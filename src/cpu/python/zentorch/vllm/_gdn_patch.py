# ****************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ****************************************************************************

"""Override ``QwenGatedDeltaNetAttention.forward_cpu`` so that the GDN core
and the gated RMSNorm of a layer run in one ZenDNN ``gdn`` call, for bf16 and
fp16 activations alike.

``forward_cpu_zen`` keeps vLLM's projections and ``out_proj`` and hands
everything between them (conv1d, gating, delta rule, gated RMSNorm) to the
opaque op ``gdn_attention_core_norm_cpu``. The op picks the kernels per layer
at its first step, because vLLM binds ``layer.kv_cache`` only after the compile
run and what ZenDNN takes depends on the cache:

- ZenDNN runs the core (``zentorch_gdn_core``) when the conv weight and state
  hold the activation type and the conv state keeps W - 1 taps (no
  speculative decoding), and either its native kernels cover the layer or the
  activations are fp16: ZenDNN then runs its reference kernel, as vLLM's CPU
  core runs fp16 only through triton-cpu. The gated RMSNorm runs in the same
  call when it is vLLM's norm-before-gate ``RMSNormGated`` over one head, else
  ``layer.norm`` follows.
- Other layers run vLLM's CPU core (its speculative path included), then
  ``layer.norm``.

fp32 activations, and bf16 ones on a CPU where ZenDNN's native GDN kernels do
not run, keep vLLM's ``forward_cpu``. Enabled by default; set
``ZENTORCH_GDN=0`` to keep vLLM's ``forward_cpu`` for every dtype.

vLLM mamba / FLA submodules are imported lazily, after the deferred import
hook fires, so loading this module during plugin registration stays side-effect
free.

``vllm.utils.torch_utils`` is bound as a module object, and only when the
deferred patch runs (``_do_patch_gdn``), never at import: since vLLM 0.33 that
module resolves the current platform while it executes, so importing it while
vLLM loads this plugin re-enters plugin loading and fails with a circular
import. Going through the module also defers the ``LayerNameType`` annotation,
which torch's ``infer_schema`` eval()s against this module's globals at op
registration time.
"""

from __future__ import annotations

import os

import torch
from einops import rearrange

from zentorch._logging import get_logger
from zentorch.vllm._import_hook import patch_now_or_on_import

logger = get_logger(__name__)

# vllm.utils.torch_utils, bound by _do_patch_gdn (see the module docstring).
_vllm_torch_utils = None

__all__ = ["_apply_gdn_patch"]

# vLLM 0.27 target: QwenGatedDeltaNetAttention (Qwen3-Next / Qwen3.5) is the
# GatedDeltaNet class that owns forward_cpu and binds it as _forward_method on
# CPU. The import hook patches the class before any instance is constructed, so
# __init__'s ``self._forward_method = self.forward_cpu`` binds the override.
_TARGET_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"

PAD_SLOT_ID: int = -1

_CORE_OP_REGISTERED = False

# Whether this CPU runs ZenDNN's native GDN kernels; decided once by
# _apply_gdn_patch.
_zendnn_native = False

_FLOAT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SSM_STATE_DTYPES = (torch.float32, torch.bfloat16)


def _gdn_enabled() -> bool:
    """Enabled by default; set ``ZENTORCH_GDN=0`` to force vLLM's native path."""
    return os.environ.get("ZENTORCH_GDN", "1") != "0"


def _conv_weights(layer) -> torch.Tensor:
    """Return the plain ``(dim, width)`` conv weight for ZenDNN.

    On CPUs with AVX512-BF16 (or Arm BF16) vLLM packs ``conv1d.weight`` in
    place at load time for its own kernel and stashes the un-packed copy;
    prefer that when present.
    """
    unpacked = getattr(layer.conv1d, "_cpu_unpacked_conv_weight", None)
    if unpacked is not None:
        return unpacked
    w = layer.conv1d.weight
    return w.view(w.size(0), w.size(2))


def _gdn_layer_metadata(layer_name):
    """The GDN layer and its metadata for this step, or None when the step
    has nothing to compute (profiling run, no tokens)."""
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    layer_name = _vllm_torch_utils._resolve_layer_name(layer_name)
    forward_context = get_forward_context()
    layer = forward_context.no_compile_layers[layer_name]
    attn_metadata = forward_context.attn_metadata

    if isinstance(attn_metadata, dict):
        attn_metadata = attn_metadata.get(layer.prefix)
    if attn_metadata is None:
        return None
    if not isinstance(attn_metadata, GDNAttentionMetadata):
        raise TypeError(
            "attn_metadata must be GDNAttentionMetadata; got "
            f"{type(attn_metadata).__name__}"
        )

    if attn_metadata.num_actual_tokens == 0:
        return None
    return layer, attn_metadata


def _check_nonspec(attn_metadata) -> None:
    """The non-speculative batch ``zentorch_gdn_core`` takes.

    Explicit runtime checks (not ``assert``) so they survive ``python -O``.
    """
    if (
        attn_metadata.spec_sequence_masks is not None
        or attn_metadata.num_accepted_tokens is not None
    ):
        raise NotImplementedError(
            "speculative decode is not supported by the ZenDNN CPU GDN core."
        )
    if attn_metadata.non_spec_state_indices_tensor is None:
        raise RuntimeError(
            "attn_metadata.non_spec_state_indices_tensor must not be None"
        )
    if attn_metadata.non_spec_query_start_loc is None:
        raise RuntimeError(
            "attn_metadata.non_spec_query_start_loc must not be None"
        )


def _gdn_attention_core_norm_cpu(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: _vllm_torch_utils.LayerNameType,
) -> None:
    """GDN core followed by the layer's gated RMSNorm, written to
    ``core_attn_out``.

    Where ZenDNN runs the core and the norm fits it, one ``gdn`` call runs
    both: a bf16 core output is rounded to bf16 before the norm, as the
    unfused pair does, and an fp16 one stays fp32 through it. Otherwise
    ``layer.norm`` follows the core, ZenDNN's or vLLM's. Rows the core does
    not write stay zero, and the norm keeps them zero.

    Registered as an opaque custom op so torch.compile treats it as a single
    external call and never specialises on the per-step integer fields of
    ``attn_metadata`` (num_decodes / num_prefills / token counts).
    """
    found = _gdn_layer_metadata(layer_name)
    if found is None:
        return
    layer, attn_metadata = found
    on_zendnn, fused_norm = _layer_route(layer, mixed_qkv.dtype)
    if on_zendnn:
        _zendnn_core(
            layer,
            attn_metadata,
            mixed_qkv,
            b,
            a,
            core_attn_out,
            z=z if fused_norm else None,
        )
        if fused_norm:
            return
    else:
        torch.ops.vllm.cpu_gdn_attention_core(
            mixed_qkv, b, a, core_attn_out, layer_name
        )
    core_attn_out.copy_(layer.norm(core_attn_out, z))


def _gdn_attention_core_norm_cpu_fake(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: _vllm_torch_utils.LayerNameType,
) -> None:
    return None


def _register_core_op() -> None:
    """Register ``torch.ops.zentorch.gdn_attention_core_norm_cpu`` (idempotent)."""
    global _CORE_OP_REGISTERED
    if _CORE_OP_REGISTERED or hasattr(
        torch.ops.zentorch, "gdn_attention_core_norm_cpu"
    ):
        _CORE_OP_REGISTERED = True
        return

    from torch.library import Library

    # A FRAGMENT of the C++-defined "zentorch" library so the op lives in the
    # zentorch namespace alongside the kernels it dispatches to. Kept at
    # module scope: the op's lifetime is tied to this Library object.
    global _zentorch_lib
    _zentorch_lib = Library("zentorch", "FRAGMENT")
    _vllm_torch_utils.direct_register_custom_op(
        op_name="gdn_attention_core_norm_cpu",
        op_func=_gdn_attention_core_norm_cpu,
        mutates_args=["core_attn_out"],
        fake_impl=_gdn_attention_core_norm_cpu_fake,
        target_lib=_zentorch_lib,
    )
    _CORE_OP_REGISTERED = True


def forward_cpu_zen(
    self, hidden_states: torch.Tensor, output: torch.Tensor | None = None
) -> torch.Tensor | None:
    """Drop-in ``QwenGatedDeltaNetAttention.forward_cpu``: vLLM's projections
    and ``out_proj`` around ``gdn_attention_core_norm_cpu``, which runs the core
    and the gated RMSNorm.

    fp16 always takes it, bf16 when ZenDNN's native GDN kernels run on this
    CPU; fp32, and bf16 otherwise, delegate to vLLM's ``forward_cpu``
    unchanged.
    """
    dtype = hidden_states.dtype
    if dtype != torch.float16 and not (dtype == torch.bfloat16 and _zendnn_native):
        # vLLM's own forward_cpu, saved on the class by the patcher.
        return type(self)._zentorch_orig_forward_cpu(self, hidden_states)

    # Explicit runtime check (not ``assert``) so it survives ``python -O``.
    if hasattr(self, "in_proj_qkv"):
        raise NotImplementedError(
            "LoRA is not supported on the zentorch CPU GDN attention path."
        )

    mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
    ba, _ = self.in_proj_ba(hidden_states)

    if self.gqa_interleaved_layout:
        query, key, value, z, b, a = self.fix_query_key_value_ordering(
            mixed_qkvz, ba
        )
        query, key, value = (
            rearrange(x, "l p d -> l (p d)") for x in (query, key, value)
        )
        mixed_qkv = torch.cat((query, key, value), dim=-1)
    else:
        qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
        z_size = self.value_dim // self.tp_size
        mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
        z = z.reshape(z.size(0), -1, self.head_v_dim)
        b, a = ba.chunk(2, dim=-1)

    num_tokens = hidden_states.size(0)
    core_attn_out = torch.zeros(
        (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )

    torch.ops.zentorch.gdn_attention_core_norm_cpu(
        mixed_qkv,
        b,
        a,
        z.reshape(core_attn_out.shape),
        core_attn_out,
        _vllm_torch_utils._encode_layer_name(self.prefix),
    )
    core_attn_out = core_attn_out.flatten(-2)  # ... h d -> ... (h d)

    out, _ = self.out_proj(core_attn_out)

    if output is None:
        # vLLM 0.27 contract: return the projected output directly.
        return out

    # Legacy contract: write into the caller-provided buffer.
    output[:num_tokens] = out
    return None


def _do_patch_gdn() -> bool:
    """Swap ``QwenGatedDeltaNetAttention.forward_cpu`` -> ``forward_cpu_zen``."""
    global _vllm_torch_utils
    import vllm.utils.torch_utils as _vllm_torch_utils

    try:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
    except ImportError:
        logger.debug(
            "[zentorch] QwenGatedDeltaNetAttention not importable; skip GDN patch"
        )
        return False

    if getattr(QwenGatedDeltaNetAttention, "_zentorch_gdn_patched", False):
        return True

    _register_core_op()
    QwenGatedDeltaNetAttention._zentorch_orig_forward_cpu = (
        QwenGatedDeltaNetAttention.forward_cpu
    )
    QwenGatedDeltaNetAttention.forward_cpu = forward_cpu_zen
    QwenGatedDeltaNetAttention._zentorch_gdn_patched = True
    logger.info(
        "[zentorch] Patched QwenGatedDeltaNetAttention.forward_cpu "
        "-> forward_cpu_zen (%s)",
        "bf16 and fp16 GDN core and gated norm on ZenDNN gdn"
        if _zendnn_native
        else "fp16 GDN core and gated norm on ZenDNN gdn; bf16 / fp32 stay native",
    )
    return True


def _zendnn_native_cpu() -> bool:
    """Whether ZenDNN's native GDN kernels (AVX512-F/BW/VL and AVX512-BF16)
    run on this CPU. Without them bf16 layers keep vLLM's ``forward_cpu``,
    which is faster than ZenDNN's reference kernel."""
    if torch.ops.zentorch.zentorch_gdn_native_supported():
        return True
    logger.info(
        "[zentorch] ZenDNN's native GDN kernels need AVX512-F/BW/VL and "
        "AVX512-BF16: bf16 GDN layers stay on vLLM's forward_cpu, fp16 ones "
        "run ZenDNN's reference kernel"
    )
    return False


def _conv_state_len(layer) -> int:
    """Taps the conv-state pool keeps per slot: W - 1, or more when vLLM
    widens it for speculative decoding."""
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    conv = layer.kv_cache[0]
    return conv.size(-1) if is_conv_state_dim_first() else conv.size(-2)


def _layer_route(layer, dtype: torch.dtype) -> tuple[bool, bool]:
    """Whether ZenDNN runs the core of ``layer`` with ``dtype`` activations, and
    whether its gated RMSNorm runs in the same call; decided at the layer's
    first step in that dtype and cached on it.

    ZenDNN takes a layer whose conv weight and state hold the activation type,
    whose conv state is exactly W - 1 taps wide (no speculative decoding),
    whose SSM state is f32 or bf16 and whose A_log and dt_bias are f32, bf16
    or f16. It runs bf16 where its native kernels cover the shape (vLLM's
    core is faster than its reference kernel) and fp16 wherever it takes the
    layer. The norm fuses when it is vLLM's norm-before-gate RMSNormGated over
    one head.
    """
    routes = getattr(layer, "_zentorch_gdn_route", None)
    if routes is None:
        routes = layer._zentorch_gdn_route = {}
    route = routes.get(dtype)
    if route is not None:
        return route
    w = _conv_weights(layer)
    bias = layer.conv1d.bias
    norm = layer.norm
    width = w.size(-1)
    takes = (
        w.dtype == dtype
        and (bias is None or bias.dtype == dtype)
        and layer.kv_cache[0].dtype == dtype
        and _conv_state_len(layer) == width - 1
        and layer.kv_cache[1].dtype in _SSM_STATE_DTYPES
        and layer.A_log.dtype in _FLOAT_DTYPES
        and layer.dt_bias.dtype in _FLOAT_DTYPES
    )
    native = takes and bool(
        torch.ops.zentorch.zentorch_gdn_native_supported(
            layer.num_k_heads // layer.tp_size,
            layer.num_v_heads // layer.tp_size,
            layer.head_k_dim,
            layer.head_v_dim,
            width,
        )
    )
    on_zendnn = native or (takes and dtype == torch.float16)
    fused_norm = (
        on_zendnn
        and norm.norm_before_gate
        and norm.group_size in (None, layer.head_v_dim)
        and norm.activation in ("silu", "swish", "sigmoid")
    )
    route = routes[dtype] = (on_zendnn, fused_norm)
    if not (native and fused_norm):
        if native:
            core = "ZenDNN's native kernels"
        elif on_zendnn:
            core = "ZenDNN's reference kernel"
        else:
            core = "vLLM's CPU core"
        logger.info(
            "[zentorch] GDN layer %s (%s): core on %s, gated norm %s",
            getattr(layer, "prefix", "?"),
            dtype,
            core,
            "fused" if fused_norm else "by layer.norm",
        )
    return route


def _zendnn_core(
    layer,
    attn_metadata,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_attn_out: torch.Tensor,
    *,
    z: torch.Tensor | None,
) -> None:
    """The non-speculative GDN core of one step in one ZenDNN ``gdn`` call,
    with ``layer.norm`` (gated RMSNorm) fused when ``z`` is given."""
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    _check_nonspec(attn_metadata)
    conv_state = layer.kv_cache[0]
    if is_conv_state_dim_first():
        conv_state = conv_state.transpose(-1, -2)  # view as (slots, width-1, dim)
    norm = (
        {}
        if z is None
        else {
            "z": z,
            "norm_weight": layer.norm.weight,
            "norm_eps": layer.norm.eps,
            "norm_gate": layer.norm.activation,
        }
    )
    torch.ops.zentorch.zentorch_gdn_core.out(
        mixed_qkv,
        b,
        a,
        layer.A_log,
        layer.dt_bias,
        _conv_weights(layer),
        layer.conv1d.bias,
        conv_state,
        layer.kv_cache[1],
        attn_metadata.non_spec_state_indices_tensor,
        attn_metadata.non_spec_query_start_loc,
        attn_metadata.has_initial_state,
        num_decodes=attn_metadata.num_decodes,
        num_prefills=attn_metadata.num_prefills,
        num_k_heads=layer.num_k_heads // layer.tp_size,
        head_k_dim=layer.head_k_dim,
        silu=layer.activation == "silu",
        pad_slot_id=PAD_SLOT_ID,
        **norm,
        out=core_attn_out,
    )


def _apply_gdn_patch() -> bool:
    """Opt out with ZENTORCH_GDN=0 to keep vLLM's native CPU GDN attention."""
    if not _gdn_enabled():
        logger.debug("[zentorch] GDN patch disabled (ZENTORCH_GDN=0)")
        return False
    global _zendnn_native
    _zendnn_native = _zendnn_native_cpu()
    return patch_now_or_on_import(_TARGET_MODULE, _do_patch_gdn)
