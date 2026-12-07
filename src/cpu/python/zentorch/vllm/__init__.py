# ****************************************************************************
# Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ****************************************************************************

"""vLLM - zentorch integration via the plugin pattern.

Supports released vLLM 0.33.0 and 0.34.0 on PyTorch 2.14.x; other versions fall
back to the stock CPU platform.

Entry points:
- vllm.platform_plugins -> returns the ZenCPUPlatform class path
- vllm.general_plugins  -> applies the Zen-CPU patches

The patches applied at registration are listed in ``_PATCHES``.

Reference: https://blog.vllm.ai/2025/11/20/vllm-plugin-system.html
"""

from __future__ import annotations

import sys

import torch
from packaging import version as pkg_version

from zentorch._logging import get_logger
from zentorch._utils import (
    zentorch_device_supported,
    zentorch_sdpa_opted_out,
)

from zentorch.vllm._int8_moe_patch import (  # noqa: E402, F401
    _apply_int8_moe_patch_impl,
)
from zentorch.vllm._da8w8_prepack_patch import (  # noqa: E402, F401
    _apply_da8w8_prepack_patch,
)
from zentorch.vllm._da8w4_prepack_patch import (  # noqa: E402, F401
    _apply_da8w4_prepack_patch,
)
from zentorch.vllm._gdn_patch import (  # noqa: E402, F401
    _apply_gdn_patch,
)
from zentorch.vllm._import_hook import patch_now_or_on_import  # noqa: E402
from zentorch.vllm._fused_mlp_patch import (  # noqa: E402, F401
    _apply_fused_mlp_patch_impl,
)
from zentorch.vllm._decoder_prefill_sdpa_patch import (  # noqa: E402, F401
    _apply_prefill_sdpa_patch,
)
from zentorch.vllm._sampling_warmup_patch import (  # noqa: E402, F401
    _apply_sampling_warmup_patch,
)
from zentorch.vllm._sdpa_utils import zentorch_sdpa_supports_dtype  # noqa: E402

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Supported runtime
# ---------------------------------------------------------------------------
# Inclusive window of released vLLM versions validated against this plugin. The
# upper bound is explicit, not an open "< next minor" range: bump VLLM_MAX_VERSION
# after validating each new patch release.
VLLM_MIN_VERSION = "0.33.0"
VLLM_MAX_VERSION = "0.34.0"
# vLLM 0.33-0.34 pin torch 2.14.0; any 2.14.x patch release is accepted (zentorch's
# native library is minor-locked, see zentorch/__init__.py).
TORCH_VERSION = (2, 14)


def get_vllm_version() -> str | None:
    """Return the imported vLLM version string, or None if vLLM is absent."""
    if "vllm" not in sys.modules:
        return None
    return getattr(sys.modules["vllm"], "__version__", None)


def _base_version(ver: str) -> str:
    """Strip the local build suffix, e.g. 0.27.0+cpu -> 0.27.0.

    rc/dev suffixes are kept so pre-releases parse below the release and are
    rejected by ``is_supported_vllm``.
    """
    return ver.split("+")[0]


def is_supported_vllm(ver: str | None) -> bool:
    """True iff ``ver`` is a released version in the inclusive
    [VLLM_MIN_VERSION, VLLM_MAX_VERSION] window. Pre-releases and versions above
    the window are rejected.
    """
    if not ver:
        return False
    try:
        parsed = pkg_version.parse(_base_version(ver))
    except pkg_version.InvalidVersion:
        return False
    if parsed.is_prerelease:  # reject rc/dev/alpha/beta (e.g. 0.27.0rc2, 0.28.0rc1)
        return False
    return (
        pkg_version.parse(VLLM_MIN_VERSION)
        <= parsed
        <= pkg_version.parse(VLLM_MAX_VERSION)
    )


def is_supported_torch() -> bool:
    """True iff the running PyTorch is 2.14.x (the vLLM 0.33-0.34 CPU pin)."""
    from torch.torch_version import TorchVersion

    version = TorchVersion(torch.__version__)
    return TORCH_VERSION <= version < (TORCH_VERSION[0], TORCH_VERSION[1] + 1)


# ---------------------------------------------------------------------------
# CPU SDPA patch (encoder-only; opt out with ZENTORCH_SDPA=0)
# ---------------------------------------------------------------------------
# Wraps CPUAttentionBackendImpl.forward and routes encoder / encoder-only
# attention through zentorch_sdpa_attn (same op as in-tree vLLM). Decoder and
# cross-attention still use the native cpu_attention_with_kv_cache path.
# Experimental; enabled by default.

_CPU_ATTN_MODULE = "vllm.v1.attention.backends.cpu_attn"


def _run_encoder_sdpa_zentorch(self, query, key, value, output, attn_metadata):
    """Encoder-only / encoder attention via zentorch_sdpa.

    Uses attn_metadata.query_start_loc for per-sequence offsets. The sliding
    window is forwarded as flash-attn radii; the op turns those into the
    ZenDNN width. ALiBi slopes, when set, are still an additive mask.
    """
    start_loc = attn_metadata.query_start_loc
    # CPUAttentionBackendImpl stores the window as a width, -1 when disabled.
    # The op counts tokens on each side of the diagonal (W - 1).
    sliding_window = int(self.sliding_window)
    window = -1 if sliding_window < 0 else sliding_window - 1

    is_causal = attn_metadata.causal

    query = query.movedim(0, query.dim() - 2)
    key = key.movedim(0, key.dim() - 2)
    value = value.movedim(0, value.dim() - 2)

    # zentorch_sdpa has no enable_gqa arg but derives the KV head count from
    # the key tensor and maps each query head onto its KV head, so GQA/MQA
    # needs no expansion here.
    start_loc_np = start_loc.numpy()
    seq_lens = start_loc_np[1:] - start_loc_np[:-1]

    # vLLM packs all encoder sequences along the token dimension. When every
    # sequence has the same length, recover a dense BHSD batch and invoke the
    # op once. Keep the loop below for ragged batches.
    if len(seq_lens) > 0 and (seq_lens == seq_lens[0]).all():
        batch_size = len(seq_lens)
        seq_len = int(seq_lens[0])

        def _packed_hsd_to_bhsd(tensor):
            # [H, total_tokens, D] -> [B, H, S, D]
            return tensor.unflatten(1, (batch_size, seq_len)).permute(1, 0, 2, 3)

        torch.ops.zentorch.zentorch_sdpa_attn(
            _packed_hsd_to_bhsd(query),
            _packed_hsd_to_bhsd(key),
            _packed_hsd_to_bhsd(value),
            # The op writes {B, H, S, D} into `out`. vLLM's buffer is packed
            # {tokens, H, D}, so hand over the matching view and let the kernel
            # store straight into it instead of materializing a second tensor.
            output.unflatten(0, (batch_size, seq_len)).permute(0, 2, 1, 3),
            scale=self.scale,
            is_causal=is_causal,
            alibi_slopes=self.alibi_slopes,
            left_window_size=window,
            right_window_size=window,
        )
        return output

    for i in range(len(seq_lens)):
        start_q = start_loc_np[i]
        end_q = start_loc_np[i + 1]
        torch.ops.zentorch.zentorch_sdpa_attn(
            query[None, :, start_q:end_q, :],
            key[None, :, start_q:end_q, :],
            value[None, :, start_q:end_q, :],
            output[start_q:end_q, :, :].movedim(0, 1).unsqueeze(0),
            scale=self.scale,
            is_causal=is_causal,
            alibi_slopes=self.alibi_slopes,
            left_window_size=window,
            right_window_size=window,
        )
    return output


def _forward_cpu_attn_zentorch(
    self,
    layer,
    query,
    key,
    value,
    kv_cache,
    attn_metadata,
    output,
    output_scale=None,
    output_block_scale=None,
):
    """CPUAttentionBackendImpl.forward wrapper.

    Routes ONLY encoder-only / encoder attention through zentorch_sdpa; every
    other case (decoder, cross-attn with cached KV, warm-up) delegates to the
    original native forward.
    """
    from vllm.v1.attention.backend import AttentionType

    is_encoder = self.attn_type in (
        AttentionType.ENCODER_ONLY,
        AttentionType.ENCODER,
    )
    # vLLM 0.31+ sets use_zentorch_sdpa and calls zentorch_sdpa_attn itself.
    # Its caller upcasts bf16 + ALiBi to fp32 because the op builds the ALiBi
    # mask in query.dtype; this wrapper does not, so defer to vLLM.
    if (
        attn_metadata is None
        or not is_encoder
        or getattr(self, "use_zentorch_sdpa", False)
        or key is None
        or value is None
        or output_scale is not None
        or output_block_scale is not None
        or not zentorch_sdpa_supports_dtype(query.dtype)
    ):
        return self._zentorch_orig_forward(
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale,
            output_block_scale,
        )

    num_actual_tokens = attn_metadata.num_actual_tokens
    _run_encoder_sdpa_zentorch(
        self,
        query[:num_actual_tokens],
        key[:num_actual_tokens],
        value[:num_actual_tokens],
        output[:num_actual_tokens],
        attn_metadata,
    )
    return output


def _do_patch_cpu_sdpa() -> bool:
    """Wrap CPUAttentionBackendImpl.forward -> zentorch_sdpa (encoder path)."""
    if not hasattr(torch.ops.zentorch, "zentorch_sdpa"):
        logger.debug("[zentorch] zentorch_sdpa op unavailable; skipping CPU SDPA patch")
        return False
    try:
        from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackendImpl
    except ImportError:
        return False

    if hasattr(CPUAttentionBackendImpl, "_zentorch_sdpa_patched"):
        return True

    CPUAttentionBackendImpl._zentorch_orig_forward = CPUAttentionBackendImpl.forward
    CPUAttentionBackendImpl.forward = _forward_cpu_attn_zentorch
    CPUAttentionBackendImpl._zentorch_sdpa_patched = True
    logger.info(
        "[zentorch] Patched CPUAttentionBackendImpl.forward "
        "-> zentorch_sdpa (encoder-only / pooling)"
    )
    return True


def _apply_cpu_sdpa_patch() -> bool:
    """Opt out with ZENTORCH_SDPA=0 to keep vLLM's native encoder attention."""
    if zentorch_sdpa_opted_out():
        logger.debug(
            "[zentorch] CPU SDPA patch disabled (set ZENTORCH_SDPA=0 to disable)"
        )
        return False
    if not hasattr(torch.ops.zentorch, "zentorch_sdpa"):
        logger.debug("[zentorch] zentorch_sdpa op unavailable; skipping CPU SDPA patch")
        return False
    return patch_now_or_on_import(_CPU_ATTN_MODULE, _do_patch_cpu_sdpa)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
#
# Order matters only in that the import hooks must be armed before the target
# vLLM modules load; register() runs at process startup, well before that.
_PATCHES = (
    ("Int8MoE", _apply_int8_moe_patch_impl),
    ("FusedMLP", _apply_fused_mlp_patch_impl),
    ("CPUSdpa", _apply_cpu_sdpa_patch),
    ("DecoderPrefillSdpa", _apply_prefill_sdpa_patch),
    ("GatedDeltaNet", _apply_gdn_patch),
    ("CPUSamplingWarmup", _apply_sampling_warmup_patch),
    ("Da8w8Prepack", _apply_da8w8_prepack_patch),
    ("Da8w4Prepack", _apply_da8w4_prepack_patch),
)

# Names of patches whose apply() returned True in this process (test hook).
APPLIED_PATCHES: list[str] = []


def _apply_all_patches() -> None:
    """Apply every Zen-specific patch, recording the ones that took effect."""
    APPLIED_PATCHES.clear()
    for name, apply_fn in _PATCHES:
        try:
            if apply_fn():
                APPLIED_PATCHES.append(name)
        except Exception:
            logger.warning("[zentorch] Patch %s FAILED", name, exc_info=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_INITIALIZED = False


def register() -> str | None:
    """Entry-point for vllm.platform_plugins and vllm.general_plugins.

    Called multiple times by vLLM (both entry points). Patches are applied once;
    the platform class path is always returned for supported runtimes.
    """
    global _INITIALIZED

    if "vllm" not in sys.modules:
        logger.warning("[zentorch] vllm not loaded")
        return None

    vllm_ver = get_vllm_version()

    if not is_supported_vllm(vllm_ver):
        logger.warning(
            "[zentorch] Unsupported vLLM %s. This zentorch plugin supports "
            "released vLLM %s (PyTorch %d.%d) only. Falling back to the "
            "stock CPU platform.",
            vllm_ver,
            VLLM_MAX_VERSION,
            TORCH_VERSION[0],
            TORCH_VERSION[1],
        )
        return None

    if not is_supported_torch():
        logger.warning(
            "[zentorch] Unsupported PyTorch %s; vLLM %s requires PyTorch "
            "%d.%d. Falling back to the stock CPU platform.",
            torch.__version__,
            vllm_ver,
            TORCH_VERSION[0],
            TORCH_VERSION[1],
        )
        return None

    # Master hardware gate: every zentorch vLLM optimization requires AVX-512.
    # Without it, return None so vLLM falls back to the stock CpuPlatform.
    # The op is registered in both libraries, so this does not import
    # zentorch._C (that would load libzentorch.so next to libzentorch_stable.so).
    if not zentorch_device_supported("zentorch_is_avx512_supported"):
        logger.warning(
            "[zentorch] AVX-512 not detected; zentorch optimizations are "
            "disabled. Falling back to the stock vLLM CPU platform."
        )
        return None

    if not _INITIALIZED:
        _INITIALIZED = True
        logger.info(
            "[zentorch] vLLM %s detected (PyTorch %s)", vllm_ver, torch.__version__
        )
        _apply_all_patches()
        logger.info("[zentorch] Applied patches: %s", APPLIED_PATCHES)

    return "zentorch.vllm._platform.ZenCPUPlatform"
