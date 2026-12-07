# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************
"""Route Zen CPU prefill through ``zentorch_prefill_sdpa_attn``.

Mirrors https://github.com/vllm-project/vllm/pull/58298 for vLLM builds that
do not have that path yet, and calls the same op. The op runs the prefill
rows on ``zentorch_sdpa.out``: equal-length fresh prompts as one dense call,
the rest with packed ``cu_seqlens`` offsets, cached prefixes gathered from
the paged KV cache. A sliding window is forwarded as the ZenDNN width. Key
blocks are unpacked column-major for the non-AMX ISAs; the op defers to
native attention for a cached prefix in an AMX tiled cache. An fp8 KV cache
(uint8 in vLLM) is read through a float8 view and multiplied by the layer's
k/v scale, and this step's K/V get the cache writer's fp8 round trip, because
the paged kernel attends the stored values. Decode stays on the paged CPU
kernel.

``ZENTORCH_SDPA=0`` opts out, and the patch needs the op to be registered.
A vLLM that already records ``_record_prefill_split`` is left alone.
"""

from __future__ import annotations

import copy

import torch

from zentorch._logging import get_logger
from zentorch.vllm._import_hook import patch_now_or_on_import
from zentorch._prefill_sdpa import fp8_kv_cache_dtype
from zentorch.vllm._sdpa_utils import (
    zentorch_sdpa_enabled,
    zentorch_sdpa_supports_dtype,
)

logger = get_logger(__name__)

_TARGET_MODULE = "vllm.v1.attention.backends.cpu_attn"
_PATCH_MARKER = "_zentorch_prefill_sdpa_patched"


def should_use_zentorch_prefill_sdpa(
    attn_type: str,
    alibi_slopes: torch.Tensor | None,
    sliding_window: int | None,
    logits_soft_cap: float | None,
    sinks: torch.Tensor | None,
    kv_quant_mode: int,
    kv_sharing_target_layer_name: str | None,
    dtype: torch.dtype,
    kv_cache_dtype: str | None = None,
) -> bool:
    """True for plain decoder self-attention that zentorch_sdpa can run."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.kv_cache_interface import KVQuantMode

    if attn_type != AttentionType.DECODER or alibi_slopes is not None:
        return False
    if logits_soft_cap or sinks is not None:
        return False
    # Gemma KV-shared layers project Q only and pass key/value as None.
    if kv_sharing_target_layer_name is not None:
        return False
    # A cached prefix has to be decoded out of the quantized cache, which is
    # only implemented for the per-tensor fp8 formats the CPU cache writer
    # produces.
    if kv_quant_mode != KVQuantMode.NONE and (
        kv_quant_mode != KVQuantMode.FP8_PER_TENSOR
        or fp8_kv_cache_dtype(kv_cache_dtype) is None
    ):
        return False
    return zentorch_sdpa_supports_dtype(dtype)


def _model_dtype() -> torch.dtype:
    try:
        from vllm.config import get_current_vllm_config_or_none
    except ImportError:
        from vllm.config import (
            get_current_vllm_config as get_current_vllm_config_or_none,
        )

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return torch.bfloat16
    return vllm_config.model_config.dtype


def _group_uses_zentorch_prefill_sdpa(builder) -> bool:
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention import Attention

    layers = get_layers_from_vllm_config(
        builder.vllm_config, Attention, builder.layer_names
    )
    return any(
        getattr(layer.impl, "use_zentorch_prefill_sdpa", False)
        for layer in layers.values()
    )


def _record_prefill_split(builder, attn_metadata, common_attn_metadata) -> None:
    from vllm import envs
    from vllm.v1.attention.backends.cpu_attn import ops
    from vllm.v1.attention.backends.utils import split_decodes_prefills_and_extends

    if (
        attn_metadata.dynamic_causal is not None
        or common_attn_metadata.seq_lens_cpu_upper_bound is None
    ):
        return

    decode_threshold = builder.reorder_batch_threshold or 1
    (
        _,
        num_extends,
        num_fresh_prefills,
        _,
        extend_tokens,
        fresh_prefill_tokens,
    ) = split_decodes_prefills_and_extends(
        common_attn_metadata, decode_threshold=decode_threshold
    )
    num_prefill_reqs = int(num_extends) + int(num_fresh_prefills)
    if not num_prefill_reqs:
        return
    num_prefill_tokens = int(extend_tokens) + int(fresh_prefill_tokens)
    num_reqs = common_attn_metadata.num_reqs
    num_native_reqs = num_reqs - num_prefill_reqs
    num_native_tokens = common_attn_metadata.num_actual_tokens - num_prefill_tokens
    query_start_loc = attn_metadata.query_start_loc

    attn_metadata.num_native_reqs = num_native_reqs
    attn_metadata.num_native_tokens = num_native_tokens
    attn_metadata.prefill_query_start_loc = (
        query_start_loc[num_native_reqs : num_reqs + 1] - num_native_tokens
    )
    if num_native_reqs:
        attn_metadata.native_scheduler_metadata = ops.cpu_attn_get_scheduler_metadata(
            num_reqs=num_native_reqs,
            num_heads=builder.num_heads,
            num_kv_heads=builder.num_kv_heads,
            head_dim=builder.head_dim,
            seq_lens=attn_metadata.seq_lens[:num_native_reqs],
            dtype=builder.dtype,
            query_start_loc=query_start_loc[: num_native_reqs + 1],
            causal=attn_metadata.causal,
            sliding_window_size=builder.window_size,
            isa=builder.isa,
            enable_kv_split=envs.VLLM_CPU_ATTN_SPLIT_KV,
            dynamic_causal=attn_metadata.dynamic_causal,
            kv_cache_dtype=builder.kv_cache_dtype,
        )


def _do_patch_prefill_sdpa() -> bool:
    from vllm.v1.attention.backends.cpu_attn import (
        CPUAttentionBackendImpl,
        CPUAttentionMetadataBuilder,
    )
    from vllm.v1.kv_cache_interface import get_kv_quant_mode

    if hasattr(CPUAttentionMetadataBuilder, "_record_prefill_split"):
        logger.debug("[zentorch] vLLM already routes prefill through zentorch_sdpa")
        return False
    if getattr(CPUAttentionBackendImpl, _PATCH_MARKER, False):
        return True

    orig_impl_init = CPUAttentionBackendImpl.__init__
    orig_forward = CPUAttentionBackendImpl.forward
    orig_builder_init = CPUAttentionMetadataBuilder.__init__
    orig_build = CPUAttentionMetadataBuilder.build

    def _impl_init(self, *args, **kwargs):
        orig_impl_init(self, *args, **kwargs)
        self.use_zentorch_prefill_sdpa = should_use_zentorch_prefill_sdpa(
            attn_type=self.attn_type,
            alibi_slopes=self.alibi_slopes,
            sliding_window=self.sliding_window,
            logits_soft_cap=self.logits_soft_cap,
            sinks=self.sinks,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
            kv_sharing_target_layer_name=self.kv_sharing_target_layer_name,
            dtype=_model_dtype(),
            kv_cache_dtype=self.kv_cache_dtype,
        )

    def _forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        *args,
        **kwargs,
    ):
        prefill_loc = getattr(attn_metadata, "prefill_query_start_loc", None)
        # Encoder-only attention (EmbeddingGemma) does not bind a paged
        # decoder cache, so kv_cache stays a rank-1 placeholder.
        if (
            attn_metadata is not None
            and self.attn_type == "decoder"
            and getattr(self, "use_zentorch_prefill_sdpa", False)
            and prefill_loc is not None
        ):
            num_blocks, num_kv_heads, block_size, _ = kv_cache.size()
            key_cache, value_cache = kv_cache.view(
                (num_blocks, num_kv_heads, block_size * 2, -1)
            ).chunk(2, dim=2)
            # The same op vLLM's own CPU backend calls once it routes prefill
            # through zentorch, so patched and native-vLLM runs share a kernel.
            if torch.ops.zentorch.zentorch_prefill_sdpa_attn(
                query,
                key,
                value,
                output,
                key_cache,
                value_cache,
                prefill_loc,
                attn_metadata.seq_lens,
                attn_metadata.block_table,
                attn_metadata.num_native_reqs,
                attn_metadata.num_native_tokens,
                self.scale,
                self.sliding_window,
                attn_metadata.causal,
                layer.isa not in ("amx", "amx_fp8"),
                self.kv_cache_dtype,
                layer._k_scale_float,
                layer._v_scale_float,
            ):
                if attn_metadata.num_native_reqs == 0:
                    return output
                attn_metadata = copy.copy(attn_metadata)
                attn_metadata.num_actual_tokens = attn_metadata.num_native_tokens
                attn_metadata.query_start_loc = attn_metadata.query_start_loc[
                    : attn_metadata.num_native_reqs + 1
                ]
                attn_metadata.seq_lens = attn_metadata.seq_lens[
                    : attn_metadata.num_native_reqs
                ]
                attn_metadata.block_table = attn_metadata.block_table[
                    : attn_metadata.num_native_reqs
                ]
                attn_metadata.scheduler_metadata = (
                    attn_metadata.native_scheduler_metadata
                )
                attn_metadata.prefill_query_start_loc = None
        return orig_forward(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            *args,
            **kwargs,
        )

    def _builder_init(self, *args, **kwargs):
        orig_builder_init(self, *args, **kwargs)
        self.use_zentorch_prefill_sdpa = _group_uses_zentorch_prefill_sdpa(self)
        if self.use_zentorch_prefill_sdpa and hasattr(
            self, "_init_reorder_batch_threshold"
        ):
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

    def _build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        attn_metadata = orig_build(
            self, common_prefix_len, common_attn_metadata, fast_build
        )
        if getattr(self, "use_zentorch_prefill_sdpa", False):
            _record_prefill_split(self, attn_metadata, common_attn_metadata)
        return attn_metadata

    CPUAttentionBackendImpl.__init__ = _impl_init
    CPUAttentionBackendImpl.forward = _forward
    CPUAttentionMetadataBuilder.__init__ = _builder_init
    CPUAttentionMetadataBuilder.build = _build
    setattr(CPUAttentionBackendImpl, _PATCH_MARKER, True)
    logger.info(
        "[zentorch] Patched CPUAttentionBackendImpl -> "
        "zentorch_prefill_sdpa_attn (prefill)"
    )
    return True


def _apply_prefill_sdpa_patch() -> bool:
    """Apply the prefill SDPA patch. ``ZENTORCH_SDPA=0`` opts out."""
    if not zentorch_sdpa_enabled("zentorch_prefill_sdpa_attn"):
        logger.debug("[zentorch] prefill SDPA patch disabled or op unavailable")
        return False
    return patch_now_or_on_import(_TARGET_MODULE, _do_patch_prefill_sdpa)
