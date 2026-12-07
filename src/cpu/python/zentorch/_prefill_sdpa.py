# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************
"""Prefill attention through zentorch_sdpa.out, with no vLLM imports.

Equal-length fresh prefills use one dense ``zentorch_sdpa.out`` call. Unequal
fresh prefills and cached-prefix prefills use the same op with packed
``cu_seqlens`` offsets. A sliding window is forwarded as
``sliding_window_size``. Key blocks are unpacked column-major
``[head_dim, block_size]`` for the non-AMX layouts; values stay token-major.
An fp8 KV cache (uint8 storage) is read through a float8 view and multiplied
by the k/v scale. This step's K/V get the same fp8 round trip as the cache
writer, because attention runs on the stored values.

``zentorch_prefill_sdpa`` reads its batch shape off a plain object
(``prefill_query_start_loc``, ``seq_lens``, ``block_table``,
``num_native_reqs``, ``num_native_tokens``). A cached prefix is any request
whose query length differs from its ``seq_lens`` entry. The vLLM patch builds
that object; nothing here imports vLLM.
"""

from __future__ import annotations

import torch

# vLLM allocates an fp8 KV cache as uint8 and the CPU writer stores each element
# as quant(x / scale). Same mapping as parse_fp8_kv_dtype in csrc/cpu/cpu_attn.cpp.
_FP8_KV_CACHE_DTYPES = {
    "fp8": torch.float8_e4m3fn,
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}


# kv_cache_dtype values whose cache holds plain floating-point K/V.
_UNQUANTIZED_KV_CACHE_DTYPES = (None, "auto", "bfloat16", "float16")
_FLOAT_KV_CACHE_STORAGE = (torch.bfloat16, torch.float16, torch.float32)


def fp8_kv_cache_dtype(kv_cache_dtype: str | None) -> torch.dtype | None:
    """The float8 dtype behind a uint8 KV cache, or None for an unquantized one."""
    return _FP8_KV_CACHE_DTYPES.get(kv_cache_dtype or "auto")


def _kv_cache_readable(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_cache_dtype: str | None,
    fp8_dtype: torch.dtype | None,
) -> bool:
    """True when both caches hold a format ``_gather_cached`` can decode.

    That is floating-point K/V for an unquantized ``kv_cache_dtype``, or byte
    storage for a per-tensor fp8 one. Any other format (per-token-head int8 or
    fp8, nvfp4, ...) would be copied into K/V as raw codes.
    """
    if fp8_dtype is not None:
        storage = (torch.uint8, fp8_dtype)
    elif kv_cache_dtype in _UNQUANTIZED_KV_CACHE_DTYPES:
        storage = _FLOAT_KV_CACHE_STORAGE
    else:
        return False
    return key_cache.dtype in storage and value_cache.dtype in storage


def _fp8_round_trip(
    tensor: torch.Tensor, fp8_dtype: torch.dtype, scale: float
) -> torch.Tensor:
    """``tensor`` as the CPU cache writer stores it, read back like a cached prefix.

    The writer stores ``fp8(float(x) * (1 / scale))`` with the reciprocal in
    fp32, rounding to nearest even and saturating at the fp8 maximum.
    """
    scaled = tensor
    if scale != 1.0:
        scaled = tensor.float() * (1.0 / torch.tensor(scale, dtype=torch.float32))
    limit = torch.finfo(fp8_dtype).max
    out = scaled.clamp(-limit, limit).to(fp8_dtype).to(tensor.dtype)
    if scale != 1.0:
        out.mul_(scale)
    return out


def _gather_cached(
    cache: torch.Tensor,
    block_row: torch.Tensor,
    token_start: int,
    n_tokens: int,
    out: torch.Tensor,
    *,
    column_major: bool,
) -> None:
    """Write ``n_tokens`` cached tokens, starting at ``token_start``, into ``out``.

    Values are stored token-major, ``[block_size, head_dim]`` per head. VEC,
    VEC16, NEON, RVV, VXE, and VSX store keys column-major,
    ``[head_dim, block_size]``. ``out`` is ``[n_tokens, heads, dim]``. An fp8
    cache keeps the same layout with one byte per element; pass it as a float8
    view so ``copy_`` decodes it (exactly) rather than casting the raw bytes.
    The caller applies the k/v scale.
    """
    if n_tokens <= 0:
        return
    block_size = int(cache.size(2))
    heads, dim = out.size(1), out.size(2)
    head_stride = cache.stride(1)
    first_block, offset_in_block = divmod(token_start, block_size)
    remaining = n_tokens
    written = 0
    block_idx = first_block

    def _block_tokens(block_id: int) -> torch.Tensor:
        slab = cache[block_id]
        if column_major:
            laid = torch.as_strided(
                slab,
                size=(heads, dim, block_size),
                stride=(head_stride, block_size, 1),
            )
            return laid.permute(2, 0, 1)
        return slab.transpose(0, 1)

    while remaining > 0 and block_idx < block_row.shape[0]:
        take = min(block_size - offset_in_block, remaining)
        tokens = _block_tokens(int(block_row[block_idx]))
        out[written : written + take].copy_(
            tokens[offset_in_block : offset_in_block + take]
        )
        written += take
        remaining -= take
        offset_in_block = 0
        block_idx += 1


def _pack_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    start_loc: list[int],
    seq_lens: list[int],
    block_table: torch.Tensor,
    *,
    key_column_major: bool,
    sliding_window_size: int = 0,
    is_causal: bool = True,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, list[int]] | None:
    """Pack K/V and return the token count actually stored for each request.

    An extend's prefix is gathered from the cache into one buffer and its
    current chunk is copied in after that prefix. A causal sliding window
    only needs the last ``window - 1`` prefix tokens. A fresh prefill is the
    current chunk only. Returns ``None`` when a block row cannot hold
    ``prefix_len``; a shorter offset list cannot stand in for the missing
    tokens. The returned lengths are what ``cu_seqlens_k`` must use.
    """
    spans: list[tuple[int, int, int, int]] = []
    total = 0
    for i, seq_len in enumerate(seq_lens):
        q0, q1 = start_loc[i], start_loc[i + 1]
        query_len = q1 - q0
        prefix_len = seq_len - query_len
        block_row = block_table[i]
        token_start = 0
        n_prefix = 0
        if prefix_len > 0:
            if block_row.numel() == 0:
                return None
            for cache in (key_cache, value_cache):
                block_size = int(cache.size(2))
                if int(block_row.shape[0]) * block_size < prefix_len:
                    return None
            if is_causal and sliding_window_size > 0:
                n_prefix = min(prefix_len, max(sliding_window_size - 1, 0))
            else:
                n_prefix = prefix_len
            token_start = prefix_len - n_prefix
        spans.append((q0, q1, token_start, n_prefix))
        total += n_prefix + query_len

    if len(spans) == 1 and spans[0][3] == 0:
        q0, q1 = spans[0][0], spans[0][1]
        return key[q0:q1], value[q0:q1], [q1 - q0]

    packed_key = key.new_empty((total, key.size(1), key.size(2)))
    packed_value = value.new_empty((total, value.size(1), value.size(2)))
    k_lens: list[int] = []
    offset = 0
    for i, (q0, q1, token_start, n_prefix) in enumerate(spans):
        if n_prefix:
            _gather_cached(
                key_cache,
                block_table[i],
                token_start,
                n_prefix,
                packed_key[offset : offset + n_prefix],
                column_major=key_column_major,
            )
            _gather_cached(
                value_cache,
                block_table[i],
                token_start,
                n_prefix,
                packed_value[offset : offset + n_prefix],
                column_major=False,
            )
            if k_scale != 1.0:
                packed_key[offset : offset + n_prefix].mul_(k_scale)
            if v_scale != 1.0:
                packed_value[offset : offset + n_prefix].mul_(v_scale)
        end = offset + n_prefix + (q1 - q0)
        packed_key[offset + n_prefix : end].copy_(key[q0:q1])
        packed_value[offset + n_prefix : end].copy_(value[q0:q1])
        k_lens.append(end - offset)
        offset = end
    return packed_key, packed_value, k_lens


def _uniform_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    num_reqs: int,
    seq_len: int,
    scale: float,
    sliding_window_size: int,
    is_causal: bool,
) -> None:
    """Equal-length fresh prefill: packed tokens to one dense SDPA."""

    def _packed_to_bhsd(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.unflatten(0, (num_reqs, seq_len)).permute(0, 2, 1, 3)

    torch.ops.zentorch.zentorch_sdpa.out(
        _packed_to_bhsd(query),
        _packed_to_bhsd(key),
        _packed_to_bhsd(value),
        dropout_p=0.0,
        is_causal=is_causal,
        scale=scale,
        sliding_window_size=sliding_window_size,
        out=_packed_to_bhsd(output),
    )


def _varlen_out(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens_q: list[int],
    output: torch.Tensor,
    scale: float,
    cu_seqlens_k: list[int] | None = None,
    sliding_window_size: int = 0,
    is_causal: bool = True,
) -> None:
    torch.ops.zentorch.zentorch_sdpa.out(
        query,
        key,
        value,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        is_causal=is_causal,
        scale=scale,
        sliding_window_size=sliding_window_size,
        out=output,
    )


def zentorch_prefill_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    attn_metadata,
    scale: float,
    sliding_window: int | None = None,
    is_causal: bool = True,
    key_column_major: bool = True,
    kv_cache_dtype: str | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> bool:
    """Fill the prefill suffix of ``output``. Decode rows are left untouched.

    Returns ``False`` when the KV cache is neither unquantized nor per-tensor
    fp8 (checked against the cache tensors, not only ``kv_cache_dtype``), when
    a cached prefix is not fully present in the block table, or when a cached
    prefix sits in an AMX tiled cache (``key_column_major=False``). The caller
    must run native attention. With an fp8 ``kv_cache_dtype``,
    ``k_scale``/``v_scale`` dequantize a cached prefix, and this step's K/V are
    rounded through fp8 to match the cache.
    """
    fp8_dtype = fp8_kv_cache_dtype(kv_cache_dtype)
    if not _kv_cache_readable(key_cache, value_cache, kv_cache_dtype, fp8_dtype):
        return False
    # None and -1 are "no window". A positive width is the ZenDNN width.
    window = 0 if sliding_window is None or sliding_window < 0 else sliding_window
    query_start_loc = getattr(attn_metadata, "prefill_query_start_loc", None)
    if query_start_loc is None or query_start_loc.numel() < 2:
        return True

    start_loc = [int(offset) for offset in query_start_loc.tolist()]
    query_lens = [
        end - start for start, end in zip(start_loc[:-1], start_loc[1:], strict=True)
    ]
    if not query_lens:
        return True
    first_req = attn_metadata.num_native_reqs
    num_prefill_reqs = len(query_lens)
    seq_lens = [int(length) for length in attn_metadata.seq_lens[first_req:].tolist()][
        :num_prefill_reqs
    ]
    # A query shorter than its sequence reads a cached prefix. AMX keeps a tiled
    # key cache that _gather_cached cannot read.
    if not key_column_major and query_lens != seq_lens:
        return False

    first_token = attn_metadata.num_native_tokens
    end_token = first_token + start_loc[-1]

    prefill_query = query[first_token:end_token]
    prefill_key = key[first_token:end_token]
    prefill_value = value[first_token:end_token]
    prefill_output = output[first_token:end_token]
    if fp8_dtype is not None:
        # The paged kernel attends what an fp8 cache stores, not the bf16 K/V.
        prefill_key = _fp8_round_trip(prefill_key, fp8_dtype, k_scale)
        prefill_value = _fp8_round_trip(prefill_value, fp8_dtype, v_scale)
    if query_lens == seq_lens and len(set(seq_lens)) == 1:
        _uniform_sdpa(
            prefill_query,
            prefill_key,
            prefill_value,
            prefill_output,
            num_prefill_reqs,
            seq_lens[0],
            scale,
            window,
            is_causal,
        )
        return True

    if query_lens == seq_lens:
        _varlen_out(
            prefill_query,
            prefill_key,
            prefill_value,
            start_loc,
            prefill_output,
            scale,
            sliding_window_size=window,
            is_causal=is_causal,
        )
        return True

    if fp8_dtype is not None:
        key_cache = key_cache.view(fp8_dtype)
        value_cache = value_cache.view(fp8_dtype)
    else:
        k_scale = v_scale = 1.0
    packed = _pack_kv(
        prefill_key,
        prefill_value,
        key_cache,
        value_cache,
        start_loc,
        seq_lens,
        attn_metadata.block_table[first_req : first_req + num_prefill_reqs],
        key_column_major=key_column_major,
        sliding_window_size=window,
        is_causal=is_causal,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    if packed is None:
        return False
    packed_key, packed_value, k_lens = packed
    cu_k = [0]
    for length in k_lens:
        cu_k.append(cu_k[-1] + length)
    _varlen_out(
        prefill_query,
        packed_key,
        packed_value,
        start_loc,
        prefill_output,
        scale,
        cu_seqlens_k=cu_k,
        sliding_window_size=window,
        is_causal=is_causal,
    )
    return True
