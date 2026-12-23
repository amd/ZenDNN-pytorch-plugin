# ******************************************************************************
# Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import torch
from torch._inductor import ir
from torch._inductor.lowering import make_fallback
import functools

from ._utils import _zen_encoder_attn_mask, zentorch_sdpa_opted_out


@functools.lru_cache(None)
def get_meta_lib():
    return torch.library.Library("zentorch", "IMPL", "Meta")


def register_meta(op_name, overload_name="default"):
    def wrapper(fn):
        op = getattr(torch.ops.zentorch, op_name, None)
        if op is None or not hasattr(op, overload_name):
            return fn
        get_meta_lib().impl(getattr(op, overload_name), fn)
        return fn

    return wrapper


# During graph compilation, inductor runs the operators with
# faketensor data to get the output shapes. And it looks for
# operators with {op}.default implementations. Hence, ops are registered
# in this file with zentorch library. The reason every op is registered
# with Meta dispatch key is that to align with pytorch framework.

# More details can be found from below link
# https://pytorch.org/docs/stable/torch.compiler_fake_tensor.html


@register_meta("zentorch_addmm")
def meta_zentorch_addmm(
    bias,
    input,
    weight,
    alpha=1,
    beta=1,
):
    return bias.new_empty((input.shape[0], weight.shape[-1]))


@register_meta("zentorch_linear_unary")
def meta_zentorch_linear_unary(
    input,
    weight,
    bias=None,
    is_weight_prepacked=False,
    post_op="none",
    zentorch_op_name="zentorch::zentorch_linear_unary",
):
    out_dim = list(input.size())
    out_dim[-1] = weight.size(0)
    return input.new_empty(out_dim)


@register_meta("zentorch_linear_unary", "out")
def meta_zentorch_linear_unary_out(
    input,
    weight,
    bias=None,
    is_weight_prepacked=False,
    post_op="none",
    zentorch_op_name="zentorch::zentorch_linear_unary_out",
    out=None,
):
    return


@register_meta("zentorch_linear_gated_act")
def meta_zentorch_linear_gated_act(
    input,
    weight,
    weight_scales=None,
    input_scales=None,
    activation="silu",
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_linear_gated_act",
):
    # weight is the merged [2I, K] gate/up projection; the output is [M, I].
    # An int8 input (input_scales set) writes bf16.
    out_dim = list(input.size())
    out_dim[-1] = weight.size(0) // 2
    dtype = torch.bfloat16 if input_scales is not None else input.dtype
    return input.new_empty(out_dim, dtype=dtype)


@register_meta("zentorch_linear_gated_act", "out")
def meta_zentorch_linear_gated_act_out(
    input,
    weight,
    weight_scales=None,
    input_scales=None,
    activation="silu",
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_linear_gated_act.out",
    out=None,
):
    return


@register_meta("zentorch_linear_binary_binary")
def meta_zentorch_linear_binary_binary(
    input,
    weight,
    binary_input_1,
    binary_input_2,
    bias=None,
    is_weight_prepacked=False,
    post_op_1="none",
    post_op_2="none",
    zentorch_op_name="zentorch::zentorch_linear_binary_binary",
):
    return binary_input_2.new_empty(binary_input_2.shape)


@register_meta("zentorch_linear_binary_binary", "out")
def meta_zentorch_linear_binary_binary_out(
    input,
    weight,
    binary_input_1,
    binary_input_2,
    bias=None,
    is_weight_prepacked=False,
    post_op_1="none",
    post_op_2="none",
    zentorch_op_name="zentorch::zentorch_linear_binary_binary_out",
    out=None,
):
    return


@register_meta("zentorch_linear_unary_binary")
def meta_zentorch_linear_unary_binary(
    input,
    weight,
    binary_input,
    bias=None,
    is_weight_prepacked=False,
    post_op_1="none",
    post_op_2="none",
    zentorch_op_name="zentorch::zentorch_linear_unary_binary",
):
    return binary_input.new_empty(binary_input.shape)


@register_meta("zentorch_linear_unary_binary", "out")
def meta_zentorch_linear_unary_binary_out(
    input,
    weight,
    binary_input,
    bias=None,
    is_weight_prepacked=False,
    post_op_1="none",
    post_op_2="none",
    zentorch_op_name="zentorch::zentorch_linear_unary_binary_out",
    out=None,
):
    return


@register_meta("zentorch_addmm_1dbias")
def meta_zentorch_addmm_1dbias(
    bias,
    input,
    weight,
    alpha=1,
    beta=1,
):
    return input.new_empty((input.shape[0], weight.shape[-1]))


@register_meta("zentorch_mm")
def meta_zentorch_mm(
    input,
    weight,
):
    return input.new_empty((input.shape[0], weight.shape[-1]))


@register_meta("zentorch_bmm")
def meta_zentorch_bmm(input, weight):
    return input.new_empty((input.shape[0], input.shape[1], weight.shape[-1]))


@register_meta("zentorch_bmm", "out")
def meta_zentorch_bmm_out(input, weight, *, out):
    return


@register_meta("zentorch_baddbmm")
def meta_zentorch_baddbmm(
    bias,
    input,
    weight,
    alpha=1,
    beta=1,
):
    return bias.new_empty(input.shape[0], input.shape[1], weight.shape[-1])


# ZENTORCH_SDPA=0 leaves the two custom ops unregistered, so vLLM's
# op-presence gates fall back to native attention and the switch keeps a
# native baseline. The Meta kernels of zentorch_sdpa itself stay registered
# below: the compile path still rewrites SDPA nodes into that op.
if hasattr(torch.ops.zentorch, "zentorch_sdpa") and not zentorch_sdpa_opted_out():

    @torch.library.custom_op("zentorch::zentorch_sdpa_attn", mutates_args={"out"})
    def zentorch_sdpa_attn(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        out: torch.Tensor,
        scale: float | None = None,
        is_causal: bool = False,
        alibi_slopes: torch.Tensor | None = None,
        left_window_size: int = -1,
        right_window_size: int = -1,
    ) -> None:
        """zentorch_sdpa for encoder attention.

        ``left_window_size`` and ``right_window_size`` are flash-attn radii
        (tokens on each side of the diagonal, ``-1`` = off). Callers pass
        the same radius ``R`` on both sides; that becomes the ZenDNN width
        ``W = R + 1``, which the kernel applies, so no window mask is built.
        ALiBi slopes are still an additive mask. Attention is written into
        `out`.
        """
        left = int(left_window_size)
        right = int(right_window_size)
        if left < 0 and right < 0:
            sliding_window_size = 0
        else:
            sliding_window_size = left + 1
        torch.ops.zentorch.zentorch_sdpa.out(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=is_causal,
            attn_mask=_zen_encoder_attn_mask(
                query.size(2), query.dtype, alibi_slopes
            ),
            scale=scale,
            sliding_window_size=sliding_window_size,
            out=out,
        )

    @zentorch_sdpa_attn.register_fake
    def _(
        query,
        key,
        value,
        out,
        scale=None,
        is_causal=False,
        alibi_slopes=None,
        left_window_size=-1,
        right_window_size=-1,
    ) -> None:
        return None

    @torch.library.custom_op(
        "zentorch::zentorch_prefill_sdpa_attn", mutates_args={"output"}
    )
    def zentorch_prefill_sdpa_attn(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        prefill_query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        num_native_reqs: int,
        num_native_tokens: int,
        scale: float,
        sliding_window: int = -1,
        is_causal: bool = True,
        key_column_major: bool = True,
        kv_cache_dtype: str = "auto",
        k_scale: float = 1.0,
        v_scale: float = 1.0,
    ) -> bool:
        """zentorch_sdpa.out for the decoder prefill rows of a vLLM CPU batch.

        Tensor/scalar form of
        ``zentorch._prefill_sdpa.zentorch_prefill_sdpa``,
        which reads these fields from vLLM's attention metadata. Rows
        ``[num_native_tokens, num_native_tokens + prefill_query_start_loc[-1])``
        of ``output`` are written; the leading decode rows are untouched.
        ``sliding_window`` is a ZenDNN width (``-1`` = off).

        Returns ``False`` when the KV cache is neither unquantized nor
        per-tensor fp8, when a cached prefix is not fully present in
        ``block_table``, or when it sits in an AMX tiled cache
        (``key_column_major=False``); the caller must then run native
        attention.
        """
        # Imported lazily: zentorch.vllm imports this module through the plugin
        # init, so a top-level import here would be circular.
        from types import SimpleNamespace

        from ._prefill_sdpa import zentorch_prefill_sdpa

        attn_metadata = SimpleNamespace(
            prefill_query_start_loc=prefill_query_start_loc,
            seq_lens=seq_lens,
            block_table=block_table,
            num_native_reqs=num_native_reqs,
            num_native_tokens=num_native_tokens,
        )
        return zentorch_prefill_sdpa(
            query,
            key,
            value,
            output,
            key_cache,
            value_cache,
            attn_metadata,
            scale,
            sliding_window,
            is_causal,
            key_column_major=key_column_major,
            kv_cache_dtype=kv_cache_dtype,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    @zentorch_prefill_sdpa_attn.register_fake
    def _(
        query,
        key,
        value,
        output,
        key_cache,
        value_cache,
        prefill_query_start_loc,
        seq_lens,
        block_table,
        num_native_reqs,
        num_native_tokens,
        scale,
        sliding_window=-1,
        is_causal=True,
        key_column_major=True,
        kv_cache_dtype="auto",
        k_scale=1.0,
        v_scale=1.0,
    ) -> bool:
        return True


@register_meta("zentorch_sdpa")
def meta_zentorch_sdpa(
    query,
    key,
    value,
    dropout_p=0.0,
    is_causal=False,
    attn_mask=None,
    scale=None,
    sliding_window_size=0,
    zentorch_op_name="zentorch::zentorch_sdpa",
):
    batch_size = query.size(0)
    num_heads = query.size(1)
    max_seqlen_batch_q = query.size(2)

    attention = torch.empty_like(query)
    logsumexp = query.new_empty(
        (
            batch_size,
            max_seqlen_batch_q,
            num_heads,
        ),
        dtype=torch.float,
    ).transpose(1, 2)
    return (
        attention,
        logsumexp,
    )


@register_meta("zentorch_sdpa", "out")
def meta_zentorch_sdpa_out(
    query,
    key,
    value,
    dropout_p=0.0,
    is_causal=False,
    attn_mask=None,
    scale=None,
    sliding_window_size=0,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    zentorch_op_name="zentorch::zentorch_sdpa.out",
    out=None,
):
    # The kernel writes through `out` and returns nothing (matches the
    # other zentorch .out ops). Packed cu_seqlens select the varlen layout.
    return


@register_meta("zentorch_embedding_bag")
def meta_zentorch_embedding_bag(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    num_bags = offsets.size(0)
    if include_last_offset:
        num_bags = num_bags - 1
    output = weight.new_empty(num_bags, weight.size(1))

    return output


@register_meta("zentorch_embedding")
def meta_zentorch_embedding(
    weight,
    indices,
    padding_idx=-1,
    scale_grad_by_freq=False,
    sparse=False,
):
    dim_embedding = weight.size(1)
    num_bags = indices.size(0)

    output = weight.new_empty(num_bags, dim_embedding)
    return output


@register_meta("zentorch_embedding", "out")
def meta_zentorch_embedding_out(
    weight,
    indices,
    padding_idx=-1,
    scale_grad_by_freq=False,
    sparse=False,
    zentorch_op_name="zentorch::zentorch_embedding_out",
    out=None,
):
    return


@register_meta("zentorch_horizontal_embedding_bag_group")
def meta_zentorch_horizontal_embedding_bag_group(
    weight,
    indices,
    offsets,
    scale_grad_by_freq,
    mode,
    sparse,
    per_sample_weights,
    include_last_offset,
    padding_idx,
):
    output_list = []

    for i in range(len(weight)):
        num_bags = offsets[i].size(0)
        if include_last_offset[i]:
            num_bags = num_bags - 1
        output = weight[i].new_empty(num_bags, weight[i].size(1))

        output_list.append(output)

    return output_list


@register_meta("zentorch_horizontal_embedding_group")
def meta_zentorch_horizontal_embedding_group(
    weight, indices, padding_idx, scale_grad_by_freq, sparse
):
    output_list = []

    for i in range(len(weight)):
        dim_embedding = weight[i].size(1)
        num_bags = indices[i].size(0)
        output = weight[i].new_empty(num_bags, dim_embedding)

        output_list.append(output)

    return output_list


@register_meta("zentorch_quant_embedding_bag", "out")
def meta_zentorch_quant_embedding_bag_out(
    output,
    weight,
    indices,
    offsets,
    num_bits_per_weight,
    output_dtype,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    return


@register_meta("zentorch_quant_embedding_bag")
def meta_zentorch_quant_embedding_bag(
    weight,
    indices,
    offsets,
    num_bits_per_weight,
    output_dtype,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    # TODO Remove this assumption
    # Currently the scale is packed as float16
    # zero point is also packed as float16
    # so scale+zp takes 32bits which is equal
    # to one element of packed embedding bag vector
    scale_tensor = torch.empty(0, dtype=torch.bfloat16)
    zp_tensor = torch.empty(0, dtype=torch.bfloat16)
    num_scale_zp_dim = (
        scale_tensor.element_size() + zp_tensor.element_size()
    ) / weight.element_size()
    embedding_dim = weight.size(1) - num_scale_zp_dim
    bits_in_1_byte = 8
    num_bits_per_packed_weight = weight.element_size() * bits_in_1_byte
    output_embedding_dim = int(
        embedding_dim * (num_bits_per_packed_weight / num_bits_per_weight)
    )
    num_bags = offsets.size(0)
    if include_last_offset:
        num_bags = num_bags - 1
    output = torch.empty(
        num_bags, output_embedding_dim, dtype=output_dtype, device="meta"
    )

    return output


@register_meta("zentorch_horizontal_quant_embedding_bag_group")
def meta_zentorch_horizontal_quant_embedding_bag_group(
    weight,
    indices,
    offsets,
    num_bits_per_weight,
    output_dtype,
    scale_grad_by_freq,
    mode,
    sparse,
    per_sample_weights,
    include_last_offset,
    padding_idx,
):
    output_list = []

    for i in range(len(weight)):
        output = meta_zentorch_quant_embedding_bag(
            weight[i],
            indices[i],
            offsets[i],
            num_bits_per_weight,
            output_dtype,
            include_last_offset=include_last_offset[i],
        )

        output_list.append(output)

    return output_list


@register_meta("zentorch_horizontal_quant_embedding_bag_group", "out")
def meta_zentorch_horizontal_quant_embedding_bag_group_out(
    outputs,
    weight,
    indices,
    offsets,
    num_bits_per_weight,
    output_dtype,
    scale_grad_by_freq,
    mode,
    sparse,
    per_sample_weights,
    include_last_offset,
    padding_idx,
):
    return


zentorch_addmm_mappings = {
    0: meta_zentorch_addmm,
}

zentorch_addmm_1dbias_mappings = {
    0: meta_zentorch_addmm_1dbias,
}

zentorch_mm_mappings = {
    0: meta_zentorch_mm,
}


@register_meta("zentorch_add_rms_norm_")
def meta_zentorch_add_rms_norm_(
    input,
    weight,
    residual,
    epsilon,
    zentorch_op_name="zentorch::zentorch_add_rms_norm",
):
    return None


@register_meta("zentorch_norm_add_norm", "out")
def meta_zentorch_norm_add_norm_out(
    input,
    weight,
    weight_residual,
    residual,
    epsilon,
    zentorch_op_name="zentorch::zentorch_norm_add_norm",
    out=None,
):
    return None


@register_meta("zentorch_rms_norm")
def meta_zentorch_rms_norm(
    input,
    weight,
    epsilon,
    zentorch_op_name="zentorch::zentorch_rms_norm",
):
    return input.new_empty(input.size())


@register_meta("zentorch_rms_norm", "out")
def meta_zentorch_rms_norm_out(
    input,
    weight,
    epsilon,
    output_dtype=None,
    zentorch_op_name="zentorch::zentorch_rms_norm",
    out=None,
    scales=None,
):
    return


@register_meta("zentorch_add_rms_norm", "out")
def meta_zentorch_add_rms_norm_out(
    input,
    weight,
    residual,
    epsilon,
    output_dtype=None,
    zentorch_op_name="zentorch::zentorch_add_rms_norm",
    out=None,
    scales=None,
):
    return


@register_meta("zentorch_hstu_mha", "out")
def meta_zentorch_hstu_mha_out(
    max_seq_len,
    alpha,
    q,
    k,
    v,
    seq_offsets,
    causal=True,
    num_targets=None,
    attn_scale=None,
    max_attn_len=0,
    contextual_seq_len=0,
    min_full_attn_seq_len=0,
    zentorch_op_name="zentorch::zentorch_hstu_mha",
    out=None,
):
    return


@register_meta("zentorch_delta_hstu_mha", "out")
def meta_zentorch_delta_hstu_mha_out(
    max_seq_len,
    alpha,
    delta_q,
    k,
    v,
    seq_offsets,
    num_targets=None,
    max_attn_len=0,
    contextual_seq_len=0,
    zentorch_op_name="zentorch::zentorch_delta_hstu_mha",
    out=None,
):
    return


@register_meta("zentorch_gated_layer_norm", "out")
def meta_zentorch_gated_layer_norm_out(
    input,
    gate,
    weight,
    bias,
    eps,
    silu_gate=False,
    concat=False,
    output_dtype=None,
    zentorch_op_name="zentorch::zentorch_gated_layer_norm",
    out=None,
    scales=None,
):
    return


@register_meta("zentorch_layer_norm", "out")
def meta_zentorch_layer_norm_out(
    input,
    weight,
    bias,
    eps,
    output_dtype=None,
    zentorch_op_name="zentorch::zentorch_layer_norm",
    out=None,
    scales=None,
):
    return


@register_meta("zentorch_norm_add_norm_")
def meta_zentorch_norm_add_norm_(
    input,
    weight,
    weight_residual,
    residual,
    epsilon,
    zentorch_op_name="zentorch::zentorch_norm_add_norm",
):
    return None


@register_meta("zentorch_weight_prepack_for_linear")
def meta_zentorch_weight_prepack_for_linear(weight):
    return weight.new_empty(weight.size())


@register_meta("zentorch_weight_prepack_for_dynamic_qlinear")
def meta_zentorch_weight_prepack_for_dynamic_qlinear(
    weight,
    input_zero_points_defined,
    per_token_src_scale,
    zentorch_op_name=None,
):
    return weight.new_empty(weight.size())


@register_meta("zentorch_weight_prepack_for_s4_linear")
def meta_zentorch_weight_prepack_for_s4_linear(
    weight, group_size, activation_dtype=None, zentorch_op_name=None
):
    return weight.new_empty(weight.size())


@register_meta("zentorch_preprocess_weights")
def meta_zentorch_preprocess_weights(weight, zentorch_op_name=None):
    return weight.new_empty(weight.size())


@register_meta("zentorch_qlinear", "out")
def meta_zentorch_qlinear_out(
    out,
    input,
    weight,
    input_scales,
    input_zero_points,
    weight_scales,
    weight_zero_points,
    bias,
    output_scales,
    output_zero_points,
    output_dtype,
    is_weight_prepacked=False,
    zentorch_op_name=None,
):
    return


@register_meta("zentorch_qlinear_relu", "out")
def meta_zentorch_qlinear_relu_out(
    out,
    input,
    weight,
    input_scales,
    input_zero_points,
    weight_scales,
    weight_zero_points,
    bias,
    output_scales,
    output_zero_points,
    output_dtype,
    is_weight_prepacked=False,
    zentorch_op_name=None,
):
    return


@register_meta("zentorch_qlinear")
def meta_zentorch_qlinear(
    input,
    weight,
    input_scales,
    input_zero_points,
    weight_scales,
    weight_zero_points,
    bias,
    output_scales,
    output_zero_points,
    output_dtype=None,
    is_weight_prepacked=False,
    zentorch_op_name=None,
):
    if output_dtype is None:
        output_dtype = torch.float32
    out_dim = list(input.size())
    out_dim[-1] = weight.size(0)
    return input.new_empty(out_dim, dtype=output_dtype)


@register_meta("zentorch_qlinear_relu")
def meta_zentorch_qlinear_relu(
    input,
    weight,
    input_scales,
    input_zero_points,
    weight_scales,
    weight_zero_points,
    bias,
    output_scales,
    output_zero_points,
    output_dtype=None,
    is_weight_prepacked=False,
    zentorch_op_name=None,
):
    return meta_zentorch_qlinear(
        input,
        weight,
        input_scales,
        input_zero_points,
        weight_scales,
        weight_zero_points,
        bias,
        output_scales,
        output_zero_points,
        output_dtype,
    )


@register_meta("zentorch_qlinear_sigmoid")
def meta_zentorch_qlinear_sigmoid(
    input,
    weight,
    input_scales,
    input_zero_points,
    weight_scales,
    weight_zero_points,
    bias,
    output_scales,
    output_zero_points,
    output_dtype=None,
    is_weight_prepacked=False,
    zentorch_op_name=None,
):
    return meta_zentorch_qlinear(
        input,
        weight,
        input_scales,
        input_zero_points,
        weight_scales,
        weight_zero_points,
        bias,
        output_scales,
        output_zero_points,
        output_dtype,
    )


@register_meta("zentorch_qlinear_mul_add")
def meta_zentorch_qlinear_mul_add(
    input,
    weight,
    input_scales,
    input_zero_points,
    weight_scales,
    weight_zero_points,
    mul_input,
    add_input,
    bias,
    output_scales,
    output_zero_points,
    output_dtype=None,
    is_weight_prepacked=False,
    zentorch_op_name=None,
):
    if output_dtype is None:
        output_dtype = torch.float32
    return add_input.new_empty((add_input.size()), dtype=output_dtype)


@register_meta("zentorch_woq_linear")
def meta_zentorch_woq_linear(
    input,
    weight,
    weight_scales,
    weight_zero_points=None,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear",
):
    out_dim = list(input.size())
    # weight_scales is [G, N]; the weight may be either view.
    out_dim[-1] = weight_scales.shape[-1]
    return input.new_empty(out_dim, dtype=input.dtype)


@register_meta("zentorch_woq_linear_relu")
def meta_zentorch_woq_linear_relu(
    input,
    weight,
    weight_scales,
    weight_zero_points=None,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_relu",
):
    return meta_zentorch_woq_linear(
        input,
        weight,
        weight_scales,
        weight_zero_points,
        bias,
        is_weight_prepacked,
        zentorch_op_name,
    )


@register_meta("zentorch_woq_linear_sigmoid")
def meta_zentorch_woq_linear_sigmoid(
    input,
    weight,
    weight_scales,
    weight_zero_points=None,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_sigmoid",
):
    return meta_zentorch_woq_linear(
        input,
        weight,
        weight_scales,
        weight_zero_points,
        bias,
        is_weight_prepacked,
        zentorch_op_name,
    )


@register_meta("zentorch_woq_linear_gelu_tanh")
def meta_zentorch_woq_linear_gelu_tanh(
    input,
    weight,
    weight_scales,
    weight_zero_points,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_gelu_tanh",
):
    return meta_zentorch_woq_linear(
        input,
        weight,
        weight_scales,
        weight_zero_points,
        bias,
        is_weight_prepacked,
        zentorch_op_name,
    )


@register_meta("zentorch_woq_linear_gelu_erf")
def meta_zentorch_woq_linear_gelu_erf(
    input,
    weight,
    weight_scales,
    weight_zero_points,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_gelu_erf",
):
    return meta_zentorch_woq_linear(
        input,
        weight,
        weight_scales,
        weight_zero_points,
        bias,
        is_weight_prepacked,
        zentorch_op_name,
    )


@register_meta("zentorch_woq_linear_add")
def meta_zentorch_woq_linear_add(
    input,
    weight,
    weight_scales,
    weight_zero_points,
    add_input,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_add",
):
    return meta_zentorch_woq_linear(
        input,
        weight,
        weight_scales,
        weight_zero_points,
        bias,
        is_weight_prepacked,
        zentorch_op_name,
    )


@register_meta("zentorch_woq_linear_mul_add")
def meta_zentorch_woq_linear_mul_add(
    input,
    weight,
    weight_scales,
    weight_zero_points,
    mul_input,
    add_input,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_mul_add",
):
    return meta_zentorch_woq_linear(
        input,
        weight,
        weight_scales,
        weight_zero_points,
        bias,
        is_weight_prepacked,
        zentorch_op_name,
    )


@register_meta("zentorch_woq_linear_add_add")
def meta_zentorch_woq_linear_add_add(
    input,
    weight,
    weight_scales,
    weight_zero_points,
    add_input,
    add_input_2,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_add_add",
):
    return meta_zentorch_woq_linear(
        input,
        weight,
        weight_scales,
        weight_zero_points,
        bias,
        is_weight_prepacked,
        zentorch_op_name,
    )


# `.out` variants: void-returning; the caller-provided `out` buffer is written
# in place, so the meta functions register the mutation and return nothing.
@register_meta("zentorch_woq_linear", "out")
def meta_zentorch_woq_linear_out(
    input,
    weight,
    weight_scales,
    weight_zero_points=None,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_out",
    out=None,
):
    return


@register_meta("zentorch_woq_linear_relu", "out")
def meta_zentorch_woq_linear_relu_out(
    input,
    weight,
    weight_scales,
    weight_zero_points=None,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_relu_out",
    out=None,
):
    return


@register_meta("zentorch_woq_linear_sigmoid", "out")
def meta_zentorch_woq_linear_sigmoid_out(
    input,
    weight,
    weight_scales,
    weight_zero_points=None,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_sigmoid_out",
    out=None,
):
    return


@register_meta("zentorch_woq_linear_gelu_tanh", "out")
def meta_zentorch_woq_linear_gelu_tanh_out(
    input,
    weight,
    weight_scales,
    weight_zero_points=None,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_gelu_tanh_out",
    out=None,
):
    return


@register_meta("zentorch_woq_linear_gelu_erf", "out")
def meta_zentorch_woq_linear_gelu_erf_out(
    input,
    weight,
    weight_scales,
    weight_zero_points=None,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_gelu_erf_out",
    out=None,
):
    return


@register_meta("zentorch_woq_linear_add", "out")
def meta_zentorch_woq_linear_add_out(
    input,
    weight,
    weight_scales,
    weight_zero_points,
    add_input,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_add_out",
    out=None,
):
    return


@register_meta("zentorch_woq_linear_mul_add", "out")
def meta_zentorch_woq_linear_mul_add_out(
    input,
    weight,
    weight_scales,
    weight_zero_points,
    mul_input,
    add_input,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_mul_add_out",
    out=None,
):
    return


@register_meta("zentorch_woq_linear_add_add", "out")
def meta_zentorch_woq_linear_add_add_out(
    input,
    weight,
    weight_scales,
    weight_zero_points,
    add_input,
    add_input_2,
    bias=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_woq_linear_add_add_out",
    out=None,
):
    return


@register_meta("zentorch_dynamic_qlinear")
def meta_zentorch_dynamic_qlinear(
    input,
    weight,
    weight_scales,
    bias=None,
    input_scales=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_dynamic_qlinear",
):
    # Output channel count N is weight.size(0) for the s8 [N, K] (DA8W8) and
    # packed-s4 [N, K/2] int8 / [N, K/8] int32 (DA8W4) weight layouts.
    # An int8 activation writes bf16. A float activation keeps its dtype.
    out_dim = list(input.size())
    out_dim[-1] = weight.size(0)
    dtype = torch.bfloat16 if input_scales is not None else input.dtype
    return input.new_empty(out_dim, dtype=dtype)


@register_meta("zentorch_dynamic_qlinear", "out")
def meta_zentorch_dynamic_qlinear_out(
    input,
    weight,
    weight_scales,
    bias=None,
    input_scales=None,
    is_weight_prepacked=False,
    zentorch_op_name="zentorch::zentorch_dynamic_qlinear.out",
    out=None,
):
    # Out variant: `out` is the last, kwarg-only arg; the op writes into it and
    # returns nothing (matches the other zentorch .out ops).
    return


@register_meta("zentorch_group_matmul", "out")
def meta_zentorch_group_matmul_out(
    gemm_outputs,
    inputs,
    w13_weights,
    w2_weights,
    moe_output,
    topk_weights,
    row_ptrs,
    activation,
    w13_bias,
    w2_bias,
    w13_scales,
    w2_scales,
    src_scales,
    zentorch_op_name="zentorch::zentorch_group_matmul.out",
):
    return


@register_meta("zentorch_fused_moe")
def meta_zentorch_fused_moe(
    output,
    input,
    w13,
    w2,
    w13_bias,
    w2_bias,
    topk_weights,
    topk_id,
    skip_weighted,
    act,
    w13_scales=None,
    w2_scales=None,
    expert_map=None,
    zentorch_op_name="zentorch::zentorch_fused_moe",
):
    return


@register_meta("zentorch_woq_repack_weight")
def meta_zentorch_woq_repack_weight(unpacked_weight):
    # Returns int32 packed weights of shape [N, K/8] (8 int4 values per int32).
    K = unpacked_weight.size(1)
    K_packed = K // 8
    return unpacked_weight.new_empty(
        (unpacked_weight.size(0), K_packed), dtype=torch.int32
    )


@register_meta("zentorch_fused_ffn_concat", "out")
def meta_zentorch_fused_ffn_concat_out(
    output,
    input,
    w13_weight,
    w2_weight,
    w13_bias=None,
    w2_bias=None,
    activation="silu",
    w13_scale=None,
    w2_scale=None,
    zentorch_op_name="zentorch::zentorch_fused_ffn_concat.out",
) -> None:
    """Meta/fake impl for torch.compile. Out-variant: nothing to return."""
    return


def _require_contiguous_args(op, *names):
    """Inductor layout constraint that makes the named args of `op` contiguous.
    Used instead of the needs_contiguous_strides op tag, which covers every
    tensor arg and would also copy the weight mat2 of mm and addmm, which the
    op reads with its own strides.
    """
    arg_indices = {arg.name: i for i, arg in enumerate(op._schema.arguments)}
    indices = {name: arg_indices[name] for name in names}

    def constraint(fx_node, *args, **kwargs):
        args, kwargs = list(args), dict(kwargs)
        for name, i in indices.items():
            if name in kwargs:
                kwargs[name] = ir.ExternKernel.require_contiguous(kwargs[name])
            else:
                args[i] = ir.ExternKernel.require_contiguous(args[i])
        return tuple(args), kwargs

    return constraint


# The C++ matmul ops expect a contiguous activation and add input; Inductor
# provides them. mat2 (the weight) is left untouched, except for baddbmm,
# where it is a runtime operand and the op no longer copies it.
make_fallback(
    torch.ops.zentorch.zentorch_addmm,
    layout_constraint=_require_contiguous_args(
        torch.ops.zentorch.zentorch_addmm.default, "self", "mat1"
    ),
)
make_fallback(
    torch.ops.zentorch.zentorch_addmm_1dbias,
    layout_constraint=_require_contiguous_args(
        torch.ops.zentorch.zentorch_addmm_1dbias.default, "self", "mat1"
    ),
)
make_fallback(torch.ops.zentorch.zentorch_embedding_bag)
# zentorch_bmm and zentorch_bmm.out carry at::Tag::needs_contiguous_strides,
# which already makes all their tensor args contiguous, so
# _require_contiguous_args is not used for them (it would be ignored).
make_fallback(torch.ops.zentorch.zentorch_bmm)
make_fallback(torch.ops.zentorch.zentorch_bmm.out)
make_fallback(
    torch.ops.zentorch.zentorch_baddbmm,
    layout_constraint=_require_contiguous_args(
        torch.ops.zentorch.zentorch_baddbmm.default, "self", "mat1", "mat2"
    ),
)
make_fallback(
    torch.ops.zentorch.zentorch_mm,
    layout_constraint=_require_contiguous_args(
        torch.ops.zentorch.zentorch_mm.default, "self"
    ),
)
make_fallback(torch.ops.zentorch.zentorch_horizontal_embedding_bag_group)
make_fallback(torch.ops.zentorch.zentorch_horizontal_embedding_group)
# `zentorch_rms_norm{,.out}`, `zentorch_add_rms_norm{_,.out}`, (`zentorch_quant_embedding_bag.{default,out}`,
# `zentorch_embedding`, `zentorch_horizontal_quant_embedding_bag_group.{default,out}`), zentorch_dynamic_qlinear,
# zentorch_fused_moe, zentorch_fused_ffn_concat and zentorch_linear_gated_act.out are routed through dedicated AOTI
# shims via `register_lowering` in `_lowerings.py` (so cpp_wrapper
# emits a direct `aoti_torch_cpu_zentorch_*` C-shim call instead of the slow
# `custom_op_wrapper` Python path); they must NOT go through `make_fallback`.
make_fallback(torch.ops.zentorch.zentorch_weight_prepack_for_linear)
make_fallback(torch.ops.zentorch.zentorch_weight_prepack_for_dynamic_qlinear)
make_fallback(torch.ops.zentorch.zentorch_weight_prepack_for_s4_linear)
make_fallback(torch.ops.zentorch.zentorch_group_matmul.out)
make_fallback(torch.ops.zentorch.zentorch_woq_repack_weight)
if hasattr(torch.ops.zentorch, "zentorch_sdpa"):
    make_fallback(torch.ops.zentorch.zentorch_sdpa)
    make_fallback(torch.ops.zentorch.zentorch_sdpa.out)


# GatedDeltaNet (GDN) ops for Qwen3.5 / Qwen3-Next CPU attention.


@register_meta("gdn_chunk_local_cumsum")
def meta_gdn_chunk_local_cumsum(
    g,
    chunk_size,
    cu_seqlens,
    chunk_indices,
    zentorch_op_name="zentorch::gdn_chunk_local_cumsum",
):
    return g.new_empty(g.size(), dtype=torch.float32)


@register_meta("gdn_l2norm_fwd")
def meta_gdn_l2norm_fwd(
    x,
    eps,
    zentorch_op_name="zentorch::gdn_l2norm_fwd",
):
    return x.new_empty(x.size())


@register_meta("gdn_chunk_scaled_dot_kkt_fwd")
def meta_gdn_chunk_scaled_dot_kkt_fwd(
    k,
    g,
    beta,
    cu_seqlens,
    chunk_indices,
    chunk_size,
    zentorch_op_name="zentorch::gdn_chunk_scaled_dot_kkt_fwd",
):
    B = k.size(0)
    T = k.size(1)
    H = beta.size(2)
    return k.new_empty((B, T, H, chunk_size), dtype=torch.float32)


@register_meta("gdn_solve_tril")
def meta_gdn_solve_tril(
    A,
    cu_seqlens,
    chunk_indices,
    zentorch_op_name="zentorch::gdn_solve_tril",
):
    return A.new_empty(A.size(), dtype=torch.float32)


@register_meta("gdn_recompute_w_u_fwd")
def meta_gdn_recompute_w_u_fwd(
    k,
    v,
    beta,
    g_cumsum,
    A,
    cu_seqlens,
    chunk_indices,
    zentorch_op_name="zentorch::gdn_recompute_w_u_fwd",
):
    B = k.size(0)
    T = k.size(1)
    H = v.size(2)
    K_dim = k.size(3)
    V_dim = v.size(3)
    w = k.new_empty((B, T, H, K_dim))
    u = v.new_empty((B, T, H, V_dim))
    return w, u


@register_meta("gdn_chunk_gated_delta_rule_fwd_h")
def meta_gdn_chunk_gated_delta_rule_fwd_h(
    k,
    w,
    u,
    g,
    initial_state,
    output_final_state,
    chunk_size,
    save_new_value,
    cu_seqlens,
    chunk_offsets,
    NT_total,
    zentorch_op_name="zentorch::gdn_chunk_gated_delta_rule_fwd_h",
):
    B = k.size(0)
    T = k.size(1)
    H = u.size(2)
    K_dim = k.size(3)
    V_dim = u.size(3)
    N = cu_seqlens.size(0) - 1
    h_out = k.new_empty((B, NT_total, H, V_dim, K_dim))
    v_new = u.new_empty((B, T, H, V_dim)) if save_new_value else u.new_empty((0,))
    final_state = (
        k.new_empty((N, H, V_dim, K_dim), dtype=torch.float32)
        if output_final_state
        else k.new_empty((0,), dtype=torch.float32)
    )
    return h_out, v_new, final_state


@register_meta("gdn_chunk_fwd_o")
def meta_gdn_chunk_fwd_o(
    q,
    k,
    v,
    h,
    g,
    scale,
    cu_seqlens,
    chunk_offsets,
    chunk_size,
    zentorch_op_name="zentorch::gdn_chunk_fwd_o",
):
    B = q.size(0)
    T = q.size(1)
    H = v.size(2)
    V_dim = v.size(3)
    return v.new_empty((B, T, H, V_dim))


@register_meta("gdn_fused_recurrent_gated_delta_rule_packed_decode")
def meta_gdn_fused_recurrent_gated_delta_rule_packed_decode(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    scale,
    initial_state,
    out,
    ssm_state_indices,
    use_qk_l2norm_in_kernel,
    zentorch_op_name="zentorch::gdn_fused_recurrent_gated_delta_rule_packed_decode",
):
    return None


@register_meta("gdn_fused_sigmoid_gating_delta_rule_update")
def meta_gdn_fused_sigmoid_gating_delta_rule_update(
    A_log,
    a,
    b,
    dt_bias,
    q,
    k,
    v,
    beta_temp,
    threshold,
    scale,
    initial_state,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    use_qk_l2norm_in_kernel,
    zentorch_op_name="zentorch::gdn_fused_sigmoid_gating_delta_rule_update",
):
    return q.new_empty(v.size())


@register_meta("gdn_fused_post_conv_prep")
def meta_gdn_fused_post_conv_prep(
    conv_output,
    a,
    b,
    A_log,
    dt_bias,
    num_k_heads,
    head_k_dim,
    head_v_dim,
    apply_l2norm,
    output_g_exp,
    zentorch_op_name="zentorch::gdn_fused_post_conv_prep",
):
    L = conv_output.size(0)
    H = num_k_heads
    K = head_k_dim
    V = head_v_dim
    HV = A_log.size(0)
    q = conv_output.new_empty((L, H, K))
    k = conv_output.new_empty((L, H, K))
    v = conv_output.new_empty((L, HV, V))
    g = conv_output.new_empty((L, HV), dtype=torch.float32)
    beta = conv_output.new_empty((L, HV), dtype=torch.float32)
    return q, k, v, g, beta


@register_meta("gdn_causal_conv1d_update")
def meta_gdn_causal_conv1d_update(
    x,
    conv_state,
    weight,
    bias,
    activation,
    conv_state_indices,
    null_block_id,
    pad_slot_id,
    zentorch_op_name="zentorch::gdn_causal_conv1d_update",
):
    return x.new_empty(x.size())


@register_meta("gdn_causal_conv1d_fn")
def meta_gdn_causal_conv1d_fn(
    x,
    weight,
    bias,
    conv_states,
    query_start_loc,
    cache_indices,
    has_initial_state,
    activation,
    pad_slot_id,
    zentorch_op_name="zentorch::gdn_causal_conv1d_fn",
):
    return x.new_empty(x.size())


@register_meta("gdn_rms_norm_gated")
def meta_gdn_rms_norm_gated(
    x,
    weight,
    z,
    eps,
    activation,
    zentorch_op_name="zentorch::gdn_rms_norm_gated",
):
    return x.new_empty(x.size())


@register_meta("zentorch_gdn_core", "out")
def meta_zentorch_gdn_core_out(
    mixed_qkv,
    b,
    a,
    A_log,
    dt_bias,
    conv_weight,
    conv_bias,
    conv_state,
    ssm_state,
    state_indices,
    query_start_loc,
    has_initial_state,
    num_decodes,
    num_prefills,
    num_k_heads,
    head_k_dim,
    silu=True,
    pad_slot_id=-1,
    z=None,
    norm_weight=None,
    norm_eps=1e-6,
    norm_gate="silu",
    zentorch_op_name="zentorch::zentorch_gdn_core",
    out=None,
):
    return


@register_meta("zentorch_gdn_rule", "out")
def meta_zentorch_gdn_rule_out(
    q,
    k,
    v,
    g,
    beta,
    ssm_state,
    state_indices,
    query_start_loc,
    has_initial_state,
    use_qk_l2norm=True,
    scale=0.0,
    update_state=True,
    pad_slot_id=-1,
    zentorch_op_name="zentorch::zentorch_gdn_rule",
    out=None,
):
    return


@register_meta("gdn_chunk_gated_delta_rule_fwd")
def meta_gdn_chunk_gated_delta_rule_fwd(
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    output_final_state,
    chunk_size,
    cu_seqlens,
    chunk_indices,
    chunk_offsets,
    zentorch_op_name="zentorch::gdn_chunk_gated_delta_rule_fwd",
):
    B = q.size(0)
    T = q.size(1)
    H = v.size(2)
    K_dim = q.size(3)
    V_dim = v.size(3)
    N = cu_seqlens.size(0) - 1
    o = v.new_empty((B, T, H, V_dim))
    if output_final_state:
        final_state = k.new_empty((N, H, V_dim, K_dim), dtype=torch.float32)
    else:
        final_state = k.new_empty((0,), dtype=torch.float32)
    return o, final_state


def _make_fallback_if_present(op_name):
    op = getattr(torch.ops.zentorch, op_name, None)
    if op is not None:
        make_fallback(op)


# These ops are registered only by libzentorch.so. The stable library omits
# GDN_ops.cpp, so the lookup has to tolerate a missing op. The make_fallback
# calls above are ops that both libraries register.
for _gdn_op in (
    "gdn_chunk_local_cumsum",
    "gdn_l2norm_fwd",
    "gdn_chunk_scaled_dot_kkt_fwd",
    "gdn_solve_tril",
    "gdn_recompute_w_u_fwd",
    "gdn_chunk_gated_delta_rule_fwd_h",
    "gdn_chunk_fwd_o",
    "gdn_chunk_gated_delta_rule_fwd",
    "gdn_rms_norm_gated",
    "gdn_causal_conv1d_fn",
    "gdn_causal_conv1d_update",
    "gdn_fused_post_conv_prep",
    "gdn_fused_sigmoid_gating_delta_rule_update",
    "gdn_fused_recurrent_gated_delta_rule_packed_decode",
):
    _make_fallback_if_present(_gdn_op)
make_fallback(torch.ops.zentorch.zentorch_hstu_mha.out)
make_fallback(torch.ops.zentorch.zentorch_delta_hstu_mha.out)
make_fallback(torch.ops.zentorch.zentorch_gated_layer_norm.out)
make_fallback(torch.ops.zentorch.zentorch_layer_norm.out)
