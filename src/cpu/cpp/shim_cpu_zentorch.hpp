/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#pragma once

#include <torch/csrc/inductor/aoti_torch/c/shim.h>

// Workaround for PyTorch C++ wrapper codegen using Python-style booleans
#ifndef True
#define True 1
#endif
#ifndef False
#define False 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_linear_unary(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle *B,
    bool is_weight_prepacked, const char *post_op, const char *zentorch_op_name,
    AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_linear_unary_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle *B, bool is_weight_prepacked, const char *post_op,
    const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_qlinear(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle X_scales,
    AtenTensorHandle X_zero_points, AtenTensorHandle W_scales,
    AtenTensorHandle W_zero_points, AtenTensorHandle *B,
    AtenTensorHandle *output_scales, AtenTensorHandle *output_zero_points,
    const int32_t *output_dtype, bool is_weight_prepacked,
    const char *zentorch_op_name, AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_qlinear_relu(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle X_scales,
    AtenTensorHandle X_zero_points, AtenTensorHandle W_scales,
    AtenTensorHandle W_zero_points, AtenTensorHandle *B,
    AtenTensorHandle *output_scales, AtenTensorHandle *output_zero_points,
    const int32_t *output_dtype, bool is_weight_prepacked,
    const char *zentorch_op_name, AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_qlinear_sigmoid(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle X_scales,
    AtenTensorHandle X_zero_points, AtenTensorHandle W_scales,
    AtenTensorHandle W_zero_points, AtenTensorHandle *B,
    AtenTensorHandle *output_scales, AtenTensorHandle *output_zero_points,
    const int32_t *output_dtype, bool is_weight_prepacked,
    const char *zentorch_op_name, AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_qlinear_mul_add(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle X_scales,
    AtenTensorHandle X_zero_points, AtenTensorHandle W_scales,
    AtenTensorHandle W_zero_points, AtenTensorHandle mul_input,
    AtenTensorHandle add_input, AtenTensorHandle *B,
    AtenTensorHandle *output_scales, AtenTensorHandle *output_zero_points,
    const int32_t *output_dtype, bool is_weight_prepacked,
    const char *zentorch_op_name, AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_qlinear_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle X_scales, AtenTensorHandle X_zero_points,
    AtenTensorHandle W_scales, AtenTensorHandle W_zero_points,
    AtenTensorHandle *B, AtenTensorHandle *output_scales,
    AtenTensorHandle *output_zero_points, const int32_t *output_dtype,
    bool is_weight_prepacked, const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_qlinear_relu_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle X_scales, AtenTensorHandle X_zero_points,
    AtenTensorHandle W_scales, AtenTensorHandle W_zero_points,
    AtenTensorHandle *B, AtenTensorHandle *output_scales,
    AtenTensorHandle *output_zero_points, const int32_t *output_dtype,
    bool is_weight_prepacked, const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_linear_unary_binary(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle binary_input,
    AtenTensorHandle *B, bool is_weight_prepacked, const char *post_op_1,
    const char *post_op_2, const char *zentorch_op_name,
    AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError
aoti_torch_cpu_zentorch_linear_unary_binary_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle binary_input, AtenTensorHandle *B,
    bool is_weight_prepacked, const char *post_op_1, const char *post_op_2,
    const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_linear_binary_binary(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle binary_input_1,
    AtenTensorHandle binary_input_2, AtenTensorHandle *B,
    bool is_weight_prepacked, const char *post_op_1, const char *post_op_2,
    const char *zentorch_op_name, AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError
aoti_torch_cpu_zentorch_linear_binary_binary_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle binary_input_1, AtenTensorHandle binary_input_2,
    AtenTensorHandle *B, bool is_weight_prepacked, const char *post_op_1,
    const char *post_op_2, const char *zentorch_op_name);

// ============================================================================
// Quantized embedding bag (single + horizontally-fused group). These ops have
// `Tensor[]`, `Tensor?[]`, `int[]` and `str` schema args, none of which are
// representable via StableIValue, so without these shims cpp_wrapper falls
// back to the slow `custom_op_wrapper` Python path (~+25us/call).
// ============================================================================

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_quant_embedding_bag(
    AtenTensorHandle weight, AtenTensorHandle indices, AtenTensorHandle offsets,
    int64_t num_bits_per_weight, int32_t output_dtype, bool scale_grad_by_freq,
    int64_t mode, bool sparse, AtenTensorHandle *per_sample_weights,
    bool include_last_offset, int64_t padding_idx, const char *zentorch_op_name,
    AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError
aoti_torch_cpu_zentorch_quant_embedding_bag_out(
    AtenTensorHandle output, AtenTensorHandle weight, AtenTensorHandle indices,
    AtenTensorHandle offsets, int64_t num_bits_per_weight, int32_t output_dtype,
    bool scale_grad_by_freq, int64_t mode, bool sparse,
    AtenTensorHandle *per_sample_weights, bool include_last_offset,
    int64_t padding_idx, const char *zentorch_op_name);

// `zentorch_horizontal_quant_embedding_bag_group.default` returns
// `Tensor[]` (variable-length list of N outputs, where N == number of input
// embedding bags fused into the group call). Inductor's standard multi-output
// cpp_wrapper codegen (`generate_c_shim_fallback_kernel`) emits one
// `&ret_i_handle` per output, which can't express a variable-length list in a
// single shim signature. We instead define the shim to take an
// `(AtenTensorHandle* ret0_handles, int64_t ret0_len_)` pair and let the
// corresponding Python lowering (`_ZentorchHorizontalQuantEmbBagGroupDefault`
// in `_lowerings.py`) emit a custom codegen sequence that allocates an array
// of N handles and passes it to the shim.

AOTI_TORCH_EXPORT AOTITorchError
aoti_torch_cpu_zentorch_horizontal_quant_embedding_bag_group(
    const AtenTensorHandle *weight, int64_t weight_len_,
    const AtenTensorHandle *indices, int64_t indices_len_,
    const AtenTensorHandle *offsets, int64_t offsets_len_,
    int64_t num_bits_per_weight, int32_t output_dtype,
    const int64_t *scale_grad_by_freq, int64_t scale_grad_by_freq_len_,
    const int64_t *mode, int64_t mode_len_, const int64_t *sparse,
    int64_t sparse_len_, const AtenTensorHandle **per_sample_weights,
    int64_t per_sample_weights_len_, const int64_t *include_last_offset,
    int64_t include_last_offset_len_, const int64_t *padding_idx,
    int64_t padding_idx_len_, const char *zentorch_op_name,
    AtenTensorHandle *ret0_handles, int64_t ret0_len_);

AOTI_TORCH_EXPORT AOTITorchError
aoti_torch_cpu_zentorch_horizontal_quant_embedding_bag_group_out(
    const AtenTensorHandle *outputs, int64_t outputs_len_,
    const AtenTensorHandle *weight, int64_t weight_len_,
    const AtenTensorHandle *indices, int64_t indices_len_,
    const AtenTensorHandle *offsets, int64_t offsets_len_,
    int64_t num_bits_per_weight, int32_t output_dtype,
    const int64_t *scale_grad_by_freq, int64_t scale_grad_by_freq_len_,
    const int64_t *mode, int64_t mode_len_, const int64_t *sparse,
    int64_t sparse_len_, const AtenTensorHandle **per_sample_weights,
    int64_t per_sample_weights_len_, const int64_t *include_last_offset,
    int64_t include_last_offset_len_, const int64_t *padding_idx,
    int64_t padding_idx_len_, const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle weight_scales,
    AtenTensorHandle *weight_zero_points, AtenTensorHandle *B,
    bool is_weight_prepacked, const char *zentorch_op_name,
    AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_relu(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle weight_scales,
    AtenTensorHandle *weight_zero_points, AtenTensorHandle *B,
    bool is_weight_prepacked, const char *zentorch_op_name,
    AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_sigmoid(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle weight_scales,
    AtenTensorHandle *weight_zero_points, AtenTensorHandle *B,
    bool is_weight_prepacked, const char *zentorch_op_name,
    AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_gelu_tanh(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle weight_scales,
    AtenTensorHandle *weight_zero_points, AtenTensorHandle *B,
    bool is_weight_prepacked, const char *zentorch_op_name,
    AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_gelu_erf(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle weight_scales,
    AtenTensorHandle *weight_zero_points, AtenTensorHandle *B,
    bool is_weight_prepacked, const char *zentorch_op_name,
    AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_add(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle weight_scales,
    AtenTensorHandle *weight_zero_points, AtenTensorHandle add_input,
    AtenTensorHandle *B, bool is_weight_prepacked, const char *zentorch_op_name,
    AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_mul_add(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle weight_scales,
    AtenTensorHandle *weight_zero_points, AtenTensorHandle mul_input,
    AtenTensorHandle add_input, AtenTensorHandle *B, bool is_weight_prepacked,
    const char *zentorch_op_name, AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_add_add(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle weight_scales,
    AtenTensorHandle *weight_zero_points, AtenTensorHandle add_input,
    AtenTensorHandle add_input_2, AtenTensorHandle *B, bool is_weight_prepacked,
    const char *zentorch_op_name, AtenTensorHandle *ret0);

// Out variants: void return; write into the Inductor-allocated `out` buffer
// passed as the first arg (per the *_out shim convention).
AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle weight_scales, AtenTensorHandle *weight_zero_points,
    AtenTensorHandle *B, bool is_weight_prepacked,
    const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_relu_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle weight_scales, AtenTensorHandle *weight_zero_points,
    AtenTensorHandle *B, bool is_weight_prepacked,
    const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_sigmoid_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle weight_scales, AtenTensorHandle *weight_zero_points,
    AtenTensorHandle *B, bool is_weight_prepacked,
    const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError
aoti_torch_cpu_zentorch_woq_linear_gelu_tanh_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle weight_scales, AtenTensorHandle *weight_zero_points,
    AtenTensorHandle *B, bool is_weight_prepacked,
    const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError
aoti_torch_cpu_zentorch_woq_linear_gelu_erf_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle weight_scales, AtenTensorHandle *weight_zero_points,
    AtenTensorHandle *B, bool is_weight_prepacked,
    const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_add_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle weight_scales, AtenTensorHandle *weight_zero_points,
    AtenTensorHandle add_input, AtenTensorHandle *B, bool is_weight_prepacked,
    const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_mul_add_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle weight_scales, AtenTensorHandle *weight_zero_points,
    AtenTensorHandle mul_input, AtenTensorHandle add_input, AtenTensorHandle *B,
    bool is_weight_prepacked, const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_woq_linear_add_add_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle weight_scales, AtenTensorHandle *weight_zero_points,
    AtenTensorHandle add_input, AtenTensorHandle add_input_2,
    AtenTensorHandle *B, bool is_weight_prepacked,
    const char *zentorch_op_name);

// Dynamic (per-token source) qlinear. Input is dynamically quantized to s8
// inside the kernel; weight is pre-quantized (s8 [N, K] for DA8W8, or packed s4
// [N, K/2] int8 / [N, K/8] int32 for DA8W4) with per-(channel|group)
// weight_scales. The mode is inferred from the weight dtype/dims. B and
// input_scales are the optional tensors. input_scales, when set, is a
// per-token scale for an already-int8 activation.
AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_dynamic_qlinear(
    AtenTensorHandle X, AtenTensorHandle W, AtenTensorHandle weight_scales,
    AtenTensorHandle *B, AtenTensorHandle *input_scales,
    bool is_weight_prepacked, const char *zentorch_op_name,
    AtenTensorHandle *ret0);

// Out variant of the above: writes into `out` (first arg, per the *_out shim
// convention); no return handle.
AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_dynamic_qlinear_out(
    AtenTensorHandle out, AtenTensorHandle X, AtenTensorHandle W,
    AtenTensorHandle weight_scales, AtenTensorHandle *B,
    AtenTensorHandle *input_scales, bool is_weight_prepacked,
    const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_fused_moe(
    AtenTensorHandle output, AtenTensorHandle input, AtenTensorHandle w13,
    AtenTensorHandle w2, AtenTensorHandle *w13_bias, AtenTensorHandle *w2_bias,
    AtenTensorHandle topk_weights, AtenTensorHandle topk_id, bool skip_weighted,
    const char *act, AtenTensorHandle *w13_scales, AtenTensorHandle *w2_scales,
    const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_fused_moe_v2(
    AtenTensorHandle output, AtenTensorHandle input, AtenTensorHandle w13,
    AtenTensorHandle w2, AtenTensorHandle *w13_bias, AtenTensorHandle *w2_bias,
    AtenTensorHandle topk_weights, AtenTensorHandle topk_id, bool skip_weighted,
    const char *act, AtenTensorHandle *w13_scales, AtenTensorHandle *w2_scales,
    AtenTensorHandle *expert_map, const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_fused_ffn_concat_out(
    AtenTensorHandle output, AtenTensorHandle input,
    AtenTensorHandle w13_weight, AtenTensorHandle w2_weight,
    AtenTensorHandle *w13_bias, AtenTensorHandle *w2_bias,
    const char *activation, AtenTensorHandle *w13_scale,
    AtenTensorHandle *w2_scale, const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_linear_gated_act_out(
    AtenTensorHandle out, AtenTensorHandle input, AtenTensorHandle weight,
    AtenTensorHandle *weight_scales, const char *activation,
    bool is_weight_prepacked, const char *zentorch_op_name);

AOTI_TORCH_EXPORT AOTITorchError
aoti_torch_cpu_zentorch_linear_gated_act_out_v2(
    AtenTensorHandle out, AtenTensorHandle input, AtenTensorHandle weight,
    AtenTensorHandle *weight_scales, AtenTensorHandle *input_scales,
    const char *activation, bool is_weight_prepacked,
    const char *zentorch_op_name);

// ============================================================================
// RMS norm. `zentorch_rms_norm` returns a normalized output tensor.
// `zentorch_add_rms_norm_` is void-returning and mutates two args in place:
// `input` (Tensor(a!)) and `residual` (Tensor(b!)). Every norm op carries a
// `float` epsilon and a `str` op-name -- the `str` is not
// StableIValue-representable, so without these shims cpp_wrapper falls back to
// the slow `custom_op_wrapper` Python path.
// ============================================================================

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_rms_norm(
    AtenTensorHandle input, AtenTensorHandle weight, double epsilon,
    const char *zentorch_op_name, AtenTensorHandle *ret0);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_add_rms_norm_(
    AtenTensorHandle input, AtenTensorHandle weight, AtenTensorHandle residual,
    double epsilon, const char *zentorch_op_name);

// `zentorch_norm_add_norm.out`: void-returning, mutates `out` (Tensor(a!)) and
// `residual` (Tensor(b!)). Without this shim cpp_wrapper falls back to the
// slow `custom_op_wrapper` Python path, which costs ~70us per call -- more
// than the kernel it wraps. Args follow the schema, so the keyword-only `out`
// comes last.
AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_norm_add_norm_out(
    AtenTensorHandle input, AtenTensorHandle weight,
    AtenTensorHandle weight_residual, AtenTensorHandle residual, double epsilon,
    const char *zentorch_op_name, AtenTensorHandle out);

// In-place form: void-returning; mutates `input` and `residual`.
AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_norm_add_norm_(
    AtenTensorHandle input, AtenTensorHandle weight,
    AtenTensorHandle weight_residual, AtenTensorHandle residual, double epsilon,
    const char *zentorch_op_name);

// `zentorch_rms_norm.out` and `zentorch_add_rms_norm.out`: void-returning,
// mutate `out` (Tensor(a!)) and, with an int8 `output_dtype`, `scales`; the
// add form also mutates `residual`. Args follow the schema.
AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_rms_norm_out(
    AtenTensorHandle input, AtenTensorHandle weight, double epsilon,
    const int32_t *output_dtype, const char *zentorch_op_name,
    AtenTensorHandle out, AtenTensorHandle *scales);

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_add_rms_norm_out(
    AtenTensorHandle input, AtenTensorHandle weight, AtenTensorHandle residual,
    double epsilon, const int32_t *output_dtype, const char *zentorch_op_name,
    AtenTensorHandle out, AtenTensorHandle *scales);

// ============================================================================
// Embedding lookup (`zentorch_embedding`). Returns a Tensor; carries `int`,
// two `bool`s and a `str` arg. The `str` op-name is not StableIValue-
// representable, so without this shim cpp_wrapper falls back to the slow
// `custom_op_wrapper` Python path.
// ============================================================================

AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_embedding(
    AtenTensorHandle weight, AtenTensorHandle indices, int64_t padding_idx,
    bool scale_grad_by_freq, bool sparse, const char *zentorch_op_name,
    AtenTensorHandle *ret0);

// Out variant (`zentorch_embedding.out`): void return; writes into the
// Inductor-allocated `out` buffer passed as the first arg.
AOTI_TORCH_EXPORT AOTITorchError aoti_torch_cpu_zentorch_embedding_out(
    AtenTensorHandle out, AtenTensorHandle weight, AtenTensorHandle indices,
    int64_t padding_idx, bool scale_grad_by_freq, bool sparse,
    const char *zentorch_op_name);

#ifdef __cplusplus
} // extern "C"
#endif
