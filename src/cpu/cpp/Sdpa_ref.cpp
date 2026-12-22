/******************************************************************************
 * Modifications Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 *
 * Was sourced from
 * https://github.com/pytorch/pytorch/blob/v2.4.0/aten/src/ATen/native/cpu/FlashAttentionKernel.cpp
 * PyTorch commit ID: d990dad
 ******************************************************************************/

#include "EnvReader.hpp"
#include "Memory.hpp"
#include "Utils.hpp"

#include <c10/util/StringUtil.h>
#include <cmath>
#include <cstdint>
#include <optional>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <tuple>
#include <vector>

namespace zentorch {

// Wrapper around zendnnl::lowoha::sdpa::sdpa_direct. Builds the sdpa_params
// struct from the input tensors and invokes the direct kernel.
inline void zendnnl_sdpa_direct_kernel(
    const torch::stable::Tensor &query, const torch::stable::Tensor &key,
    const torch::stable::Tensor &value, torch::stable::Tensor &output,
    const double dropout_p, const bool is_causal,
    const std::optional<torch::stable::Tensor> &attn_mask,
    const std::optional<double> &scale, int64_t sliding_window_size,
    const std::optional<std::vector<int32_t>> &cu_seqlens_q = std::nullopt,
    const std::optional<std::vector<int32_t>> &cu_seqlens_k = std::nullopt) {
  zendnnl::lowoha::sdpa::sdpa_params fp{};
  // Packed Q/K/V are [tokens, heads, dim]; dense Q/K/V are
  // [batch, heads, seq, dim]. Head is axis 1 in both. Packed seq/dim are 0/2;
  // dense seq/dim are 2/3.
  const bool packed = cu_seqlens_q.has_value();
  const int64_t seq_axis = packed ? 0 : 2;
  const int64_t dim_axis = packed ? 2 : 3;

  fp.num_heads = query.size(1);
  fp.kv_num_heads = key.size(1);
  fp.head_dim = query.size(dim_axis);
  fp.seq_len = query.size(seq_axis);
  fp.kv_seq_len = key.size(seq_axis);
  fp.q_stride_h = query.stride(1);
  fp.q_stride_s = query.stride(seq_axis);
  fp.q_stride_d = query.stride(dim_axis);
  fp.k_stride_h = key.stride(1);
  fp.k_stride_s = key.stride(seq_axis);
  fp.k_stride_d = key.stride(dim_axis);
  fp.v_stride_h = value.stride(1);
  fp.v_stride_s = value.stride(seq_axis);
  fp.v_stride_d = value.stride(dim_axis);

  if (packed) {
    // seq_len / kv_seq_len are loose upper bounds; batch strides are unused.
    fp.batch = static_cast<int64_t>(cu_seqlens_q->size()) - 1;
    fp.o_stride_s = output.stride(0);
    fp.o_stride_h = output.stride(1);
    fp.o_stride_d = output.stride(2);
    // sdpa_params::cu_seqlens_q / cu_seqlens_k are added by an upcoming
    // ZenDNN PR. The lists are already int32, which is what those fields store.
    fp.cu_seqlens_q = cu_seqlens_q->data();
    fp.cu_seqlens_k = cu_seqlens_k.has_value() ? cu_seqlens_k->data() : nullptr;
  } else {
    fp.batch = query.size(0);
    fp.q_stride_b = query.stride(0);
    fp.k_stride_b = key.stride(0);
    fp.v_stride_b = value.stride(0);
    // output layout is BSHD after transpose(1,2)
    fp.o_stride_b = output.stride(0);
    fp.o_stride_s = output.stride(1);
    fp.o_stride_h = output.stride(2);
    fp.o_stride_d = output.stride(3);
  }

  fp.qkv_dt = get_zendnnl_dtype(query);
  fp.out_dt = get_zendnnl_dtype(query);
  fp.scale = scale.value_or(1.0 / std::sqrt(static_cast<double>(fp.head_dim)));
  fp.is_causal = is_causal;
  fp.sliding_window = sliding_window_size > 0;
  fp.sliding_window_size = sliding_window_size > 0 ? sliding_window_size : 0;
  fp.dropout_p = dropout_p;

  const void *mask_ptr = nullptr;
  if (!cu_seqlens_q.has_value() && attn_mask.has_value() &&
      attn_mask->defined()) {
    const torch::stable::Tensor &mask = *attn_mask;
    mask_ptr = mask.data_ptr();
    fp.mask_ndims = static_cast<int>(mask.dim());
    fp.mask_dt = get_zendnnl_dtype(mask);
    for (int64_t i = 0; i < mask.dim(); ++i) {
      fp.mask_sizes[i] = mask.size(i);
      fp.mask_strides[i] = mask.stride(i);
    }
  }

  fp.is_qk_quant =
      EnvReader::getEnvVariableAsInt("ZENTORCH_SDPA_QK_QUANT") != 0;
  fp.is_pv_quant =
      EnvReader::getEnvVariableAsInt("ZENTORCH_SDPA_PV_QUANT") != 0;

  ZENTORCH_CHECK(zendnnl::lowoha::sdpa::sdpa_direct(
                     query.data_ptr(), key.data_ptr(), value.data_ptr(),
                     mask_ptr, output.data_ptr(), fp) == status_t::success,
                 "zentorch_sdpa: sdpa_direct failed");
}

std::tuple<torch::stable::Tensor, torch::stable::Tensor>
zentorch_scaled_dot_product_attention_impl(
    const torch::stable::Tensor &query, const torch::stable::Tensor &key,
    const torch::stable::Tensor &value, double dropout_p, bool is_causal,
    std::optional<torch::stable::Tensor> attn_mask, std::optional<double> scale,
    int64_t sliding_window_size, torch::stable::Tensor &output) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__;
  const auto dtype = query.scalar_type();
  int64_t batchSize = query.size(0);
  int64_t qSize = query.size(2);
  int64_t num_head = query.size(1);

  ZENTORCH_CHECK(
      dtype == c10::kFloat || dtype == c10::kBFloat16 || dtype == c10::kHalf,
      "zentorch_scaled_dot_product_attention_flash_attention: Expected data "
      "type in FP32, BF16, FP16, but got ",
      dtype, " instead.");
  ZENTORCH_CHECK(
      query.dim() == 4 && key.dim() == 4 && value.dim() == 4,
      "zentorch_scaled_dot_product_attention_flash_attention: Accept only 4 "
      "dims inputs shape of {B, H, T, K}");
  ZENTORCH_CHECK(
      dropout_p == 0.0,
      "zentorch_scaled_dot_product_attention_flash_attention: Currently do "
      "not support dropout > 0");
  ZENTORCH_CHECK(
      (query.size(3) == value.size(3)) && (key.size(3) == value.size(3)),
      "zentorch_scaled_dot_product_attention_flash_attention: Q/K/V should "
      "have the same head size");
  ZENTORCH_CHECK(!attn_mask.has_value() ||
                     attn_mask->scalar_type() == c10::kFloat ||
                     dtype == attn_mask->scalar_type(),
                 "zentorch_scaled_dot_product_attention_flash_attention: "
                 "Attention Mask should have the same data type as Query");
  ZENTORCH_CHECK(
      !attn_mask.has_value() ||
          (attn_mask->dim() == 2 || attn_mask->dim() == 4),
      "zentorch_scaled_dot_product_attention_flash_attention: Attention mask "
      "dim is {2, 4}");
  ZENTORCH_CHECK(output.scalar_type() == dtype,
                 "zentorch_sdpa.out: output should have the same data type as "
                 "Query, but got ",
                 output.scalar_type(), " instead.");
  ZENTORCH_CHECK(output.sizes().equals(query.sizes()),
                 "zentorch_sdpa.out: output should have the same shape as "
                 "Query, expected [",
                 c10::Join(", ", query.sizes()), "] but got [",
                 c10::Join(", ", output.sizes()), "]");
  // Input validation for tensor types, shapes,attention mask and AVX512
  // support.
  bool is_dtype_supported =
      (dtype == c10::kBFloat16 && zendnn_bf16_device_check()) ||
      (dtype == c10::kHalf && zendnn_fp16_device_check()) ||
      (dtype == c10::kFloat && is_avx512_supported());
  ZENTORCH_CHECK(
      is_dtype_supported,
      "zentorch_scaled_dot_product_attention_flash_attention: dtype ", dtype,
      " is not supported on this hardware (FP32 requires AVX-512; BF16 and "
      "FP16 require the matching ISA)");
  // The kernel addresses the result as {B, S, H, D}. This view shares the
  // caller's {B, H, S, D} storage, and the store goes through o_stride_d, so
  // a non-unit head stride is written in place.
  torch::stable::Tensor output_bshd = torch::stable::transpose(output, 1, 2);

  // FP32, BF16, and FP16 all accumulate in FP32. Avoid at::toOpMathType,
  // whose default branch references an unstable ATen assert.
  const auto accumulate_dtype = c10::kFloat;
  torch::stable::Tensor logsumexp = torch::stable::new_empty(
      query, {batchSize, qSize, num_head}, accumulate_dtype);

  // The kernel loads the mask on its innermost (KV) axis and requires
  // stride(-1) == 1. Normalize here for callers that do not satisfy this
  // (e.g. T5 cross-attention); a no-op when already so.
  if (attn_mask.has_value() && attn_mask->defined() &&
      attn_mask->stride(attn_mask->dim() - 1) != 1) {
    attn_mask = torch::stable::contiguous(*attn_mask);
  }
  // Inference kernel: it writes `output` and does not fill logsumexp. A
  // sliding window is a kernel parameter, not an additive mask.
  zendnnl_sdpa_direct_kernel(query, key, value, output_bshd, dropout_p,
                             is_causal, attn_mask, scale, sliding_window_size);

  logsumexp = torch::stable::transpose(logsumexp, 1, 2);

  return std::make_tuple(output, std::move(logsumexp));
}

// Out variant: writes the attention result directly into a caller-owned
// buffer. Lets callers that already hold a destination (e.g. the vLLM CPU
// attention backend, which is handed a pre-allocated output tensor) skip the
// full-size copy that the allocating variant forces on them. The impl still
// returns a logsumexp placeholder; this variant drops it.
void zentorch_sdpa_out(const torch::stable::Tensor &query,
                       const torch::stable::Tensor &key,
                       const torch::stable::Tensor &value, double dropout_p,
                       bool is_causal,
                       std::optional<torch::stable::Tensor> attn_mask,
                       std::optional<double> scale, int64_t sliding_window_size,
                       std::optional<std::vector<int32_t>> cu_seqlens_q,
                       std::optional<std::vector<int32_t>> cu_seqlens_k,
                       std::string zentorch_op_name,
                       torch::stable::Tensor &out) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__
                     << " zentorch_op_name: " << zentorch_op_name;
  // Packed [total_tokens, heads, head_dim]. A missing cu_seqlens_k uses the
  // query offsets. seq_len / kv_seq_len are loose upper bounds.
  if (cu_seqlens_q.has_value()) {
    ZENTORCH_CHECK(out.scalar_type() == query.scalar_type(),
                   "zentorch_sdpa.out: output should have the same data type "
                   "as Query, but got ",
                   out.scalar_type(), " instead.");
    ZENTORCH_CHECK(out.sizes().equals(query.sizes()),
                   "zentorch_sdpa.out: output should have the same shape as "
                   "Query, expected [",
                   c10::Join(", ", query.sizes()), "] but got [",
                   c10::Join(", ", out.sizes()), "]");
    zendnnl_sdpa_direct_kernel(query, key, value, out, dropout_p, is_causal,
                               /*attn_mask=*/std::nullopt, scale,
                               sliding_window_size, cu_seqlens_q, cu_seqlens_k);
    return;
  }
  zentorch_scaled_dot_product_attention_impl(query, key, value, dropout_p,
                                             is_causal, std::move(attn_mask),
                                             scale, sliding_window_size, out);
}

std::tuple<torch::stable::Tensor, torch::stable::Tensor> zentorch_sdpa(
    const torch::stable::Tensor &query, const torch::stable::Tensor &key,
    const torch::stable::Tensor &value, double dropout_p, bool is_causal,
    std::optional<torch::stable::Tensor> attn_mask, std::optional<double> scale,
    int64_t sliding_window_size, std::string zentorch_op_name) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__
                     << " zentorch_op_name: " << zentorch_op_name;
  torch::stable::Tensor output = torch::stable::empty_like(query);
  return zentorch_scaled_dot_product_attention_impl(
      query, key, value, dropout_p, is_causal, std::move(attn_mask), scale,
      sliding_window_size, output);
}

STABLE_TORCH_LIBRARY_FRAGMENT(zentorch, m) {
  m.def("zentorch_sdpa(Tensor query, Tensor key, "
        "Tensor value , float dropout_p=0.0, "
        "bool is_causal=False, *, Tensor? attn_mask=None, float? scale=None, "
        "int sliding_window_size=0, "
        "str zentorch_op_name = "
        "'zentorch::zentorch_sdpa')-> (Tensor, Tensor)");
  m.def("zentorch_sdpa.out(Tensor query, Tensor key, "
        "Tensor value , float dropout_p=0.0, "
        "bool is_causal=False, *, Tensor? attn_mask=None, float? scale=None, "
        "int sliding_window_size=0, "
        "int[]? cu_seqlens_q=None, int[]? cu_seqlens_k=None, "
        "str zentorch_op_name = "
        "'zentorch::zentorch_sdpa.out', "
        "Tensor(a!) out)-> ()");
}
STABLE_TORCH_LIBRARY_IMPL(zentorch, CPU, m) {
  m.impl("zentorch_sdpa", TORCH_BOX(&zentorch::zentorch_sdpa));
  m.impl("zentorch_sdpa.out", TORCH_BOX(&zentorch::zentorch_sdpa_out));
}
} // namespace zentorch
