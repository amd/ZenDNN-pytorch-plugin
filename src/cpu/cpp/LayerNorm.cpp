/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

// LayerNorm on the ZenDNN LOWOHA LAYER_NORM normalization:
//
//   y = weight * (x - mean) / sqrt(var + eps) + bias
//
// The normalization runs over the last dimension of `input`; every leading
// dimension is flattened into a batch of rows. `weight` and `bias` are
// optional 1-D tensors of size input.size(-1). The result is written into the
// caller-supplied `out`, which has the shape of `input` and the input dtype
// (statistics and affine math are done in FP32 by ZenDNN, or in FP16 by its
// native AVX512-FP16 kernel for float16 on hosts that have it).
//
// output_dtype=int8 asks ZenDNN for a quantized normalization output: the
// kernel writes int8 and stores one float32 scale per row. The input must
// already be bf16. dynamic_qlinear consumes that int8 directly when
// input_scales is set.

#include "Memory.hpp"
#include "Utils.hpp"

#include <cmath>
#include <optional>
#include <string>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>

namespace zentorch {

namespace {

namespace nz = zendnnl::lowoha::normalization;

} // namespace

void zentorch_layer_norm_out(const torch::stable::Tensor &input,
                             const std::optional<torch::stable::Tensor> &weight,
                             const std::optional<torch::stable::Tensor> &bias,
                             double eps,
                             const std::optional<c10::ScalarType> &output_dtype,
                             const std::string &zentorch_op_name,
                             torch::stable::Tensor &out,
                             std::optional<torch::stable::Tensor> scales) {
  const std::string &op = zentorch_op_name;
  ZENTORCH_CHECK(input.dim() >= 1, op,
                 ": input must have at least 1 dimension");
  ZENTORCH_CHECK(is_float_dtype(input), op,
                 ": input must be bfloat16, float16 or float32 but got ",
                 input.scalar_type());
  // ZenDNN takes eps as a float.
  const float eps_f = static_cast<float>(eps);
  ZENTORCH_CHECK(std::isfinite(eps_f) && eps_f > 0, op,
                 ": eps must be positive and finite in float32 but got ",
                 eps_f);
  const int64_t dim = input.size(input.dim() - 1);
  ZENTORCH_CHECK(dim > 0, op, ": the normalized dim must be non-empty");
  const int64_t rows = input.numel() / dim;
  const bool quantize_int8 =
      output_dtype.has_value() && *output_dtype == c10::kChar;
  if (output_dtype.has_value() && !quantize_int8) {
    ZENTORCH_CHECK(*output_dtype == input.scalar_type(), op,
                   ": output_dtype must be the input dtype or int8 but got ",
                   *output_dtype);
  }
  ZENTORCH_CHECK(out.sizes().equals(input.sizes()), op,
                 ": out must have the same shape as input");
  ZENTORCH_CHECK(out.is_contiguous(), op, ": out must be contiguous");
  if (quantize_int8) {
    ZENTORCH_CHECK(input.scalar_type() == c10::kBFloat16, op,
                   ": int8 output requires a bfloat16 input");
    ZENTORCH_CHECK(out.scalar_type() == c10::kChar, op,
                   ": out must be int8 when output_dtype is int8");
    ZENTORCH_CHECK(tensor_defined(scales), op,
                   ": int8 output requires a scales tensor");
    ZENTORCH_CHECK(scales->scalar_type() == c10::kFloat && scales->dim() == 1 &&
                       scales->size(0) == rows && scales->is_contiguous(),
                   op, ": scales must be a contiguous float32 vector of ", rows,
                   " rows");
  } else {
    ZENTORCH_CHECK(!tensor_defined(scales), op,
                   ": scales is only used when output_dtype is int8");
    ZENTORCH_CHECK(out.scalar_type() == input.scalar_type(), op,
                   ": out dtype must match input");
  }

  const auto w = affine(op, weight, dim, "weight");
  const auto b = affine(op, bias, dim, "bias");
  if (quantize_int8) {
    if (w)
      ZENTORCH_CHECK(w->scalar_type() == c10::kFloat ||
                         w->scalar_type() == c10::kBFloat16,
                     op, ": int8 output weight must be float32 or bfloat16");
    if (b)
      ZENTORCH_CHECK(b->scalar_type() == c10::kFloat ||
                         b->scalar_type() == c10::kBFloat16,
                     op, ": int8 output bias must be float32 or bfloat16");
  }

  if (rows == 0)
    return;

  const torch::stable::Tensor x =
      input.is_contiguous() ? input : torch::stable::contiguous(input);
  nz::norm_params p;
  p.norm_type = nz::norm_type_t::LAYER_NORM;
  p.batch = static_cast<uint64_t>(rows);
  p.norm_size = static_cast<uint64_t>(dim);
  p.epsilon = eps_f;
  p.src_dt = get_zendnnl_dtype(x);
  p.dst_dt = quantize_int8 ? data_type_t::s8 : get_zendnnl_dtype(out);
  if (quantize_int8) {
    p.quantized_output.enabled = true;
    p.quantized_output.scale = scales->data_ptr();
    p.quantized_output.scale_dt = data_type_t::f32;
  }
  p.use_scale = w.has_value();
  p.use_shift = b.has_value();
  if (w)
    p.gamma_dt = get_zendnnl_dtype(*w);
  if (b)
    p.beta_dt = get_zendnnl_dtype(*b);

  const auto status = nz::normalization_direct(
      x.data_ptr(), out.data_ptr(), w ? w->data_ptr() : nullptr,
      b ? b->data_ptr() : nullptr,
      /*running_mean=*/nullptr, /*running_var=*/nullptr,
      /*residual=*/nullptr, p);
  ZENTORCH_CHECK(status == zendnnl::common::status_t::success, op,
                 ": ZenDNN LAYER_NORM failed");
}

STABLE_TORCH_LIBRARY_FRAGMENT(zentorch, m) {
  m.def("zentorch_layer_norm.out(Tensor input, Tensor? weight, Tensor? bias, "
        "float eps, *, ScalarType? output_dtype=None, "
        "str zentorch_op_name='zentorch::zentorch_layer_norm', "
        "Tensor(a!) out, Tensor(b!)? scales=None) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(zentorch, CPU, m) {
  m.impl("zentorch_layer_norm.out",
         TORCH_BOX(&zentorch::zentorch_layer_norm_out));
}

} // namespace zentorch
