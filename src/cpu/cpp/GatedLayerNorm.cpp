/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

// Gated LayerNorm of DLRM v3 / generative-recommenders (the norm-mul of the
// HSTU output block, `pytorch_norm_mul_dropout` at inference) on the ZenDNN
// LOWOHA FUSED_GATED_LAYER_NORM normalization:
//
//   g   = silu(gate) if silu_gate else gate
//   y   = g * layer_norm(input, weight, bias, eps)        (FP32 math)
//   out = cat([g, input, y], dim=1) if concat else y      (input dtype)
//
// The gate may be a row-strided view (e.g. the u slice of the uvqk GEMM
// output), and with concat the three slices are written in one pass.
// The result is written into the caller-supplied `out`.
//
// output_dtype=int8 asks ZenDNN for a quantized normalization output: the
// kernel quantizes the fp32 norm row directly to int8 and stores one float32
// scale per row. It does not round that row to bf16 first. With concat, the
// copied source is quantized from the bf16 input. The input and gate must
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

/// Row stride for a [rows, D] view with a contiguous last dim (0 = dense).
uint64_t row_stride(const torch::stable::Tensor &t) {
  return t.size(0) > 1 ? static_cast<uint64_t>(t.stride(0)) : 0;
}

torch::stable::Tensor rows_view(const torch::stable::Tensor &t) {
  return t.stride(1) == 1 && t.stride(0) >= t.size(1)
             ? t
             : torch::stable::contiguous(t);
}

} // namespace

void zentorch_gated_layer_norm_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &gate,
    const std::optional<torch::stable::Tensor> &weight,
    const std::optional<torch::stable::Tensor> &bias, double eps,
    const bool silu_gate, const bool concat,
    const std::optional<c10::ScalarType> &output_dtype,
    const std::string &zentorch_op_name, torch::stable::Tensor &out,
    std::optional<torch::stable::Tensor> scales) {
  const std::string &op = zentorch_op_name;
  ZENTORCH_CHECK(input.dim() == 2 && gate.dim() == 2, op,
                 ": input and gate must be 2 dimensional tensors but got ",
                 input.dim(), " and ", gate.dim());
  ZENTORCH_CHECK(input.size(0) == gate.size(0) && input.size(1) == gate.size(1),
                 op, ": input and gate must have the same shape");
  ZENTORCH_CHECK(
      is_float_dtype(input) && is_float_dtype(gate) &&
          input.scalar_type() == gate.scalar_type(),
      op, ": input and gate must be bfloat16, float16 or float32 but got ",
      input.scalar_type(), " and ", gate.scalar_type());
  // ZenDNN takes eps as a float.
  const float eps_f = static_cast<float>(eps);
  ZENTORCH_CHECK(std::isfinite(eps_f) && eps_f > 0, op,
                 ": eps must be positive and finite in float32 but got ",
                 eps_f);
  const int64_t rows = input.size(0), dim = input.size(1);
  ZENTORCH_CHECK(dim > 0, op, ": the normalized dim must be non-empty");
  const int64_t cols = concat ? 3 * dim : dim;
  const bool quantize_int8 =
      output_dtype.has_value() && *output_dtype == c10::kChar;
  if (output_dtype.has_value() && !quantize_int8) {
    ZENTORCH_CHECK(*output_dtype == input.scalar_type(), op,
                   ": output_dtype must be the input dtype or int8 but got ",
                   *output_dtype);
  }
  ZENTORCH_CHECK(out.dim() == 2, op,
                 ": out must be 2 dimensional tensor but got ", out.dim());

  ZENTORCH_CHECK(out.size(0) == rows && out.size(1) == cols, op,
                 ": out must be [rows, dim], or [rows, 3 * dim] when "
                 "concat but got ",
                 out.size(0), " and ", out.size(1));
  ZENTORCH_CHECK(out.is_contiguous(), op, ": out must be contiguous");
  if (quantize_int8) {
    ZENTORCH_CHECK(input.scalar_type() == c10::kBFloat16 &&
                       gate.scalar_type() == c10::kBFloat16,
                   op, ": int8 output requires bfloat16 input and gate");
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

  const torch::stable::Tensor x = rows_view(input);
  const torch::stable::Tensor g = rows_view(gate);
  const size_t out_elem = out.element_size();
  char *out_base = static_cast<char *>(out.data_ptr());

  nz::norm_params p;
  p.norm_type = nz::norm_type_t::FUSED_GATED_LAYER_NORM;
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
  p.src_stride = row_stride(x);
  p.dst_stride = static_cast<uint64_t>(out.size(1));
  p.gated.gate = g.data_ptr();
  p.gated.gate_dt = get_zendnnl_dtype(g);
  p.gated.gate_stride = row_stride(g);
  p.gated.gate_silu = silu_gate;
  void *y = out_base;
  if (concat) {
    p.gated.gate_out = out_base;
    p.gated.gate_out_stride = p.dst_stride;
    p.gated.src_out = out_base + dim * out_elem;
    p.gated.src_out_stride = p.dst_stride;
    y = out_base + 2 * dim * out_elem;
  }

  const auto status = nz::normalization_direct(
      x.data_ptr(), y, w ? w->data_ptr() : nullptr, b ? b->data_ptr() : nullptr,
      /*running_mean=*/nullptr,
      /*running_var=*/nullptr, /*residual=*/nullptr, p);
  ZENTORCH_CHECK(status == zendnnl::common::status_t::success, op,
                 ": ZenDNN FUSED_GATED_LAYER_NORM failed");
}

STABLE_TORCH_LIBRARY_FRAGMENT(zentorch, m) {
  m.def("zentorch_gated_layer_norm.out(Tensor input, Tensor gate, Tensor? "
        "weight, Tensor? bias, float eps, bool silu_gate=False, bool "
        "concat=False, *, ScalarType? output_dtype=None, str "
        "zentorch_op_name='zentorch::zentorch_gated_layer_norm', "
        "Tensor(a!) out, Tensor(b!)? scales=None) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(zentorch, CPU, m) {
  m.impl("zentorch_gated_layer_norm.out",
         TORCH_BOX(&zentorch::zentorch_gated_layer_norm_out));
}

} // namespace zentorch
