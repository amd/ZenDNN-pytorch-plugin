/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#pragma once

#include "EnvReader.hpp"
#include "Memory.hpp"
#include "Utils.hpp"
#include <ATen/ATen.h>
#include <c10/util/Optional.h>
#include <string>
#include <string_view>
#include <torch/csrc/stable/tensor.h>

namespace zentorch {

// MXFP4: uint8 E2M1 codes [.., N, K/2] with the checkpoint's E8M0 block
// scales as float8_e8m0fnu {K/32, N}. uint8 has no other meaning as a weight
// here, so it marks the regime alone; decided from one weight like DA8W4.
inline bool is_e2m1_weight(const torch::stable::Tensor &weight) {
  return weight.scalar_type() == c10::ScalarType::Byte;
}

// Infers the weight-quant mode from the input/weight shapes and weight dtype:
// true for DA8W4 (s4 packed 2-per-int8 or 8-per-int32), false for DA8W8 (s8) or
// a non-int8/int32 weight. Expects a 2D [N, K-dim] weight; K-dim is the
// contraction dim, packed or not.
//
// Header-only because torch::stable has hidden visibility, which would make a
// definition in the .cpp a local symbol its cross-TU callers cannot resolve.
//
// Infer the weight mode from the packing (pack_factor = K / weight.size(1),
// where K is the input's last dim) and check the weight dtype for that mode.
// Returns true for DA8W4, false for DA8W8:
//   pack_factor 1 -> DA8W8 (s8,    [N, K])
//   pack_factor 2 -> DA8W4 (int8,  [N, K/2])
//   pack_factor 8 -> DA8W4 (int32, [N, K/8])
// weight.size(1) must divide K and yield one of the pack factors above, so an
// invalid layout errors here instead of being mis-dispatched to matmul_direct.
inline bool
check_weight_and_infer_is_da8w4(const torch::stable::Tensor &input,
                                const torch::stable::Tensor &weight) {
  const auto wdt = weight.scalar_type();
  if (wdt != c10::kChar && wdt != c10::kInt) {
    return false;
  }

  const int64_t K = input.size(input.dim() - 1);
  const int64_t wk = weight.size(1);
  ZENTORCH_CHECK(wk > 0 && K % wk == 0,
                 "zentorch_dynamic_qlinear: weight dim 1 (", wk,
                 ") must divide the input K (", K, ")");

  switch (K / wk) {
  case 1: // DA8W8
    ZENTORCH_CHECK(wdt == c10::kChar,
                   "zentorch_dynamic_qlinear: DA8W8 weight must be int8, got ",
                   wdt);
    return false;
  case 2: // DA8W4, 2 s4 per byte
    ZENTORCH_CHECK(
        wdt == c10::kChar,
        "zentorch_dynamic_qlinear: DA8W4 (K/2) weight must be int8, got ", wdt);
    return true;
  case 8: // DA8W4, 8 s4 per int32
    ZENTORCH_CHECK(
        wdt == c10::kInt,
        "zentorch_dynamic_qlinear: DA8W4 (K/8) weight must be int32, got ",
        wdt);
    return true;
  default:
    ZENTORCH_CHECK(false,
                   "zentorch_dynamic_qlinear: unsupported weight dim 1 (", wk,
                   ") for input K (", K, "); expected K, K/2, or K/8");
    return false; // unreachable
  }
}

// Fills the matmul_direct dtypes and quant params for dynamic per-token s8
// activations x s8 (DA8W8, per-channel {N} or {1, N} scales) or s4 (DA8W4,
// per-group {G, N} scales) weights of a [N, K-dim] weight.  `is_e2m1` selects
// MXFP4, which is four-bit like DA8W4 but carries f8_e8m0 block scales.
inline void
set_dynamic_quant_params(zendnnl::lowoha::matmul::matmul_params &params,
                         const torch::stable::Tensor &weight_scales, int64_t M,
                         int64_t N, bool is_da8w4, bool is_e2m1 = false) {
  params.dtypes.wei = is_e2m1    ? data_type_t::f4_e2m1
                      : is_da8w4 ? data_type_t::s4
                                 : data_type_t::s8;
  params.dtypes.compute = data_type_t::s8;
  params.dynamic_quant = true;

  // Dynamic per-token source scale: buffer computed at runtime by the kernel.
  // src_scale.dt must match wei_scale.dt (DLP backend requirement), except on
  // MXFP4, which only the custom kernel serves and where E8M0 is not a
  // source-scale type.
  params.quant_params.src_scale.buff = nullptr;
  params.quant_params.src_scale.dt =
      is_e2m1 ? data_type_t::f32 : get_zendnnl_dtype(weight_scales);
  params.quant_params.src_scale.dims = {M, 1};

  params.quant_params.wei_scale.buff = weight_scales.data_ptr();
  params.quant_params.wei_scale.dt = get_zendnnl_dtype(weight_scales);
  if (is_da8w4 || is_e2m1) {
    params.quant_params.wei_scale.dims = {weight_scales.size(0), N};
  } else {
    // Per-channel: normalize 1D {N} to 2D {1, N} as required by LowOHA.
    auto ws_dims = std::vector<int64_t>(weight_scales.sizes().begin(),
                                        weight_scales.sizes().end());
    if (ws_dims.size() == 1) {
      ws_dims = {1, ws_dims[0]};
    }
    params.quant_params.wei_scale.dims = ws_dims;
  }
}

// Dynamic-quant weight scales are read through a raw data_ptr() in the dtype
// set_dynamic_quant_params passes to ZenDNN. Checked only with
// ZENTORCH_ENABLE_CHECKS=1. MXFP4 takes its E8M0 block scales and nothing else.
inline void
check_dynamic_quant_weight_scales(const torch::stable::Tensor &weight_scales,
                                  std::string_view op_name,
                                  bool is_e2m1 = false) {
  if (!zentorch_checks_enabled()) {
    return;
  }
  if (is_e2m1) {
    ZENTORCH_CHECK(weight_scales.scalar_type() ==
                       c10::ScalarType::Float8_e8m0fnu,
                   op_name, ": E2M1 weight_scales must be float8_e8m0fnu, got ",
                   weight_scales.scalar_type());
  } else {
    ZENTORCH_CHECK(weight_scales.scalar_type() == c10::kFloat ||
                       weight_scales.scalar_type() == c10::kBFloat16,
                   op_name, ": weight_scales must be float32 or bfloat16, got ",
                   weight_scales.scalar_type());
  }
  ZENTORCH_CHECK(weight_scales.is_contiguous(), op_name,
                 ": weight_scales must be contiguous; the calling replacement "
                 "path must normalize it");
}

// `input_scales` marks a 2-D `input` already quantized to int8, with one
// float32 scale per row. Checked only with ZENTORCH_ENABLE_CHECKS=1.
inline void check_int8_input_scales(const torch::stable::Tensor &input,
                                    const torch::stable::Tensor &input_scales,
                                    const torch::stable::Tensor &weight_scales,
                                    std::string_view op_name) {
  if (!zentorch_checks_enabled()) {
    return;
  }
  ZENTORCH_CHECK(input.scalar_type() == c10::kChar, op_name,
                 ": input_scales requires an int8 input, got ",
                 input.scalar_type());
  ZENTORCH_CHECK(input_scales.is_contiguous(), op_name,
                 ": input_scales must be contiguous");
  ZENTORCH_CHECK(input_scales.scalar_type() == c10::kFloat, op_name,
                 ": input_scales must be float32, got ",
                 input_scales.scalar_type());
  ZENTORCH_CHECK(input_scales.numel() == input.size(0), op_name,
                 ": input_scales must have one value per row (", input.size(0),
                 "), got ", input_scales.numel());
  // AOCL-DLP rejects f32 source scales paired with bf16 weight scales.
  ZENTORCH_CHECK(input_scales.scalar_type() == weight_scales.scalar_type(),
                 op_name,
                 ": input_scales dtype must match weight_scales, got "
                 "input_scales ",
                 input_scales.scalar_type(), " and weight_scales ",
                 weight_scales.scalar_type());
}

// Turns the params set_dynamic_quant_params filled into those of an int8
// activation: the GEMM reads `input_scales` and does not quantize again.
inline void
set_int8_input_params(zendnnl::lowoha::matmul::matmul_params &params,
                      const torch::stable::Tensor &input_scales) {
  params.dtypes.src = data_type_t::s8;
  params.dynamic_quant = false;
  params.quant_params.src_scale.buff = input_scales.data_ptr();
}

// Dynamic-quantization linear op (DA8W8 / DA8W4).
// `input_scales`, when set, means `input` is already per-token int8. The GEMM
// uses those values and scales directly and does not quantize the activation.
// That path writes bf16. A float activation keeps its own dtype.
torch::stable::Tensor zentorch_dynamic_qlinear(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &bias,
    const std::optional<torch::stable::Tensor> &input_scales,
    bool is_weight_prepacked, std::string zentorch_op_name);

// Out variant: writes into the caller-provided `out` (last, kwarg-only per the
// aten out convention) and returns nothing.
void zentorch_dynamic_qlinear_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &bias,
    const std::optional<torch::stable::Tensor> &input_scales,
    bool is_weight_prepacked, std::string zentorch_op_name,
    torch::stable::Tensor &out);

} // namespace zentorch
