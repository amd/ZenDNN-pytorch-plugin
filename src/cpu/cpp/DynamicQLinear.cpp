/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "DynamicQLinear.hpp"
#include "EnvReader.hpp"
#include "MatmulUtils.hpp"
#include "Memory.hpp"

#include <ATen/ATen.h>
#include <c10/util/StringUtil.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>

using namespace zendnnl::interface;

namespace zentorch {

// Result dtype. An int8 activation (input_scales set) writes bf16. A float
// activation keeps its own dtype.
static c10::ScalarType
result_dtype_for_qlinear(const torch::stable::Tensor &input,
                         bool has_input_scales) {
  return has_input_scales ? c10::kBFloat16 : input.scalar_type();
}

// Dtype checks common to both modes. weight_scales and bias are the same in
// every mode. A defined input_scales means the activation is already int8.
// Otherwise DA8W8 accepts bf16 or f32 and DA8W4 is bf16-only
// (allow_fp32_input == false).
template <typename TensorT>
static void check_valid_common_dtypes_for_qlinear(
    const TensorT &input, const TensorT &weight_scales, const TensorT &bias,
    bool allow_fp32_input, bool is_e2m1, const TensorT &input_scales) {
  if (!zentorch_checks_enabled())
    return;

  if (input_scales.defined()) {
    ZENTORCH_CHECK(input.scalar_type() == c10::kChar,
                   "zentorch_dynamic_qlinear: input_scales requires an int8 "
                   "input, got ",
                   input.scalar_type());
    ZENTORCH_CHECK(input_scales.is_contiguous(),
                   "zentorch_dynamic_qlinear: input_scales must be contiguous");
    ZENTORCH_CHECK(input_scales.scalar_type() == c10::kFloat,
                   "zentorch_dynamic_qlinear: input_scales must be float32, "
                   "got ",
                   input_scales.scalar_type());
    ZENTORCH_CHECK(input_scales.numel() == input.size(0),
                   "zentorch_dynamic_qlinear: input_scales must have one value "
                   "per row (",
                   input.size(0), "), got ", input_scales.numel());
    // AOCL-DLP rejects f32 source scales paired with bf16 weight scales.
    ZENTORCH_CHECK(input_scales.scalar_type() == weight_scales.scalar_type(),
                   "zentorch_dynamic_qlinear: input_scales dtype must match "
                   "weight_scales, got input_scales ",
                   input_scales.scalar_type(), " and weight_scales ",
                   weight_scales.scalar_type());
  } else {
    const bool is_input_bf16 = (input.scalar_type() == c10::kBFloat16);
    const bool is_input_fp32 = (input.scalar_type() == c10::kFloat);
    ZENTORCH_CHECK(is_input_bf16 || (allow_fp32_input && is_input_fp32),
                   "zentorch_dynamic_qlinear: input must be ",
                   allow_fp32_input ? "bfloat16 or float32" : "bfloat16",
                   ", got ", input.scalar_type());
  }

  check_dynamic_quant_weight_scales(weight_scales, "zentorch_dynamic_qlinear",
                                    is_e2m1);

  if (bias.defined()) {
    ZENTORCH_CHECK(
        bias.scalar_type() == c10::kFloat ||
            bias.scalar_type() == c10::kBFloat16,
        "zentorch_dynamic_qlinear: bias must be float32 or bfloat16, got ",
        bias.scalar_type());
  }
}

// Core implementation shared by DA8W8 (s8 weight) and DA8W4 (packed s4 weight).
static void zentorch_dynamic_qlinear_impl(
    const torch::stable::Tensor &input_2d, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &bias, torch::stable::Tensor &result_2d,
    const torch::stable::Tensor &weight_scales,
    const torch::stable::Tensor &input_scales, bool is_da8w4, bool is_e2m1,
    const bool is_weight_prepacked, const std::string &zentorch_op_name) {

  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__
                     << " (is_da8w4=" << is_da8w4 << ", is_e2m1=" << is_e2m1
                     << ")";
  ZENTORCH_LOG(INFO) << "input dimensions: ["
                     << c10::Join(", ", input_2d.sizes()) << "]";
  ZENTORCH_LOG(INFO) << "weight dimensions: ["
                     << c10::Join(", ", weight.sizes()) << "]";
  ZENTORCH_LOG(INFO) << "weight_scales dimensions: ["
                     << c10::Join(", ", weight_scales.sizes()) << "]";
  ZENTORCH_LOG(INFO) << "result dimensions: ["
                     << c10::Join(", ", result_2d.sizes()) << "]";

  // Four-bit either way: neither DA8W4 nor E2M1 accepts a prepacked weight.
  check_prepacked_weight_is_da8w8(is_weight_prepacked, is_da8w4 || is_e2m1,
                                  "zentorch_dynamic_qlinear");

  const int64_t M = input_2d.size(0);
  const int64_t K = input_2d.size(1);
  // Weight is [N, K-dim]; N = size(0) for all modes.
  const int64_t N = weight.size(0);

  // A caller-supplied per-token scale means the activation is already s8.
  // The GEMM uses those values; it does not quantize again.
  const bool static_src = input_scales.defined();
  zendnnl::lowoha::matmul::matmul_params params;
  params.dtypes.src =
      static_src ? data_type_t::s8 : get_zendnnl_dtype(input_2d);
  params.dtypes.dst = get_zendnnl_dtype(result_2d);
  params.dtypes.bias =
      bias.defined() ? get_zendnnl_dtype(bias) : data_type_t::none;
  // lowoha_algo is left unset: ZenDNN auto-detects W4A8 (dynamic s8 x s4) and
  // routes it to AOCL-DLP, honoring any runtime algo override.
  params.plugin_op = zentorch_op_name;

  if (is_weight_prepacked) {
    params.mem_format_b = 'r';
  }

  set_dynamic_quant_params(params, weight_scales, M, N, is_da8w4, is_e2m1);
  if (static_src) {
    params.dynamic_quant = false;
    params.quant_params.src_scale.buff = input_scales.data_ptr();
  }

  zendnnl::lowoha::matmul::matmul_batch_params_t batch_params;

  // Weight passed in [N, K-dim] orientation, transposed via transB=true;
  // ldb = K (in element units for s8, nibble units for packed s4).
  status_t status = zendnnl::lowoha::matmul::matmul_direct(
      'r', false /* transA */, true /* transB */, M, N, K, 1.0f /* alpha */,
      input_2d.data_ptr(), K, weight.data_ptr(), K,
      bias.defined() ? bias.data_ptr() : nullptr, 0.0f /* beta */,
      result_2d.data_ptr(), N, true /* is_weights_const */, batch_params,
      params);

  ZENTORCH_CHECK(status == status_t::success,
                 "zentorch_dynamic_qlinear: matmul_direct execution failed");

  ZENTORCH_LOG(INFO) << "Finished executing: " << __FUNCTION__ << "!\n";
}

static void check_valid_dims_for_qlinear(const torch::stable::Tensor &input,
                                         const torch::stable::Tensor &weight) {
  if (!zentorch_checks_enabled())
    return;
  ZENTORCH_CHECK(input.dim() >= 2,
                 "zentorch_dynamic_qlinear: input must be at least 2D, got ",
                 input.dim(), "D");
  ZENTORCH_CHECK(weight.dim() == 2,
                 "zentorch_dynamic_qlinear: weight must be 2D [N, K-dim], got ",
                 weight.dim(), "D");
}

// The layout is checked even with checks off: any other container would be
// read as E2M1 codes, and the scale descriptor takes its N from the weight, so
// a narrower scale would be read past its end.
static void check_e2m1_qlinear(const torch::stable::Tensor &input,
                               const torch::stable::Tensor &weight,
                               const torch::stable::Tensor &weight_scales) {
  const int64_t K = input.size(input.dim() - 1);
  ZENTORCH_CHECK(input.scalar_type() == c10::kBFloat16,
                 "zentorch_dynamic_qlinear: E2M1 weights need bfloat16 "
                 "input, got ",
                 input.scalar_type());
  ZENTORCH_CHECK(weight.size(1) * 2 == K,
                 "zentorch_dynamic_qlinear: E2M1 weight dim 1 (",
                 weight.size(1), ") must be K/2 for input K (", K, ")");
  ZENTORCH_CHECK(weight_scales.dim() == 2 &&
                     weight_scales.size(1) == weight.size(0),
                 "zentorch_dynamic_qlinear: E2M1 weight_scales must be "
                 "[G, N] with N = ",
                 weight.size(0));
}

// Shared by the functional and out variants; assumes valid dims (see
// check_valid_dims_for_qlinear) and writes into the pre-shaped `result`.
static void dispatch_dynamic_qlinear(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const torch::stable::Tensor &bias_t,
    const torch::stable::Tensor &input_scales_t, torch::stable::Tensor &result,
    const bool is_weight_prepacked, const std::string &zentorch_op_name) {
  if (zentorch_checks_enabled()) {
    ZENTORCH_CHECK(is_contiguous_by_strides(input), zentorch_op_name,
                   ": input must be contiguous, got sizes [",
                   c10::Join(", ", input.sizes()), "] and strides [",
                   c10::Join(", ", input.strides()), "]");
  }
  auto input_2d = get_2d_view(input);

  // E2M1 shares the packed-s4 path; ZenDNN reads it as f4_e2m1 with E8M0
  // scales.
  const bool is_e2m1 = is_e2m1_weight(weight);
  if (is_e2m1) {
    check_e2m1_qlinear(input, weight, weight_scales);
  }
  // Infers the mode and validates the weight dtype/shape in one step; a uint8
  // weight returns early, so E2M1 stays its own regime. An int8 activation
  // with input_scales skips the float-input check inside the dtype check below.
  const bool is_da8w4 = check_weight_and_infer_is_da8w4(input, weight);

  check_valid_common_dtypes_for_qlinear(
      input_2d, weight_scales, bias_t,
      /*allow_fp32_input=*/!(is_da8w4 || is_e2m1), is_e2m1, input_scales_t);

  // The impl reads weight / weight_scales / bias through raw data_ptr() with
  // hardcoded leading dims (weight ldb = K), so they MUST be contiguous. These
  // are static params, so normalizing them is the caller's responsibility: the
  // frontends that lower to this op (e.g. the torchao Int8Tensor replacement)
  // pass contiguous weight/scales/bias, and the Inductor lowering pins the same
  // contiguity for the compiled / cpp_wrapper path.
  //
  // We deliberately do NOT call .contiguous() here. Doing so would silently fix
  // a non-contiguous tensor coming from a buggy replacement path by copying it
  // on every call -- correct results, but a per-call copy that surfaces only as
  // an unexplained throughput drop, traceable solely via profiling (a "silent
  // performance regression"). Asserting instead makes such a bug fail loudly in
  // first-level testing.
  //
  // Tradeoff: with checks disabled (production default) a non-contiguous static
  // param that slips past testing is undefined behaviour -- the kernel reads
  // the wrong strides and produces silently wrong results rather than a slow
  // but correct one. We accept this because the compiled path is already safe
  // (lowering require_contiguous) and every frontend is expected to uphold the
  // contract. `input` falls under the same contract: the caller (lowering or
  // vLLM's torchao patch) makes it contiguous; dispatch_dynamic_qlinear
  // checks it.
  if (zentorch_checks_enabled()) {
    // weight_scales contiguity is checked with its dtype in
    // check_valid_common_dtypes_for_qlinear.
    ZENTORCH_CHECK(weight.is_contiguous(),
                   "zentorch_dynamic_qlinear: weight must be contiguous; "
                   "the calling replacement path must normalize it");
    if (bias_t.defined()) {
      ZENTORCH_CHECK(bias_t.dim() == 1 && bias_t.size(0) == weight.size(0),
                     "zentorch_dynamic_qlinear: bias must be 1D with size N (",
                     weight.size(0), ")");
      ZENTORCH_CHECK(bias_t.is_contiguous(),
                     "zentorch_dynamic_qlinear: bias must be contiguous; "
                     "the calling replacement path must normalize it");
    }
  }

  auto result_2d = get_2d_view(result);
  zentorch_dynamic_qlinear_impl(input_2d, weight, bias_t, result_2d,
                                weight_scales, input_scales_t, is_da8w4,
                                is_e2m1, is_weight_prepacked, zentorch_op_name);
}

torch::stable::Tensor zentorch_dynamic_qlinear(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &bias,
    const std::optional<torch::stable::Tensor> &input_scales,
    bool is_weight_prepacked, std::string zentorch_op_name) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__;

  static const torch::stable::Tensor kUndefinedTensor;
  const torch::stable::Tensor &bias_t =
      bias.has_value() ? *bias : kUndefinedTensor;
  const torch::stable::Tensor &input_scales_t =
      input_scales.has_value() ? *input_scales : kUndefinedTensor;

  check_valid_dims_for_qlinear(input, weight);

  // Output last dim is N = weight.size(0) for the s8 [N, K] and packed-s4
  // [N, K/2] / [N, K/8] weight layouts.
  auto output_sz =
      std::vector<int64_t>(input.sizes().begin(), input.sizes().end());
  output_sz.back() = weight.size(0);
  const auto result_dtype =
      result_dtype_for_qlinear(input, input_scales_t.defined());
  auto result = torch::stable::new_empty(input, output_sz, result_dtype);

  dispatch_dynamic_qlinear(input, weight, weight_scales, bias_t, input_scales_t,
                           result, is_weight_prepacked, zentorch_op_name);
  return result;
}

void zentorch_dynamic_qlinear_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &bias,
    const std::optional<torch::stable::Tensor> &input_scales,
    bool is_weight_prepacked, std::string zentorch_op_name,
    torch::stable::Tensor &out) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__;

  static const torch::stable::Tensor kUndefinedTensor;
  const torch::stable::Tensor &bias_t =
      bias.has_value() ? *bias : kUndefinedTensor;
  const torch::stable::Tensor &input_scales_t =
      input_scales.has_value() ? *input_scales : kUndefinedTensor;

  check_valid_dims_for_qlinear(input, weight);

  if (zentorch_checks_enabled()) {
    auto output_sz =
        std::vector<int64_t>(input.sizes().begin(), input.sizes().end());
    output_sz.back() = weight.size(0);
    const auto expected_dtype =
        result_dtype_for_qlinear(input, input_scales_t.defined());
    ZENTORCH_CHECK(out.scalar_type() == expected_dtype,
                   "zentorch_dynamic_qlinear.out: out dtype (",
                   out.scalar_type(), ") must be ", expected_dtype);
    ZENTORCH_CHECK(
        out.sizes().equals(output_sz),
        "zentorch_dynamic_qlinear.out: out shape must be [*, N] with "
        "N = weight.size(0)");
    ZENTORCH_CHECK(out.is_contiguous(),
                   "zentorch_dynamic_qlinear.out: out must be contiguous");
  }

  dispatch_dynamic_qlinear(input, weight, weight_scales, bias_t, input_scales_t,
                           out, is_weight_prepacked, zentorch_op_name);
}

STABLE_TORCH_LIBRARY_FRAGMENT(zentorch, m) {
  m.def("zentorch_dynamic_qlinear(Tensor input, Tensor weight, "
        "Tensor weight_scales, Tensor? bias=None, *, "
        "Tensor? input_scales=None, bool is_weight_prepacked=False, "
        "str zentorch_op_name="
        "'zentorch::zentorch_dynamic_qlinear') -> Tensor");
  m.def("zentorch_dynamic_qlinear.out(Tensor input, Tensor weight, "
        "Tensor weight_scales, Tensor? bias=None, *, "
        "Tensor? input_scales=None, bool is_weight_prepacked=False, "
        "str zentorch_op_name='zentorch::zentorch_dynamic_qlinear.out', "
        "Tensor(a!) out) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(zentorch, CPU, m) {
  m.impl("zentorch_dynamic_qlinear",
         TORCH_BOX(&zentorch::zentorch_dynamic_qlinear));
  m.impl("zentorch_dynamic_qlinear.out",
         TORCH_BOX(&zentorch::zentorch_dynamic_qlinear_out));
}

} // namespace zentorch
