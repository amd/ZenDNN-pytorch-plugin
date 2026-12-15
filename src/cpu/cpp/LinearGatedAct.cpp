/*****************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "LinearGatedAct.hpp"
#include "DynamicQLinear.hpp"
#include "EnvReader.hpp"
#include "MatmulUtils.hpp"
#include "Utils.hpp"

#include <c10/util/StringUtil.h>
#include <string>
#include <string_view>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <vector>

namespace zentorch {

namespace {

constexpr std::string_view kOpName = "zentorch_linear_gated_act";

// Always checked: map_activation_to_gated_act also accepts "none" (a plain
// matmul, which would write 2I columns into the [M, I] output) and
// "swigluoai" (which expects an interleaved [g0, u0, g1, u1, ...] gate/up
// weight the graph fusion never produces).
void check_gated_activation(std::string_view activation) {
  ZENTORCH_CHECK(activation == "silu" || activation == "gelu" ||
                     activation == "gelu_tanh",
                 kOpName, ": unsupported activation '", std::string(activation),
                 "', expected 'silu', 'gelu' or 'gelu_tanh'");
}

// Validates the operands and returns whether the weight is DA8W4-packed
// (only meaningful when weight_scales is given). The dynamic-quant mode is
// always inferred, since the matmul depends on it. Prepacked DA8W8 and DA8W4
// weights are accepted, as in zentorch_dynamic_qlinear. The other checks
// run only with ZENTORCH_ENABLE_CHECKS=1; the graph passes only emit calls
// that satisfy them.
bool check_linear_gated_act_inputs(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const std::optional<torch::stable::Tensor> &weight_scales,
    const std::optional<torch::stable::Tensor> &input_scales,
    bool is_weight_prepacked) {
  const bool quantized = tensor_defined(weight_scales);
  const bool is_da8w4 =
      quantized && check_weight_and_infer_is_da8w4(input, weight);
  if (!zentorch_checks_enabled()) {
    return is_da8w4;
  }

  ZENTORCH_CHECK(input.dim() == 2, kOpName, ": input must be 2-D, got ",
                 input.dim(), "-D");
  if (tensor_defined(input_scales)) {
    ZENTORCH_CHECK(quantized, kOpName,
                   ": input_scales requires a quantized weight");
    check_int8_input_scales(input, *input_scales, *weight_scales, kOpName);
  } else {
    // The [M, I] output is written directly, which ZenDNN supports only with
    // a fused gated-activation writer; fp32 has none at any M.
    ZENTORCH_CHECK(input.scalar_type() == c10::ScalarType::BFloat16, kOpName,
                   ": only bfloat16 inputs are supported");
  }
  ZENTORCH_CHECK(weight.dim() == 2, kOpName,
                 ": weight must be 2-D [2I, K-dim], got ", weight.dim(), "-D");
  ZENTORCH_CHECK(weight.is_contiguous(), kOpName,
                 ": weight must be contiguous");
  ZENTORCH_CHECK(weight.size(0) > 0 && weight.size(0) % 2 == 0, kOpName,
                 ": weight dim 0 must be 2*I (even), got ", weight.size(0));

  if (quantized) {
    // check_weight_and_infer_is_da8w4 checks the dtype for each int8/int32
    // packing, but returns early for any other weight dtype.
    ZENTORCH_CHECK(weight.scalar_type() == c10::ScalarType::Char ||
                       weight.scalar_type() == c10::ScalarType::Int,
                   kOpName,
                   ": weight_scales given but the weight is not int8/int32");
    check_dynamic_quant_weight_scales(*weight_scales, kOpName);
  } else {
    const int64_t in_features = input.size(input.dim() - 1);
    ZENTORCH_CHECK(in_features == weight.size(1), kOpName, ": input last dim (",
                   in_features, ") must match weight dim 1 (", weight.size(1),
                   ")");
    ZENTORCH_CHECK(weight.scalar_type() == input.scalar_type(), kOpName,
                   ": weight dtype must match input");
  }
  return is_da8w4;
}

// [M, I] for an [M, K] input and a [2I, K-dim] gate/up weight.
std::vector<int64_t>
linear_gated_act_out_size(const torch::stable::Tensor &input,
                          const torch::stable::Tensor &weight) {
  std::vector<int64_t> out_size(input.sizes().begin(), input.sizes().end());
  out_size.back() = weight.size(0) / 2;
  return out_size;
}

// An int8 input (input_scales given) writes bf16; a bf16 input keeps its
// dtype.
c10::ScalarType
linear_gated_act_out_dtype(const torch::stable::Tensor &input,
                           const std::optional<torch::stable::Tensor> &scales) {
  return tensor_defined(scales) ? c10::ScalarType::BFloat16
                                : input.scalar_type();
}

// ZenDNN writes act(gate) * up straight into the [M, I] output (ldc = I).
// That needs a route with a fused gated-activation writer, which ZenDNN lacks
// for fp32 inputs at any M and with a gate/up bias at prompt-sized M (those
// calls fail with error_tight_dst_no_fused_writer). So the op takes bf16
// inputs, or int8 ones with input_scales, which write bf16, and has no bias.
void run_linear_gated_act(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const std::optional<torch::stable::Tensor> &weight_scales,
    const std::optional<torch::stable::Tensor> &input_scales, bool is_da8w4,
    std::string_view activation, bool is_weight_prepacked,
    const std::string &zentorch_op_name, torch::stable::Tensor &out) {
  const bool quantized = tensor_defined(weight_scales);

  zendnnl::lowoha::matmul::matmul_gated_act_params gated_act;
  gated_act.act =
      map_activation_to_gated_act<zendnnl::lowoha::matmul::matmul_gated_act_t>(
          activation, kOpName);

  check_contiguous(input, kOpName);
  const auto input_2d = get_2d_view(input);
  torch::stable::Tensor out_2d = get_2d_view(out);
  const int M = static_cast<int>(input_2d.size(0));
  const int K = static_cast<int>(input_2d.size(1));
  const int lda = static_cast<int>(input_2d.strides()[0]);
  const int64_t N = weight.size(0);

  zendnnl::lowoha::matmul::matmul_params params;
  params.dtypes.src = get_zendnnl_dtype(input);
  params.dtypes.wei = get_zendnnl_dtype(weight);
  params.dtypes.bias = data_type_t::none;
  params.dtypes.dst = get_zendnnl_dtype(out);
  params.dtypes.compute = data_type_t::none;
  if (quantized) {
    set_dynamic_quant_params(params, *weight_scales, M, N, is_da8w4);
    if (tensor_defined(input_scales)) {
      set_int8_input_params(params, *input_scales);
    }
  }
  if (is_weight_prepacked) {
    params.mem_format_b = 'r';
  }
  params.plugin_op = zentorch_op_name;

  zendnnl::lowoha::matmul::matmul_batch_params_t batch_params;
  batch_params.Batch_A = 1;
  batch_params.Batch_B = 1;

  // Weight passed in [2I, K-dim] orientation, transposed via transB=true;
  // ldb = K (element units for bf16/s8, nibble units for packed s4).
  const status_t status = zendnnl::lowoha::matmul::matmul_direct(
      'r', false /* transA */, true /* transB */, M, static_cast<int>(N), K,
      1.0f /* alpha */, input_2d.data_ptr(), lda, weight.data_ptr(),
      K /* ldb */, nullptr /* bias */, 0.0f /* beta */, out_2d.data_ptr(),
      static_cast<int>(N / 2) /* ldc */, true /* is_weights_const */,
      batch_params, params, &gated_act);
  ZENTORCH_CHECK(status == status_t::success, kOpName,
                 ": matmul_direct with gated activation '",
                 std::string(activation), "' failed (M=", M, ", K=", K,
                 ", N=", N, quantized ? (is_da8w4 ? ", DA8W4" : ", DA8W8") : "",
                 tensor_defined(input_scales) ? ", int8 input" : "", ")");
}

} // namespace

// act(gate) * up for gate_up = x @ W13.T, a merged [gate | up] projection
// with 2I output features, for a 2-D input [M, K]; returns [M, I]. W13 is
// bf16, or DA8W8 (int8 [2I, K]) / DA8W4 (packed int8 [2I, K/2] or int32
// [2I, K/8]) when weight_scales is given. input_scales marks an input already
// quantized to int8 per row; the result is then bf16.
torch::stable::Tensor zentorch_linear_gated_act(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const std::optional<torch::stable::Tensor> &weight_scales,
    const std::optional<torch::stable::Tensor> &input_scales,
    std::string_view activation, bool is_weight_prepacked,
    std::string zentorch_op_name) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__;

  check_gated_activation(activation);
  const bool is_da8w4 = check_linear_gated_act_inputs(
      input, weight, weight_scales, input_scales, is_weight_prepacked);
  auto out =
      torch::stable::new_empty(input, linear_gated_act_out_size(input, weight),
                               linear_gated_act_out_dtype(input, input_scales));
  run_linear_gated_act(input, weight, weight_scales, input_scales, is_da8w4,
                       activation, is_weight_prepacked, zentorch_op_name, out);

  ZENTORCH_LOG(INFO) << "Finished executing: " << __FUNCTION__ << "!\n";
  return out;
}

void zentorch_linear_gated_act_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const std::optional<torch::stable::Tensor> &weight_scales,
    const std::optional<torch::stable::Tensor> &input_scales,
    std::string_view activation, bool is_weight_prepacked,
    std::string zentorch_op_name, torch::stable::Tensor &out) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__;

  check_gated_activation(activation);
  const bool is_da8w4 = check_linear_gated_act_inputs(
      input, weight, weight_scales, input_scales, is_weight_prepacked);
  if (zentorch_checks_enabled()) {
    const auto out_size = linear_gated_act_out_size(input, weight);
    ZENTORCH_CHECK(
        out.scalar_type() == linear_gated_act_out_dtype(input, input_scales) &&
            out.is_contiguous() && out.sizes().equals(out_size),
        kOpName,
        ".out: out must be a contiguous tensor of the input dtype (bfloat16 "
        "for an int8 input) with the input shape and last dim ",
        out_size.back());
  }
  run_linear_gated_act(input, weight, weight_scales, input_scales, is_da8w4,
                       activation, is_weight_prepacked, zentorch_op_name, out);

  ZENTORCH_LOG(INFO) << "Finished executing: " << __FUNCTION__ << "!\n";
}

STABLE_TORCH_LIBRARY_FRAGMENT(zentorch, m) {
  m.def("zentorch_linear_gated_act(Tensor input, Tensor weight, "
        "Tensor? weight_scales=None, *, Tensor? input_scales=None, "
        "str activation='silu', bool is_weight_prepacked=False, "
        "str zentorch_op_name='zentorch::zentorch_linear_gated_act') "
        "-> Tensor");
  m.def("zentorch_linear_gated_act.out(Tensor input, Tensor weight, "
        "Tensor? weight_scales=None, *, Tensor? input_scales=None, "
        "str activation='silu', bool is_weight_prepacked=False, "
        "str zentorch_op_name='zentorch::zentorch_linear_gated_act.out', "
        "Tensor(a!) out) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(zentorch, CPU, m) {
  m.impl("zentorch_linear_gated_act",
         TORCH_BOX(&zentorch::zentorch_linear_gated_act));
  m.impl("zentorch_linear_gated_act.out",
         TORCH_BOX(&zentorch::zentorch_linear_gated_act_out));
}

} // namespace zentorch
