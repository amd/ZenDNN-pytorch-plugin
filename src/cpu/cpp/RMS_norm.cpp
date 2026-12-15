/*****************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "RMS_norm.hpp"
#include "MatmulUtils.hpp"

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>

using namespace zendnnl::interface;
using namespace zendnnl::lowoha::normalization;

namespace zentorch {

// The kernels read every tensor as contiguous rows of `input.size(-1)`
// elements, so a strided or differently typed tensor gives wrong results or
// out-of-bounds writes. As in the linear-family ops, the input is checked on
// every call, and so are the int8 output's `out` and `scales`, which ZenDNN
// writes one row at a time. The vLLM norm providers and the norm fusion
// passes guarantee the rest, so it is checked only with
// ZENTORCH_ENABLE_CHECKS, for other callers (eager, export).
static void check_norm_args(const torch::stable::Tensor &input,
                            const torch::stable::Tensor &weight,
                            const torch::stable::Tensor *residual,
                            const torch::stable::Tensor &out,
                            const std::optional<c10::ScalarType> &output_dtype,
                            const std::optional<torch::stable::Tensor> &scales,
                            const std::string &op) {
  ZENTORCH_CHECK(input.dim() >= 1 && input.size(-1) > 0, op,
                 ": input must have a non-empty last dim, got sizes [",
                 c10::Join(", ", input.sizes()), "]");
  check_contiguous(input, op);
  const int64_t norm_size = input.size(-1);
  const bool quantize_int8 = output_dtype == c10::kChar;
  if (quantize_int8) {
    const int64_t rows = input.numel() / norm_size;
    ZENTORCH_CHECK(input.scalar_type() == c10::kBFloat16, op,
                   ": int8 output requires a bfloat16 input");
    ZENTORCH_CHECK(out.scalar_type() == c10::kChar &&
                       out.sizes().equals(input.sizes()),
                   op, ": out must be int8 with the shape of input");
    check_contiguous(out, op, "out");
    ZENTORCH_CHECK(tensor_defined(scales), op,
                   ": int8 output requires a scales tensor");
    ZENTORCH_CHECK(scales->scalar_type() == c10::kFloat && scales->dim() == 1 &&
                       scales->size(0) == rows && scales->is_contiguous(),
                   op, ": scales must be a contiguous float32 vector of ", rows,
                   " rows");
  }
  if (!zentorch_checks_enabled())
    return;

  const auto check_matches_input = [&](const torch::stable::Tensor &tensor,
                                       const char *name) {
    ZENTORCH_CHECK(tensor.sizes().equals(input.sizes()), op, ": '", name,
                   "' must have the shape of 'input' [",
                   c10::Join(", ", input.sizes()), "], got [",
                   c10::Join(", ", tensor.sizes()), "]");
    ZENTORCH_CHECK(tensor.scalar_type() == input.scalar_type(), op, ": '", name,
                   "' must have the dtype of 'input' (", input.scalar_type(),
                   "), got ", tensor.scalar_type());
    check_contiguous(tensor, op, name);
  };
  ZENTORCH_CHECK(weight.dim() == 1 && weight.size(0) == norm_size, op,
                 ": weight must be a vector of ", norm_size, " elements");
  check_contiguous(weight, op, "weight");
  if (residual != nullptr)
    check_matches_input(*residual, "residual");
  if (quantize_int8)
    return;

  ZENTORCH_CHECK(!output_dtype || *output_dtype == input.scalar_type(), op,
                 ": output_dtype must be the input dtype or int8 but got ",
                 *output_dtype);
  ZENTORCH_CHECK(!tensor_defined(scales), op,
                 ": scales is only used when output_dtype is int8");
  check_matches_input(out, "out");
}

// output_dtype=int8 asks ZenDNN for a quantized normalization output: the
// kernel quantizes each fp32 norm row directly to symmetric int8 and stores
// one float32 scale per row, without rounding the row to bf16 first.
// dynamic_qlinear consumes that pair when input_scales is set. Without
// output_dtype (or with the input dtype) `out` gets the plain norm.
static void zentorch_rms_norm_out_impl(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    torch::stable::Tensor *residual, const double &epsilon,
    const std::optional<c10::ScalarType> &output_dtype, const std::string &op,
    torch::stable::Tensor &out,
    const std::optional<torch::stable::Tensor> &scales) {
  check_norm_args(input, weight, residual, out, output_dtype, scales, op);
  const int64_t norm_size = input.size(-1);
  const int64_t rows = input.numel() / norm_size;
  const bool quantize_int8 = output_dtype == c10::kChar;

  norm_params params;
  params.batch = static_cast<uint64_t>(rows);
  params.norm_size = static_cast<uint64_t>(norm_size);
  params.norm_type =
      residual ? norm_type_t::FUSED_ADD_RMS_NORM : norm_type_t::RMS_NORM;
  params.src_dt = get_zendnnl_dtype(input);
  params.dst_dt = quantize_int8 ? data_type_t::s8 : get_zendnnl_dtype(input);
  params.gamma_dt = get_zendnnl_dtype(weight);
  params.epsilon = static_cast<float>(epsilon);
  params.use_scale = true;
  if (quantize_int8) {
    params.quantized_output.enabled = true;
    params.quantized_output.scale = scales->data_ptr();
    params.quantized_output.scale_dt = data_type_t::f32;
  }
  const status_t status = normalization_direct(
      input.data_ptr(), out.data_ptr(), weight.data_ptr(),
      /*beta=*/nullptr, /*running_mean=*/nullptr, /*running_var=*/nullptr,
      residual ? residual->data_ptr() : nullptr, params);
  ZENTORCH_CHECK(status == status_t::success, op, ": ZenDNN RMS_NORM failed");
}

// FUSED_ADD_RMS_NORM supports writing the result over `input`.
void zentorch_add_rms_norm_(torch::stable::Tensor &input,
                            const torch::stable::Tensor &weight,
                            torch::stable::Tensor &residual,
                            const double &epsilon,
                            const std::string &zentorch_op_name) {
  zentorch_rms_norm_out_impl(input, weight, &residual, epsilon, std::nullopt,
                             zentorch_op_name, input, std::nullopt);
}

torch::stable::Tensor zentorch_rms_norm(const torch::stable::Tensor &input,
                                        const torch::stable::Tensor &weight,
                                        const double &epsilon,
                                        const std::string &zentorch_op_name) {
  torch::stable::Tensor out = torch::stable::new_empty(input, input.sizes());
  zentorch_rms_norm_out_impl(input, weight, nullptr, epsilon, std::nullopt,
                             zentorch_op_name, out, std::nullopt);
  return out;
}

// rms_norm followed by fused_add_rms_norm, issued as a single ZENDNNL call.
// The split form costs two passes over the whole activation because each
// primitive materializes its result; RMS_NORM_ADD_RMS_NORM keeps the
// intermediate in a per-row scratch instead. ZENDNNL takes the second scale,
// `weight_residual`, through the `beta` pointer.
void zentorch_norm_add_norm_out(const torch::stable::Tensor &input,
                                const torch::stable::Tensor &weight,
                                const torch::stable::Tensor &weight_residual,
                                torch::stable::Tensor &residual,
                                const double &epsilon,
                                const std::string &zentorch_op_name,
                                torch::stable::Tensor &out) {
  check_norm_args(input, weight, &residual, out, std::nullopt, std::nullopt,
                  zentorch_op_name);
  norm_params params;
  params.norm_size = static_cast<uint64_t>(input.size(-1));
  params.batch = static_cast<uint64_t>(input.numel()) / params.norm_size;
  params.norm_type = norm_type_t::RMS_NORM_ADD_RMS_NORM;
  params.src_dt = get_zendnnl_dtype(input);
  params.dst_dt = get_zendnnl_dtype(input);
  params.gamma_dt = get_zendnnl_dtype(weight);
  params.beta_dt = get_zendnnl_dtype(weight_residual);
  params.epsilon = epsilon;
  params.use_scale = true;
  status_t status =
      normalization_direct(input.data_ptr(), out.data_ptr(), weight.data_ptr(),
                           /*beta=*/weight_residual.data_ptr(),
                           /*running_mean=*/nullptr, /*running_var=*/nullptr,
                           residual.data_ptr(), params);
  ZENTORCH_CHECK(status == status_t::success, zentorch_op_name,
                 ": RMS_NORM_ADD_RMS_NORM execution failed.");
}

// Each row's first norm lands in the per-row scratch before anything is
// stored, so `out` may be `input`.
void zentorch_norm_add_norm_(torch::stable::Tensor &input,
                             const torch::stable::Tensor &weight,
                             const torch::stable::Tensor &weight_residual,
                             torch::stable::Tensor &residual,
                             const double &epsilon,
                             const std::string &zentorch_op_name) {
  zentorch_norm_add_norm_out(input, weight, weight_residual, residual, epsilon,
                             zentorch_op_name, input);
}

void zentorch_rms_norm_out(const torch::stable::Tensor &input,
                           const torch::stable::Tensor &weight,
                           const double &epsilon,
                           const std::optional<c10::ScalarType> &output_dtype,
                           const std::string &zentorch_op_name,
                           torch::stable::Tensor &out,
                           std::optional<torch::stable::Tensor> scales) {
  zentorch_rms_norm_out_impl(input, weight, nullptr, epsilon, output_dtype,
                             zentorch_op_name, out, scales);
}

void zentorch_add_rms_norm_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    torch::stable::Tensor &residual, const double &epsilon,
    const std::optional<c10::ScalarType> &output_dtype,
    const std::string &zentorch_op_name, torch::stable::Tensor &out,
    std::optional<torch::stable::Tensor> scales) {
  zentorch_rms_norm_out_impl(input, weight, &residual, epsilon, output_dtype,
                             zentorch_op_name, out, scales);
}

STABLE_TORCH_LIBRARY_FRAGMENT(zentorch, m) {
  m.def("zentorch_add_rms_norm_(Tensor(a!) input, Tensor weight, Tensor(b!) "
        "residual, "
        "float epsilon, *, str "
        "zentorch_op_name='zentorch::zentorch_add_rms_norm')"
        "-> ()");
  m.def("zentorch_norm_add_norm.out(Tensor input, Tensor weight, "
        "Tensor weight_residual, Tensor(b!) residual, float epsilon, *, "
        "str zentorch_op_name='zentorch::zentorch_norm_add_norm', "
        "Tensor(a!) out) -> ()");
  m.def("zentorch_norm_add_norm_(Tensor(a!) input, Tensor weight, "
        "Tensor weight_residual, Tensor(b!) residual, float epsilon, *, "
        "str zentorch_op_name='zentorch::zentorch_norm_add_norm') -> ()");
  m.def("zentorch_rms_norm(Tensor input, Tensor weight, float epsilon, *, "
        "str "
        "zentorch_op_name='zentorch::zentorch_rms_norm') -> Tensor");
  m.def("zentorch_rms_norm.out(Tensor input, Tensor weight, float epsilon, *, "
        "ScalarType? output_dtype=None, "
        "str zentorch_op_name='zentorch::zentorch_rms_norm', "
        "Tensor(a!) out, Tensor(b!)? scales=None) -> ()");
  m.def("zentorch_add_rms_norm.out(Tensor input, Tensor weight, "
        "Tensor(b!) residual, float epsilon, *, "
        "ScalarType? output_dtype=None, "
        "str zentorch_op_name='zentorch::zentorch_add_rms_norm', "
        "Tensor(a!) out, Tensor(c!)? scales=None) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(zentorch, CPU, m) {
  m.impl("zentorch_add_rms_norm_",
         TORCH_BOX(&zentorch::zentorch_add_rms_norm_));
  m.impl("zentorch_rms_norm", TORCH_BOX(&zentorch::zentorch_rms_norm));
  m.impl("zentorch_norm_add_norm.out",
         TORCH_BOX(&zentorch::zentorch_norm_add_norm_out));
  m.impl("zentorch_norm_add_norm_",
         TORCH_BOX(&zentorch::zentorch_norm_add_norm_));
  m.impl("zentorch_rms_norm.out", TORCH_BOX(&zentorch::zentorch_rms_norm_out));
  m.impl("zentorch_add_rms_norm.out",
         TORCH_BOX(&zentorch::zentorch_add_rms_norm_out));
}
} // namespace zentorch
