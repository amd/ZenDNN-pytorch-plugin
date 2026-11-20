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

static void check_matches_input(const torch::stable::Tensor &input,
                                const torch::stable::Tensor &tensor,
                                const std::string &tensor_name,
                                const std::string &zentorch_op_name) {
  ZENTORCH_CHECK(tensor.sizes().equals(input.sizes()), zentorch_op_name, ": '",
                 tensor_name, "' must have the shape of 'input' [",
                 c10::Join(", ", input.sizes()), "], got [",
                 c10::Join(", ", tensor.sizes()), "]");
  ZENTORCH_CHECK(tensor.scalar_type() == input.scalar_type(), zentorch_op_name,
                 ": '", tensor_name, "' must have the dtype of 'input' (",
                 input.scalar_type(), "), got ", tensor.scalar_type());
  ZENTORCH_CHECK(tensor.is_contiguous(), zentorch_op_name, ": '", tensor_name,
                 "' must be contiguous");
}

// The kernels read every tensor as `input.size(0)` contiguous rows of
// `input.size(-1)` elements of `input`'s dtype, so a 3-D, strided or
// differently typed tensor gives wrong results or out-of-bounds writes.
// The vLLM norm providers and the norm fusion pass only pass such tensors;
// this covers other callers (eager, export). Gated behind
// ZENTORCH_ENABLE_CHECKS.
static void
check_norm_tensors(const torch::stable::Tensor &input,
                   const std::optional<torch::stable::Tensor> &residual,
                   const std::optional<torch::stable::Tensor> &out,
                   const std::string &zentorch_op_name) {
  if (!zentorch_checks_enabled())
    return;
  ZENTORCH_CHECK(input.dim() == 2, zentorch_op_name,
                 ": 'input' must be 2-D, got sizes [",
                 c10::Join(", ", input.sizes()), "]");
  ZENTORCH_CHECK(input.is_contiguous(), zentorch_op_name,
                 ": 'input' must be contiguous");
  if (residual)
    check_matches_input(input, *residual, "residual", zentorch_op_name);
  if (out)
    check_matches_input(input, *out, "out", zentorch_op_name);
}

// `input` is a mutable ref because this impl is shared with the in-place
// add path (`zentorch_add_rms_norm_`), which writes the normalized result
// back through `input.data_ptr()`. The non-mutating `zentorch_rms_norm`
// caller passes a cheap non-const alias of `input` (it only reads it in the
// result path).
static void zentorch_rms_norm_impl(
    torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const std::optional<torch::stable::Tensor> &result,
    const std::optional<torch::stable::Tensor> &residual, const double &epsilon,
    const std::string &zentorch_op_name) {
  check_norm_tensors(input, residual, result, zentorch_op_name);
  norm_params params;
  params.batch = static_cast<uint64_t>(input.size(0));
  params.norm_size = static_cast<uint64_t>(input.size(-1));
  params.norm_type =
      residual ? norm_type_t::FUSED_ADD_RMS_NORM : norm_type_t::RMS_NORM;
  params.src_dt = get_zendnnl_dtype(input);
  params.dst_dt = get_zendnnl_dtype(input);
  params.gamma_dt = get_zendnnl_dtype(weight);
  params.epsilon = epsilon;
  params.use_scale = true;
  if (result) {
    normalization_direct(input.data_ptr(), result->data_ptr(),
                         weight.data_ptr(),
                         /*beta=*/nullptr,
                         /*running_mean=*/nullptr, /*running_var=*/nullptr,
                         residual ? residual->data_ptr() : nullptr, params);
  } else {
    normalization_direct(input.data_ptr(), input.data_ptr(), weight.data_ptr(),
                         /*beta=*/nullptr,
                         /*running_mean=*/nullptr, /*running_var=*/nullptr,
                         residual ? residual->data_ptr() : nullptr, params);
  }
}

void zentorch_add_rms_norm_(torch::stable::Tensor &input,
                            const torch::stable::Tensor &weight,
                            torch::stable::Tensor &residual,
                            const double &epsilon,
                            const std::string &zentorch_op_name) {
  zentorch_rms_norm_impl(input, weight, std::nullopt, residual, epsilon,
                         zentorch_op_name);
}

torch::stable::Tensor zentorch_rms_norm(const torch::stable::Tensor &input,
                                        const torch::stable::Tensor &weight,
                                        const double &epsilon,
                                        const std::string &zentorch_op_name) {
  torch::stable::Tensor result = torch::stable::new_empty(input, input.sizes());
  // The shared impl takes a mutable `input` for its in-place add path; here
  // (result path) it only reads `input`. Use a cheap non-const alias (shares
  // the same TensorImpl -- no data copy) instead of casting away constness.
  torch::stable::Tensor input_mut = input;
  zentorch_rms_norm_impl(input_mut, weight, result, std::nullopt, epsilon,
                         zentorch_op_name);
  return result;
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
  check_norm_tensors(input, residual, out, zentorch_op_name);
  norm_params params;
  params.batch = static_cast<uint64_t>(input.size(0));
  params.norm_size = static_cast<uint64_t>(input.size(-1));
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
}

STABLE_TORCH_LIBRARY_IMPL(zentorch, CPU, m) {
  m.impl("zentorch_add_rms_norm_",
         TORCH_BOX(&zentorch::zentorch_add_rms_norm_));
  m.impl("zentorch_rms_norm", TORCH_BOX(&zentorch::zentorch_rms_norm));
  m.impl("zentorch_norm_add_norm.out",
         TORCH_BOX(&zentorch::zentorch_norm_add_norm_out));
  m.impl("zentorch_norm_add_norm_",
         TORCH_BOX(&zentorch::zentorch_norm_add_norm_));
}
} // namespace zentorch
