/*****************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "../../../RMS_norm.hpp"
#include "../../../Utils.hpp"
#include "GdnStableOps.hpp"

#include <string>

namespace zentorch {

torch::stable::Tensor zentorch_gdn_rms_norm_gated(
    const torch::stable::Tensor &x, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &z, double eps, std::string activation,
    std::string zentorch_op_name) {
  ZENTORCH_RECORD_SCOPE("zentorch::gdn_rms_norm_gated");

  ZENTORCH_CHECK(x.dim() == 2, "x must be 2-D (M, V); got dim=", x.dim());
  const int64_t M = x.size(0);
  const int64_t V = x.size(1);
  ZENTORCH_CHECK(z.dim() == 2 && z.size(0) == M && z.size(1) == V,
                 "z must match x shape (", M, ", ", V, ")");
  ZENTORCH_CHECK(weight.dim() == 1 && weight.size(0) == V,
                 "weight must be 1-D of size V=", V);

  ZENTORCH_CHECK(is_supported_gdn_float(x.scalar_type()),
                 "x must be fp16, bf16, or fp32; got ", x.scalar_type());
  ZENTORCH_CHECK(z.scalar_type() == x.scalar_type(),
                 "z must share dtype with x; got x=", x.scalar_type(),
                 " z=", z.scalar_type());
  ZENTORCH_CHECK(is_supported_gdn_float(weight.scalar_type()),
                 "weight must be fp16, bf16, or fp32; got ",
                 weight.scalar_type());

  const bool is_silu = (activation == "silu" || activation == "swish");
  const bool is_sigmoid = (activation == "sigmoid");
  ZENTORCH_CHECK(is_silu || is_sigmoid,
                 "activation must be 'silu', 'swish', or 'sigmoid'; got '",
                 activation, "'");

  if (M == 0 || V == 0) {
    return torch::stable::new_empty(x, x.sizes());
  }

  torch::stable::Tensor x_f =
      torch::stable::contiguous(torch::stable::to(x, c10::kFloat));
  torch::stable::Tensor w_f =
      torch::stable::contiguous(torch::stable::to(weight, c10::kFloat));
  torch::stable::Tensor z_f =
      torch::stable::contiguous(torch::stable::to(z, c10::kFloat));

  torch::stable::Tensor y_f =
      zentorch::zentorch_rms_norm(x_f, w_f, eps, "zentorch::zentorch_rms_norm");

  torch::stable::Tensor gate_f =
      is_sigmoid ? gdn::sigmoid(z_f) : gdn::silu(z_f);

  return torch::stable::to(gdn::mul(y_f, gate_f), x.scalar_type());
}

} // namespace zentorch
