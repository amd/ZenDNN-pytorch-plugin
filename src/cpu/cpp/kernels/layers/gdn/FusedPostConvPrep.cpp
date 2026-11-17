/*****************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "../../../Utils.hpp"
#include "GdnStableOps.hpp"

#include <string>
#include <tuple>

namespace zentorch {

constexpr double kL2NormEps = 1e-6;
constexpr double kSoftplusThreshold = 20.0;

std::tuple<torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor,
           torch::stable::Tensor, torch::stable::Tensor>
zentorch_gdn_fused_post_conv_prep(
    const torch::stable::Tensor &conv_output, const torch::stable::Tensor &a,
    const torch::stable::Tensor &b, const torch::stable::Tensor &A_log,
    const torch::stable::Tensor &dt_bias, int64_t num_k_heads,
    int64_t head_k_dim, int64_t head_v_dim, bool apply_l2norm,
    bool output_g_exp, std::string zentorch_op_name) {
  ZENTORCH_RECORD_SCOPE("zentorch::gdn_fused_post_conv_prep");

  ZENTORCH_CHECK(
      conv_output.dim() == 2,
      "conv_output must be 2-D (L, qkv_dim); got dim=", conv_output.dim());
  const int64_t L = conv_output.size(0);
  const int64_t qkv_dim = conv_output.size(1);
  const int64_t H = num_k_heads;
  const int64_t K = head_k_dim;
  const int64_t V = head_v_dim;
  ZENTORCH_CHECK(A_log.dim() == 1, "A_log must be 1-D (HV,)");
  const int64_t HV = A_log.size(0);
  ZENTORCH_CHECK(qkv_dim == 2 * H * K + HV * V, "qkv_dim=", qkv_dim,
                 " != 2*H*K + HV*V");
  ZENTORCH_CHECK(a.dim() == 2 && a.size(0) == L && a.size(1) == HV,
                 "a must be (L, HV)");
  ZENTORCH_CHECK(b.dim() == 2 && b.size(0) == L && b.size(1) == HV,
                 "b must be (L, HV)");
  ZENTORCH_CHECK(dt_bias.dim() == 1 && dt_bias.size(0) == HV,
                 "dt_bias must be 1-D of size HV=", HV);

  ZENTORCH_CHECK(is_supported_gdn_float(conv_output.scalar_type()),
                 "conv_output must be fp16, bf16, or fp32; got ",
                 conv_output.scalar_type());
  ZENTORCH_CHECK(a.scalar_type() == conv_output.scalar_type() &&
                     b.scalar_type() == conv_output.scalar_type(),
                 "a/b must share dtype with conv_output");
  ZENTORCH_CHECK(is_supported_gdn_float(A_log.scalar_type()),
                 "A_log must be fp16, bf16, or fp32; got ",
                 A_log.scalar_type());
  ZENTORCH_CHECK(is_supported_gdn_float(dt_bias.scalar_type()),
                 "dt_bias must be fp16, bf16, or fp32; got ",
                 dt_bias.scalar_type());

  const auto model_dtype = conv_output.scalar_type();

  if (L == 0) {
    return std::make_tuple(
        torch::stable::new_empty(conv_output, {0, H, K}),
        torch::stable::new_empty(conv_output, {0, H, K}),
        torch::stable::new_empty(conv_output, {0, HV, V}),
        torch::stable::new_empty(conv_output, {0, HV}, c10::kFloat),
        torch::stable::new_empty(conv_output, {0, HV}, c10::kFloat));
  }

  torch::stable::Tensor q_view =
      torch::stable::view(gdn::narrow(conv_output, 1, 0, H * K), {L, H, K});
  torch::stable::Tensor k_view =
      torch::stable::view(gdn::narrow(conv_output, 1, H * K, H * K), {L, H, K});
  torch::stable::Tensor v_view = torch::stable::view(
      gdn::narrow(conv_output, 1, 2 * H * K, HV * V), {L, HV, V});

  torch::stable::Tensor q;
  torch::stable::Tensor k;
  if (apply_l2norm) {
    torch::stable::Tensor q_f = torch::stable::to(q_view, c10::kFloat);
    torch::stable::Tensor k_f = torch::stable::to(k_view, c10::kFloat);
    q = torch::stable::to(gdn::l2_normalize_last(q_f, kL2NormEps), model_dtype);
    k = torch::stable::to(gdn::l2_normalize_last(k_f, kL2NormEps), model_dtype);
  } else {
    q = torch::stable::to(torch::stable::to(q_view, c10::kFloat), model_dtype);
    k = torch::stable::to(torch::stable::to(k_view, c10::kFloat), model_dtype);
  }

  torch::stable::Tensor v = torch::stable::contiguous(v_view);
  q = torch::stable::contiguous(q);
  k = torch::stable::contiguous(k);

  torch::stable::Tensor a_f = torch::stable::to(a, c10::kFloat);
  torch::stable::Tensor b_f = torch::stable::to(b, c10::kFloat);
  torch::stable::Tensor A_log_f = torch::stable::to(A_log, c10::kFloat);
  torch::stable::Tensor dt_bias_f = torch::stable::to(dt_bias, c10::kFloat);

  torch::stable::Tensor sp =
      gdn::softplus(gdn::add(a_f, dt_bias_f), /*beta=*/1.0,
                    /*threshold=*/kSoftplusThreshold);
  torch::stable::Tensor g = gdn::mul(gdn::neg(gdn::exp(A_log_f)), sp);
  if (output_g_exp) {
    g = gdn::exp(g);
  }
  torch::stable::Tensor beta = gdn::sigmoid(b_f);

  return std::make_tuple(q, k, v, torch::stable::contiguous(g),
                         torch::stable::contiguous(beta));
}

} // namespace zentorch
