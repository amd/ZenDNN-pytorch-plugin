/*****************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "../../../Utils.hpp"
#include "GdnStableOps.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

namespace zentorch {

constexpr double kL2NormEps = 1e-6;
constexpr int32_t kNullBlockId = 0;

namespace {

// 1-D indices = plain decode; 2-D indices = spec-decode (per-token slot).
inline int64_t
lookup_state_index(const torch::stable::Tensor &ssm_state_indices, int64_t n,
                   int64_t t) {
  if (ssm_state_indices.dim() == 1) {
    return ssm_state_indices.const_data_ptr<int32_t>()[n];
  }
  const int32_t *p = ssm_state_indices.const_data_ptr<int32_t>();
  const int64_t stride0 = ssm_state_indices.stride(0);
  return p[n * stride0 + t];
}

} // anonymous namespace

torch::stable::Tensor zentorch_gdn_fused_sigmoid_gating_delta_rule_update(
    const torch::stable::Tensor &A_log, const torch::stable::Tensor &a,
    const torch::stable::Tensor &b, const torch::stable::Tensor &dt_bias,
    const torch::stable::Tensor &q, const torch::stable::Tensor &k,
    const torch::stable::Tensor &v, double beta_temp, double threshold,
    double scale, torch::stable::Tensor &initial_state,
    const torch::stable::Tensor &cu_seqlens,
    const torch::stable::Tensor &ssm_state_indices,
    const std::optional<torch::stable::Tensor> &num_accepted_tokens,
    bool use_qk_l2norm_in_kernel, std::string zentorch_op_name) {
  ZENTORCH_RECORD_SCOPE("zentorch::gdn_fused_sigmoid_gating_delta_rule_update");

  ZENTORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
                 "q/k/v must be 4-D");
  ZENTORCH_CHECK(q.size(0) == 1, "q.size(0) must be 1; got ", q.size(0));

  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t H = q.size(2);
  const int64_t K_dim = q.size(3);
  const int64_t HV = v.size(2);
  const int64_t V_dim = v.size(3);
  ZENTORCH_CHECK(k.sizes() == q.sizes(), "k must match q in shape");
  ZENTORCH_CHECK(v.size(0) == B && v.size(1) == T,
                 "v must agree with q on (B, T)");
  ZENTORCH_CHECK(HV % H == 0, "HV must be a multiple of H");
  const int64_t r = HV / H;

  ZENTORCH_CHECK(a.dim() == 3 && a.size(0) == B && a.size(1) == T &&
                     a.size(2) == HV,
                 "a must be (B, T, HV)");
  ZENTORCH_CHECK(b.sizes() == a.sizes(), "b must match a in shape");
  ZENTORCH_CHECK(A_log.dim() == 1 && A_log.size(0) == HV,
                 "A_log must be (HV,)");
  ZENTORCH_CHECK(dt_bias.dim() == 1 && dt_bias.size(0) == HV,
                 "dt_bias must be (HV,)");
  ZENTORCH_CHECK(initial_state.dim() == 4 && initial_state.size(1) == HV &&
                     initial_state.size(2) == V_dim &&
                     initial_state.size(3) == K_dim,
                 "initial_state must be (num_cache_lines, HV, V, K)");
  ZENTORCH_CHECK(is_supported_gdn_float(initial_state.scalar_type()),
                 "initial_state must be fp16, bf16, or fp32; got ",
                 initial_state.scalar_type());

  ZENTORCH_CHECK(is_supported_gdn_float(q.scalar_type()),
                 "q must be fp16, bf16, or fp32; got ", q.scalar_type());
  ZENTORCH_CHECK(k.scalar_type() == q.scalar_type() &&
                     v.scalar_type() == q.scalar_type(),
                 "q/k/v must share dtype");
  ZENTORCH_CHECK(a.scalar_type() == q.scalar_type() &&
                     b.scalar_type() == q.scalar_type(),
                 "a/b must share dtype with q");
  ZENTORCH_CHECK(is_supported_gdn_float(A_log.scalar_type()),
                 "A_log must be fp16, bf16, or fp32; got ",
                 A_log.scalar_type());
  ZENTORCH_CHECK(is_supported_gdn_float(dt_bias.scalar_type()),
                 "dt_bias must be fp16, bf16, or fp32; got ",
                 dt_bias.scalar_type());

  ZENTORCH_CHECK(cu_seqlens.dim() == 1 &&
                     cu_seqlens.scalar_type() == c10::ScalarType::Int,
                 "cu_seqlens must be 1-D int32");
  ZENTORCH_CHECK(cu_seqlens.is_contiguous(), "cu_seqlens must be contiguous");
  ZENTORCH_CHECK(ssm_state_indices.scalar_type() == c10::ScalarType::Int,
                 "ssm_state_indices must be int32");
  ZENTORCH_CHECK(ssm_state_indices.dim() == 1 || ssm_state_indices.dim() == 2,
                 "ssm_state_indices must be 1-D or 2-D");
  const int64_t N = cu_seqlens.size(0) - 1;
  ZENTORCH_CHECK(ssm_state_indices.size(0) == N,
                 "ssm_state_indices.size(0) must equal N=", N);
  if (num_accepted_tokens.has_value()) {
    ZENTORCH_CHECK(
        num_accepted_tokens->dim() == 1 && num_accepted_tokens->size(0) == N &&
            num_accepted_tokens->scalar_type() == c10::ScalarType::Int,
        "num_accepted_tokens must be 1-D int32 of length N=", N);
    ZENTORCH_CHECK(ssm_state_indices.dim() == 2,
                   "num_accepted_tokens requires 2-D ssm_state_indices");
  }

  // Reject metadata mismatches that would otherwise return an
  // uninitialised buffer to the caller below.
  ZENTORCH_CHECK(N > 0 || B == 0 || T == 0 || HV == 0 || V_dim == 0,
                 "cu_seqlens implies N=0 (size=", cu_seqlens.size(0),
                 ") but output is non-empty: B=", B, " T=", T, " HV=", HV,
                 " V_dim=", V_dim);

  torch::stable::Tensor o = torch::stable::new_empty(q, {B, T, HV, V_dim});

  if (B == 0 || T == 0 || N == 0 || HV == 0 || V_dim == 0) {
    return o;
  }

  torch::stable::Tensor A_log_f =
      torch::stable::contiguous(torch::stable::to(A_log, c10::kFloat));
  torch::stable::Tensor dt_bias_f =
      torch::stable::contiguous(torch::stable::to(dt_bias, c10::kFloat));
  torch::stable::Tensor a_f = torch::stable::to(a, c10::kFloat);
  torch::stable::Tensor b_f = torch::stable::to(b, c10::kFloat);
  torch::stable::Tensor q_f = torch::stable::to(q, c10::kFloat);
  torch::stable::Tensor k_f = torch::stable::to(k, c10::kFloat);
  torch::stable::Tensor v_f = torch::stable::to(v, c10::kFloat);

  const auto out_dtype = q.scalar_type();
  const auto state_dtype = initial_state.scalar_type();

  const int32_t *cu_seqlens_p = cu_seqlens.const_data_ptr<int32_t>();
  torch::stable::Tensor ssm_idx = torch::stable::contiguous(ssm_state_indices);
  std::optional<torch::stable::Tensor> num_accepted_contig;
  if (num_accepted_tokens.has_value()) {
    num_accepted_contig = torch::stable::contiguous(*num_accepted_tokens);
  }
  const int32_t *num_accepted_p =
      num_accepted_contig.has_value()
          ? num_accepted_contig->const_data_ptr<int32_t>()
          : nullptr;

  // t[0, pos] for a (1, T, ...) tensor.
  auto at_pos = [](const torch::stable::Tensor &t, int64_t pos) {
    return torch::stable::select(torch::stable::select(t, 0, 0), 0, pos);
  };

  // A_log is (HV,) and does not depend on the sequence or the token.
  const torch::stable::Tensor neg_exp_A_log = gdn::neg(gdn::exp(A_log_f));

  torch::stable::parallel_for(
      0, N, /*grain_size=*/1, [&](int64_t n_begin, int64_t n_end) {
        for (int64_t n = n_begin; n < n_end; ++n) {
          const int64_t bos = cu_seqlens_p[n];
          const int64_t eos = cu_seqlens_p[n + 1];
          const int64_t T_n = eos - bos;
          if (T_n <= 0)
            continue;

          // Guard num_accepted_p[n] == 0: without the >0 check this would be
          // -1, which the 2-D (spec-decode) lookup_state_index reads as
          // p[n*stride0-1], an out-of-bounds access. Clamp to 0; the
          // init_idx <= kNullBlockId check below then handles a null/invalid
          // slot by zeroing the output.
          const int64_t i_t0 = (num_accepted_p && num_accepted_p[n] > 0)
                                   ? static_cast<int64_t>(num_accepted_p[n]) - 1
                                   : 0;
          const int64_t init_idx = lookup_state_index(ssm_idx, n, i_t0);
          if (init_idx <= kNullBlockId) {
            gdn::zero_(
                gdn::narrow(torch::stable::select(o, 0, 0), 0, bos, T_n));
            continue;
          }

          torch::stable::Tensor h = torch::stable::clone(torch::stable::to(
              torch::stable::select(initial_state, 0, init_idx), c10::kFloat));

          for (int64_t t = 0; t < T_n; ++t) {
            const int64_t pos = bos + t;

            torch::stable::Tensor a_t = at_pos(a_f, pos);
            torch::stable::Tensor b_t = at_pos(b_f, pos);
            torch::stable::Tensor q_t = at_pos(q_f, pos);
            torch::stable::Tensor k_t = at_pos(k_f, pos);
            torch::stable::Tensor v_t = at_pos(v_f, pos);

            // Gating.
            torch::stable::Tensor x = gdn::add(a_t, dt_bias_f);
            torch::stable::Tensor sp = gdn::softplus(x, beta_temp, threshold);
            torch::stable::Tensor g_t = gdn::mul(neg_exp_A_log, sp);
            torch::stable::Tensor beta_out = gdn::sigmoid(b_t);

            if (use_qk_l2norm_in_kernel) {
              q_t = gdn::l2_normalize_last(q_t, kL2NormEps);
              k_t = gdn::l2_normalize_last(k_t, kL2NormEps);
            }
            q_t = gdn::mul_scalar(q_t, scale);

            // GQA expansion (H, K) → (HV, K).
            torch::stable::Tensor q_e =
                gdn::repeat_interleave(q_t, r, /*dim=*/0);
            torch::stable::Tensor k_e =
                gdn::repeat_interleave(k_t, r, /*dim=*/0);

            // Recurrence in (HV, V, K) state layout.
            h = gdn::mul(h, torch::stable::reshape(gdn::exp(g_t), {HV, 1, 1}));
            torch::stable::Tensor kv_mem =
                gdn::sum_last(gdn::mul(h, torch::stable::unsqueeze(k_e, 1)));
            torch::stable::Tensor delta = gdn::mul(
                gdn::sub(v_t, kv_mem), torch::stable::unsqueeze(beta_out, 1));
            h = gdn::add(h, gdn::mul(torch::stable::unsqueeze(delta, 2),
                                     torch::stable::unsqueeze(k_e, 1)));
            torch::stable::Tensor o_pos =
                gdn::sum_last(gdn::mul(h, torch::stable::unsqueeze(q_e, 1)));
            gdn::copy_(at_pos(o, pos), torch::stable::to(o_pos, out_dtype));

            const int64_t final_idx = lookup_state_index(ssm_idx, n, t);
            if (final_idx > kNullBlockId) {
              gdn::copy_(torch::stable::select(initial_state, 0, final_idx),
                         torch::stable::to(h, state_dtype));
            }
          }
        }
      });

  return o;
}

} // namespace zentorch
