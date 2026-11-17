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
#include <tuple>

namespace zentorch {

std::tuple<torch::stable::Tensor, torch::stable::Tensor, torch::stable::Tensor>
zentorch_gdn_chunk_gated_delta_rule_fwd_h(
    const torch::stable::Tensor &k, const torch::stable::Tensor &w,
    const torch::stable::Tensor &u, const torch::stable::Tensor &g,
    const std::optional<torch::stable::Tensor> &initial_state,
    bool output_final_state, int64_t chunk_size, bool save_new_value,
    const torch::stable::Tensor &cu_seqlens,
    const torch::stable::Tensor &chunk_offsets, int64_t NT_total,
    std::string zentorch_op_name) {
  ZENTORCH_RECORD_SCOPE("zentorch::gdn_chunk_gated_delta_rule_fwd_h");

  ZENTORCH_CHECK(k.dim() == 4 && w.dim() == 4 && u.dim() == 4 && g.dim() == 3,
                 "shape ranks: k/w/u=4, g=3");
  ZENTORCH_CHECK(k.size(0) == 1, "B must be 1 (varlen); got ", k.size(0));

  const int64_t B = k.size(0);
  const int64_t T = k.size(1);
  const int64_t Hg = k.size(2);
  const int64_t K_dim = k.size(3);
  const int64_t H = u.size(2);
  const int64_t V_dim = u.size(3);
  const int64_t BT = chunk_size;
  ZENTORCH_CHECK(H % Hg == 0, "H must be a multiple of Hg");
  const int64_t r = H / Hg;
  ZENTORCH_CHECK(BT > 0 && (BT & (BT - 1)) == 0,
                 "chunk_size must be a positive power of 2; got ", BT);

  ZENTORCH_CHECK(is_supported_gdn_float(k.scalar_type()),
                 "k must be fp16, bf16, or fp32; got ", k.scalar_type());
  ZENTORCH_CHECK(u.scalar_type() == k.scalar_type() &&
                     w.scalar_type() == k.scalar_type(),
                 "u/w/k must share dtype");
  ZENTORCH_CHECK(is_supported_gdn_float(g.scalar_type()),
                 "g must be fp16, bf16, or fp32; got ", g.scalar_type());

  ZENTORCH_CHECK(cu_seqlens.dim() == 1 &&
                     cu_seqlens.scalar_type() == c10::ScalarType::Int,
                 "cu_seqlens must be 1-D int32");
  ZENTORCH_CHECK(chunk_offsets.dim() == 1 &&
                     (chunk_offsets.scalar_type() == c10::ScalarType::Int ||
                      chunk_offsets.scalar_type() == c10::ScalarType::Long),
                 "chunk_offsets must be 1-D int32 or int64");
  ZENTORCH_CHECK(chunk_offsets.size(0) == cu_seqlens.size(0),
                 "chunk_offsets.size(0)=", chunk_offsets.size(0),
                 " must equal cu_seqlens.size(0)=", cu_seqlens.size(0));
  ZENTORCH_CHECK(cu_seqlens.is_contiguous(), "cu_seqlens must be contiguous");

  const int64_t N = cu_seqlens.size(0) - 1;
  torch::stable::Tensor co_long = torch::stable::contiguous(
      torch::stable::to(chunk_offsets, c10::ScalarType::Long));
  const int64_t *co_p = co_long.const_data_ptr<int64_t>();
  ZENTORCH_CHECK(NT_total == co_p[N], "NT_total argument (", NT_total,
                 ") must equal chunk_offsets[-1] (", co_p[N], ")");

  torch::stable::Tensor h_out =
      torch::stable::new_zeros(k, {B, NT_total, H, V_dim, K_dim});
  torch::stable::Tensor v_new =
      save_new_value ? torch::stable::new_zeros(u, {B, T, H, V_dim})
                     : torch::stable::new_empty(u, {0});
  torch::stable::Tensor final_state =
      output_final_state
          ? torch::stable::new_zeros(k, {N, H, V_dim, K_dim}, c10::kFloat)
          : torch::stable::new_empty(k, {0}, c10::kFloat);

  if (NT_total == 0 || H == 0 || N == 0) {
    return std::make_tuple(h_out, v_new, final_state);
  }

  torch::stable::Tensor k_f = torch::stable::to(k, c10::kFloat);
  torch::stable::Tensor w_f = torch::stable::to(w, c10::kFloat);
  torch::stable::Tensor u_f = torch::stable::to(u, c10::kFloat);
  torch::stable::Tensor g_f = torch::stable::to(g, c10::kFloat);
  std::optional<torch::stable::Tensor> initial_state_f;
  if (initial_state.has_value() && initial_state->numel() > 0) {
    ZENTORCH_CHECK(is_supported_gdn_float(initial_state->scalar_type()),
                   "initial_state must be fp16, bf16, or fp32; got ",
                   initial_state->scalar_type());
    initial_state_f = torch::stable::to(*initial_state, c10::kFloat);
  }

  const int32_t *cu_seqlens_p = cu_seqlens.const_data_ptr<int32_t>();
  const auto k_dtype = k.scalar_type();
  const auto u_dtype = u.scalar_type();

  // t[0, start:start+len, head] for a (1, T, heads, ...) tensor.
  auto block = [](const torch::stable::Tensor &t, int64_t start, int64_t len,
                  int64_t head) {
    return torch::stable::select(
        gdn::narrow(torch::stable::select(t, 0, 0), 0, start, len), 1, head);
  };
  // t[a, b] for a tensor with at least two leading dims.
  auto select2 = [](const torch::stable::Tensor &t, int64_t a, int64_t b) {
    return torch::stable::select(torch::stable::select(t, 0, a), 0, b);
  };

  for (int64_t n = 0; n < N; ++n) {
    const int64_t bos = cu_seqlens_p[n];
    const int64_t eos = cu_seqlens_p[n + 1];
    const int64_t boh = co_p[n];
    const int64_t chunks_in_seq = co_p[n + 1] - boh;

    for (int64_t h_idx = 0; h_idx < H; ++h_idx) {
      const int64_t kh = h_idx / r;

      torch::stable::Tensor state;
      if (initial_state_f.has_value()) {
        state = torch::stable::clone(select2(*initial_state_f, n, h_idx));
      } else {
        state = torch::stable::new_zeros(k, {V_dim, K_dim}, c10::kFloat);
      }

      for (int64_t i_t = 0; i_t < chunks_in_seq; ++i_t) {
        const int64_t chunk_start = bos + i_t * BT;
        const int64_t chunk_end = std::min(chunk_start + BT, eos);
        const int64_t BT_eff = chunk_end - chunk_start;
        if (BT_eff <= 0)
          continue;

        // Snapshot state before this chunk's update.
        gdn::copy_(
            torch::stable::select(select2(h_out, 0, boh + i_t), 0, h_idx),
            torch::stable::to(state, k_dtype));

        // Value correction: v_corr = u - w @ state.T
        torch::stable::Tensor w_block = block(w_f, chunk_start, BT_eff, h_idx);
        torch::stable::Tensor u_block = block(u_f, chunk_start, BT_eff, h_idx);
        torch::stable::Tensor v_corr = gdn::sub(
            u_block, torch::stable::matmul(
                         w_block, torch::stable::transpose(state, 0, 1)));

        if (save_new_value) {
          gdn::copy_(block(v_new, chunk_start, BT_eff, h_idx),
                     torch::stable::to(v_corr, u_dtype));
        }

        // Per-token + bulk decay.
        torch::stable::Tensor g_block = block(g_f, chunk_start, BT_eff, h_idx);
        torch::stable::Tensor g_last =
            torch::stable::select(g_block, 0, BT_eff - 1);
        v_corr = gdn::mul(v_corr, torch::stable::unsqueeze(
                                      gdn::exp(gdn::sub(g_last, g_block)), 1));
        state = gdn::mul(state, gdn::exp(g_last));

        // State update: state += v_corr.T @ k_block.
        torch::stable::Tensor k_block = block(k_f, chunk_start, BT_eff, kh);
        state = gdn::add(
            state, torch::stable::matmul(torch::stable::transpose(v_corr, 0, 1),
                                         k_block));
      }

      if (output_final_state) {
        gdn::copy_(select2(final_state, n, h_idx), state);
      }
    }
  }

  return std::make_tuple(h_out, v_new, final_state);
}

} // namespace zentorch
