/*****************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "../../../Utils.hpp"
#include "GdnStableOps.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace zentorch {

torch::stable::Tensor zentorch_gdn_chunk_fwd_o(
    const torch::stable::Tensor &q, const torch::stable::Tensor &k,
    const torch::stable::Tensor &v, const torch::stable::Tensor &h,
    const torch::stable::Tensor &g, double scale,
    const torch::stable::Tensor &cu_seqlens,
    const torch::stable::Tensor &chunk_offsets, int64_t chunk_size,
    std::string zentorch_op_name) {
  ZENTORCH_RECORD_SCOPE("zentorch::gdn_chunk_fwd_o");

  ZENTORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && h.dim() == 5,
                 "shape ranks: q/k/v=4, h=5");
  ZENTORCH_CHECK(g.dim() == 3, "g must be 3-D (B, T, H)");
  ZENTORCH_CHECK(q.size(0) == 1, "B must be 1 (varlen); got ", q.size(0));

  const int64_t B = q.size(0);
  const int64_t T = q.size(1);
  const int64_t Hg = q.size(2);
  const int64_t H = v.size(2);
  const int64_t V_dim = v.size(3);
  const int64_t BT = chunk_size;
  ZENTORCH_CHECK(H % Hg == 0, "H must be a multiple of Hg");
  const int64_t r = H / Hg;
  ZENTORCH_CHECK(BT > 0 && (BT & (BT - 1)) == 0,
                 "chunk_size must be a positive power of 2; got ", BT);

  ZENTORCH_CHECK(is_supported_gdn_float(q.scalar_type()),
                 "q must be fp16, bf16, or fp32; got ", q.scalar_type());
  ZENTORCH_CHECK(k.scalar_type() == q.scalar_type() &&
                     v.scalar_type() == q.scalar_type(),
                 "q/k/v must share dtype");
  ZENTORCH_CHECK(is_supported_gdn_float(h.scalar_type()),
                 "h must be fp16, bf16, or fp32; got ", h.scalar_type());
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

  torch::stable::Tensor o = torch::stable::new_zeros(v, {B, T, H, V_dim});

  if (N == 0 || H == 0 || T == 0)
    return o;

  torch::stable::Tensor q_f = torch::stable::to(q, c10::kFloat);
  torch::stable::Tensor k_f = torch::stable::to(k, c10::kFloat);
  torch::stable::Tensor v_f = torch::stable::to(v, c10::kFloat);
  torch::stable::Tensor h_f = torch::stable::to(h, c10::kFloat);
  torch::stable::Tensor g_f = torch::stable::to(g, c10::kFloat);
  const int32_t *cu_seqlens_p = cu_seqlens.const_data_ptr<int32_t>();
  const auto out_dtype = v.scalar_type();

  // t[0, start:start+len, head] for a (1, T, heads, ...) tensor.
  auto block = [](const torch::stable::Tensor &t, int64_t start, int64_t len,
                  int64_t head) {
    return torch::stable::select(
        gdn::narrow(torch::stable::select(t, 0, 0), 0, start, len), 1, head);
  };

  for (int64_t n = 0; n < N; ++n) {
    const int64_t bos = cu_seqlens_p[n];
    const int64_t eos = cu_seqlens_p[n + 1];
    const int64_t boh = co_p[n];
    const int64_t chunks_in_seq = co_p[n + 1] - boh;

    for (int64_t h_idx = 0; h_idx < H; ++h_idx) {
      const int64_t kh = h_idx / r;

      for (int64_t i_t = 0; i_t < chunks_in_seq; ++i_t) {
        const int64_t chunk_start = bos + i_t * BT;
        const int64_t chunk_end = std::min(chunk_start + BT, eos);
        const int64_t BT_eff = chunk_end - chunk_start;
        if (BT_eff <= 0)
          continue;

        torch::stable::Tensor q_block = block(q_f, chunk_start, BT_eff, kh);
        torch::stable::Tensor k_block = block(k_f, chunk_start, BT_eff, kh);
        torch::stable::Tensor v_block = block(v_f, chunk_start, BT_eff, h_idx);
        torch::stable::Tensor h_chunk = torch::stable::select(
            torch::stable::select(torch::stable::select(h_f, 0, 0), 0,
                                  boh + i_t),
            0, h_idx);
        torch::stable::Tensor g_block = block(g_f, chunk_start, BT_eff, h_idx);

        // History contribution.
        torch::stable::Tensor o_history = torch::stable::matmul(
            q_block, torch::stable::transpose(h_chunk, 0, 1));
        o_history =
            gdn::mul(o_history, torch::stable::unsqueeze(gdn::exp(g_block), 1));

        // In-chunk attention with exp(g[i] - g[j]) decay and causal mask.
        torch::stable::Tensor A = torch::stable::matmul(
            q_block, torch::stable::transpose(k_block, 0, 1));
        A = gdn::mul(A,
                     gdn::exp(gdn::sub(torch::stable::unsqueeze(g_block, 1),
                                       torch::stable::unsqueeze(g_block, 0))));
        // Keep s <= t.
        A = gdn::tril(A, /*diagonal=*/0);

        torch::stable::Tensor o_in_chunk = torch::stable::matmul(A, v_block);

        torch::stable::Tensor o_block =
            gdn::mul_scalar(gdn::add(o_history, o_in_chunk), scale);
        gdn::copy_(block(o, chunk_start, BT_eff, h_idx),
                   torch::stable::to(o_block, out_dtype));
      }
    }
  }

  return o;
}

} // namespace zentorch
