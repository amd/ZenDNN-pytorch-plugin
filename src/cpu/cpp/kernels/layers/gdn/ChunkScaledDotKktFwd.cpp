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

torch::stable::Tensor zentorch_gdn_chunk_scaled_dot_kkt_fwd(
    const torch::stable::Tensor &k, const torch::stable::Tensor &g,
    const torch::stable::Tensor &beta, const torch::stable::Tensor &cu_seqlens,
    const torch::stable::Tensor &chunk_indices, int64_t chunk_size,
    std::string zentorch_op_name) {
  ZENTORCH_RECORD_SCOPE("zentorch::gdn_chunk_scaled_dot_kkt_fwd");

  ZENTORCH_CHECK(k.dim() == 4, "k must be 4-D (B, T, Hg, K)");
  ZENTORCH_CHECK(beta.dim() == 3, "beta must be 3-D (B, T, H)");
  ZENTORCH_CHECK(g.dim() == 3, "g must be 3-D (B, T, H)");
  ZENTORCH_CHECK(k.size(0) == 1, "B must be 1 (varlen); got ", k.size(0));

  const int64_t B = k.size(0);
  const int64_t T = k.size(1);
  const int64_t Hg = k.size(2);
  const int64_t H = beta.size(2);
  ZENTORCH_CHECK(H % Hg == 0, "H must be a multiple of Hg");
  const int64_t r = H / Hg;
  const int64_t BT = chunk_size;
  ZENTORCH_CHECK(BT > 0 && (BT & (BT - 1)) == 0,
                 "chunk_size must be a positive power of 2; got ", BT);

  ZENTORCH_CHECK(beta.size(0) == B && beta.size(1) == T,
                 "beta must agree with k on (B, T)");
  ZENTORCH_CHECK(g.sizes() == beta.sizes(),
                 "g must have the same shape as beta");

  ZENTORCH_CHECK(is_supported_gdn_float(k.scalar_type()),
                 "k must be fp16, bf16, or fp32; got ", k.scalar_type());
  ZENTORCH_CHECK(is_supported_gdn_float(beta.scalar_type()),
                 "beta must be fp16, bf16, or fp32; got ", beta.scalar_type());
  ZENTORCH_CHECK(is_supported_gdn_float(g.scalar_type()),
                 "g must be fp16, bf16, or fp32; got ", g.scalar_type());

  ZENTORCH_CHECK(cu_seqlens.dim() == 1 &&
                     cu_seqlens.scalar_type() == c10::ScalarType::Int,
                 "cu_seqlens must be 1-D int32");
  ZENTORCH_CHECK(chunk_indices.dim() == 2 && chunk_indices.size(1) == 2 &&
                     chunk_indices.scalar_type() == c10::ScalarType::Int,
                 "chunk_indices must be 2-D int32 (NT, 2)");
  ZENTORCH_CHECK(cu_seqlens.is_contiguous() && chunk_indices.is_contiguous(),
                 "cu_seqlens and chunk_indices must be contiguous");

  const int64_t NT = chunk_indices.size(0);

  torch::stable::Tensor A =
      torch::stable::new_zeros(k, {B, T, H, BT}, c10::kFloat);

  if (NT == 0 || H == 0 || T == 0) {
    return A;
  }

  torch::stable::Tensor k_f = torch::stable::to(k, c10::kFloat);
  torch::stable::Tensor beta_f = torch::stable::to(beta, c10::kFloat);
  torch::stable::Tensor g_f = torch::stable::to(g, c10::kFloat);

  const int32_t *cu_seqlens_p = cu_seqlens.const_data_ptr<int32_t>();
  const int32_t *chunk_indices_p = chunk_indices.const_data_ptr<int32_t>();

  // t[0, start:start+len, head] for a (1, T, heads, ...) tensor.
  auto block = [](const torch::stable::Tensor &t, int64_t start, int64_t len,
                  int64_t head) {
    return torch::stable::select(
        gdn::narrow(torch::stable::select(t, 0, 0), 0, start, len), 1, head);
  };

  for (int64_t row = 0; row < NT; ++row) {
    const int32_t seq_idx = chunk_indices_p[2 * row + 0];
    const int32_t chunk_idx = chunk_indices_p[2 * row + 1];
    const int64_t bos = cu_seqlens_p[seq_idx];
    const int64_t eos = cu_seqlens_p[seq_idx + 1];
    const int64_t cs_start = bos + chunk_idx * BT;
    const int64_t cs_end = std::min(cs_start + BT, eos);
    const int64_t chunk_len = cs_end - cs_start;
    if (chunk_len <= 0)
      continue;

    for (int64_t h = 0; h < H; ++h) {
      const int64_t kh = h / r;

      torch::stable::Tensor k_chunk = block(k_f, cs_start, chunk_len, kh);
      torch::stable::Tensor beta_chunk = block(beta_f, cs_start, chunk_len, h);
      torch::stable::Tensor g_chunk = block(g_f, cs_start, chunk_len, h);

      // (β · k) @ k.T  with exp(g[i] - g[j]) decay, strict lower triangle.
      torch::stable::Tensor kb =
          gdn::mul(k_chunk, torch::stable::unsqueeze(beta_chunk, 1));
      torch::stable::Tensor A_chunk =
          torch::stable::matmul(kb, torch::stable::transpose(k_chunk, 0, 1));

      torch::stable::Tensor decay =
          gdn::exp(gdn::sub(torch::stable::unsqueeze(g_chunk, 1),
                            torch::stable::unsqueeze(g_chunk, 0)));
      A_chunk = gdn::mul(A_chunk, decay);

      A_chunk = gdn::tril(A_chunk, /*diagonal=*/-1);

      gdn::copy_(gdn::narrow(block(A, cs_start, chunk_len, h), 1, 0, chunk_len),
                 A_chunk);
    }
  }

  return A;
}

} // namespace zentorch
