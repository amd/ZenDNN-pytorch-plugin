/*****************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "../../../Utils.hpp"
#include "GdnStableOps.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <tuple>

namespace zentorch {

std::tuple<torch::stable::Tensor, torch::stable::Tensor>
zentorch_gdn_recompute_w_u_fwd(
    const torch::stable::Tensor &k, const torch::stable::Tensor &v,
    const torch::stable::Tensor &beta, const torch::stable::Tensor &g_cumsum,
    const torch::stable::Tensor &A, const torch::stable::Tensor &cu_seqlens,
    const torch::stable::Tensor &chunk_indices, std::string zentorch_op_name) {
  ZENTORCH_RECORD_SCOPE("zentorch::gdn_recompute_w_u_fwd");

  ZENTORCH_CHECK(k.dim() == 4 && v.dim() == 4 && A.dim() == 4 &&
                     beta.dim() == 3 && g_cumsum.dim() == 3,
                 "shape ranks: k/v/A=4, beta/g=3");
  ZENTORCH_CHECK(k.size(0) == 1, "B must be 1 (varlen); got ", k.size(0));

  const int64_t B = k.size(0);
  const int64_t T = k.size(1);
  const int64_t Hg = k.size(2);
  const int64_t K_dim = k.size(3);
  const int64_t H = v.size(2);
  const int64_t V_dim = v.size(3);
  const int64_t BT = A.size(3);

  ZENTORCH_CHECK(H % Hg == 0, "H must be a multiple of Hg");
  const int64_t r = H / Hg;
  ZENTORCH_CHECK(beta.sizes() == g_cumsum.sizes(),
                 "beta and g must agree on shape");
  ZENTORCH_CHECK(beta.size(2) == H, "beta last dim must equal H=", H);
  ZENTORCH_CHECK(A.size(0) == B && A.size(1) == T && A.size(2) == H,
                 "A must be (B, T, H, BT)");

  ZENTORCH_CHECK(is_supported_gdn_float(k.scalar_type()),
                 "k must be fp16, bf16, or fp32; got ", k.scalar_type());
  ZENTORCH_CHECK(v.scalar_type() == k.scalar_type(),
                 "v dtype must match k dtype");
  ZENTORCH_CHECK(is_supported_gdn_float(beta.scalar_type()),
                 "beta must be fp16, bf16, or fp32; got ", beta.scalar_type());
  ZENTORCH_CHECK(is_supported_gdn_float(g_cumsum.scalar_type()),
                 "g_cumsum must be fp16, bf16, or fp32; got ",
                 g_cumsum.scalar_type());
  ZENTORCH_CHECK(is_supported_gdn_float(A.scalar_type()),
                 "A must be fp16, bf16, or fp32; got ", A.scalar_type());

  ZENTORCH_CHECK(cu_seqlens.dim() == 1 &&
                     cu_seqlens.scalar_type() == c10::ScalarType::Int,
                 "cu_seqlens must be 1-D int32");
  ZENTORCH_CHECK(chunk_indices.dim() == 2 && chunk_indices.size(1) == 2 &&
                     chunk_indices.scalar_type() == c10::ScalarType::Int,
                 "chunk_indices must be 2-D int32 (NT, 2)");
  ZENTORCH_CHECK(cu_seqlens.is_contiguous(), "cu_seqlens must be contiguous");
  ZENTORCH_CHECK(chunk_indices.is_contiguous(),
                 "chunk_indices must be contiguous");

  const int64_t NT = chunk_indices.size(0);

  torch::stable::Tensor w = torch::stable::new_zeros(k, {B, T, H, K_dim});
  torch::stable::Tensor u = torch::stable::new_zeros(v, {B, T, H, V_dim});
  if (NT == 0 || H == 0 || T == 0)
    return std::make_tuple(w, u);

  torch::stable::Tensor k_f = torch::stable::to(k, c10::kFloat);
  torch::stable::Tensor v_f = torch::stable::to(v, c10::kFloat);
  torch::stable::Tensor beta_f = torch::stable::to(beta, c10::kFloat);
  torch::stable::Tensor g_f = torch::stable::to(g_cumsum, c10::kFloat);
  torch::stable::Tensor A_f = torch::stable::to(A, c10::kFloat);

  // t[0, start:start+len, head] for a (1, T, heads, ...) tensor.
  auto block = [](const torch::stable::Tensor &t, int64_t start, int64_t len,
                  int64_t head) {
    return torch::stable::select(
        gdn::narrow(torch::stable::select(t, 0, 0), 0, start, len), 1, head);
  };

  const int32_t *cu_seqlens_p = cu_seqlens.const_data_ptr<int32_t>();
  const int32_t *chunk_indices_p = chunk_indices.const_data_ptr<int32_t>();

  for (int64_t row = 0; row < NT; ++row) {
    const int32_t seq_idx = chunk_indices_p[2 * row + 0];
    const int32_t chunk_idx = chunk_indices_p[2 * row + 1];
    const int64_t bos = cu_seqlens_p[seq_idx];
    const int64_t eos = cu_seqlens_p[seq_idx + 1];
    const int64_t cs_start = bos + chunk_idx * BT;
    const int64_t cs_end = std::min(cs_start + BT, eos);
    const int64_t BT_eff = cs_end - cs_start;
    if (BT_eff <= 0)
      continue;

    for (int64_t h = 0; h < H; ++h) {
      const int64_t kh = h / r;

      torch::stable::Tensor A_block =
          gdn::narrow(block(A_f, cs_start, BT_eff, h), 1, 0, BT_eff);
      torch::stable::Tensor v_block = block(v_f, cs_start, BT_eff, h);
      torch::stable::Tensor k_block = block(k_f, cs_start, BT_eff, kh);
      torch::stable::Tensor beta_block = block(beta_f, cs_start, BT_eff, h);
      torch::stable::Tensor g_block = block(g_f, cs_start, BT_eff, h);
      torch::stable::Tensor beta_col = torch::stable::unsqueeze(beta_block, 1);

      // u = A @ (β · v)
      torch::stable::Tensor vb = gdn::mul(v_block, beta_col);
      torch::stable::Tensor u_block = torch::stable::matmul(A_block, vb);

      // w = A @ (β · exp(g) · k)
      torch::stable::Tensor kb =
          gdn::mul(gdn::mul(k_block, beta_col),
                   torch::stable::unsqueeze(gdn::exp(g_block), 1));
      torch::stable::Tensor w_block = torch::stable::matmul(A_block, kb);

      gdn::copy_(block(u, cs_start, BT_eff, h), u_block);
      gdn::copy_(block(w, cs_start, BT_eff, h), w_block);
    }
  }

  return std::make_tuple(w, u);
}

} // namespace zentorch
