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

torch::stable::Tensor zentorch_gdn_solve_tril(
    const torch::stable::Tensor &A, const torch::stable::Tensor &cu_seqlens,
    const torch::stable::Tensor &chunk_indices, std::string zentorch_op_name) {
  ZENTORCH_RECORD_SCOPE("zentorch::gdn_solve_tril");

  ZENTORCH_CHECK(A.dim() == 4,
                 "A must be 4-D (B, T, H, BT); got dim=", A.dim());
  ZENTORCH_CHECK(A.size(0) == 1, "B must be 1 (varlen); got ", A.size(0));
  const int64_t T = A.size(1);
  const int64_t H = A.size(2);
  const int64_t BT = A.size(3);
  ZENTORCH_CHECK(BT == 16 || BT == 32 || BT == 64,
                 "BT must be one of {16, 32, 64}; got ", BT);

  ZENTORCH_CHECK(is_supported_gdn_float(A.scalar_type()),
                 "A must be fp16, bf16, or fp32; got ", A.scalar_type());

  ZENTORCH_CHECK(cu_seqlens.dim() == 1 &&
                     cu_seqlens.scalar_type() == c10::ScalarType::Int,
                 "cu_seqlens must be 1-D int32");
  ZENTORCH_CHECK(chunk_indices.dim() == 2 && chunk_indices.size(1) == 2 &&
                     chunk_indices.scalar_type() == c10::ScalarType::Int,
                 "chunk_indices must be 2-D int32 (NT, 2)");
  ZENTORCH_CHECK(cu_seqlens.is_contiguous() && chunk_indices.is_contiguous(),
                 "cu_seqlens and chunk_indices must be contiguous");

  const int64_t NT = chunk_indices.size(0);

  torch::stable::Tensor Ai =
      torch::stable::new_zeros(A, A.sizes(), c10::kFloat);

  if (NT == 0 || H == 0 || T == 0)
    return Ai;

  torch::stable::Tensor A_f = torch::stable::to(A, c10::kFloat);
  torch::stable::Tensor I_max = gdn::eye(BT, c10::kFloat);

  const int32_t *cu_seqlens_p = cu_seqlens.const_data_ptr<int32_t>();
  const int32_t *chunk_indices_p = chunk_indices.const_data_ptr<int32_t>();

  // t[0, start:start+len, head, 0:len] for a (1, T, H, BT) tensor.
  auto block = [](const torch::stable::Tensor &t, int64_t start, int64_t len,
                  int64_t head) {
    return gdn::narrow(
        torch::stable::select(
            gdn::narrow(torch::stable::select(t, 0, 0), 0, start, len), 1,
            head),
        1, 0, len);
  };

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

    torch::stable::Tensor I_eff =
        gdn::narrow(gdn::narrow(I_max, 0, 0, BT_eff), 1, 0, BT_eff);

    for (int64_t h = 0; h < H; ++h) {
      torch::stable::Tensor A_block = block(A_f, cs_start, BT_eff, h);
      torch::stable::Tensor A_strict = gdn::tril(A_block, /*diagonal=*/-1);
      torch::stable::Tensor L = gdn::add(I_eff, A_strict);

      torch::stable::Tensor M = gdn::linalg_solve_triangular(
          L, I_eff, /*upper=*/false, /*left=*/true, /*unitriangular=*/true);

      gdn::copy_(block(Ai, cs_start, BT_eff, h), M);
    }
  }

  return Ai;
}

} // namespace zentorch
