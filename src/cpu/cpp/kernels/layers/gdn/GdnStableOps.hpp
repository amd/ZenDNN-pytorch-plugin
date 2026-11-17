/*****************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#pragma once

// GDN formulas that are not plain ATen ops. The shared stable-ABI wrappers
// (exp, mul, cat, index_copy_, ...) live in StableOps.hpp; the names are
// re-exported here so the kernels keep calling them as gdn::.

#include "../../../StableOps.hpp"
#include "../../../Utils.hpp"

#include <cmath>

namespace zentorch {
namespace gdn {

using torch::stable::Tensor;

using ::zentorch::add;
using ::zentorch::add_scalar;
using ::zentorch::cat;
using ::zentorch::conv1d;
using ::zentorch::copy_;
using ::zentorch::exp;
using ::zentorch::eye;
using ::zentorch::index_copy_;
using ::zentorch::linalg_solve_triangular;
using ::zentorch::mul;
using ::zentorch::mul_scalar;
using ::zentorch::narrow;
using ::zentorch::neg;
using ::zentorch::repeat_interleave;
using ::zentorch::rsqrt;
using ::zentorch::sigmoid;
using ::zentorch::silu;
using ::zentorch::sub;
using ::zentorch::sum_last;
using ::zentorch::sum_last_keepdim;
using ::zentorch::tril;
using ::zentorch::zero_;

// x / sqrt(sum(x^2, -1) + eps), with x already fp32.
inline Tensor l2_normalize_last(const Tensor &x, double eps) {
  return mul(x, rsqrt(add_scalar(sum_last_keepdim(mul(x, x)), eps)));
}

// Single pass over fp32 data, same formula as the ATen CPU softplus kernel:
//   (x * beta) > threshold ? x : log1p(exp(x * beta)) / beta
inline Tensor softplus(const Tensor &x, double beta, double threshold) {
  ZENTORCH_CHECK(x.scalar_type() == c10::kFloat,
                 "gdn::softplus expects a float32 tensor");
  const Tensor src = torch::stable::contiguous(x);
  Tensor out = torch::stable::empty_like(src);
  const float *in = src.const_data_ptr<float>();
  float *dst = out.mutable_data_ptr<float>();
  const float b = static_cast<float>(beta);
  const float t = static_cast<float>(threshold);
  torch::stable::parallel_for(
      0, src.numel(), /*grain_size=*/32768, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
          const float xb = in[i] * b;
          dst[i] = xb > t ? in[i] : std::log1p(std::exp(xb)) / b;
        }
      });
  return out;
}

} // namespace gdn
} // namespace zentorch
