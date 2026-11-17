/*****************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#pragma once

// Stable-ABI stand-ins for ATen ops that torch/csrc/stable/ops.h does not
// wrap. Shared by the GDN kernels and later ports (attention mask, SDPA).
//
// add / sub / mul go through the typed AOTI shims. A scalar is a double on
// those calls, so there is no 0-d tensor and no boxed dispatcher. sub is
// add_Tensor with alpha -1: the shim computes self + alpha * other.
// mul_scalar is the one scalar-multiply shim; Matmul.cpp uses it too.
//
// The remaining ops are boxed through torch_call_dispatcher. That path cannot
// box an ATen Scalar, so only Tensor / int / bool / list / optional overloads
// are wrapped here.

#include <torch/csrc/inductor/aoti_torch/generated/c_shim_cpu.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/stableivalue_conversions.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/util/shim_utils.h>

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace zentorch {

// Boxed through torch_call_dispatcher. A by-value Tensor only bumps the
// refcount, so if GDN decode regresses the cost is these dispatcher calls.
// CausalConv1dUpdate runs index_select, cat, conv1d, silu, and index_copy_
// on every decode step for each GDN layer; start there.
template <size_t N>
inline torch::stable::Tensor call_aten(const char *name, const char *overload,
                                       std::array<StableIValue, N> stack) {
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_call_dispatcher(name, overload, stack.data(), TORCH_ABI_VERSION));
  return torch::stable::detail::to<torch::stable::Tensor>(stack[0]);
}

inline StableIValue box(const torch::stable::Tensor &t) {
  return torch::stable::detail::from(t);
}

// torch::stable::narrow, copy_, and zero_ take a non-const Tensor&, so a
// temporary view cannot bind to them. These wrappers take the tensor by
// value. A Tensor is a refcounted handle, so that copies the handle and bumps
// the refcount; it does not copy the storage. It is what lets a view chain
// without naming each temporary.
inline torch::stable::Tensor narrow(torch::stable::Tensor x, int64_t dim,
                                    int64_t start, int64_t length) {
  return torch::stable::narrow(x, dim, start, length);
}
inline void copy_(torch::stable::Tensor dst, const torch::stable::Tensor &src) {
  torch::stable::copy_(dst, src);
}
inline void zero_(torch::stable::Tensor x) { torch::stable::zero_(x); }

inline torch::stable::Tensor unary(const char *name,
                                   const torch::stable::Tensor &x) {
  return call_aten<1>(name, "", {box(x)});
}

inline torch::stable::Tensor exp(const torch::stable::Tensor &x) {
  return unary("aten::exp", x);
}
inline torch::stable::Tensor neg(const torch::stable::Tensor &x) {
  return unary("aten::neg", x);
}
inline torch::stable::Tensor rsqrt(const torch::stable::Tensor &x) {
  return unary("aten::rsqrt", x);
}
inline torch::stable::Tensor sigmoid(const torch::stable::Tensor &x) {
  return unary("aten::sigmoid", x);
}
inline torch::stable::Tensor silu(const torch::stable::Tensor &x) {
  return unary("aten::silu", x);
}

inline torch::stable::Tensor add(const torch::stable::Tensor &a,
                                 const torch::stable::Tensor &b) {
  AtenTensorHandle ret = nullptr;
  TORCH_ERROR_CODE_CHECK(
      aoti_torch_cpu_add_Tensor(a.get(), b.get(), /*alpha=*/1.0, &ret));
  return torch::stable::Tensor(ret);
}
inline torch::stable::Tensor sub(const torch::stable::Tensor &a,
                                 const torch::stable::Tensor &b) {
  AtenTensorHandle ret = nullptr;
  TORCH_ERROR_CODE_CHECK(
      aoti_torch_cpu_add_Tensor(a.get(), b.get(), /*alpha=*/-1.0, &ret));
  return torch::stable::Tensor(ret);
}
inline torch::stable::Tensor mul(const torch::stable::Tensor &a,
                                 const torch::stable::Tensor &b) {
  AtenTensorHandle ret = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_cpu_mul_Tensor(a.get(), b.get(), &ret));
  return torch::stable::Tensor(ret);
}

inline torch::stable::Tensor add_scalar(const torch::stable::Tensor &self,
                                        double scalar) {
  AtenTensorHandle ret = nullptr;
  TORCH_ERROR_CODE_CHECK(
      aoti_torch_cpu_add_Scalar(self.get(), scalar, /*alpha=*/1.0, &ret));
  return torch::stable::Tensor(ret);
}
inline torch::stable::Tensor mul_scalar(const torch::stable::Tensor &self,
                                        double scalar) {
  AtenTensorHandle ret = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_cpu_mul_Scalar(self.get(), scalar, &ret));
  return torch::stable::Tensor(ret);
}

inline torch::stable::Tensor tril(const torch::stable::Tensor &x,
                                  int64_t diagonal) {
  return call_aten<2>("aten::tril", "",
                      {box(x), torch::stable::detail::from(diagonal)});
}

inline torch::stable::Tensor eye(int64_t n, c10::ScalarType dtype) {
  return call_aten<5>(
      "aten::eye", "",
      {torch::stable::detail::from(n),
       torch::stable::detail::from(std::optional<c10::ScalarType>(dtype)),
       torch::stable::detail::from(std::nullopt),
       torch::stable::detail::from(std::nullopt),
       torch::stable::detail::from(std::nullopt)});
}

inline torch::stable::Tensor
cat(const std::vector<torch::stable::Tensor> &tensors, int64_t dim) {
  return call_aten<2>(
      "aten::cat", "",
      {torch::stable::detail::from(tensors), torch::stable::detail::from(dim)});
}

// Depthwise-capable conv1d with unit stride/dilation and no padding.
inline torch::stable::Tensor
conv1d(const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
       const std::optional<torch::stable::Tensor> &bias, int64_t groups) {
  const std::vector<int64_t> one{1};
  const std::vector<int64_t> zero{0};
  return call_aten<7>(
      "aten::conv1d", "",
      {box(input), box(weight), torch::stable::detail::from(bias),
       torch::stable::detail::from(one), torch::stable::detail::from(zero),
       torch::stable::detail::from(one), torch::stable::detail::from(groups)});
}

inline torch::stable::Tensor
linalg_solve_triangular(const torch::stable::Tensor &A,
                        const torch::stable::Tensor &B, bool upper, bool left,
                        bool unitriangular) {
  return call_aten<5>("aten::linalg_solve_triangular", "",
                      {box(A), box(B), torch::stable::detail::from(upper),
                       torch::stable::detail::from(left),
                       torch::stable::detail::from(unitriangular)});
}

inline torch::stable::Tensor repeat_interleave(const torch::stable::Tensor &x,
                                               int64_t repeats, int64_t dim) {
  return call_aten<4>("aten::repeat_interleave", "self_int",
                      {box(x), torch::stable::detail::from(repeats),
                       torch::stable::detail::from(std::optional<int64_t>(dim)),
                       torch::stable::detail::from(std::nullopt)});
}

inline void index_copy_(torch::stable::Tensor &self, int64_t dim,
                        const torch::stable::Tensor &index,
                        const torch::stable::Tensor &source) {
  call_aten<4>(
      "aten::index_copy_", "",
      {box(self), torch::stable::detail::from(dim), box(index), box(source)});
}

// Sum over the last dim, keeping it (size 1).
inline torch::stable::Tensor sum_last_keepdim(const torch::stable::Tensor &x) {
  const std::vector<int64_t> dims{x.dim() - 1};
  return torch::stable::sum(x, dims, /*keepdim=*/true);
}

// Sum over the last dim, dropping it.
inline torch::stable::Tensor sum_last(const torch::stable::Tensor &x) {
  const std::vector<int64_t> dims{x.dim() - 1};
  return torch::stable::sum(x, dims, /*keepdim=*/false);
}

} // namespace zentorch
