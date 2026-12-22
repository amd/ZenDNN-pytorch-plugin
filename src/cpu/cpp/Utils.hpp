/******************************************************************************
 * Copyright (c) 2024-2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <cpuinfo.h>
#include <torch/all.h>
#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/tensor.h>

#define ZENTORCH_CHECK(condition, ...) STD_TORCH_CHECK(condition, ##__VA_ARGS__)

// Profiler scope for the rest of the enclosing block. at::RecordFunction is not
// part of the stable ABI, so this goes through the C shim's
// aoti_record_function_start / aoti_record_function_end instead.
#define ZENTORCH_RECORD_SCOPE_CAT_(a, b) a##b
#define ZENTORCH_RECORD_SCOPE_CAT(a, b) ZENTORCH_RECORD_SCOPE_CAT_(a, b)
#define ZENTORCH_RECORD_SCOPE(name)                                            \
  ::zentorch::RecordScope ZENTORCH_RECORD_SCOPE_CAT(zentorch_scope_,           \
                                                    __LINE__)(name)

// c10's LOG() is backed by c10::MessageLogger, which is not part of the stable
// ABI. ZENTORCH_LOG is a header-only replacement. The level is read from
// TORCH_CPP_LOG_LEVEL, the variable c10 reads, and is checked before the
// message is built, so nothing is formatted when the level is off.
#define ZENTORCH_LOG(n)                                                        \
  if (::zentorch::kLog##n < ::zentorch::cpp_log_level()) {                     \
  } else                                                                       \
    ::zentorch::LogMessage(#n, __FILE__, __LINE__).stream()

namespace zentorch {

constexpr int kLogINFO = 0;
constexpr int kLogWARNING = 1;
constexpr int kLogERROR = 2;

inline int cpp_log_level() {
  static const int level = [] {
    const char *env = std::getenv("TORCH_CPP_LOG_LEVEL");
    std::string value = env ? env : "";
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return std::toupper(c); });
    if (value == "0" || value == "INFO")
      return kLogINFO;
    if (value == "2" || value == "ERROR")
      return kLogERROR;
    if (value == "3" || value == "FATAL")
      return kLogERROR + 1;
    return kLogWARNING;
  }();
  return level;
}

class LogMessage {
public:
  LogMessage(const char *level, const char *file, int line) {
    stream_ << "[" << level << " " << file << ":" << line << "] ";
  }
  ~LogMessage() {
    stream_ << "\n";
    std::cerr << stream_.str();
  }
  std::ostream &stream() { return stream_; }

private:
  std::ostringstream stream_;
};

class RecordScope {
public:
  explicit RecordScope(const char *name) {
    aoti_record_function_start(name, nullptr, nullptr, 0, &handle_);
  }
  ~RecordScope() {
    if (handle_ != nullptr)
      aoti_record_function_end(handle_);
  }
  RecordScope(const RecordScope &) = delete;
  RecordScope &operator=(const RecordScope &) = delete;

private:
  AtenRecordFunctionHandle handle_ = nullptr;
};

// An optional tensor argument is present when the caller passed a defined
// tensor.
inline bool tensor_defined(const std::optional<torch::stable::Tensor> &t) {
  return t.has_value() && t->defined();
}

// bfloat16, float16 and float32: the dtypes the normalization kernels accept.
inline bool is_float_dtype(const torch::stable::Tensor &t) {
  return t.scalar_type() == c10::kBFloat16 || t.scalar_type() == c10::kFloat ||
         t.scalar_type() == c10::kHalf;
}

// Validates an optional 1-D affine parameter (weight or bias) of a
// normalization op: size `dim`, a float dtype and contiguous, since the kernel
// reads it through a raw pointer. Returns nullopt when absent.
inline std::optional<torch::stable::Tensor>
affine(const std::string &op, const std::optional<torch::stable::Tensor> &t,
       int64_t dim, const char *name) {
  if (!tensor_defined(t))
    return std::nullopt;
  ZENTORCH_CHECK(t->dim() == 1 && t->size(0) == dim, op, ": ", name,
                 " must be a 1-D tensor of size ", dim);
  ZENTORCH_CHECK(is_float_dtype(*t), op, ": ", name,
                 " must be bfloat16, float16 or float32");
  ZENTORCH_CHECK(t->is_contiguous(), op, ": ", name, " must be contiguous");
  return t;
}

// zentorch:: Check if m/c supports AVX512/AVX256
inline bool is_avx512_supported() {
  static bool is_avx512_supported =
      cpuinfo_initialize() && cpuinfo_has_x86_avx512f() &&
      cpuinfo_has_x86_avx512vl() && cpuinfo_has_x86_avx512dq() &&
      cpuinfo_has_x86_avx512vnni() && cpuinfo_has_x86_avx512bf16() &&
      cpuinfo_has_x86_avx512bw();
  return is_avx512_supported;
}

inline bool zendnn_bf16_device_check() {
  static bool is_bf16_supported =
      cpuinfo_initialize() && cpuinfo_has_x86_avx512bf16();
  return is_bf16_supported;
}

inline bool zendnn_fp16_device_check() {
  static bool is_fp16_supported =
      cpuinfo_initialize() && cpuinfo_has_x86_avx512fp16();
  return is_fp16_supported;
}

// GDN kernels compute in fp32 and only accept model dtypes they can convert
// from; fp64 is excluded so a caller's fp64 tensor cannot silently promote a
// whole kernel to double precision.
constexpr bool is_supported_gdn_float(c10::ScalarType dtype) {
  return dtype == c10::kFloat || dtype == c10::kHalf || dtype == c10::kBFloat16;
}

enum EMBEDDING_BAG_ALGO {
  // Add unary post ops here
  SUM = 0,
  MEAN = 1,
  MAX = 2
};

enum UNARY_POST_OP {
  // Add unary post ops here
  POST_OP_NONE,
  RELU,
  GELU_TANH,
  GELU_ERF,
  SILU,
  SIGMOID,
  TANH,
  // Add unary post op before this,
  // if you add any post op
  // update UNARY_OP_COUNT by that post op.
  UNARY_OP_COUNT = TANH
};
// Initializing the first enum in BINARY_POST_OP so that all post ops will have
// unique value.
enum BINARY_POST_OP { MUL = UNARY_POST_OP::UNARY_OP_COUNT + 1, ADD };

static const std::map<std::string_view, int> post_op_map = {
    {"none", UNARY_POST_OP::POST_OP_NONE},
    {"relu", UNARY_POST_OP::RELU},
    {"gelu_tanh", UNARY_POST_OP::GELU_TANH},
    {"gelu_erf", UNARY_POST_OP::GELU_ERF},
    {"silu", UNARY_POST_OP::SILU},
    {"sigmoid", UNARY_POST_OP::SIGMOID},
    {"tanh", UNARY_POST_OP::TANH},
    {"mul", BINARY_POST_OP::MUL},
    {"add", BINARY_POST_OP::ADD}};

// Each value of QUANT_GRANULARITY enum indicates the mappings for various
// quantization granularity levels(PER_TENSOR/PER_CHANNEL/PER_GROUP)
// with the zendnn library's tensor mask values.
enum QUANT_GRANULARITY { PER_TENSOR = 0, PER_CHANNEL = 2, PER_GROUP = 3 };
} // namespace zentorch