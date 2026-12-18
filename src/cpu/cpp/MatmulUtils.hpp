/******************************************************************************
 * Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#pragma once

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <string_view>
#include <unordered_map>

#include "EnvReader.hpp"
#include "Memory.hpp"

#include <c10/util/StringUtil.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>

using namespace zendnnl::interface;
namespace zentorch {

// Map from post-op enum values to their corresponding post_op_type_t
static const std::unordered_map<int64_t, post_op_type_t> post_op_type_map = {
    // Unary post-ops
    {UNARY_POST_OP::RELU, post_op_type_t::relu},
    {UNARY_POST_OP::GELU_TANH, post_op_type_t::gelu_tanh},
    {UNARY_POST_OP::GELU_ERF, post_op_type_t::gelu_erf},
    {UNARY_POST_OP::SIGMOID, post_op_type_t::sigmoid},
    {UNARY_POST_OP::SILU, post_op_type_t::swish},
    {UNARY_POST_OP::TANH, post_op_type_t::tanh},

    // Binary post-ops
    {BINARY_POST_OP::MUL, post_op_type_t::binary_mul},
    {BINARY_POST_OP::ADD, post_op_type_t::binary_add}};

/** Fills matmul_params.postop_ from post_op_ids and post_op_buffers. */
inline void
matmul_post_ops(zendnnl::lowoha::matmul::matmul_params &params,
                const torch::stable::Tensor &result,
                const std::vector<int64_t> &post_op_ids,
                const std::vector<torch::stable::Tensor> &post_op_buffers) {
  std::vector<int64_t> result_sizes =
      std::vector<int64_t>(result.sizes().begin(), result.sizes().end());
  auto unary_post_op = [&params, &result_sizes](post_op_type_t op_type) {
    zendnnl::lowoha::matmul::matmul_post_op post_op;
    post_op.po_type = op_type;
    post_op.buff = nullptr;
    post_op.dtype = data_type_t::none;
    post_op.dims = result_sizes;
    params.postop_.emplace_back(post_op);
  };

  auto binary_post_op = [&params](post_op_type_t op_type,
                                  const torch::stable::Tensor &post_op_buffer) {
    zendnnl::lowoha::matmul::matmul_post_op post_op;
    post_op.po_type = op_type;
    post_op.buff = post_op_buffer.data_ptr();
    post_op.dtype = get_zendnnl_dtype(post_op_buffer);
    post_op.dims = std::vector<int64_t>(post_op_buffer.sizes().begin(),
                                        post_op_buffer.sizes().end());
    params.postop_.emplace_back(post_op);
  };

  int post_op_buffer_index = 0;
  for (const long &post_op_id : post_op_ids) {
    auto it = post_op_type_map.find(post_op_id);
    if (it != post_op_type_map.end()) {
      post_op_type_t op_type = it->second;
      if (post_op_id == BINARY_POST_OP::MUL ||
          post_op_id == BINARY_POST_OP::ADD) {
        binary_post_op(op_type, post_op_buffers[post_op_buffer_index++]);
      } else {
        unary_post_op(op_type);
      }
    }
  }
}

inline torch::stable::Tensor
get_contiguous_view(const torch::stable::Tensor &tensor) {
  auto stride = tensor.strides();
  auto sizes = tensor.sizes();
  std::vector<int64_t> size_vec(sizes.begin(), sizes.end());
  bool is_zero =
      std::any_of(stride.begin(), stride.end(), [](auto s) { return s == 0; });
  if (!tensor.is_contiguous() || is_zero) {
    auto new_tensor = torch::stable::contiguous(tensor);
    ZENTORCH_LOG(INFO)
        << "Tensor is not contiguous. Converting the tensor to a "
           "contiguous format in "
        << __FILE__ << ": " << __LINE__ << " in " << __FUNCTION__;
    return torch::stable::view(new_tensor, size_vec);
  }
  return torch::stable::view(tensor, size_vec);
}

// True if the tensor is contiguous (row-major, no gaps, no broadcast), decided
// from sizes and strides only. This avoids the tensor.is_contiguous() call.
// Like PyTorch, the stride of a size-1 dim is ignored and an empty tensor is
// contiguous; a stride of 0 on a dim with size > 1 (expanded) is not.
inline bool is_contiguous_by_strides(const torch::stable::Tensor &tensor) {
  const auto sizes = tensor.sizes();
  const auto strides = tensor.strides();
  int64_t expected_stride = 1;
  for (int64_t dim = tensor.dim() - 1; dim >= 0; --dim) {
    if (sizes[dim] == 0) {
      return true;
    }
    if (sizes[dim] != 1) {
      if (strides[dim] != expected_stride) {
        return false;
      }
      expected_stride *= sizes[dim];
    }
  }
  return true;
}

// Runs regardless of ZENTORCH_ENABLE_CHECKS. The tests match the message.
inline void check_contiguous(const torch::stable::Tensor &tensor,
                             std::string_view zentorch_op_name,
                             std::string_view name = "input") {
  ZENTORCH_CHECK(is_contiguous_by_strides(tensor), zentorch_op_name, ": ", name,
                 " must be contiguous, got sizes [",
                 c10::Join(", ", tensor.sizes()), "] and strides [",
                 c10::Join(", ", tensor.strides()), "]");
}

// Sizes and strides of a 2-d [N, K] (nn.Linear layout) weight read as the
// [K, N] right-hand side of input @ weight^T. No data is copied.
struct LinearWeightKN {
  std::array<int64_t, 2> sizes;
  std::array<int64_t, 2> strides;
};

inline LinearWeightKN
get_linear_weight_kn(const torch::stable::Tensor &weight) {
  return {{weight.size(1), weight.size(0)},
          {weight.stride(1), weight.stride(0)}};
}

inline std::vector<int64_t>
get_matmul_output_sizes(const torch::stable::Tensor &tensor1, const int64_t n) {
  auto tensor1_size = tensor1.sizes();
  std::vector<int64_t> output_size(tensor1_size.begin(),
                                   tensor1_size.end() - 1);
  output_size.push_back(n);
  return output_size;
}

// this function returns the output size for matrix multiplication of two
// tensors - tensor1 @ tensor2, where tensor2 is laid out as [.., K, N]. Its
// remaining linear user is WOQ linear, whose packed weight is [K, N]. If
// tensor2 is packed on the last dim it will support the unpacking the size of
// last dim of tensor2
inline std::vector<int64_t>
get_matmul_and_linear_output_sizes(const torch::stable::Tensor &tensor1,
                                   const torch::stable::Tensor &tensor2,
                                   const int64_t unpacking_ratio = 1) {
  return get_matmul_output_sizes(tensor1, tensor2.size(tensor2.dim() - 1) *
                                              unpacking_ratio);
}

// mat2 is multiplied as a [.., k, n] matrix, whatever its own layout is.
inline void check_valid_sizes_for_matmul(
    const torch::stable::Tensor &mat1, const torch::stable::Tensor &mat2,
    const int64_t k, const int64_t n, const torch::stable::Tensor &bias,
    const torch::stable::Tensor &result,
    const std::vector<torch::stable::Tensor> &post_op_buffers) {

  // The flow of this check is as follows:
  // -> Generic dim check for the mat1 and mat2. The functionality of aten::mv
  //    is covered here.
  // -> Next the result shape is checked to be compatible with the matrix
  //    multiplication shape. This is done at the second stage as rest of the
  //    tensors can be optional, and irrespective of the other tensors, the
  //    matrix multiplication of mat1 and mat2 will happen.
  // -> Bias being optional in the addmm variants, needs to be checked if it is
  //    a defined tensor or not, and based on that shape of bias is checked.
  //    Here, only 1-D bias case is checked, as bias if 2-D or 3-D will be
  //    passed as post op and checked in the post op checks.
  // -> Based on the post op buffer vector size, the shapes of all the post ops
  //    are determined. Again here, all the post op buffers must be of the same
  //    shape as the matmul product shape or result tensor shape.

  const int mat1_dim = mat1.dim();
  const int mat2_dim = mat2.dim();

  ZENTORCH_CHECK(
      // dimensionality check for batched matrix multiplication
      ((mat1_dim == 3 && mat2_dim == 3) ||
       // dimensionality check for matrix multiplication
       (mat1_dim == 2 && mat2_dim == 2)),
      "unsupported dims for mat1 and mat2");

  // Array access is faster than .size(n)
  const auto mat1_sizes = mat1.sizes();
  const auto mat2_sizes = mat2.sizes();

  // matmul shape compatibility check
  // Eg:
  // If mat1_sizes was (2, 5, 6) and mat2_sizes was (2, 6, 5)
  // Then the mat1_dim equals 3 in value
  // mat1_dim - 1 would point to the last dimension in both the sizes vector.
  // So, mat1_sizes[mat1_dim - 1] == mat2_sizes[mat1_dim - 2]
  //                6             ==            6
  // pass

  // If mat1_sizes was (2, 5, 6) and mat2_sizes was (2, 5, 6)
  // Then the mat1_dim equals 3 in value
  // mat1_dim - 1 would point to the last dimension in both the sizes vector.
  // So, mat1_sizes[mat1_dim - 1] == mat2_sizes[mat1_dim - 2]
  //                6             ==            5
  // fail

  if (mat1_dim == 3) {
    ZENTORCH_CHECK(
        mat1_sizes[0] == mat2_sizes[0],
        "Tensor shapes incompatible for batch matrix multiplication");
  }

  ZENTORCH_CHECK(mat1_sizes[mat1_dim - 1] == k,
                 "Tensor shapes incompatible for matrix multiplication");

  ZENTORCH_CHECK(result.dim() == mat1_dim,
                 "unsupported dims for mat1, mat2 and "
                 "result buffer");

  const bool is_bias_defined = bias.defined() && bias.numel() != 0;
  if (is_bias_defined) {
    if (bias.dim() != 1) {
      ZENTORCH_CHECK(false, "unsupported dimensions for input/bias/self");
    }
    const auto bias_sizes = bias.sizes();
    if (mat1_dim == 2) {
      ZENTORCH_CHECK(bias_sizes[0] == n,
                     "input/bias/self shape is incompatible for addition with "
                     "matrix multiplication product (",
                     mat1_sizes[0], "x", mat1_sizes[1], " @ ", k, "x", n,
                     " != ", mat1_sizes[0], "x", bias_sizes[0], ")");
    } else if (mat1_dim == 3) {
      ZENTORCH_CHECK(bias_sizes[0] == n,
                     "input/bias/self shape is incompatible for addition with "
                     "matrix multiplication product (",
                     mat1_sizes[0], "x", mat1_sizes[1], "x", mat1_sizes[2],
                     " @ ", mat2_sizes[0], "x", mat2_sizes[1], "x",
                     mat2_sizes[2], " != ", mat1_sizes[0], "x", mat1_sizes[1],
                     "x", bias_sizes[0], ")");
    }
  }

  if (post_op_buffers.empty()) {
    ZENTORCH_LOG(INFO) << "Post Op buffers are not present!\n";
    return;
  }
  bool are_postops_dim_compatible = true;
  bool are_postops_shape_compatible = true;

  for (const torch::stable::Tensor &buffer : post_op_buffers) {
    are_postops_dim_compatible =
        are_postops_dim_compatible && (buffer.dim() == mat1_dim);
    are_postops_shape_compatible =
        are_postops_shape_compatible &&
        (std::vector<int64_t>(buffer.sizes().begin(), buffer.sizes().end()) ==
         std::vector<int64_t>(result.sizes().begin(), result.sizes().end()));
  }

  ZENTORCH_CHECK(are_postops_dim_compatible,
                 "unsupported dims for mat1, mat2 and "
                 "post op buffers");
  ZENTORCH_CHECK(are_postops_shape_compatible,
                 "unsupported shapes for mat1, mat2 and "
                 "post op buffers");
}

inline void check_valid_dtypes_for_matmul(
    const torch::stable::Tensor &mat1, const torch::stable::Tensor &mat2,
    const torch::stable::Tensor &bias, const torch::stable::Tensor &result,
    const std::vector<torch::stable::Tensor> &post_op_buffers) {

  // The flow of this check is as follows:
  // -> The individual datatypes of the tensors are inferred.
  // -> Bias being optional in the addmm variants, needs to be checked if it is
  //    a defined tensor or not.
  // -> The tensors which are inputs to the actual matmul call are confirmed
  //    to be either of datatype float32, bfloat16 or float16, but not a
  //    combination.
  // -> The previous check is combined with the check of the
  //    destination (result) buffer.
  // -> If the dataype is bfloat16 or float16, the machine capability is
  //    checked.
  // -> Based on the post op buffer vector size, the dtypes of all the post ops
  //    are determined. Again here, all the post op buffers must be of the same
  //    dtype as the matmul parameters, either float32, bfloat16 or float16,
  //    not a combination.

  const bool is_bias_defined = bias.defined() && bias.numel() != 0;
  const bool is_mat1_fp32 = (mat1.scalar_type() == c10::ScalarType::Float);
  const bool is_mat1_bf16 = (mat1.scalar_type() == c10::ScalarType::BFloat16);
  const bool is_mat1_fp16 = (mat1.scalar_type() == c10::ScalarType::Half);
  const bool is_mat2_fp32 = (mat2.scalar_type() == c10::ScalarType::Float);
  const bool is_mat2_bf16 = (mat2.scalar_type() == c10::ScalarType::BFloat16);
  const bool is_mat2_fp16 = (mat2.scalar_type() == c10::ScalarType::Half);
  const bool is_result_fp32 = (result.scalar_type() == c10::ScalarType::Float);
  const bool is_result_bf16 =
      (result.scalar_type() == c10::ScalarType::BFloat16);
  const bool is_result_fp16 = (result.scalar_type() == c10::ScalarType::Half);
  bool is_bias_fp32, is_bias_bf16, is_bias_fp16;

  if (is_bias_defined) {
    is_bias_fp32 = (bias.scalar_type() == c10::ScalarType::Float);
    is_bias_bf16 = (bias.scalar_type() == c10::ScalarType::BFloat16);
    is_bias_fp16 = (bias.scalar_type() == c10::ScalarType::Half);
  }

  const bool are_params_fp32 =
      is_bias_defined
          ? (is_mat1_fp32 && is_mat2_fp32 && is_bias_fp32 && is_result_fp32)
          : (is_mat1_fp32 && is_mat2_fp32 && is_result_fp32);
  const bool are_params_bf16 =
      is_bias_defined
          ? (is_mat1_bf16 && is_mat2_bf16 && is_bias_bf16 && is_result_bf16)
          : (is_mat1_bf16 && is_mat2_bf16 && is_result_bf16);
  const bool are_params_fp16 =
      is_bias_defined
          ? (is_mat1_fp16 && is_mat2_fp16 && is_bias_fp16 && is_result_fp16)
          : (is_mat1_fp16 && is_mat2_fp16 && is_result_fp16);

  ZENTORCH_CHECK((are_params_fp32 ^ are_params_bf16 ^ are_params_fp16) &&
                     !(are_params_fp32 && are_params_bf16 && are_params_fp16),
                 "zentorch_matmul only supports Float32, BFloat16 and Float16");

  if (are_params_bf16) {
    ZENTORCH_CHECK(zentorch::zendnn_bf16_device_check(),
                   "zentorch_matmul bf16 path needs the cpu support "
                   "avx512bf16");
  }

  if (are_params_fp16) {
    ZENTORCH_CHECK(zentorch::zendnn_fp16_device_check(),
                   "zentorch_matmul fp16 path needs the cpu support "
                   "avx512fp16");
  }

  if (post_op_buffers.empty()) {
    ZENTORCH_LOG(INFO) << "Post Op buffers are not present!\n";
    return;
  }
  bool are_postops_fp32 = true;
  bool are_postops_bf16 = true;
  bool are_postops_fp16 = true;

  for (const torch::stable::Tensor &buffer : post_op_buffers) {
    are_postops_fp32 =
        are_postops_fp32 && (buffer.scalar_type() == c10::ScalarType::Float);
    are_postops_bf16 =
        are_postops_bf16 && (buffer.scalar_type() == c10::ScalarType::BFloat16);
    are_postops_fp16 =
        are_postops_fp16 && (buffer.scalar_type() == c10::ScalarType::Half);
  }

  if (are_params_fp32 && !are_params_bf16 && !are_params_fp16) {
    ZENTORCH_CHECK((are_postops_fp32 && !are_postops_bf16 && !are_postops_fp16),
                   "zentorch_matmul only supports Float32 post ops "
                   "when input matrix is Float32");
  } else if (are_params_bf16 && !are_params_fp32 && !are_params_fp16) {
    ZENTORCH_CHECK((are_postops_bf16 && !are_postops_fp32 && !are_postops_fp16),
                   "zentorch_matmul only supports BFloat16 post ops "
                   "when input matrix is BFloat16");
  } else if (are_params_fp16 && !are_params_fp32 && !are_params_bf16) {
    ZENTORCH_CHECK((are_postops_fp16 && !are_postops_fp32 && !are_postops_bf16),
                   "zentorch_matmul only supports Float16 post ops "
                   "when input matrix is Float16");
  } else {
    ZENTORCH_CHECK(false, "zentorch_matmul only supports Float, BFloat16 and"
                          "Float16 parameters and postops");
  }
}

inline void check_valid_dtypes_for_quantized_matmul(
    const torch::stable::Tensor &bias, const torch::stable::Tensor &input,
    const torch::stable::Tensor &weight, const torch::stable::Tensor &result,
    const torch::stable::Tensor &input_scales,
    const torch::stable::Tensor &input_zero_points,
    const torch::stable::Tensor &weight_scales,
    const torch::stable::Tensor &weight_zero_points,
    const torch::stable::Tensor &output_scales,
    const torch::stable::Tensor &output_zero_points,
    const std::vector<torch::stable::Tensor> &post_op_buffers) {
  // fp32 and bf16 inputs are supported by quantizing it to int8(s8) or
  // uint8(u8).
  const bool is_input_fp32 = (input.scalar_type() == c10::kFloat);
  const bool is_input_bf16 = (input.scalar_type() == c10::kBFloat16);
  // ZenDNN matmul's quantized kernel only supports u8 & s8 dtype for quantized
  // input.
  const bool is_input_u8 = (input.scalar_type() == c10::kByte);
  const bool is_input_s8 = (input.scalar_type() == c10::kChar);

  // ZenDNN matmul's quantized kernel only supports s8 dtype for quantized
  // weight.
  const bool is_weight_s8 = (weight.scalar_type() == c10::kChar);

  // ZenDNN matmul's quantized kernel only supports u8, s8, fp32 and bf16
  // dtypes for result.
  const bool is_result_u8 = (result.scalar_type() == c10::kByte);
  const bool is_result_s8 = (result.scalar_type() == c10::kChar);
  const bool is_result_fp32 = (result.scalar_type() == c10::kFloat);
  const bool is_result_bf16 = (result.scalar_type() == c10::kBFloat16);

  const bool is_input_dtype_valid =
      (is_input_fp32 || is_input_bf16 || is_input_u8 || is_input_s8);
  const bool is_result_dtype_valid =
      (is_result_fp32 || is_result_bf16 || is_result_u8 || is_result_s8);

  ZENTORCH_CHECK(is_input_dtype_valid,
                 "unsupported dtype for input tensor, "
                 "only float32/bfloat16/uint8/int8 is supported");

  ZENTORCH_CHECK(is_weight_s8,
                 "unsupported dtype for weight tensor, only int8 is supported");
  ZENTORCH_CHECK(is_result_dtype_valid,
                 "unsupported dtype for result tensor, "
                 "only float32/bfloat16/uint8/int8 is supported");

  if (bias.defined()) {
    // zentorch_qlinear op only supports fp32 and bf16 bias.
    ZENTORCH_CHECK((bias.scalar_type() == c10::kFloat ||
                    bias.scalar_type() == c10::kBFloat16),
                   "unsupported dtype for bias tensor, only float32 or "
                   "bfloat16 is supported");
  }
  // Torch dtype checks specfic for quantized matmul.
  ZENTORCH_CHECK(input_scales.scalar_type() == c10::kFloat,
                 "unsupported dtype for input_scales, only float32 "
                 "is supported");
  if (input_zero_points.defined()) {
    ZENTORCH_CHECK(
        (input_zero_points.scalar_type() == c10::kInt),
        "unsupported dtype for input_zero_points, only int32 supported");
  }
  ZENTORCH_CHECK(weight_scales.scalar_type() == c10::kFloat,
                 "unsupported dtype for weight_scales, only float32 "
                 "is supported");
  if (weight_zero_points.defined()) {
    ZENTORCH_CHECK(
        weight_zero_points.scalar_type() == c10::kInt,
        "unsupported dtype for weight_zero_points, only int32 is supported");
  }
  if (output_scales.defined()) {
    ZENTORCH_CHECK(output_scales.scalar_type() == c10::kFloat,
                   "unsupported dtype for output_scales, only float32 "
                   "is supported");
    if (output_zero_points.defined()) {
      ZENTORCH_CHECK((output_zero_points.scalar_type() == c10::kInt),
                     "unsupported dtype for output_zero_points, only int32 "
                     "is supported");

      ZENTORCH_CHECK(
          (result.scalar_type() == c10::kByte),
          "unsupported dtype for result tensor when output_zero_points"
          "are defined, uint8 are supported dtype");
    } else {
      ZENTORCH_CHECK(
          (result.scalar_type() == c10::kChar),
          "unsupported dtype for result tensor when output_zero_points"
          "are not defined while output_scales are defined,"
          "int8 are supported dtype");
    }
  } else {
    ZENTORCH_CHECK((result.scalar_type() == c10::kFloat ||
                    result.scalar_type() == c10::kBFloat16),
                   "unsupported dtype for result tensor, only float32/bfloat16 "
                   "is supported when output_scales are not defined");
  }
  if (post_op_buffers.size() != 0) {
    bool are_postops_fp32 = true;
    bool are_postops_bf16 = true;

    for (const torch::stable::Tensor &buffer : post_op_buffers) {
      are_postops_fp32 =
          are_postops_fp32 && (buffer.scalar_type() == c10::ScalarType::Float);
      are_postops_bf16 = are_postops_bf16 &&
                         (buffer.scalar_type() == c10::ScalarType::BFloat16);
    }
    ZENTORCH_CHECK((are_postops_fp32 || are_postops_bf16),
                   "unsupported dtype for post_ops, only float32/bfloat16 "
                   "is supported");
  } else {
    ZENTORCH_LOG(INFO) << "Post Op buffers are not present!\n";
  }
}

inline void check_valid_sizes_for_quantized_linear(
    const torch::stable::Tensor &bias, const torch::stable::Tensor &input,
    const torch::stable::Tensor &weight, const torch::stable::Tensor &result,
    const torch::stable::Tensor &input_scales,
    const torch::stable::Tensor &input_zero_points,
    const torch::stable::Tensor &weight_scales,
    const torch::stable::Tensor &weight_zero_points,
    const torch::stable::Tensor &output_scales,
    const torch::stable::Tensor &output_zero_points,
    const std::vector<torch::stable::Tensor> &post_op_buffers) {
  check_valid_sizes_for_matmul(input, weight, weight.size(1) /* k */,
                               weight.size(0) /* n */, bias, result,
                               post_op_buffers);

  // Size checks specfic for quantized matmul.
  // Per-tensor config check.
  // Per-tensor scales are represented as 1-dimensional tensors, while
  // zero_points may be either scalar (0-dimensional) or 1-dimensional.
  ZENTORCH_CHECK((input_scales.dim() == 1),
                 "unsupported dims for input_scales with respect to "
                 "input tensor");
  if (input_zero_points.defined()) {
    ZENTORCH_CHECK(
        (input_zero_points.dim() == 0 || input_zero_points.dim() == 1),
        "only scalar and 1-d input_zero_points are supported");
    ZENTORCH_CHECK((input_zero_points.numel() == 1),
                   "only supporting per-tensor quantization for input");
  }

  ZENTORCH_CHECK((input_scales.numel() == 1),
                 "unsupported number of elements for input_scales "
                 "with respect to input tensor");

  // Per-tensor/channel config check.
  ZENTORCH_CHECK((weight_scales.dim() == 1),
                 "unsupported dims for weight_scales with respect "
                 "to weight tensor");
  ZENTORCH_CHECK(
      (weight_scales.numel() == 1) || (weight_scales.numel() == weight.size(0)),
      "unsupported number of elements for weight_scales with respect "
      "to weight tensor");
  if (weight_zero_points.defined()) {
    ZENTORCH_CHECK(
        (weight_zero_points.dim() == 0 || weight_zero_points.dim() == 1),
        "only scalar and 1-d weight_zero_points are supported");
    ZENTORCH_CHECK(
        (weight_zero_points.numel() == 1) ||
            (weight_zero_points.numel() == weight.size(0)),
        "only supporting per-tensor and per-channel quantization for weight");
  }
  if (output_scales.defined() && output_zero_points.defined()) {
    ZENTORCH_CHECK((output_scales.dim() == 1),
                   "unsupported dims for output_scales with respect "
                   "to output tensor");
    ZENTORCH_CHECK(
        (output_zero_points.dim() == 0 || output_zero_points.dim() == 1),
        "unsupported dims for output_zero_points with respect "
        "to output tensor");

    ZENTORCH_CHECK(
        (output_scales.numel() == 1),
        "unsupported number of elements for output_scales with respect "
        "to output tensor");
    ZENTORCH_CHECK(
        (output_zero_points.numel() == 1),
        "unsupported number of elements for output_zero_points with respect "
        "to output tensor");
  }

  if (post_op_buffers.size() != 0) {
    bool are_postops_dim_compatible = true;
    bool are_postops_shape_compatible = true;

    for (const torch::stable::Tensor &buffer : post_op_buffers) {
      are_postops_dim_compatible =
          are_postops_dim_compatible && (buffer.dim() == input.dim());
      are_postops_shape_compatible =
          are_postops_shape_compatible &&
          (std::vector<int64_t>(buffer.sizes().begin(), buffer.sizes().end()) ==
           get_matmul_output_sizes(input, weight.size(0)));
    }

    ZENTORCH_CHECK(are_postops_dim_compatible,
                   "unsupported dims for post op buffers for input and weight");
    ZENTORCH_CHECK(
        are_postops_shape_compatible,
        "unsupported shapes for post op buffers for input and weight");
  } else {
    ZENTORCH_LOG(INFO) << "Post Op buffers are not present!\n";
  }
}

// TODO
// Check if this and the is_transposed function can be merged into one
inline bool is_zendnn_optimized_format(const at::Tensor &t) {
  const auto sizes = t.sizes();
  const auto strides = t.strides();

  bool is_sorted =
      std::is_sorted(strides.begin(), strides.end(), std::greater<int64_t>());
  bool is_zero = std::any_of(strides.begin(), strides.end(),
                             [](auto s) { return s == 0; });
  if (!is_zero && is_sorted) {
    return true;
  }

  // check for transposed tensors
  if (t.dim() == 2) {
    return strides[0] == 1 && strides[1] == sizes[0];
  } else {
    // dim = 3
    return strides[0] == sizes[1] * sizes[2] && strides[1] == 1 &&
           strides[2] == sizes[1];
  }
}

// this function returns the 2-d size for n-d inp_tensor,
// also if inp_tensor is packed on the last dim it will
// support the unpacking the size of last dim of inp_tensor
inline std::vector<int64_t>
get_2d_size_for_tensor(const torch::stable::Tensor &inp_tensor,
                       const int64_t unpacking_ratio = 1) {
  const int64_t dim = inp_tensor.dim();
  std::vector<int64_t> output_size(2);

  output_size[0] = inp_tensor.numel() / inp_tensor.size(dim - 1);
  output_size[1] = inp_tensor.size(dim - 1) * unpacking_ratio;
  return output_size;
}

// Returns tensor as a 2-d row-major view. A tensor that is already 2-d with
// strides {size(1), 1} is returned as is, skipping torch::stable::view, which
// is a boxed dispatcher call. The kernels read stride(0) as the leading
// dimension.
inline torch::stable::Tensor get_2d_view(const torch::stable::Tensor &tensor) {
  if (tensor.dim() == 2) {
    const auto sizes = tensor.sizes();
    const auto strides = tensor.strides();
    if (strides[1] == 1 && strides[0] == sizes[1]) {
      return tensor;
    }
  }
  return torch::stable::view(tensor, get_2d_size_for_tensor(tensor));
}

// this function returns the output stride for matrix multiplication of two
// tensors - tensor1 @ tensor2 and also it returns the output stride for
// linear operation of these two tensors
inline std::vector<int64_t>
get_matmul_and_linear_output_strides(const std::vector<int64_t> &output_size) {
  int output_size_sz = output_size.size();
  std::vector<int64_t> output_strides;
  int64_t mul = 1;
  for (int cnt = 0; cnt < output_size_sz; cnt++) {
    if (cnt > 0) {
      mul *= output_size[output_size_sz - cnt];
    }
    output_strides.emplace_back(mul);
  }
  std::reverse(output_strides.begin(), output_strides.end());
  return output_strides;
}

inline torch::stable::Tensor
create_linear_and_matmul_output_tensor(const torch::stable::Tensor &input,
                                       const torch::stable::Tensor &weight) {
  auto output_size = get_matmul_and_linear_output_sizes(input, weight);
  return torch::stable::new_empty(input, output_size);
}

// Validates a caller-supplied `out` tensor for the linear/matmul `.out`
// variants against the expected shape and contiguity, guarding the downstream
// `out.view(...)` reshape. The Inductor lowering already allocates a contiguous
// `out`, but this covers other callers (eager, export) where that isn't
// guaranteed. Gated behind ZENTORCH_ENABLE_CHECKS.
inline void check_matmul_out_tensor(const torch::stable::Tensor &input,
                                    const int64_t n,
                                    const torch::stable::Tensor &out) {
  const bool enable_checks = static_cast<bool>(
      EnvReader::getEnvVariableAsInt("ZENTORCH_ENABLE_CHECKS"));
  if (!enable_checks)
    return;
  ZENTORCH_CHECK(out.defined(),
                 "'out' tensor in the linear out variant must be defined");
  const auto expected_sizes = get_matmul_output_sizes(input, n);
  const auto out_sizes =
      std::vector<int64_t>(out.sizes().begin(), out.sizes().end());
  ZENTORCH_CHECK(out_sizes == expected_sizes,
                 "unsupported shape for 'out' tensor in the linear out "
                 "variant, expected ",
                 c10::IntArrayRef(expected_sizes), " but got ",
                 c10::IntArrayRef(out_sizes));
  ZENTORCH_CHECK(out.is_contiguous(),
                 "'out' tensor in the linear out variant must be contiguous");
}

// TODO
// Check if this and the is_zendnn_optimized_format function can be merged into
// one
inline bool
is_transposed(const torch::headeronly::IntHeaderOnlyArrayRef sizes,
              const torch::headeronly::IntHeaderOnlyArrayRef strides) {
  // check for transposed tensors
  if (sizes.size() == 2) {
    return strides[0] == 1 && strides[1] >= sizes[0];
  } else {
    // dim = 3
    return strides[0] >= sizes[1] * sizes[2] && strides[1] == 1 &&
           strides[2] >= sizes[1];
  }
}

inline bool is_transposed(const torch::stable::Tensor &t) {
  return is_transposed(t.sizes(), t.strides());
}

inline bool is_stride_valid(const torch::stable::Tensor &t) {
  const auto sizes = t.sizes();
  const auto strides = t.strides();
  if (t.dim() == 2) {
    return true;
  } else if (t.dim() == 3 && strides[0] >= sizes[1] * sizes[2]) {
    return true;
  }
  return false;
}

inline bool validate_zendnnl_direct_kernel_usage(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const int64_t k, const int64_t n, const torch::stable::Tensor &bias,
    const torch::stable::Tensor &result,
    const std::vector<torch::stable::Tensor> &post_op_buffers) {

  auto is_dtype_supported = [](const torch::stable::Tensor &x) {
    return ((x.scalar_type() == c10::ScalarType::Float) ||
            (x.scalar_type() == c10::ScalarType::BFloat16) ||
            (x.scalar_type() == c10::ScalarType::Half));
  };

  const bool bias_defined = bias.defined() && bias.numel() != 0;
  const bool are_tensor_dtypes_valid =
      is_dtype_supported(input) && is_dtype_supported(weight) &&
      ((bias_defined && is_dtype_supported(bias)) || !bias_defined) &&
      is_dtype_supported(result);

  if (!are_tensor_dtypes_valid) {
    return false;
  }

  check_valid_dtypes_for_matmul(input, weight, bias, result, post_op_buffers);

  // By the time the control comes to this function, we are working with tensors
  // that are of 2d or 3d shape and all the tensors are of same shape. So,
  // creating check with only one of the tensors should suffice for all the
  // validations.
  const bool are_tensors_compatible_for_matmul =
      input.dim() == weight.dim() && input.dim() == result.dim();

  // Bias is optional and can be of 1d when weight is 2d, or 3d when weight is
  // 3d.
  const bool is_bias_compatible_for_matmul =
      bias_defined ? (weight.dim() == 2 ? bias.dim() == 1 : bias.dim() == 3)
                   : true;

  if (!(are_tensors_compatible_for_matmul && is_bias_compatible_for_matmul)) {
    return false;
  }

  check_valid_sizes_for_matmul(input, weight, k, n, bias, result,
                               post_op_buffers);

  return true;
}

// weight_sizes and weight_strides describe weight as the [.., K, N] right-hand
// side of the matmul.
inline void zendnnl_direct_kernel(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::headeronly::IntHeaderOnlyArrayRef weight_sizes,
    const torch::headeronly::IntHeaderOnlyArrayRef weight_strides,
    const torch::stable::Tensor &bias, const torch::stable::Tensor &result,
    const float &alpha, const std::vector<int64_t> &post_op_ids,
    const std::vector<torch::stable::Tensor> &post_op_buffers,
    const bool is_weight_const, const bool is_weight_prepacked,
    const std::string &zentorch_op_name,
    std::optional<std::reference_wrapper<
        zendnnl::lowoha::matmul::matmul_quantization_params_t>>
        quantization_params = std::nullopt) {

  torch::stable::Tensor input_ =
      is_stride_valid(input) ? input : get_contiguous_view(input);
  // The contiguous copy has its own sizes and strides, so it is only correct
  // when weight_sizes and weight_strides are the weight's own layout.
  const bool is_weight_stride_valid = is_stride_valid(weight);
  ZENTORCH_CHECK(is_weight_stride_valid ||
                     (weight_sizes.equals(weight.sizes()) &&
                      weight_strides.equals(weight.strides())),
                 "a weight that needs a contiguous copy must be passed with "
                 "its own sizes and strides");
  torch::stable::Tensor weight_ =
      is_weight_stride_valid ? weight : get_contiguous_view(weight);
  const auto sizesB = is_weight_stride_valid ? weight_sizes : weight_.sizes();
  const auto stridesB =
      is_weight_stride_valid ? weight_strides : weight_.strides();

  // By the time the control comes to this function, we are working with tensors
  // that are of 2d or 3d shape and all the tensors are of same shape. So,
  // creating check with only one of the tensors should suffice for all the
  // validations.

  bool is_matmul_2d = input_.dim() == 2;

  bool transA = is_transposed(input_);
  bool transB = is_transposed(sizesB, stridesB);
  int batch_A = is_matmul_2d ? 1 : input_.size(0);
  int batch_B = is_matmul_2d ? 1 : sizesB[0];
  int M = is_matmul_2d ? input_.size(0) : input_.size(1);
  int K = is_matmul_2d ? input_.size(1) : input_.size(2);
  int N = is_matmul_2d ? sizesB[1] : sizesB[2];

  // matmul_direct takes a single leading dimension (ldb) for the weight, so the
  // other dimension must have unit stride. transB already implies a unit
  // stride along K; otherwise N must have it.
  ZENTORCH_CHECK(transB || N == 1 || stridesB[is_matmul_2d ? 1 : 2] == 1,
                 "zendnnl direct kernel requires the weight to have a "
                 "unit-stride dimension, got strides [",
                 c10::Join(", ", stridesB), "]");

  auto stridesA = input_.strides();
  auto stridesC = result.strides();
  int lda, ldb, ldc;

  if (transA) {
    lda = is_matmul_2d ? stridesA[1] : stridesA[2];
  } else {
    lda = is_matmul_2d ? stridesA[0] : stridesA[1];
  }

  if (transB) {
    ldb = is_matmul_2d ? stridesB[1] : stridesB[2];
  } else {
    ldb = is_matmul_2d ? stridesB[0] : stridesB[1];
  }

  ldc = is_matmul_2d ? stridesC[0] : stridesC[1];

  void *input_ptr = input_.data_ptr();
  void *weight_ptr = weight_.data_ptr();
  void *bias_ptr =
      (bias.defined() && bias.numel() != 0) ? bias.data_ptr() : nullptr;
  void *result_ptr = result.data_ptr();

  zendnnl::lowoha::matmul::matmul_data_types matmul_dtype;
  matmul_dtype.src = get_zendnnl_dtype(input);
  matmul_dtype.wei = get_zendnnl_dtype(weight);
  matmul_dtype.bias = (bias.defined() && bias.numel() != 0)
                          ? get_zendnnl_dtype(bias)
                          : data_type_t::none;
  matmul_dtype.dst = get_zendnnl_dtype(result);

  matmul_dtype.compute = data_type_t::none;

  zendnnl::lowoha::matmul::matmul_params params;
  params.dtypes = matmul_dtype;
  if (is_weight_prepacked) {
    params.mem_format_b = 'r';
  }
  if (quantization_params.has_value()) {
    zendnnl::lowoha::matmul::matmul_quantization_params_t &quant_params_ref =
        quantization_params->get();
    params.quant_params = quant_params_ref;
  }

  matmul_post_ops(params, result, post_op_ids, post_op_buffers);

  zendnnl::lowoha::matmul::matmul_batch_params_t batch_params;
  batch_params.Batch_A = batch_A;
  batch_params.Batch_B = batch_B;

  params.plugin_op = zentorch_op_name;

  // A rejected call leaves result unwritten, so fail rather than return it.
  const status_t status = zendnnl::lowoha::matmul::matmul_direct(
      'r' /* layout: row-major */, transA, transB, M, N, K, alpha, input_ptr,
      lda, weight_ptr, ldb, bias_ptr, 0.0f /* beta */, result_ptr, ldc,
      is_weight_const, batch_params, params);
  ZENTORCH_CHECK(status == status_t::success, zentorch_op_name,
                 ": matmul_direct failed with status ",
                 static_cast<int>(status), " (M=", M, ", K=", K, ", N=", N,
                 "); the ZenDNN log has the reason");
}

inline void set_matmul_context_attributes(
    matmul_context_t &matmul_context, tensor_t &weights,
    const std::vector<int64_t> &post_op_ids, const float &alpha,
    std::optional<std::reference_wrapper<tensor_t>> bias_opt_ref =
        std::nullopt) {
  matmul_context.set_param("weights", weights);
  matmul_context.set_alpha(alpha);

  if (bias_opt_ref.has_value()) {
    tensor_t &bias = bias_opt_ref->get();
    matmul_context.set_param("bias", bias);
  }

  for (const long &post_op_id : post_op_ids) {
    auto it = post_op_type_map.find(post_op_id);
    if (it != post_op_type_map.end()) {
      post_op_type_t op_type = it->second;
      auto post_op = post_op_t{op_type};
      matmul_context.set_post_op(post_op);
    }
  }

  matmul_context.create();
  ZENTORCH_CHECK(matmul_context.check(), "matmul context creation failed.");
}

inline void set_matmul_operator_attributes(
    matmul_operator_t &matmul_operator, const matmul_context_t &matmul_context,
    tensor_t &input_tensor, tensor_t &output_tensor,
    const std::vector<int64_t> &post_op_ids,
    const std::vector<torch::stable::Tensor> &post_op_buffers,
    const std::string &matmul_operator_name) {

  matmul_operator.set_name(matmul_operator_name)
      .set_context(matmul_context)
      .create();

  ZENTORCH_CHECK(!matmul_operator.is_bad_object(), "operator ",
                 matmul_operator.get_name(), " creation failed.");

  matmul_operator.set_input("matmul_input", input_tensor)
      .set_output("matmul_output", output_tensor);

  int post_op_buffer_tracker = 0;
  int count_none_activations = 0;
  for (int op_id = 0; op_id < static_cast<int>(post_op_ids.size()); op_id++) {
    switch (post_op_ids[op_id]) {
    case BINARY_POST_OP::MUL: {
      tensor_t binary_tensor = tensor_t();
      std::string tensor_name =
          "binary_input" + std::to_string(op_id - count_none_activations);
      set_zendnnl_tensor_attributes(post_op_buffers[post_op_buffer_tracker++],
                                    binary_tensor, tensor_name);
      matmul_operator.set_input(
          matmul_context.get_post_op(op_id - count_none_activations)
              .binary_mul_params.tensor_name,
          binary_tensor);
      break;
    }
    case BINARY_POST_OP::ADD: {
      tensor_t binary_tensor = tensor_t();
      std::string tensor_name =
          "binary_input" + std::to_string(op_id - count_none_activations);
      set_zendnnl_tensor_attributes(post_op_buffers[post_op_buffer_tracker++],
                                    binary_tensor, tensor_name);
      matmul_operator.set_input(
          matmul_context.get_post_op(op_id - count_none_activations)
              .binary_add_params.tensor_name,
          binary_tensor);
      break;
    }
    case UNARY_POST_OP::POST_OP_NONE: {
      count_none_activations++;
      break;
    }
    default:
      break;
    }
  }
}

inline void create_zendnnl_quantized_tensor(const torch::stable::Tensor &tensor,
                                            tensor_t &z_tensor,
                                            std::string_view name) {
  if (tensor.dim() <= 1) {
    // The library's current implementation requires the tensors in the form
    // of 2d tensors. Hence the {1, numel} for the tensors is used.
    unsigned long tensor_numel = tensor.numel();
    set_zendnnl_tensor_attributes(tensor, z_tensor, name,
                                  false /* is_weight_prepacked */,
                                  {1, tensor_numel}, {tensor_numel, 1});
  } else {
    set_zendnnl_tensor_attributes(tensor, z_tensor, name);
  }
}

// Maps an activation string to a LowOHA gated activation. GatedActT is
// matmul_gated_act_t (matmul_direct) or grp_matmul_gated_act_t
// (group_matmul_direct); both enums have the same values.
// Supported: "none", "silu", "gelu", "gelu_tanh", "swigluoai".
// "gelu" and "gelu_tanh" both map to the same gelu_and_mul: ZenDNN applies
// exact-erf GELU on the AOCL epilogue and the int8 custom kernel, and a
// tanh-approx GELU on the bf16/f16 custom kernels (matches vLLM
// MoEActivation.GELU_TANH / Gemma-4).
template <typename GatedActT>
inline GatedActT map_activation_to_gated_act(std::string_view activation,
                                             std::string_view op_name) {
  if (activation.empty() || activation == "none")
    return GatedActT::none;
  if (activation == "silu")
    return GatedActT::silu_and_mul;
  if (activation == "gelu" || activation == "gelu_tanh")
    return GatedActT::gelu_and_mul;
  if (activation == "swigluoai")
    return GatedActT::swiglu_oai_mul;
  ZENTORCH_CHECK(false, std::string(op_name), ": unsupported activation '",
                 std::string(activation), "'");
  return GatedActT::none;
}

} // namespace zentorch
