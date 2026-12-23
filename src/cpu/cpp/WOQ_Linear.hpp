/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#pragma once

#include "Utils.hpp"
#include <optional>
#include <string>
#include <torch/csrc/stable/tensor.h>

namespace zentorch {

// The packed s4 weight holds eight int4 values per int32 along K.
inline constexpr int64_t kInt4PackedPerInt32 = 8;

template <UNARY_POST_OP fuse>
torch::stable::Tensor zentorch_woq_linear_unary(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const std::optional<torch::stable::Tensor> &bias, bool is_weight_prepacked,
    std::string zentorch_op_name);

template <UNARY_POST_OP fuse1, BINARY_POST_OP fuse2>
torch::stable::Tensor zentorch_woq_linear_unary_binary(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const torch::stable::Tensor &binary_input,
    const std::optional<torch::stable::Tensor> &bias, bool is_weight_prepacked,
    std::string zentorch_op_name);

template <BINARY_POST_OP fuse1, BINARY_POST_OP fuse2>
torch::stable::Tensor zentorch_woq_linear_binary_binary(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const torch::stable::Tensor &binary1_input,
    const torch::stable::Tensor &binary2_input,
    const std::optional<torch::stable::Tensor> &bias, bool is_weight_prepacked,
    std::string zentorch_op_name);

// `.out` variants: write the result into the caller-supplied `out` tensor
// instead of allocating. Registered directly for `zentorch_woq_linear*.out`
// and reused by the AOTI shims.
template <UNARY_POST_OP fuse>
void zentorch_woq_linear_unary_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const std::optional<torch::stable::Tensor> &bias, bool is_weight_prepacked,
    std::string zentorch_op_name, torch::stable::Tensor &out);

template <UNARY_POST_OP fuse1, BINARY_POST_OP fuse2>
void zentorch_woq_linear_unary_binary_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const torch::stable::Tensor &binary_input,
    const std::optional<torch::stable::Tensor> &bias, bool is_weight_prepacked,
    std::string zentorch_op_name, torch::stable::Tensor &out);

template <BINARY_POST_OP fuse1, BINARY_POST_OP fuse2>
void zentorch_woq_linear_binary_binary_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const torch::stable::Tensor &binary1_input,
    const torch::stable::Tensor &binary2_input,
    const std::optional<torch::stable::Tensor> &bias, bool is_weight_prepacked,
    std::string zentorch_op_name, torch::stable::Tensor &out);

torch::stable::Tensor
zentorch_woq_repack_weight(const torch::stable::Tensor &unpacked_weight);

} // namespace zentorch
