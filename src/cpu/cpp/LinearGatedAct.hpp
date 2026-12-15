/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <torch/csrc/stable/tensor.h>

namespace zentorch {

// Merged gate/up linear fused with its gated activation; returns [M, I].
torch::stable::Tensor zentorch_linear_gated_act(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const std::optional<torch::stable::Tensor> &weight_scales,
    const std::optional<torch::stable::Tensor> &input_scales,
    std::string_view activation, bool is_weight_prepacked,
    std::string zentorch_op_name);

// Out variant: writes into the caller-provided `out` (last, kwarg-only per the
// aten out convention) and returns nothing.
void zentorch_linear_gated_act_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const std::optional<torch::stable::Tensor> &weight_scales,
    const std::optional<torch::stable::Tensor> &input_scales,
    std::string_view activation, bool is_weight_prepacked,
    std::string zentorch_op_name, torch::stable::Tensor &out);

} // namespace zentorch
