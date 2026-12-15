/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#pragma once

#include <optional>
#include <string>

#include <torch/csrc/stable/tensor.h>

namespace zentorch {

// Fused-add RMS norm: normalizes `input` in place (Tensor(a!)) after adding
// `residual` into it, and writes the running residual back through `residual`
// (Tensor(b!)). Returns void. See RMS_norm.cpp for the full contract.
void zentorch_add_rms_norm_(torch::stable::Tensor &input,
                            const torch::stable::Tensor &weight,
                            torch::stable::Tensor &residual,
                            const double &epsilon,
                            const std::string &zentorch_op_name);

// RMS norm: returns the normalized output in a freshly allocated tensor.
// `input` is read-only (non-mutating; schema `Tensor input`), hence const ref.
torch::stable::Tensor zentorch_rms_norm(const torch::stable::Tensor &input,
                                        const torch::stable::Tensor &weight,
                                        const double &epsilon,
                                        const std::string &zentorch_op_name);

// Single-call rms_norm -> fused_add_rms_norm. See RMS_norm.cpp.
void zentorch_norm_add_norm_out(const torch::stable::Tensor &input,
                                const torch::stable::Tensor &weight,
                                const torch::stable::Tensor &weight_residual,
                                torch::stable::Tensor &residual,
                                const double &epsilon,
                                const std::string &zentorch_op_name,
                                torch::stable::Tensor &out);

// As above, with the result written over `input` (Tensor(a!)).
void zentorch_norm_add_norm_(torch::stable::Tensor &input,
                             const torch::stable::Tensor &weight,
                             const torch::stable::Tensor &weight_residual,
                             torch::stable::Tensor &residual,
                             const double &epsilon,
                             const std::string &zentorch_op_name);

// RMS norm of `input` written into `out`. output_dtype=int8 stores symmetric
// per-row int8 in `out` and one float32 scale per row in `scales`. See
// RMS_norm.cpp.
void zentorch_rms_norm_out(const torch::stable::Tensor &input,
                           const torch::stable::Tensor &weight,
                           const double &epsilon,
                           const std::optional<c10::ScalarType> &output_dtype,
                           const std::string &zentorch_op_name,
                           torch::stable::Tensor &out,
                           std::optional<torch::stable::Tensor> scales);

// As above for input + residual: `residual` (Tensor(b!)) receives the sum and
// `input` is only read.
void zentorch_add_rms_norm_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    torch::stable::Tensor &residual, const double &epsilon,
    const std::optional<c10::ScalarType> &output_dtype,
    const std::string &zentorch_op_name, torch::stable::Tensor &out,
    std::optional<torch::stable::Tensor> scales);

} // namespace zentorch
