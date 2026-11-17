/*****************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "../../../Utils.hpp"
#include "GdnStableOps.hpp"

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace zentorch {

namespace {

torch::stable::Tensor long_tensor_like(const torch::stable::Tensor &like,
                                       const std::vector<int64_t> &values) {
  torch::stable::Tensor t = torch::stable::new_empty(
      like, {static_cast<int64_t>(values.size())}, c10::ScalarType::Long);
  std::memcpy(t.mutable_data_ptr<int64_t>(), values.data(),
              values.size() * sizeof(int64_t));
  return t;
}

} // namespace

torch::stable::Tensor zentorch_gdn_causal_conv1d_update(
    const torch::stable::Tensor &x, torch::stable::Tensor &conv_state,
    const torch::stable::Tensor &weight,
    const std::optional<torch::stable::Tensor> &bias, std::string activation,
    const torch::stable::Tensor &conv_state_indices, int64_t null_block_id,
    int64_t pad_slot_id, std::string zentorch_op_name) {
  ZENTORCH_RECORD_SCOPE("zentorch::gdn_causal_conv1d_update");

  ZENTORCH_CHECK(x.dim() == 2 || x.dim() == 3,
                 "x must be 2-D (batch, dim) or 3-D (batch, dim, seqlen)");
  ZENTORCH_CHECK(weight.dim() == 2, "weight must be 2-D (dim, width)");
  ZENTORCH_CHECK(conv_state.dim() == 3,
                 "conv_state must be 3-D (num_cache_lines, dim, state_len)");

  const bool is_2d = (x.dim() == 2);
  const int64_t batch = x.size(0);
  const int64_t dim = x.size(1);

  const int64_t weight_dim = weight.size(0);
  const int64_t width = weight.size(1);
  const int64_t state_len = width - 1;

  ZENTORCH_CHECK(weight_dim == dim, "weight.size(0)=", weight_dim,
                 " must match dim=", dim);
  ZENTORCH_CHECK(width >= 2,
                 "weight width must be >= 2 (1-tap conv is degenerate and "
                 "unsupported); got ",
                 width);
  ZENTORCH_CHECK(conv_state.size(1) == dim,
                 "conv_state.size(1) must match dim=", dim);
  ZENTORCH_CHECK(conv_state.size(2) >= state_len,
                 "conv_state.size(2) must be >= width-1=", state_len);
  if (bias.has_value()) {
    ZENTORCH_CHECK(bias->dim() == 1 && bias->size(0) == dim,
                   "bias must be 1-D of size dim=", dim);
    ZENTORCH_CHECK(is_supported_gdn_float(bias->scalar_type()),
                   "bias must be fp16, bf16, or fp32; got ",
                   bias->scalar_type());
  }
  ZENTORCH_CHECK(conv_state_indices.dim() == 1 &&
                     conv_state_indices.size(0) == batch,
                 "conv_state_indices must be 1-D of length batch=", batch);

  ZENTORCH_CHECK(is_supported_gdn_float(x.scalar_type()),
                 "x must be fp16, bf16, or fp32; got ", x.scalar_type());
  ZENTORCH_CHECK(is_supported_gdn_float(weight.scalar_type()),
                 "weight must be fp16, bf16, or fp32; got ",
                 weight.scalar_type());
  // compute_dtype is taken from conv_state below, so it must also be one of the
  // supported floating dtypes to keep the kernel out of fp64.
  ZENTORCH_CHECK(is_supported_gdn_float(conv_state.scalar_type()),
                 "conv_state must be fp16, bf16, or fp32; got ",
                 conv_state.scalar_type());

  const bool is_silu = (activation == "silu" || activation == "swish");
  const bool is_none = activation.empty();
  ZENTORCH_CHECK(is_silu || is_none,
                 "activation must be 'silu', 'swish', or '' (none); got '",
                 activation, "'");

  const auto compute_dtype = conv_state.scalar_type();
  const auto out_dtype = x.scalar_type();

  // Clone x_3d in compute_dtype so skipped slots retain original x values.
  torch::stable::Tensor x_3d = is_2d ? torch::stable::unsqueeze(x, 2) : x;
  torch::stable::Tensor out_3d =
      torch::stable::clone(torch::stable::to(x_3d, compute_dtype));

  // Rows whose slot is neither the null block nor padding, and their slots.
  torch::stable::Tensor csi_long = torch::stable::contiguous(
      torch::stable::to(conv_state_indices, c10::ScalarType::Long));
  const int64_t *csi_p = csi_long.const_data_ptr<int64_t>();
  std::vector<int64_t> valid_rows;
  std::vector<int64_t> valid_slots;
  for (int64_t b = 0; b < batch; ++b) {
    if (csi_p[b] != null_block_id && csi_p[b] != pad_slot_id) {
      valid_rows.push_back(b);
      valid_slots.push_back(csi_p[b]);
    }
  }

  if (valid_rows.empty()) {
    torch::stable::Tensor out =
        is_2d ? torch::stable::squeeze(out_3d, 2) : out_3d;
    return torch::stable::to(out, out_dtype);
  }

  torch::stable::Tensor rows_t = long_tensor_like(csi_long, valid_rows);
  torch::stable::Tensor slots_t = long_tensor_like(csi_long, valid_slots);

  const int64_t state_off = conv_state.size(2) - state_len;
  torch::stable::Tensor conv_state_tail =
      gdn::narrow(conv_state, 2, state_off, state_len);

  torch::stable::Tensor selected_x = torch::stable::to(
      torch::stable::index_select(x_3d, 0, rows_t), compute_dtype);
  torch::stable::Tensor state_used = torch::stable::to(
      torch::stable::index_select(conv_state_tail, 0, slots_t), compute_dtype);

  torch::stable::Tensor padded = gdn::cat({state_used, selected_x}, /*dim=*/2);

  torch::stable::Tensor weight_for_conv =
      torch::stable::to(torch::stable::unsqueeze(weight, 1), compute_dtype);
  std::optional<torch::stable::Tensor> bias_compute;
  if (bias.has_value()) {
    bias_compute = torch::stable::to(*bias, compute_dtype);
  }
  torch::stable::Tensor out_valid =
      gdn::conv1d(padded, weight_for_conv, bias_compute, /*groups=*/dim);

  if (is_silu) {
    out_valid = gdn::silu(out_valid);
  }

  gdn::index_copy_(out_3d, 0, rows_t, out_valid);

  torch::stable::Tensor new_state =
      gdn::narrow(padded, 2, padded.size(2) - state_len, state_len);
  gdn::index_copy_(conv_state_tail, 0, slots_t,
                   torch::stable::to(new_state, conv_state.scalar_type()));

  torch::stable::Tensor out =
      is_2d ? torch::stable::squeeze(out_3d, 2) : out_3d;
  return torch::stable::to(out, out_dtype);
}

} // namespace zentorch
