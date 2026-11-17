/*****************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "../../../Utils.hpp"
#include "GdnStableOps.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace zentorch {

torch::stable::Tensor zentorch_gdn_causal_conv1d_fn(
    const torch::stable::Tensor &x, const torch::stable::Tensor &weight,
    const std::optional<torch::stable::Tensor> &bias,
    torch::stable::Tensor &conv_states,
    const torch::stable::Tensor &query_start_loc,
    const torch::stable::Tensor &cache_indices,
    const torch::stable::Tensor &has_initial_state, std::string activation,
    int64_t pad_slot_id, std::string zentorch_op_name) {
  ZENTORCH_RECORD_SCOPE("zentorch::gdn_causal_conv1d_fn");

  ZENTORCH_CHECK(x.dim() == 2, "x must be 2-D (dim, cu_seqlen)");
  ZENTORCH_CHECK(weight.dim() == 2, "weight must be 2-D (dim, width)");
  ZENTORCH_CHECK(conv_states.dim() == 3,
                 "conv_states must be 3-D (num_cache_lines, dim, state_len)");

  const int64_t dim = x.size(0);
  const int64_t cu_seqlen = x.size(1);
  const int64_t width = weight.size(1);
  const int64_t state_len = width - 1;

  ZENTORCH_CHECK(weight.size(0) == dim, "weight.size(0) must match dim=", dim);
  ZENTORCH_CHECK(width >= 2,
                 "weight width must be >= 2 (1-tap conv is degenerate and "
                 "unsupported); got ",
                 width);
  ZENTORCH_CHECK(conv_states.size(1) == dim,
                 "conv_states.size(1) must match dim=", dim);
  ZENTORCH_CHECK(conv_states.size(2) >= state_len,
                 "conv_states.size(2) must be >= width-1=", state_len);

  ZENTORCH_CHECK(query_start_loc.dim() == 1 &&
                     query_start_loc.scalar_type() == c10::ScalarType::Int,
                 "query_start_loc must be 1-D int32");
  ZENTORCH_CHECK(query_start_loc.is_contiguous(),
                 "query_start_loc must be contiguous");
  const int64_t batch = query_start_loc.size(0) - 1;
  ZENTORCH_CHECK(batch >= 0, "query_start_loc must have at least 1 entry");

  ZENTORCH_CHECK(cache_indices.dim() == 1 && cache_indices.size(0) == batch,
                 "cache_indices must be 1-D of length batch=", batch);
  ZENTORCH_CHECK(has_initial_state.dim() == 1 &&
                     has_initial_state.size(0) == batch,
                 "has_initial_state must be 1-D of length batch=", batch);

  if (bias.has_value()) {
    ZENTORCH_CHECK(bias->dim() == 1 && bias->size(0) == dim,
                   "bias must be 1-D of size dim=", dim);
    ZENTORCH_CHECK(is_supported_gdn_float(bias->scalar_type()),
                   "bias must be fp16, bf16, or fp32; got ",
                   bias->scalar_type());
  }

  ZENTORCH_CHECK(is_supported_gdn_float(x.scalar_type()),
                 "x must be fp16, bf16, or fp32; got ", x.scalar_type());
  ZENTORCH_CHECK(is_supported_gdn_float(weight.scalar_type()),
                 "weight must be fp16, bf16, or fp32; got ",
                 weight.scalar_type());
  // compute_dtype is taken from conv_states below, so it must also be one of
  // the supported floating dtypes to keep the kernel out of fp64.
  ZENTORCH_CHECK(is_supported_gdn_float(conv_states.scalar_type()),
                 "conv_states must be fp16, bf16, or fp32; got ",
                 conv_states.scalar_type());

  const bool is_silu = (activation == "silu" || activation == "swish");
  const bool is_none = activation.empty();
  ZENTORCH_CHECK(is_silu || is_none,
                 "activation must be 'silu', 'swish', or '' (none); got '",
                 activation, "'");

  const auto out_dtype = x.scalar_type();
  const auto compute_dtype = conv_states.scalar_type();

  // Initialise out from x so pad-slot sequences preserve their input
  // (mirrors gdn_causal_conv1d_update which clones x_3d before the masked
  // overwrite). Without this, the pad_slot_id `continue` below would leave
  // out[:, start:end] uninitialised for any skipped non-empty sequence.
  torch::stable::Tensor out = torch::stable::clone(x);
  if (batch == 0 || cu_seqlen == 0 || dim == 0) {
    return out;
  }

  torch::stable::Tensor x_compute = torch::stable::to(x, compute_dtype);
  torch::stable::Tensor weight_compute =
      torch::stable::to(weight, compute_dtype);
  std::optional<torch::stable::Tensor> bias_compute;
  if (bias.has_value()) {
    bias_compute = torch::stable::to(*bias, compute_dtype);
  }
  torch::stable::Tensor weight_for_conv =
      torch::stable::unsqueeze(weight_compute, 1);

  const int32_t *qsl_p = query_start_loc.const_data_ptr<int32_t>();

  torch::stable::Tensor cache_indices_long = torch::stable::contiguous(
      torch::stable::to(cache_indices, c10::ScalarType::Long));
  torch::stable::Tensor has_initial_state_bool = torch::stable::contiguous(
      torch::stable::to(has_initial_state, c10::ScalarType::Bool));
  const int64_t *ci_p = cache_indices_long.const_data_ptr<int64_t>();
  const bool *his_p = has_initial_state_bool.const_data_ptr<bool>();

  const int64_t state_off = conv_states.size(2) - state_len;

  for (int64_t b = 0; b < batch; ++b) {
    const int64_t start = qsl_p[b];
    const int64_t end = qsl_p[b + 1];
    const int64_t T_b = end - start;
    if (T_b <= 0)
      continue;

    const int64_t slot = ci_p[b];
    if (slot == pad_slot_id)
      continue;

    torch::stable::Tensor x_b = gdn::narrow(x_compute, 1, start, T_b);

    torch::stable::Tensor state;
    if (his_p[b]) {
      state = torch::stable::to(
          gdn::narrow(torch::stable::select(conv_states, 0, slot), -1,
                      state_off, state_len),
          compute_dtype);
    } else {
      state = torch::stable::new_zeros(x_compute, {dim, state_len});
    }

    torch::stable::Tensor padded = gdn::cat({state, x_b}, /*dim=*/-1);

    torch::stable::Tensor padded_3d = torch::stable::unsqueeze(padded, 0);
    torch::stable::Tensor conv_out = torch::stable::squeeze(
        gdn::conv1d(padded_3d, weight_for_conv, bias_compute, /*groups=*/dim),
        0);

    if (is_silu) {
      conv_out = gdn::silu(conv_out);
    }

    gdn::copy_(gdn::narrow(out, 1, start, T_b),
               torch::stable::to(conv_out, out_dtype));

    if (state_len > 0) {
      gdn::copy_(
          gdn::narrow(torch::stable::select(conv_states, 0, slot), -1,
                      state_off, state_len),
          torch::stable::to(
              gdn::narrow(padded, -1, padded.size(-1) - state_len, state_len),
              conv_states.scalar_type()));
    }
  }

  return out;
}

} // namespace zentorch
