/*****************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

// GatedDeltaNet (GDN) attention on ZenDNN's LowOHA gdn operator, one
// gdn_direct call per batch.
// zentorch_gdn_core.out runs a vLLM GDN layer's core: causal conv1d + gating +
// delta rule, optionally followed by the layer's gated RMSNorm in the same
// call. vLLM orders the decode tokens (one per sequence) before the packed
// prefill tokens, which is gdn_direct's batch layout, so its metadata tensors
// go to ZenDNN as they are.
// zentorch_gdn_rule.out takes the inputs of FLA's chunk_gated_delta_rule, the
// kernel slot vllm-srun's GDN layers call: already convolved q / k / v and the
// gates as given, for a batch of packed prefills.

#include "EnvReader.hpp"
#include "Memory.hpp"
#include "lowoha_operators/gdn/lowoha_gdn.hpp"

#include <c10/util/StringUtil.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace zentorch {

namespace {

namespace zgdn = zendnnl::lowoha::gdn;
using torch::stable::Tensor;

std::string sizes_of(const Tensor &t) {
  return "[" + c10::Join(", ", t.sizes()) + "]";
}

std::string strides_of(const Tensor &t) {
  std::string s = "[";
  for (int64_t i = 0; i < t.dim(); ++i) {
    s += (i ? ", " : "") + std::to_string(t.stride(i));
  }
  return s + "]";
}

// The index tensors come from the caller's metadata and reach gdn_direct as
// untyped pointers, so they are checked on every call.

// The offsets of num_seqs packed sequences: num_seqs + 1 contiguous int32.
const int32_t *seq_offsets(const Tensor &query_start_loc, int64_t num_seqs,
                           const std::string &op) {
  ZENTORCH_CHECK(query_start_loc.scalar_type() == c10::kInt &&
                     query_start_loc.dim() == 1 &&
                     query_start_loc.is_contiguous() &&
                     query_start_loc.numel() > num_seqs,
                 op,
                 ": query_start_loc must be contiguous 1-D int32 with at "
                 "least ",
                 num_seqs + 1, " entries, got ", query_start_loc.scalar_type(),
                 " of sizes ", sizes_of(query_start_loc));
  return static_cast<const int32_t *>(query_start_loc.data_ptr());
}

// The first n slot ids, contiguous: a strided column (vLLM's eager metadata
// passes a block-table column) is gathered.
const int32_t *slot_ids(const Tensor &state_indices, int64_t n,
                        std::vector<int32_t> &buf, const std::string &op) {
  ZENTORCH_CHECK(state_indices.scalar_type() == c10::kInt &&
                     state_indices.dim() == 1 && state_indices.numel() >= n,
                 op, ": state_indices must be 1-D int32 with at least ", n,
                 " entries, got ", state_indices.scalar_type(), " of sizes ",
                 sizes_of(state_indices));
  const auto *idx = static_cast<const int32_t *>(state_indices.data_ptr());
  if (const int64_t s = state_indices.stride(0); s != 1) {
    buf.resize(n);
    for (int64_t i = 0; i < n; ++i) {
      buf[i] = idx[i * s];
    }
    idx = buf.data();
  }
  return idx;
}

// One flag per sequence; null without flags.
const bool *initial_state_flags(const std::optional<Tensor> &flags, int64_t n,
                                const std::string &op) {
  if (!flags.has_value()) {
    return nullptr;
  }
  ZENTORCH_CHECK(
      flags->scalar_type() == c10::kBool && flags->is_contiguous() &&
          flags->numel() >= n,
      op, ": has_initial_state must be contiguous bool with at least ", n,
      " entries, got ", flags->scalar_type(), " of sizes ", sizes_of(*flags));
  return static_cast<const bool *>(flags->data_ptr());
}

// The remaining checks run only with ZENTORCH_ENABLE_CHECKS=1. The vLLM patch
// passes the pools, weights and views of a layer whose dtypes and conv width
// its route checked; they guard other callers.

void check_ssm_pool(const Tensor &ssm_state, int64_t num_v_heads,
                    int64_t head_k_dim, int64_t head_v_dim,
                    const std::string &op) {
  ZENTORCH_CHECK(
      ssm_state.dim() == 4 && ssm_state.size(1) == num_v_heads &&
          ssm_state.size(2) * ssm_state.size(3) == head_k_dim * head_v_dim &&
          ssm_state.stride(3) == 1 && ssm_state.stride(2) == ssm_state.size(3),
      op, ": ssm_state must be [slots, ", num_v_heads, ", ", head_k_dim, ", ",
      head_v_dim, "] with a contiguous inner matrix, got sizes ",
      sizes_of(ssm_state), " and strides ", strides_of(ssm_state));
}

void check_core_tensors(
    const Tensor &mixed_qkv, const Tensor &b, const Tensor &a,
    const Tensor &A_log, const Tensor &dt_bias, const Tensor &conv_weight,
    const std::optional<Tensor> &conv_bias, const Tensor &conv_state,
    const Tensor &ssm_state, const Tensor &out, const std::optional<Tensor> &z,
    const std::optional<Tensor> &norm_weight, const std::string &norm_gate,
    const int32_t *qsl, int64_t num_decodes, int64_t num_seqs,
    int64_t num_k_heads, int64_t head_k_dim, const std::string &op) {
  if (!zentorch_checks_enabled()) {
    return;
  }
  ZENTORCH_CHECK(mixed_qkv.dim() == 2 && a.dim() == 2 && b.dim() == 2 &&
                     out.dim() == 3 && conv_weight.dim() == 2 &&
                     conv_state.dim() == 3,
                 op,
                 ": mixed_qkv, a and b must be 2-D, out 3-D, conv_weight "
                 "2-D and conv_state 3-D, got sizes ",
                 sizes_of(mixed_qkv), ", ", sizes_of(a), ", ", sizes_of(b),
                 ", ", sizes_of(out), ", ", sizes_of(conv_weight), " and ",
                 sizes_of(conv_state));
  ZENTORCH_CHECK(mixed_qkv.stride(1) == 1 && a.stride(1) == 1 &&
                     b.stride(1) == 1 && out.stride(2) == 1,
                 op,
                 ": mixed_qkv, a, b and out need a unit-stride inner dim, "
                 "got strides ",
                 strides_of(mixed_qkv), ", ", strides_of(a), ", ",
                 strides_of(b), " and ", strides_of(out));
  ZENTORCH_CHECK(A_log.is_contiguous() && dt_bias.is_contiguous() &&
                     conv_weight.is_contiguous() &&
                     (!conv_bias.has_value() || conv_bias->is_contiguous()),
                 op,
                 ": A_log, dt_bias and the conv weight and bias must be "
                 "contiguous");
  const int64_t num_v_heads = out.size(1);
  const int64_t head_v_dim = out.size(2);
  const int64_t conv_dim =
      2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
  ZENTORCH_CHECK(mixed_qkv.size(1) >= conv_dim && a.size(1) >= num_v_heads &&
                     b.size(1) >= num_v_heads,
                 op, ": mixed_qkv needs at least ", conv_dim,
                 " columns and a and b ", num_v_heads, ", got sizes ",
                 sizes_of(mixed_qkv), ", ", sizes_of(a), " and ", sizes_of(b));
  ZENTORCH_CHECK(A_log.numel() == num_v_heads && dt_bias.numel() == num_v_heads,
                 op, ": A_log and dt_bias need one entry per value head (",
                 num_v_heads, "), got ", A_log.numel(), " and ",
                 dt_bias.numel());
  check_ssm_pool(ssm_state, num_v_heads, head_k_dim, head_v_dim, op);
  const int64_t width = conv_weight.size(1);
  ZENTORCH_CHECK(
      conv_weight.size(0) == conv_dim &&
          (!conv_bias.has_value() || conv_bias->numel() == conv_dim) &&
          conv_state.size(0) == ssm_state.size(0) &&
          conv_state.size(1) == width - 1 && conv_state.size(2) == conv_dim,
      op, ": the conv weight, bias and state must be [", conv_dim, ", W], [",
      conv_dim, "] and [", ssm_state.size(0), ", W - 1, ", conv_dim,
      "], got sizes ", sizes_of(conv_weight), ", ",
      conv_bias.has_value() ? sizes_of(*conv_bias) : std::string("none"),
      " and ", sizes_of(conv_state));
  const auto dt = mixed_qkv.scalar_type();
  for (const Tensor *t : {&a, &b, &out, &conv_weight, &conv_state}) {
    ZENTORCH_CHECK(t->scalar_type() == dt, op,
                   ": a, b, out and the conv weight and state must have "
                   "mixed_qkv's dtype ",
                   dt, ", got ", t->scalar_type());
  }
  ZENTORCH_CHECK(!conv_bias.has_value() || conv_bias->scalar_type() == dt, op,
                 ": conv_bias must have mixed_qkv's dtype ", dt, ", got ",
                 conv_bias->scalar_type());
  const int64_t num_tokens = qsl[num_seqs];
  ZENTORCH_CHECK(qsl[0] == 0 && qsl[num_decodes] == num_decodes, op,
                 ": decode sequences must lead the batch with one token each "
                 "(speculative decode is not supported), got offsets ",
                 qsl[0], " and ", qsl[num_decodes], " for ", num_decodes,
                 " decodes");
  ZENTORCH_CHECK(num_tokens <= mixed_qkv.size(0) && num_tokens <= a.size(0) &&
                     num_tokens <= b.size(0) && num_tokens <= out.size(0),
                 op, ": query_start_loc ends at token ", num_tokens,
                 ", past mixed_qkv, a, b or out of sizes ", sizes_of(mixed_qkv),
                 ", ", sizes_of(a), ", ", sizes_of(b), " and ", sizes_of(out));
  ZENTORCH_CHECK(z.has_value() == norm_weight.has_value(), op,
                 ": the fused norm needs both z and norm_weight");
  if (!norm_weight.has_value()) {
    return;
  }
  ZENTORCH_CHECK(z->dim() == 3 && z->size(0) >= num_tokens &&
                     z->size(1) == num_v_heads && z->size(2) == head_v_dim &&
                     z->stride(2) == 1,
                 op, ": z must be [>= ", num_tokens, ", ", num_v_heads, ", ",
                 head_v_dim, "] with a unit-stride inner dim, got sizes ",
                 sizes_of(*z), " and strides ", strides_of(*z));
  ZENTORCH_CHECK(z->scalar_type() == dt, op, ": z must have mixed_qkv's dtype ",
                 dt, ", got ", z->scalar_type());
  ZENTORCH_CHECK(norm_weight->dim() == 1 &&
                     norm_weight->numel() == head_v_dim &&
                     norm_weight->is_contiguous(),
                 op, ": norm_weight must be contiguous [", head_v_dim,
                 "], got sizes ", sizes_of(*norm_weight));
  ZENTORCH_CHECK(norm_gate == "silu" || norm_gate == "swish" ||
                     norm_gate == "sigmoid",
                 op, ": norm_gate must be 'silu', 'swish' or 'sigmoid', got '",
                 norm_gate, "'");
}

void check_rule_tensors(const Tensor &q, const Tensor &k, const Tensor &v,
                        const Tensor &g, const Tensor &beta,
                        const Tensor &ssm_state, const Tensor &out,
                        int64_t num_tokens, const std::string &op) {
  if (!zentorch_checks_enabled()) {
    return;
  }
  ZENTORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && g.dim() == 2 &&
                     beta.dim() == 2 && out.dim() == 3,
                 op,
                 ": q, k, v and out must be 3-D and g and beta 2-D, got "
                 "sizes ",
                 sizes_of(q), ", ", sizes_of(k), ", ", sizes_of(v), ", ",
                 sizes_of(out), ", ", sizes_of(g), " and ", sizes_of(beta));
  ZENTORCH_CHECK(
      q.stride(2) == 1 && k.stride(2) == 1 && v.stride(2) == 1 &&
          g.stride(1) == 1 && beta.stride(1) == 1 && out.stride(2) == 1,
      op,
      ": q, k, v, g, beta and out need a unit-stride inner dim, "
      "got strides ",
      strides_of(q), ", ", strides_of(k), ", ", strides_of(v), ", ",
      strides_of(g), ", ", strides_of(beta), " and ", strides_of(out));
  const int64_t num_k_heads = q.size(1);
  const int64_t num_v_heads = v.size(1);
  ZENTORCH_CHECK(
      k.size(1) == num_k_heads && k.size(2) == q.size(2) &&
          out.size(1) == num_v_heads && out.size(2) == v.size(2) &&
          g.size(1) >= num_v_heads && beta.size(1) >= num_v_heads,
      op,
      ": q and k must be [T, HK, K], v and out [T, HV, V] and g and beta "
      "[T, >= HV], got sizes ",
      sizes_of(q), ", ", sizes_of(k), ", ", sizes_of(v), ", ", sizes_of(out),
      ", ", sizes_of(g), " and ", sizes_of(beta));
  check_ssm_pool(ssm_state, num_v_heads, q.size(2), v.size(2), op);
  const auto dt = q.scalar_type();
  for (const Tensor *t : {&k, &v, &out}) {
    ZENTORCH_CHECK(t->scalar_type() == dt, op,
                   ": k, v and out must have q's dtype ", dt, ", got ",
                   t->scalar_type());
  }
  ZENTORCH_CHECK(num_tokens <= q.size(0) && num_tokens <= k.size(0) &&
                     num_tokens <= v.size(0) && num_tokens <= g.size(0) &&
                     num_tokens <= beta.size(0) && num_tokens <= out.size(0),
                 op, ": query_start_loc ends at token ", num_tokens,
                 ", past an input of sizes ", sizes_of(q), ", ", sizes_of(k),
                 ", ", sizes_of(v), ", ", sizes_of(g), ", ", sizes_of(beta),
                 " or ", sizes_of(out));
}

// ssm_state: [slots, HV, K, V] whose inner K x V matrix is contiguous and
// read with V contiguous; p's heads must be set.
void set_ssm_pool(zgdn::gdn_params &p, const Tensor &ssm_state) {
  p.ssm_state_slot_stride = ssm_state.stride(0);
  p.ssm_state_head_stride = ssm_state.stride(1);
  p.state_layout = zgdn::gdn_state_layout_t::kv;
  p.num_state_slots = ssm_state.size(0);
  p.state_dt = get_zendnnl_dtype(ssm_state);
}

// mixed_qkv: [T, >= conv_dim]; a, b: [T, >= HV]; conv_weight: [conv_dim, W];
// conv_state: [slots, W - 1, conv_dim] with any strides (SD or DS storage);
// ssm_state: as set_ssm_pool takes it; out: [T, HV, V].
zgdn::gdn_params make_params(const Tensor &mixed_qkv, const Tensor &b,
                             const Tensor &a, const Tensor &A_log,
                             const Tensor &dt_bias, const Tensor &conv_weight,
                             const Tensor &conv_state, const Tensor &ssm_state,
                             const Tensor &out, int64_t num_k_heads,
                             int64_t head_k_dim, bool silu,
                             int64_t pad_slot_id) {
  zgdn::gdn_params p;
  p.num_k_heads = num_k_heads;
  p.num_v_heads = out.size(1);
  p.head_k_dim = head_k_dim;
  p.head_v_dim = out.size(2);
  set_ssm_pool(p, ssm_state);
  p.conv_width = conv_weight.size(1);
  p.silu = silu;
  p.qkv_stride = mixed_qkv.stride(0);
  p.a_stride = a.stride(0);
  p.b_stride = b.stride(0);
  p.out_stride_t = out.stride(0);
  p.out_stride_h = out.stride(1);
  p.conv_state_slot_stride = conv_state.stride(0);
  p.conv_state_tap_stride = conv_state.stride(1);
  p.conv_state_dim_stride = conv_state.stride(2);
  p.pad_slot_id = static_cast<int32_t>(pad_slot_id);
  p.src_dt = get_zendnnl_dtype(mixed_qkv);
  p.a_log_dt = get_zendnnl_dtype(A_log);
  p.dt_bias_dt = get_zendnnl_dtype(dt_bias);
  return p;
}

// out = rmsnorm(core) * norm_weight * gate(z) per value head (vLLM's
// RMSNormGated with norm_before_gate and one group). z: [T, HV, V] with a
// unit-stride inner dim. A bf16 core output is rounded to bf16 first, as an
// unfused core -> norm pipeline reads it; an fp16 one stays fp32 through the
// norm, since over a long prompt the readout can exceed fp16's range before
// the norm scales it back.
void set_fused_norm(zgdn::gdn_params &p, const Tensor &z,
                    const Tensor &norm_weight, double norm_eps,
                    const std::string &norm_gate) {
  p.norm_gate = norm_gate == "sigmoid" ? zgdn::gdn_norm_gate_t::sigmoid
                                       : zgdn::gdn_norm_gate_t::silu;
  p.norm_weight = norm_weight.data_ptr();
  p.norm_weight_dt = get_zendnnl_dtype(norm_weight);
  p.z = z.data_ptr();
  p.z_stride_t = z.stride(0);
  p.z_stride_h = z.stride(1);
  p.norm_eps = static_cast<float>(norm_eps);
  p.round_core_out = p.src_dt != data_type_t::f16;
}

} // namespace

void zentorch_gdn_core_out(
    const Tensor &mixed_qkv, const Tensor &b, const Tensor &a,
    const Tensor &A_log, const Tensor &dt_bias, const Tensor &conv_weight,
    std::optional<Tensor> conv_bias, Tensor &conv_state, Tensor &ssm_state,
    const Tensor &state_indices, const Tensor &query_start_loc,
    std::optional<Tensor> has_initial_state, int64_t num_decodes,
    int64_t num_prefills, int64_t num_k_heads, int64_t head_k_dim, bool silu,
    int64_t pad_slot_id, std::optional<Tensor> z,
    std::optional<Tensor> norm_weight, double norm_eps, std::string norm_gate,
    std::string zentorch_op_name, Tensor &out) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__
                     << " zentorch_op_name: " << zentorch_op_name;
  const std::string &op = zentorch_op_name;
  ZENTORCH_CHECK(num_decodes >= 0 && num_prefills >= 0, op,
                 ": sequence counts must not be negative, got ", num_decodes,
                 " decodes and ", num_prefills, " prefills");
  const int64_t num_seqs = num_decodes + num_prefills;
  const int32_t *qsl = seq_offsets(query_start_loc, num_seqs, op);
  std::vector<int32_t> idx_buf;
  const int32_t *idx = slot_ids(state_indices, num_seqs, idx_buf, op);
  const bool *init = initial_state_flags(has_initial_state, num_seqs, op);
  check_core_tensors(mixed_qkv, b, a, A_log, dt_bias, conv_weight, conv_bias,
                     conv_state, ssm_state, out, z, norm_weight, norm_gate, qsl,
                     num_decodes, num_seqs, num_k_heads, head_k_dim, op);

  zgdn::gdn_params p =
      make_params(mixed_qkv, b, a, A_log, dt_bias, conv_weight, conv_state,
                  ssm_state, out, num_k_heads, head_k_dim, silu, pad_slot_id);
  if (z.has_value() && norm_weight.has_value()) {
    set_fused_norm(p, *z, *norm_weight, norm_eps, norm_gate);
  }
  p.batch = num_seqs;
  p.num_decodes = num_decodes;
  p.num_tokens = qsl[num_seqs];
  p.cu_seqlens = qsl;
  p.has_initial_state = init;
  const void *bias = conv_bias.has_value() ? conv_bias->data_ptr() : nullptr;
  ZENTORCH_CHECK(zgdn::gdn_direct(mixed_qkv.data_ptr(), a.data_ptr(),
                                  b.data_ptr(), A_log.data_ptr(),
                                  dt_bias.data_ptr(), conv_weight.data_ptr(),
                                  bias, conv_state.data_ptr(),
                                  ssm_state.data_ptr(), idx, out.data_ptr(),
                                  p) == status_t::success,
                 op, ": gdn_direct failed");
}

// The chunk_gated_delta_rule contract of FLA on gdn_direct: q, k [T, HK, K]
// and v [T, HV, V], already convolved, each with a unit-stride inner dim; g
// (the log decay) and beta [T, HV] of their own float types; one prefill per
// query_start_loc interval, continuing from ssm_state[state_indices[i]] when
// has_initial_state says so; out [T, HV, V] of q's type. With
// update_state=False the call reads its initial states but leaves the pool
// unchanged: sequences may then share a slot, and a pool that no sequence
// reads may have no slot at all.
void zentorch_gdn_rule_out(const Tensor &q, const Tensor &k, const Tensor &v,
                           const Tensor &g, const Tensor &beta,
                           Tensor &ssm_state, const Tensor &state_indices,
                           const Tensor &query_start_loc,
                           std::optional<Tensor> has_initial_state,
                           bool use_qk_l2norm, double scale, bool update_state,
                           int64_t pad_slot_id, std::string zentorch_op_name,
                           Tensor &out) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__
                     << " zentorch_op_name: " << zentorch_op_name;
  const std::string &op = zentorch_op_name;
  const int64_t num_seqs = query_start_loc.numel() - 1;
  const int32_t *qsl =
      seq_offsets(query_start_loc, std::max<int64_t>(num_seqs, 1), op);
  std::vector<int32_t> idx_buf;
  const int32_t *idx = slot_ids(state_indices, num_seqs, idx_buf, op);
  const bool *init = initial_state_flags(has_initial_state, num_seqs, op);
  const int64_t num_tokens = qsl[num_seqs];
  check_rule_tensors(q, k, v, g, beta, ssm_state, out, num_tokens, op);

  zgdn::gdn_params p;
  p.num_k_heads = q.size(1);
  p.num_v_heads = v.size(1);
  p.head_k_dim = q.size(2);
  p.head_v_dim = v.size(2);
  set_ssm_pool(p, ssm_state);
  p.src_dt = get_zendnnl_dtype(q);
  p.conv_width = 0;
  p.silu = false;
  p.qkv_stride = q.stride(0);
  p.q_stride_h = q.stride(1);
  p.k = k.data_ptr();
  p.k_stride_t = k.stride(0);
  p.k_stride_h = k.stride(1);
  p.v = v.data_ptr();
  p.v_stride_t = v.stride(0);
  p.v_stride_h = v.stride(1);
  p.gate_input = zgdn::gdn_gate_input_t::precomputed;
  p.a_dt = get_zendnnl_dtype(g);
  p.b_dt = get_zendnnl_dtype(beta);
  p.a_stride = g.stride(0);
  p.b_stride = beta.stride(0);
  p.out_stride_t = out.stride(0);
  p.out_stride_h = out.stride(1);
  p.pad_slot_id = static_cast<int32_t>(pad_slot_id);
  p.use_qk_l2norm = use_qk_l2norm;
  p.scale = static_cast<float>(scale);
  p.update_state = update_state;
  p.batch = num_seqs;
  p.num_decodes = 0;
  p.num_tokens = num_tokens;
  p.cu_seqlens = qsl;
  p.has_initial_state = init;
  ZENTORCH_CHECK(zgdn::gdn_direct(q.data_ptr(), g.data_ptr(), beta.data_ptr(),
                                  nullptr, nullptr, nullptr, nullptr, nullptr,
                                  ssm_state.data_ptr(), idx, out.data_ptr(),
                                  p) == status_t::success,
                 op, ": gdn_direct failed");
}

// Whether ZenDNN's native GDN kernels cover a layer of this shape on this
// CPU; arguments left at 0 do not restrict the answer, so the defaults ask
// about the CPU alone.
bool zentorch_gdn_native_supported(int64_t num_k_heads, int64_t num_v_heads,
                                   int64_t head_k_dim, int64_t head_v_dim,
                                   int64_t conv_width) {
  zgdn::gdn_params p;
  p.num_k_heads = num_k_heads;
  p.num_v_heads = num_v_heads;
  p.head_k_dim = head_k_dim;
  p.head_v_dim = head_v_dim;
  p.conv_width = conv_width;
  return zgdn::gdn_native_supported(p);
}

STABLE_TORCH_LIBRARY_FRAGMENT(zentorch, m) {
  m.def("zentorch_gdn_core.out(Tensor mixed_qkv, Tensor b, Tensor a, "
        "Tensor A_log, Tensor dt_bias, Tensor conv_weight, Tensor? conv_bias, "
        "Tensor(a!) conv_state, Tensor(b!) ssm_state, Tensor state_indices, "
        "Tensor query_start_loc, Tensor? has_initial_state, "
        "int num_decodes, int num_prefills, int num_k_heads, int head_k_dim, "
        "bool silu=True, int pad_slot_id=-1, Tensor? z=None, "
        "Tensor? norm_weight=None, float norm_eps=1e-06, "
        "str norm_gate='silu', *, "
        "str zentorch_op_name='zentorch::zentorch_gdn_core', "
        "Tensor(c!) out) -> ()");
  m.def("zentorch_gdn_rule.out(Tensor q, Tensor k, Tensor v, Tensor g, "
        "Tensor beta, Tensor(a!) ssm_state, Tensor state_indices, "
        "Tensor query_start_loc, Tensor? has_initial_state, "
        "bool use_qk_l2norm=True, float scale=0.0, bool update_state=True, "
        "int pad_slot_id=-1, *, "
        "str zentorch_op_name='zentorch::zentorch_gdn_rule', "
        "Tensor(b!) out) -> ()");
  m.def("zentorch_gdn_native_supported(int num_k_heads=0, "
        "int num_v_heads=0, int head_k_dim=0, int head_v_dim=0, "
        "int conv_width=0) -> bool");
}

STABLE_TORCH_LIBRARY_IMPL(zentorch, CPU, m) {
  m.impl("zentorch_gdn_core.out", TORCH_BOX(&zentorch::zentorch_gdn_core_out));
  m.impl("zentorch_gdn_rule.out", TORCH_BOX(&zentorch::zentorch_gdn_rule_out));
}

// No tensor arguments: the dispatcher needs a backend-agnostic kernel (see
// Capabilities.cpp).
STABLE_TORCH_LIBRARY_IMPL(zentorch, CompositeExplicitAutograd, m) {
  m.impl("zentorch_gdn_native_supported",
         TORCH_BOX(&zentorch::zentorch_gdn_native_supported));
}

} // namespace zentorch
