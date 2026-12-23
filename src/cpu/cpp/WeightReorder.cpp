/******************************************************************************
 * Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "Memory.hpp"
#include "WOQ_Linear.hpp"
#include "zendnnl.hpp"

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>

#include <algorithm>
#include <optional>

namespace zendnnl::lowoha::matmul {
namespace native {
void clear_all_weight_caches();
} // namespace native
void clear_aocl_matmul_weight_caches();
void clear_onednn_matmul_weight_cache();
} // namespace zendnnl::lowoha::matmul

namespace zentorch {

using namespace zendnnl::interface;

namespace {

torch::stable::Tensor
stable_as_strided(const torch::stable::Tensor &self,
                  torch::headeronly::IntHeaderOnlyArrayRef sizes,
                  torch::headeronly::IntHeaderOnlyArrayRef strides) {
  AtenTensorHandle result = nullptr;
  TORCH_ERROR_CODE_CHECK(
      aoti_torch_as_strided(self.get(), sizes.data(), strides.data(), &result));
  return torch::stable::Tensor(result);
}

// Runs the LOWOHA prepack described by `rp` from `src` into a new buffer of
// max(prepacked size, span of `weight`'s [sizes, strides] view) elements and
// returns it viewed with `weight`'s sizes and strides, so a reader of the view
// never runs past the buffer.
torch::stable::Tensor
run_weight_prepack(zendnnl::lowoha::reorder::reorder_params_t &rp, void *src,
                   const torch::stable::Tensor &weight) {
  const size_t reorder_bytes =
      zendnnl::lowoha::reorder::weight_prepack_size(rp);
  ZENTORCH_CHECK(reorder_bytes > 0, "weight_prepack_size failed.");

  const int64_t elt_size = static_cast<int64_t>(weight.element_size());
  const int64_t packed_elements =
      (static_cast<int64_t>(reorder_bytes) + elt_size - 1) / elt_size;
  // Max element offset the [sizes, strides] view can reach, + 1.
  const int64_t view_elements = (weight.size(0) - 1) * weight.stride(0) +
                                (weight.size(1) - 1) * weight.stride(1) + 1;
  const int64_t num_elements = std::max(packed_elements, view_elements);
  torch::stable::Tensor packed =
      torch::stable::new_empty(weight, {1, num_elements});

  const status_t status =
      zendnnl::lowoha::reorder::reorder_direct(src, packed.data_ptr(), rp);
  ZENTORCH_CHECK(status == status_t::success,
                 "weight prepack reorder_direct failed.");

  return stable_as_strided(packed, weight.sizes(), weight.strides());
}

} // namespace

// Clears all ZenDNN matmul and group-matmul weight-reorder caches.
void clear_zendnn_weight_caches() {
  zendnnl::lowoha::matmul::native::clear_all_weight_caches();
  zendnnl::lowoha::matmul::clear_aocl_matmul_weight_caches();
  zendnnl::lowoha::matmul::clear_onednn_matmul_weight_cache();
  zendnnl::lowoha::matmul::clear_grp_matmul_weight_caches();
}

// The matmul weight cache as ZenDNN resolved it, from
// ZENDNNL_MATMUL_WEIGHT_CACHE, ZENDNNL_LRU_CACHE_CAPACITY, ZENDNNL_CACHE_OFF
// and ZENDNNL_CONFIG_FILE. get() runs ZenDNN's one-time config setup if no op
// has run yet.
static bool zendnn_matmul_weight_cache_enabled() {
  zendnnl::common::zendnnl_global_block_t::get();
  auto &config = zendnnl::common::matmul_config_t::instance();
  return config.get_weight_cache() != 0 && config.get_lru_cache_capacity() != 0;
}

// AOCL picks its reorder routine per (wei_dtype, src_dtype) pair.
// `wei_dtype` defaults to the weight's own dtype. A packed weight (s4: eight
// values per int32 along K) passes its value dtype and `values_per_element`;
// it must be laid out [N, K / values_per_element], packed along K.
torch::stable::Tensor prepack_weight_for_blocked_matmul_stable(
    const torch::stable::Tensor &weight_in, const data_type_t src_dtype,
    const int64_t sym_group_size = 0,
    const std::optional<data_type_t> wei_dtype = std::nullopt,
    const int64_t values_per_element = 1) {
  const torch::stable::Tensor weight = torch::stable::contiguous(weight_in);

  // Matmul weight B = weight.t() = [K, N] = [in_features, out_features];
  // a contiguous [N, K] weight makes this view column-major ("ba").
  torch::stable::Tensor reorder_input = torch::stable::transpose(weight, 0, 1);
  const auto in_sizes = reorder_input.sizes();
  const auto in_strides = reorder_input.strides();

  // in_features (rows of B), counted in values, not packed elements.
  const int64_t K = in_sizes[0] * values_per_element;
  const int64_t N = in_sizes[1]; // out_features (cols of B)
  ZENTORCH_CHECK(K > 0 && N > 0,
                 "weight prepack does not support empty weights; got K=", K,
                 ", N=", N, ".");

  // Match matmul's is_transposed (relaxed >=); ldb from the actual stride,
  // in values.
  const bool transposed =
      (in_strides[0] == 1 && in_strides[1] * values_per_element >= K);
  ZENTORCH_CHECK(transposed || (values_per_element == 1 && in_strides[1] == 1 &&
                                in_strides[0] >= N),
                 "weight prepack expects a 2D weight whose transposed view is "
                 "row-major- or transpose-contiguous.");
  const int64_t ldb =
      transposed ? in_strides[1] * values_per_element : in_strides[0];

  // LOWOHA prepack; matmul reads it via mem_format_b = 'r'. No algo is
  // passed: ZenDNN chooses the prepack layout.
  zendnnl::lowoha::reorder::reorder_params_t rp;
  rp.is_prepack = true;
  rp.prepack.wei_dtype = wei_dtype.value_or(get_zendnnl_dtype(weight));
  rp.prepack.src_dtype = src_dtype;
  rp.prepack.K = K;
  rp.prepack.N = N;
  rp.prepack.ldb = ldb;
  rp.prepack.transposed = transposed;
  rp.prepack.sym_group_size = static_cast<int>(sym_group_size);

  return run_weight_prepack(rp, reorder_input.data_ptr(), weight);
}

torch::stable::Tensor
zentorch_weight_prepack_for_linear(const torch::stable::Tensor &weight,
                                   const std::string & /*zentorch_op_name*/) {
  ZENTORCH_CHECK(weight.dim() == 2,
                 "Weight tensor must be 2D for linear layer prepacking, got ",
                 weight.dim(), "D tensor.");
  const auto dtype = weight.scalar_type();
  ZENTORCH_CHECK(dtype == c10::ScalarType::Float ||
                     dtype == c10::ScalarType::BFloat16 ||
                     dtype == c10::ScalarType::Half,
                 "Currently weight prepacking only supports float32, "
                 "bfloat16 or float16 dtype for weight tensor");

  // Non-quantized GEMMs run activations and weights at the same precision.
  return prepack_weight_for_blocked_matmul_stable(weight,
                                                  get_zendnnl_dtype(weight));
}

torch::stable::Tensor zentorch_weight_prepack_for_dynamic_qlinear(
    const torch::stable::Tensor &weight, bool input_zero_points_defined,
    bool per_token_src_scale, const std::string & /*zentorch_op_name*/) {
  ZENTORCH_CHECK(weight.dim() == 2,
                 "Weight tensor must be 2D for qlinear layer prepacking, got ",
                 weight.dim(), "D tensor.");
  ZENTORCH_CHECK(weight.scalar_type() == c10::ScalarType::Char,
                 "Currently qlinear weight prepacking only supports int8 "
                 "dtype for weight tensor, got ",
                 weight.scalar_type(), ".");

  // AOCL's blocked reorder is selected per (wei_dtype, src_dtype). qlinear
  // quantizes activations to u8 when input zero points are present and s8
  // otherwise, so the caller passes that flag rather than the activation
  // tensor, keeping this node independent of the tensor.
  const c10::ScalarType src_dtype =
      input_zero_points_defined ? c10::kByte : c10::kChar;

  // Per-token DA8W8 has no u8 source, so zero points cannot be combined with
  // it. Fail instead of quietly returning the u8 pack.
  ZENTORCH_CHECK(!(per_token_src_scale && input_zero_points_defined),
                 "per_token_src_scale with input_zero_points_defined is not "
                 "supported by DA8W8 prepack.");

  // Per-token DA8W8: the activation scale is per token, and this op never
  // sees it. The weight scale is per output channel, so group size K (one
  // group per full row) matches that per-channel weight scale.
  const int64_t sym_group_size =
      per_token_src_scale && !input_zero_points_defined ? weight.size(1) : 0;
  return prepack_weight_for_blocked_matmul_stable(
      weight, get_zendnnl_dtype(src_dtype), sym_group_size);
}

// s4 prepack for an int8 (DA8W4, zentorch_dynamic_qlinear) or bfloat16
// (W4A16, zentorch_woq_linear) activation; activation_dtype defaults to int8.
// ``weight`` is the s4 weight exactly as zentorch_woq_repack_weight returns
// it: contiguous int32 [N, K/8], eight s4 values per int32. ``group_size`` is
// K / G for the per-group weight scale [G, N]; 0 or K means one group over K
// (per channel), as in ZenDNN. The result has the shape and strides of the
// input and holds the blocked layout.
//
// The prepack algorithm is left at ZenDNN's default (aocl_dlp_blocked).
torch::stable::Tensor zentorch_weight_prepack_for_s4_linear(
    const torch::stable::Tensor &weight, int64_t group_size,
    const std::optional<c10::ScalarType> &activation_dtype,
    const std::string & /*zentorch_op_name*/) {
  ZENTORCH_CHECK(weight.dim() == 2,
                 "Packed s4 weight must be 2D for prepacking, got ",
                 weight.dim(), "D tensor.");
  ZENTORCH_CHECK(weight.scalar_type() == c10::ScalarType::Int,
                 "s4 weight prepacking expects the int32 [N, K/8] weight "
                 "from zentorch_woq_repack_weight, got ",
                 weight.scalar_type(), ".");
  ZENTORCH_CHECK(weight.stride(1) == 1 && weight.stride(0) == weight.size(1),
                 "s4 weight prepacking expects a contiguous [N, K/8] weight.");
  const c10::ScalarType act = activation_dtype.value_or(c10::ScalarType::Char);
  ZENTORCH_CHECK(act == c10::ScalarType::Char ||
                     act == c10::ScalarType::BFloat16,
                 "s4 weight prepacking supports an int8 (DA8W4) or bfloat16 "
                 "(W4A16) activation_dtype, got ",
                 act, ".");
  const int64_t K = weight.size(1) * kInt4PackedPerInt32;
  if (group_size == 0) {
    group_size = K;
  }
  // One rule for both activation types: a group of K, or a multiple of 4. It is
  // ZenDNN's valid_symmetric_group() for an int8 (W4A8) source, where the s8
  // dot product consumes K four values at a time and a group may not split
  // them. It is accepted for bf16 (W4A16) too as the stricter of the two:
  // ZenDNN's bf16 prepack takes any group size and its GEMM needs K or an even
  // group. The scale has K / group_size groups, so it divides K.
  ZENTORCH_CHECK(group_size > 0 && group_size <= K && K % group_size == 0 &&
                     (group_size == K || group_size % 4 == 0),
                 "invalid s4 group_size=", group_size, " for K=", K,
                 "; expected a divisor of K that is K or a multiple of 4.");

  return prepack_weight_for_blocked_matmul_stable(
      weight,
      act == c10::ScalarType::BFloat16 ? data_type_t::bf16 : data_type_t::s8,
      group_size, data_type_t::s4, kInt4PackedPerInt32);
}

// Re-allocates an [E, N, K] int8 expert weight with slack after every expert.
// Without room for ZenDNN's N * 4 byte compensation row the blocked reorder
// duplicates them all, and a single tail gap would land on the next expert.
torch::stable::Tensor
zentorch_preprocess_weights(const torch::stable::Tensor &weight_in,
                            const std::string & /*zentorch_op_name*/) {
  if (weight_in.dim() != 3 ||
      weight_in.scalar_type() != c10::ScalarType::Char) {
    return weight_in;
  }

  const torch::stable::Tensor weight = torch::stable::contiguous(weight_in);

  const int64_t E = weight.size(0);
  const int64_t N = weight.size(1);
  const int64_t K = weight.size(2);
  const int64_t per_expert = N * K;
  const int64_t elt_size = static_cast<int64_t>(weight.element_size());

  const int64_t pad_bytes = ((N * 4 + 63) / 64) * 64 + 64;
  const int64_t pad = (pad_bytes + elt_size - 1) / elt_size;

  // 3D because aoti_torch_as_strided takes its rank from the tensor, not sizes.
  torch::stable::Tensor storage =
      torch::stable::new_empty(weight, {E, 1, per_expert + pad});
  torch::stable::Tensor out =
      stable_as_strided(storage, {E, N, K}, {per_expert + pad, K, 1});
  torch::stable::copy_(out, weight);
  return out;
}

// The cache flush is also exposed as an op, not only through the _C pybind
// module, because _C links libtorch_python.so and cannot be imported when the
// portable library is the one that loaded. Callers must be able to flush in
// both modes: the caches are keyed on the weight's data pointer, so a freed
// buffer whose address is later reused by a different same-shaped weight
// scores a stale hit and returns wrong results.
STABLE_TORCH_LIBRARY_FRAGMENT(zentorch, m) {
  m.def("zentorch_weight_prepack_for_linear(Tensor weight, "
        "str zentorch_op_name='zentorch::zentorch_weight_prepack_for_linear') "
        "-> Tensor");
  m.def("zentorch_weight_prepack_for_dynamic_qlinear(Tensor weight, "
        "bool input_zero_points_defined, bool per_token_src_scale, str "
        "zentorch_op_name='zentorch::zentorch_weight_prepack_for_dynamic_"
        "qlinear') "
        "-> Tensor");
  m.def("zentorch_weight_prepack_for_s4_linear(Tensor weight, "
        "int group_size, ScalarType? activation_dtype=None, "
        "str zentorch_op_name='zentorch::zentorch_weight_prepack_for_s4_"
        "linear') "
        "-> Tensor");
  m.def("zentorch_preprocess_weights(Tensor weight, str "
        "zentorch_op_name='zentorch::zentorch_preprocess_weights') -> Tensor");
  m.def("zentorch_clear_weight_cache() -> ()");
  m.def("zentorch_zendnn_weight_cache_enabled() -> bool");
}

STABLE_TORCH_LIBRARY_IMPL(zentorch, CPU, m) {
  m.impl("zentorch_weight_prepack_for_linear",
         TORCH_BOX(&zentorch::zentorch_weight_prepack_for_linear));
  m.impl("zentorch_weight_prepack_for_dynamic_qlinear",
         TORCH_BOX(&zentorch::zentorch_weight_prepack_for_dynamic_qlinear));
  m.impl("zentorch_weight_prepack_for_s4_linear",
         TORCH_BOX(&zentorch::zentorch_weight_prepack_for_s4_linear));
  m.impl("zentorch_preprocess_weights",
         TORCH_BOX(&zentorch::zentorch_preprocess_weights));
}

// Keyed on CompositeExplicitAutograd rather than CPU because the schema takes
// no tensors, so the dispatcher computes an empty key set and needs a
// backend-agnostic kernel.
STABLE_TORCH_LIBRARY_IMPL(zentorch, CompositeExplicitAutograd, m) {
  m.impl("zentorch_clear_weight_cache",
         TORCH_BOX(&zentorch::clear_zendnn_weight_caches));
  m.impl("zentorch_zendnn_weight_cache_enabled",
         TORCH_BOX(&zentorch::zendnn_matmul_weight_cache_enabled));
}

} // namespace zentorch
