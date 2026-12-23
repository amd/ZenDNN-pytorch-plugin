/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#include "WOQ_Linear.hpp"
#include "EnvReader.hpp"
#include "MatmulUtils.hpp"
#include "Memory.hpp"
#include <c10/util/StringUtil.h>
#include <torch/csrc/stable/library.h>

namespace zentorch {
using namespace zendnnl::interface;

namespace {

// The int32 s4 weight is the contiguous [N, K/8] from
// zentorch_woq_repack_weight, or its transposed [K/8, N] view (vLLM's W4A16
// kernel passes that). Both hold the same N-major bytes, so the layout is read
// from the strides. A misread swaps N and K/8, which the weight_scales and
// input K checks reject, except in these cases that are not detected:
// - N == K/8: a contiguous copy of the transposed view (.t().contiguous()) is
//   K-major but has the strides of [N, K/8], so it is read as [N, K/8] and
//   gives wrong output.
// - N == 1 or K == 8: the stride of a size-1 dim carries no layout information
//   (both views count as contiguous, and e.g. .clone() may rewrite it), so the
//   weight can be read in the wrong orientation; the shape checks then raise.
struct WoqWeightDims {
  int64_t N;
  int64_t K_packed;
};

WoqWeightDims get_woq_weight_dims(const torch::stable::Tensor &weight) {
  ZENTORCH_CHECK(weight.dim() == 2, "weight must be 2D, got ", weight.dim(),
                 "D");
  if (weight.stride(1) == 1 && weight.stride(0) == weight.size(1)) {
    return {weight.size(0), weight.size(1)};
  }
  ZENTORCH_CHECK(weight.stride(0) == 1 && weight.stride(1) == weight.size(0),
                 "weight must be the int32 [N, K/8] tensor returned by "
                 "zentorch_woq_repack_weight, or its transposed [K/8, N] "
                 "view; got sizes [",
                 c10::Join(", ", weight.sizes()), "] and strides [",
                 c10::Join(", ", weight.strides()), "]");
  return {weight.size(1), weight.size(0)};
}

// ZenDNN reads weight_scales and weight_zero_points by their sizes only, so
// both must be contiguous [K/group_size, N]. Checked only with
// ZENTORCH_ENABLE_CHECKS=1.
void check_woq_scales(
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    std::string_view zentorch_op_name) {
  if (!zentorch_checks_enabled()) {
    return;
  }
  ZENTORCH_CHECK(weight_scales.dim() == 2, zentorch_op_name,
                 ": weight_scales must be 2D [K/group_size, N], got ",
                 weight_scales.dim(), "D");
  check_contiguous(weight_scales, zentorch_op_name, "weight_scales");
  if (weight_zero_points.has_value()) {
    ZENTORCH_CHECK(weight_zero_points->dim() == 2, zentorch_op_name,
                   ": weight_zero_points must be 2D [K/group_size, N], got ",
                   weight_zero_points->dim(), "D");
    check_contiguous(*weight_zero_points, zentorch_op_name,
                     "weight_zero_points");
    ZENTORCH_CHECK(weight_zero_points->size(0) == weight_scales.size(0) &&
                       weight_zero_points->size(1) == weight_scales.size(1),
                   zentorch_op_name, ": weight_zero_points sizes [",
                   c10::Join(", ", weight_zero_points->sizes()),
                   "] must match weight_scales sizes [",
                   c10::Join(", ", weight_scales.sizes()), "]");
  }
}

} // namespace

void zentorch_woq_linear_impl(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const std::optional<torch::stable::Tensor> &bias,
    torch::stable::Tensor &result, const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const std::vector<int64_t> &post_op_ids,
    const std::vector<torch::stable::Tensor> &post_op_buffers,
    bool is_weight_prepacked, std::string zentorch_op_name) {

  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__;
  ZENTORCH_LOG(INFO) << "input sizes: [" << c10::Join(", ", input.sizes())
                     << "]";
  ZENTORCH_LOG(INFO) << "weight sizes: [" << c10::Join(", ", weight.sizes())
                     << "]";
  ZENTORCH_LOG(INFO) << "weight_scales sizes: ["
                     << c10::Join(", ", weight_scales.sizes()) << "]";
  ZENTORCH_LOG(INFO) << "result sizes: [" << c10::Join(", ", result.sizes())
                     << "]";
  ZENTORCH_LOG(INFO) << "post_op_ids size: " << post_op_ids.size();
  ZENTORCH_LOG(INFO) << "post_op_buffers size: " << post_op_buffers.size();

  ZENTORCH_CHECK(weight.scalar_type() == c10::kInt,
                 "weight must have dtype int32, got ", weight.scalar_type());
  const auto [N, K_packed] = get_woq_weight_dims(weight);
  ZENTORCH_CHECK(weight_scales.size(1) == N, "weight_scales dim 1 (",
                 weight_scales.size(1), ") must match the weight's N (", N,
                 "); a contiguous copy of the transposed [K/8, N] view is "
                 "read as [N, K/8]");
  const auto unpackedK = K_packed * kInt4PackedPerInt32;
  ZENTORCH_CHECK(input.size(1) == unpackedK, "input K (", input.size(1),
                 ") must match the weight's K (", unpackedK, ")");
  const auto num_groups = weight_scales.size(0);
  ZENTORCH_CHECK(num_groups > 0 && unpackedK % num_groups == 0,
                 "weight_scales dim 0 (", num_groups,
                 ") must be a divisor of K (", unpackedK, ")");

  // TODO: Consider moving weight_dtype selection to graph pass level.
  // Use u4 for unsigned int4 weights (asymmetric: zero_points provided),
  // s4 for signed int4 weights (symmetric: zero_points is None)
  const auto weight_dtype = weight_zero_points.has_value()
                                ? data_type_t::u4  // Asymmetric quantization
                                : data_type_t::s4; // Symmetric quantization

  // The prepack is symmetric s4, blocked for a bf16 activation. It carries no
  // metadata: the weight must come from zentorch_weight_prepack_for_s4_linear
  // with activation_dtype=bfloat16 and the group size of weight_scales, or the
  // output is wrong without an error. The zero-point and input-dtype checks run
  // only with ZENTORCH_ENABLE_CHECKS=1.
  if (is_weight_prepacked && zentorch_checks_enabled()) {
    ZENTORCH_CHECK(!weight_zero_points.has_value(), zentorch_op_name,
                   ": a prepacked weight cannot have weight_zero_points");
    ZENTORCH_CHECK(input.scalar_type() == c10::kBFloat16, zentorch_op_name,
                   ": a prepacked weight needs a bfloat16 input, got ",
                   input.scalar_type());
  }

  status_t status;
  const int int_env_value =
      EnvReader::getEnvVariableAsInt("USE_ZENDNN_MATMUL_DIRECT");
  const bool use_zendnnl_direct_kernel = static_cast<bool>(int_env_value);
  if (use_zendnnl_direct_kernel) {
    // Get dimensions at runtime (cannot use constexpr)
    // Weight is packed format [N, K/8]; unpacked it is [N, K], used as B^T.
    const auto M = input.size(0);
    const auto K = input.size(1);

    zendnnl::lowoha::matmul::matmul_quantization_params_t quantization_params{};

    // Setup per-group quantization parameters
    // weight scale
    quantization_params.wei_scale.buff = weight_scales.data_ptr();
    quantization_params.wei_scale.dt = get_zendnnl_dtype(weight_scales);
    quantization_params.wei_scale.dims = std::vector<int64_t>(
        weight_scales.sizes().begin(), weight_scales.sizes().end());

    // weight zero point
    if (weight_zero_points.has_value()) {
      quantization_params.wei_zp.buff = weight_zero_points->data_ptr();
      quantization_params.wei_zp.dt = get_zendnnl_dtype(*weight_zero_points);
      quantization_params.wei_zp.dims =
          std::vector<int64_t>(weight_zero_points->sizes().begin(),
                               weight_zero_points->sizes().end());
    }

    zendnnl::lowoha::matmul::matmul_data_types dtypes;
    dtypes.src = get_zendnnl_dtype(input);
    dtypes.wei = weight_dtype;
    dtypes.bias =
        bias.has_value() ? get_zendnnl_dtype(*bias) : data_type_t::none;
    dtypes.dst = get_zendnnl_dtype(result); // Match actual result tensor dtype

    zendnnl::lowoha::matmul::matmul_params params;
    params.dtypes = dtypes;
    // Add quantization params to matmul params
    params.quant_params = quantization_params;
    params.plugin_op = zentorch_op_name;
    if (is_weight_prepacked) {
      params.mem_format_b = 'r';
    }
    matmul_post_ops(params, result, post_op_ids, post_op_buffers);
    // Batch parameters
    zendnnl::lowoha::matmul::matmul_batch_params_t batch_params;
    batch_params.Batch_A = 1;
    batch_params.Batch_B = 1;

    // Get actual tensor strides
    // For row-major layout ('r'), leading dimension is the number of columns
    // lda = stride in first dimension for input (row-major)
    // ldb = K: the weight is [N, K] row-major, passed with transB = true
    // ldc = stride in first dimension for result (row-major)
    const auto lda = input.stride(0);
    const auto ldb = unpackedK;
    const auto ldc = N;

    status = zendnnl::lowoha::matmul::matmul_direct(
        'r', is_transposed(input), true /* transB */, M, N, K, 1.0f /* alpha */,
        input.data_ptr(), lda, weight.data_ptr(), ldb,
        bias.has_value() ? bias->data_ptr() : nullptr, 0.0f /* beta */,
        result.data_ptr(), ldc, true /* is_weights_const (required for WOQ) */,
        batch_params, params);

    ZENTORCH_CHECK(status == status_t::success, zentorch_op_name,
                   ": matmul_direct failed with status ",
                   static_cast<int>(status), " (M=", M, ", K=", K, ", N=", N,
                   "); the ZenDNN log has the reason");

    ZENTORCH_LOG(INFO) << "zendnnl_direct_kernel completed successfully";
    return;
  }

  // The Tensor-API path below always describes the weight as plain, so a
  // prepacked (blocked) weight is read correctly only by matmul_direct.
  ZENTORCH_CHECK(!is_weight_prepacked, zentorch_op_name,
                 ": a prepacked weight needs USE_ZENDNN_MATMUL_DIRECT=1");

  using tensor_opt_ref = std::optional<std::reference_wrapper<tensor_t>>;
  tensor_t woq_input, woq_weight, woq_result, woq_weight_scales,
      woq_weight_zero_points;

  set_zendnnl_tensor_attributes(input, woq_input, "woq_input",
                                false /* is_weight_prepacked */);

  tensor_opt_ref woq_weight_scales_opt_ref = std::nullopt;
  create_zendnnl_quantized_tensor(weight_scales, woq_weight_scales,
                                  "woq_weight_scales");
  woq_weight_scales_opt_ref = tensor_opt_ref(std::ref(woq_weight_scales));

  tensor_opt_ref woq_weight_zero_points_opt_ref = std::nullopt;
  if (weight_zero_points.has_value()) {
    create_zendnnl_quantized_tensor(*weight_zero_points, woq_weight_zero_points,
                                    "woq_weight_zero_points");
    woq_weight_zero_points_opt_ref =
        tensor_opt_ref(std::ref(woq_weight_zero_points));
  }

  set_zendnnl_tensor_attributes(
      weight.data_ptr(), weight_dtype, woq_weight, "woq_weight",
      false /* is_weight_prepacked */,
      {static_cast<size_t>(unpackedK),
       static_cast<size_t>(N)} /* tensor_sizes */,
      {1UL, static_cast<size_t>(unpackedK)} /* tensor_strides */,
      {} /* tensor_aligned_sizes */,
      static_cast<int64_t>(weight.numel() * 4) /* nbytes */,
      woq_weight_scales_opt_ref, woq_weight_zero_points_opt_ref);

  set_zendnnl_tensor_attributes(result, woq_result, "woq_result",
                                false /* is_weight_prepacked */);

  auto matmul_context = matmul_context_t();
  if (bias.has_value()) {
    tensor_t bias_tensor = tensor_t();
    unsigned long bias_numel = bias->numel();
    set_zendnnl_tensor_attributes(*bias, bias_tensor, "bias",
                                  false /* is_weight_prepacked */,
                                  {1UL, bias_numel}, {bias_numel, 1UL});
    set_matmul_context_attributes(matmul_context, woq_weight, post_op_ids,
                                  1.0f /* alpha */, bias_tensor);
  } else {
    set_matmul_context_attributes(matmul_context, woq_weight, post_op_ids,
                                  1.0f /* alpha */);
  }
  matmul_context.create();

  auto matmul_operator = matmul_operator_t();
  set_matmul_operator_attributes(matmul_operator, matmul_context, woq_input,
                                 woq_result, post_op_ids, post_op_buffers,
                                 zentorch_op_name);

  status = matmul_operator.execute();
  ZENTORCH_CHECK(status == status_t::success, "operator ",
                 matmul_operator.get_name(),
                 " execution failed for zentorch_matmul_impl.");
  ZENTORCH_LOG(INFO) << "Finished executing: " << __FUNCTION__ << "!\n";
}

// Core compute for the unary variants: writes the result into `out`. Shared by
// the allocating impl and the `.out` variant.
template <UNARY_POST_OP fuse>
void zentorch_woq_linear_unary_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const std::optional<torch::stable::Tensor> &bias, bool is_weight_prepacked,
    std::string zentorch_op_name, torch::stable::Tensor &out) {

  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__;

  check_woq_scales(weight_scales, weight_zero_points, zentorch_op_name);
  const int64_t n = weight_scales.size(1);
  // Validate the caller-supplied `out` (shape/contiguity) before viewing it;
  // gated behind ZENTORCH_ENABLE_CHECKS.
  check_matmul_out_tensor(input, n, out);

  // `input` is viewed as 2d for matmul computation.
  check_contiguous(input, zentorch_op_name);
  auto input_2d_view = get_2d_view(input);
  // `out` is viewed as 2d for matmul computation.
  auto out_2d = get_2d_view(out);

  // Set unary post ops.
  std::vector<torch::stable::Tensor> post_op_buffers = {};
  std::vector<int64_t> post_op_ids = {fuse};

  zentorch_woq_linear_impl(input_2d_view, weight, bias, out_2d, weight_scales,
                           weight_zero_points, post_op_ids, post_op_buffers,
                           is_weight_prepacked, zentorch_op_name);
}

template <UNARY_POST_OP fuse>
torch::stable::Tensor zentorch_woq_linear_unary(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const std::optional<torch::stable::Tensor> &bias, bool is_weight_prepacked,
    std::string zentorch_op_name) {

  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__;

  check_woq_scales(weight_scales, weight_zero_points, zentorch_op_name);
  const int64_t n = weight_scales.size(1);
  // `result` tensor's dtype will be same as input dtype.
  torch::stable::Tensor result =
      torch::stable::new_empty(input, get_matmul_output_sizes(input, n));

  zentorch_woq_linear_unary_out<fuse>(
      input, weight, weight_scales, weight_zero_points, bias,
      is_weight_prepacked, zentorch_op_name, result);

  return result;
}

// Core compute for the unary+binary variants: writes the result into `out`.
// Shared by the allocating impl and the `.out` variant.
template <UNARY_POST_OP fuse1, BINARY_POST_OP fuse2>
void zentorch_woq_linear_unary_binary_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const torch::stable::Tensor &binary_input,
    const std::optional<torch::stable::Tensor> &bias, bool is_weight_prepacked,
    std::string zentorch_op_name, torch::stable::Tensor &out) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__;

  check_woq_scales(weight_scales, weight_zero_points, zentorch_op_name);
  const int64_t n = weight_scales.size(1);
  check_matmul_out_tensor(input, n, out);

  // `input` is viewed as 2d for matmul computation.
  check_contiguous(input, zentorch_op_name);
  auto input_2d_view = get_2d_view(input);
  auto binary_input_2d_view = get_2d_view(get_contiguous_view(binary_input));
  // `out` is viewed as 2d for matmul computation.
  auto out_2d = get_2d_view(out);

  std::vector<torch::stable::Tensor> post_op_buffers = {binary_input_2d_view};
  std::vector<int64_t> post_op_ids = {fuse1, fuse2};

  ZENTORCH_LOG(INFO) << "Calling  zentorch_woq_linear_impl from "
                     << __FUNCTION__ << "!\n";

  zentorch_woq_linear_impl(input_2d_view, weight, bias, out_2d, weight_scales,
                           weight_zero_points, post_op_ids, post_op_buffers,
                           is_weight_prepacked, zentorch_op_name);
}

template <UNARY_POST_OP fuse1, BINARY_POST_OP fuse2>
inline torch::stable::Tensor zentorch_woq_linear_unary_binary(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const torch::stable::Tensor &binary_input,
    const std::optional<torch::stable::Tensor> &bias, bool is_weight_prepacked,
    std::string zentorch_op_name) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__;

  check_woq_scales(weight_scales, weight_zero_points, zentorch_op_name);
  const int64_t n = weight_scales.size(1);
  // `result` tensor's dtype will be same as input dtype.
  torch::stable::Tensor result =
      torch::stable::new_empty(input, get_matmul_output_sizes(input, n));

  zentorch_woq_linear_unary_binary_out<fuse1, fuse2>(
      input, weight, weight_scales, weight_zero_points, binary_input, bias,
      is_weight_prepacked, zentorch_op_name, result);
  return result;
}

// Core compute for the binary+binary variants: writes the result into `out`.
// Shared by the allocating impl and the `.out` variant.
template <BINARY_POST_OP fuse1, BINARY_POST_OP fuse2>
void zentorch_woq_linear_binary_binary_out(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const torch::stable::Tensor &binary1_input,
    const torch::stable::Tensor &binary2_input,
    const std::optional<torch::stable::Tensor> &bias, bool is_weight_prepacked,
    std::string zentorch_op_name, torch::stable::Tensor &out) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__;

  check_woq_scales(weight_scales, weight_zero_points, zentorch_op_name);
  const int64_t n = weight_scales.size(1);
  check_matmul_out_tensor(input, n, out);

  // `input` is viewed as 2d for matmul computation.
  check_contiguous(input, zentorch_op_name);
  auto input_2d_view = get_2d_view(input);
  auto binary1_input_2d_view = get_2d_view(get_contiguous_view(binary1_input));
  auto binary2_input_2d_view = get_2d_view(get_contiguous_view(binary2_input));
  // `out` is viewed as 2d for matmul computation.
  auto out_2d = get_2d_view(out);

  std::vector<torch::stable::Tensor> post_op_buffers = {binary1_input_2d_view,
                                                        binary2_input_2d_view};
  std::vector<int64_t> post_op_ids = {fuse1, fuse2};

  ZENTORCH_LOG(INFO) << "Calling  zentorch_woq_linear_impl from "
                     << __FUNCTION__ << "!\n";

  zentorch_woq_linear_impl(input_2d_view, weight, bias, out_2d, weight_scales,
                           weight_zero_points, post_op_ids, post_op_buffers,
                           is_weight_prepacked, zentorch_op_name);
}

template <BINARY_POST_OP fuse1, BINARY_POST_OP fuse2>
inline torch::stable::Tensor zentorch_woq_linear_binary_binary(
    const torch::stable::Tensor &input, const torch::stable::Tensor &weight,
    const torch::stable::Tensor &weight_scales,
    const std::optional<torch::stable::Tensor> &weight_zero_points,
    const torch::stable::Tensor &binary1_input,
    const torch::stable::Tensor &binary2_input,
    const std::optional<torch::stable::Tensor> &bias, bool is_weight_prepacked,
    std::string zentorch_op_name) {
  ZENTORCH_LOG(INFO) << "[" << __FILE__ << ": " << __LINE__ << "] "
                     << "Executing function: " << __FUNCTION__;

  check_woq_scales(weight_scales, weight_zero_points, zentorch_op_name);
  const int64_t n = weight_scales.size(1);
  // `result` tensor's dtype will be same as input dtype.
  torch::stable::Tensor result =
      torch::stable::new_empty(input, get_matmul_output_sizes(input, n));

  zentorch_woq_linear_binary_binary_out<fuse1, fuse2>(
      input, weight, weight_scales, weight_zero_points, binary1_input,
      binary2_input, bias, is_weight_prepacked, zentorch_op_name, result);
  return result;
}

torch::stable::Tensor
zentorch_woq_repack_weight(const torch::stable::Tensor &unpacked_weight) {
  ZENTORCH_CHECK(unpacked_weight.scalar_type() == c10::kChar,
                 "unpacked_weight must have dtype int8, got ",
                 unpacked_weight.scalar_type());
  ZENTORCH_CHECK(unpacked_weight.dim() == 2, "unpacked_weight must be 2D, got ",
                 unpacked_weight.dim(), "D");

  int N = unpacked_weight.size(0);
  int K = unpacked_weight.size(1);
  // Pack 8 int4 columns into 1 int32, reducing column count by 8x
  constexpr int pack_num = 8;
  int K_packed = K / pack_num;

  ZENTORCH_CHECK(K >= pack_num, "K must be at least ", pack_num, ", got ", K);
  ZENTORCH_CHECK(K % pack_num == 0, "K must be divisible by ", pack_num,
                 ", got ", K);

  int8_t *weight_data = unpacked_weight.mutable_data_ptr<int8_t>();

  // Tensor for row-wise repacked weights [N, K/8], dtype int32
  std::vector<int64_t> packed_sizes = {N, K_packed};
  torch::stable::Tensor weight_packed_rowwise = torch::stable::empty(
      packed_sizes, c10::kInt, std::nullopt, unpacked_weight.device());
  int32_t *packed_rowwise_data =
      weight_packed_rowwise.mutable_data_ptr<int32_t>();

  // Process each row independently (parallelized)
  torch::stable::parallel_for(0, N, 0, [&](int64_t begin, int64_t end) {
    for (const auto n : c10::irange(begin, end)) {
      // Get pointer to current row in unpacked data
      const int8_t *row_src = weight_data + n * K;

      // Get pointer to current row in row-wise packed data
      // Each row of K values packs into K/8 int32 values
      int32_t *row_dst = packed_rowwise_data + n * K_packed;

      // Pack groups of 8 consecutive values into one int32
      for (int c = 0; c < K_packed; c++) {
        int32_t packed = 0;
        int base_col = c * pack_num;

        // Nibble i of the int32 holds column i: on little-endian, the packed
        // s4 byte stream zendnnl reads.
        for (int i = 0; i < pack_num; i++) {
          int8_t val = row_src[base_col + i];
          // Mask to 4 bits and shift to correct position
          packed |= static_cast<int32_t>(val & 0x0F) << (i * 4);
        }

        row_dst[c] = packed;
      }
    }
  });

  return weight_packed_rowwise;
}

STABLE_TORCH_LIBRARY_FRAGMENT(zentorch, m) {
  m.def("zentorch_woq_linear(Tensor input, Tensor weight, Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor? bias=None, *, bool "
        "is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear') -> Tensor");
  m.def("zentorch_woq_linear_relu(Tensor input, Tensor weight,Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor? bias=None, *, bool "
        "is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear_relu') -> Tensor");

  m.def("zentorch_woq_linear_sigmoid(Tensor input, Tensor weight,Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor? bias=None, *, bool "
        "is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear_sigmoid') -> Tensor");

  m.def(
      "zentorch_woq_linear_gelu_tanh(Tensor input, Tensor weight,Tensor "
      "weight_scales, Tensor? weight_zero_points, Tensor? bias=None, *, bool "
      "is_weight_prepacked=False, str "
      "zentorch_op_name='zentorch::zentorch_woq_linear_gelu_tanh') -> Tensor");

  m.def("zentorch_woq_linear_gelu_erf(Tensor input, Tensor weight,Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor? bias=None, *, bool "
        "is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear_gelu_erf') -> Tensor");

  m.def("zentorch_woq_linear_add(Tensor input, Tensor weight, Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor add_input, Tensor? "
        "bias=None, *, bool is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear_add') -> Tensor",
        {at::Tag::needs_fixed_stride_order});
  m.def("zentorch_woq_linear_mul_add(Tensor input, Tensor weight,Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor mul_input, Tensor "
        "add_input, Tensor? bias=None, *, bool is_weight_prepacked=False, str "
        "zentorch_op_name= 'zentorch::zentorch_woq_linear_mul_add') -> Tensor",
        {at::Tag::needs_fixed_stride_order});
  m.def(
      "zentorch_woq_linear_add_add(Tensor input, Tensor weight,Tensor "
      "weight_scales, Tensor? weight_zero_points, Tensor add_input, Tensor "
      "add_input_2, Tensor? bias=None, *, bool is_weight_prepacked=False, str "
      "zentorch_op_name='zentorch::zentorch_woq_linear_add_add') -> Tensor",
      {at::Tag::needs_fixed_stride_order});

  // `.out` variants:
  m.def("zentorch_woq_linear.out(Tensor input, Tensor weight, Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor? bias=None, bool "
        "is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear_out', *, Tensor(a!) "
        "out) -> ()");
  m.def("zentorch_woq_linear_relu.out(Tensor input, Tensor weight, Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor? bias=None, bool "
        "is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear_relu_out', *, "
        "Tensor(a!) out) -> ()");
  m.def("zentorch_woq_linear_sigmoid.out(Tensor input, Tensor weight, Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor? bias=None, bool "
        "is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear_sigmoid_out', *, "
        "Tensor(a!) out) -> ()");
  m.def("zentorch_woq_linear_gelu_tanh.out(Tensor input, Tensor weight, Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor? bias=None, bool "
        "is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear_gelu_tanh_out', *, "
        "Tensor(a!) out) -> ()");
  m.def("zentorch_woq_linear_gelu_erf.out(Tensor input, Tensor weight, Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor? bias=None, bool "
        "is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear_gelu_erf_out', *, "
        "Tensor(a!) out) -> ()");

  m.def("zentorch_woq_linear_add.out(Tensor input, Tensor weight, Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor add_input, Tensor? "
        "bias=None, bool is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear_add_out', *, "
        "Tensor(a!) out) -> ()",
        {at::Tag::needs_fixed_stride_order});
  m.def("zentorch_woq_linear_mul_add.out(Tensor input, Tensor weight,Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor mul_input, Tensor "
        "add_input, Tensor? bias=None, bool is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear_mul_add_out', *, "
        "Tensor(a!) out) -> ()",
        {at::Tag::needs_fixed_stride_order});
  m.def("zentorch_woq_linear_add_add.out(Tensor input, Tensor weight,Tensor "
        "weight_scales, Tensor? weight_zero_points, Tensor add_input, Tensor "
        "add_input_2, Tensor? bias=None, bool is_weight_prepacked=False, str "
        "zentorch_op_name='zentorch::zentorch_woq_linear_add_add_out', *, "
        "Tensor(a!) out) -> ()",
        {at::Tag::needs_fixed_stride_order});

  m.def("zentorch_woq_repack_weight(Tensor unpacked_weight) -> Tensor");
}

STABLE_TORCH_LIBRARY_IMPL(zentorch, CPU, m) {
  m.impl(
      "zentorch_woq_linear",
      TORCH_BOX(
          (&zentorch::zentorch_woq_linear_unary<UNARY_POST_OP::POST_OP_NONE>)));

  m.impl(
      "zentorch_woq_linear_relu",
      TORCH_BOX((&zentorch::zentorch_woq_linear_unary<UNARY_POST_OP::RELU>)));

  m.impl("zentorch_woq_linear_sigmoid",
         TORCH_BOX(
             (&zentorch::zentorch_woq_linear_unary<UNARY_POST_OP::SIGMOID>)));

  m.impl("zentorch_woq_linear_add",
         TORCH_BOX((&zentorch::zentorch_woq_linear_unary_binary<
                    UNARY_POST_OP::POST_OP_NONE, BINARY_POST_OP::ADD>)));

  m.impl("zentorch_woq_linear_gelu_tanh",
         TORCH_BOX(
             (&zentorch::zentorch_woq_linear_unary<UNARY_POST_OP::GELU_TANH>)));

  m.impl("zentorch_woq_linear_gelu_erf",
         TORCH_BOX(
             (&zentorch::zentorch_woq_linear_unary<UNARY_POST_OP::GELU_ERF>)));

  m.impl("zentorch_woq_linear_mul_add",
         TORCH_BOX((&zentorch::zentorch_woq_linear_binary_binary<
                    BINARY_POST_OP::MUL, BINARY_POST_OP::ADD>)));
  m.impl("zentorch_woq_linear_add_add",
         TORCH_BOX((&zentorch::zentorch_woq_linear_binary_binary<
                    BINARY_POST_OP::ADD, BINARY_POST_OP::ADD>)));

  m.impl("zentorch_woq_linear.out",
         TORCH_BOX((&zentorch::zentorch_woq_linear_unary_out<
                    UNARY_POST_OP::POST_OP_NONE>)));
  m.impl("zentorch_woq_linear_relu.out",
         TORCH_BOX(
             (&zentorch::zentorch_woq_linear_unary_out<UNARY_POST_OP::RELU>)));
  m.impl(
      "zentorch_woq_linear_sigmoid.out",
      TORCH_BOX(
          (&zentorch::zentorch_woq_linear_unary_out<UNARY_POST_OP::SIGMOID>)));
  m.impl(
      "zentorch_woq_linear_gelu_tanh.out",
      TORCH_BOX((
          &zentorch::zentorch_woq_linear_unary_out<UNARY_POST_OP::GELU_TANH>)));
  m.impl(
      "zentorch_woq_linear_gelu_erf.out",
      TORCH_BOX(
          (&zentorch::zentorch_woq_linear_unary_out<UNARY_POST_OP::GELU_ERF>)));

  m.impl("zentorch_woq_linear_add.out",
         TORCH_BOX((&zentorch::zentorch_woq_linear_unary_binary_out<
                    UNARY_POST_OP::POST_OP_NONE, BINARY_POST_OP::ADD>)));
  m.impl("zentorch_woq_linear_mul_add.out",
         TORCH_BOX((&zentorch::zentorch_woq_linear_binary_binary_out<
                    BINARY_POST_OP::MUL, BINARY_POST_OP::ADD>)));
  m.impl("zentorch_woq_linear_add_add.out",
         TORCH_BOX((&zentorch::zentorch_woq_linear_binary_binary_out<
                    BINARY_POST_OP::ADD, BINARY_POST_OP::ADD>)));

  m.impl("zentorch_woq_repack_weight",
         TORCH_BOX(&zentorch::zentorch_woq_repack_weight));
}

} // namespace zentorch
