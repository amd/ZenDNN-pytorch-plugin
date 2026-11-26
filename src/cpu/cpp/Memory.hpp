/******************************************************************************
 * Copyright (c) 2023-2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 ******************************************************************************/

#pragma once

#include "Utils.hpp"
#include <functional> // For std::reference_wrapper, std::ref, std::cref
#include <optional>   // For std::optional, std::nullopt

#include "zendnnl.hpp"

#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

using namespace zendnnl::interface;

namespace zentorch {

inline data_type_t get_zendnnl_dtype(c10::ScalarType dtype) {
  switch (dtype) {
  case c10::kByte:
    return data_type_t::u8;
  case c10::kChar:
    return data_type_t::s8;
  case c10::kInt:
    return data_type_t::s32;
  case c10::kLong:
    return data_type_t::s64;
  case c10::kFloat:
    return data_type_t::f32;
  case c10::kBFloat16:
    return data_type_t::bf16;
  case c10::kQUInt8:
    return data_type_t::u8;
  case c10::kQInt8:
    return data_type_t::s8;
  case c10::kHalf:
    return data_type_t::f16;
  case c10::ScalarType::Float8_e8m0fnu:
    return data_type_t::f8_e8m0;
  default:
    ZENTORCH_CHECK(false, "Unsupported data type.");
    return data_type_t::f32; // unreachable; satisfies -Werror=return-type
  }
}

template <typename TensorT>
inline data_type_t get_zendnnl_dtype(const TensorT &tensor) {
  return get_zendnnl_dtype(tensor.scalar_type());
}

/**
 * @brief Sets zendnnl tensor attributes from raw pointer and explicit
 * parameters.
 *
 * This is the core implementation that directly configures the zendnnl tensor
 * object with all the necessary metadata for tensor operations in the zendnnl
 * backend.
 *
 * @param at_tensor_ptr       Raw pointer to the tensor data buffer.
 * @param zendnnl_dtype       The zendnnl data type.
 * @param zendnnl_tensor      Reference to the zendnnl tensor object to be
 * configured.
 * @param tensor_name         Human-readable name for debugging/logging
 * purposes.
 * @param is_weight_prepacked Flag indicating if this is a pre-packed weight
 * tensor (which requires blocked layout for optimized access).
 * @param tensor_sizes        Dimensions of the tensor.
 * @param tensor_strides      Stride in each dimension.
 * @param tensor_aligned_sizes Padded/aligned dimensions.
 * @param nbytes              Total size of the tensor data in bytes.
 * @param scales_opt_ref      Optional reference to the tensor_t object that
 * represents the scales of the incoming aten tensor pointer. (by default
 * std::nullopt)
 * @param zero_points_opt_ref Optional reference to the tensor_t object that
 * represents the zero points of the incoming aten tensor pointer. (by default
 * std::nullopt)
 *
 * @note All parameters are mandatory and must not be empty or null, except for
 *       the quantization scale and zero point parameters which are optional.
 *
 * @warning This variant of the function must only be used in special cases
 * where all parameters are known and provided explicitly, since we are working
 *          with buffer pointers directly. In all general cases, use the
 * convenience wrapper of the function.
 */
inline void set_zendnnl_tensor_attributes(
    void *at_tensor_ptr, const data_type_t &zendnnl_dtype,
    tensor_t &zendnnl_tensor, const std::string_view &tensor_name,
    const bool &is_weight_prepacked,
    const std::vector<unsigned long> &tensor_sizes,
    const std::vector<unsigned long> &tensor_strides,
    const std::vector<unsigned long> &tensor_aligned_sizes,
    const int64_t &nbytes,
    std::optional<std::reference_wrapper<tensor_t>> scales_opt_ref =
        std::nullopt,
    std::optional<std::reference_wrapper<tensor_t>> zero_points_opt_ref =
        std::nullopt) {

  zendnnl_tensor.set_name(static_cast<std::string>(tensor_name))
      .set_data_type(zendnnl_dtype)
      .set_storage(at_tensor_ptr, nbytes)
      .set_size(tensor_sizes)
      .set_stride(tensor_strides);

  if (!tensor_aligned_sizes.empty()) {
    zendnnl_tensor.set_aligned_size(tensor_aligned_sizes);
  }

  if (is_weight_prepacked) {
    zendnnl_tensor.set_layout(tensor_layout_t::blocked);
  }

  if (scales_opt_ref.has_value()) {
    tensor_t &scales = scales_opt_ref->get();
    zendnnl_tensor.set_quant_scale(scales);
  }

  if (zero_points_opt_ref.has_value()) {
    tensor_t &zero_points = zero_points_opt_ref->get();
    zendnnl_tensor.set_quant_zero_point(zero_points);
  }

  zendnnl_tensor.create();

  ZENTORCH_CHECK(zendnnl_tensor.check(), "tensor creation of ",
                 zendnnl_tensor.get_name(),
                 " failed. Size: ", zendnnl_tensor.get_size(),
                 " Stride: ", zendnnl_tensor.get_stride());
}

/**
 * @brief Convenience wrapper that extracts attributes from a PyTorch tensor
 *        and forwards them to the inner variant.
 *
 * Works with both at::Tensor and torch::stable::Tensor.
 *
 * @param tensor              PyTorch tensor to extract properties from.
 * @param zendnnl_tensor      Reference to zendnnl tensor object to configure.
 * @param tensor_name         Name for the tensor (for debugging/logging).
 * @param is_weight_prepacked Whether this is a pre-packed weight.
 *                            (by default false)
 * @param tensor_sizes        Optional override for tensor dimensions.
 *                            Uses tensor.sizes() if empty.
 *                            (by default empty)
 * @param tensor_strides      Optional override for strides.
 *                            Uses tensor.strides() if empty.
 *                            (by default empty)
 * @param tensor_aligned_sizes Optional aligned dimensions for SIMD
 * optimization. (by default empty)
 * @param nbytes              Optional override for byte count.
 *                            Uses tensor.numel() * tensor.element_size() if -1.
 *                            (by default -1)
 * @param scales_opt_ref      Optional reference to the tensor_t object that
 * represents the scales of the incoming tensor. (by default std::nullopt)
 * @param zero_points_opt_ref Optional reference to the tensor_t object that
 * represents the zero points of the incoming tensor. (by default
 * std::nullopt)
 *
 * @see set_zendnnl_tensor_attributes(void*, const data_type_t&, tensor_t&,
 *      const std::string_view&, const bool&, const std::vector<unsigned long>&,
 *      const std::vector<unsigned long>&, const std::vector<unsigned long>&,
 *      const int64_t&, std::optional<std::reference_wrapper<tensor_t>>,
 *      std::optional<std::reference_wrapper<tensor_t>>)
 */
template <typename TensorT>
inline void set_zendnnl_tensor_attributes(
    const TensorT &tensor, tensor_t &zendnnl_tensor,
    const std::string_view &tensor_name,
    const bool &is_weight_prepacked = false,
    const std::vector<unsigned long> &tensor_sizes = {},
    const std::vector<unsigned long> &tensor_strides = {},
    const std::vector<unsigned long> &tensor_aligned_sizes = {},
    const int64_t &nbytes = -1,
    std::optional<std::reference_wrapper<tensor_t>> scales_opt_ref =
        std::nullopt,
    std::optional<std::reference_wrapper<tensor_t>> zero_points_opt_ref =
        std::nullopt) {

  void *tensor_ptr = tensor.data_ptr();
  const auto sizes_ref = tensor.sizes();
  const auto strides_ref = tensor.strides();

  const std::vector<unsigned long> zendnnl_tensor_sizes =
      tensor_sizes.empty()
          ? std::vector<unsigned long>(sizes_ref.begin(), sizes_ref.end())
          : tensor_sizes;
  const std::vector<unsigned long> zendnnl_tensor_strides =
      tensor_strides.empty()
          ? std::vector<unsigned long>(strides_ref.begin(), strides_ref.end())
          : tensor_strides;

  set_zendnnl_tensor_attributes(
      tensor_ptr, get_zendnnl_dtype(tensor), zendnnl_tensor, tensor_name,
      is_weight_prepacked, zendnnl_tensor_sizes, zendnnl_tensor_strides,
      tensor_aligned_sizes,
      nbytes == -1
          ? static_cast<int64_t>(tensor.numel() * tensor.element_size())
          : nbytes,
      scales_opt_ref, zero_points_opt_ref);
}

} // namespace zentorch
