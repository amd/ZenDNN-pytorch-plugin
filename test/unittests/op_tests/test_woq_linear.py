# ******************************************************************************
# Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import os
import unittest
import torch
from torch import nn
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: 402
    WOQTestCase,
    has_zentorch,
    run_tests,
    compiled_frozen_reference,
    woq_dtypes,
    batch_opt,
    in_features_opt,
    out_features_opt,
    woq_bias_opt,
    input_dim_opt,
    DataTypes,
    Range,
)

# The scale and zero-point checks run only with ZENTORCH_ENABLE_CHECKS=1, which
# zentorch reads once at startup.
CHECKS_ENABLED = os.environ.get("ZENTORCH_ENABLE_CHECKS") == "1"


# NOTE: Zentorch fused ops are compared against a torch.compile reference model so that
# torch fuses the linear with its post-ops, giving a fused baseline to validate against.
class WOQ_Linear_Gelu_Model(nn.Module):
    """Reference model for WOQ linear + GELU.
    Args:
        dq_weight:   Dequantized weight, shape ``(out_features, in_features)``.
        bias:        Optional additive bias, shape ``(out_features,)``.
        approximate: GELU approximation mode, ``"none"`` (erf) or ``"tanh"``.
    """

    def __init__(self, dq_weight, bias=None, approximate="none"):
        super().__init__()
        self.register_buffer("dq_weight", dq_weight)
        self.register_buffer("bias", bias)
        self.approximate = approximate

    def forward(self, x):
        out = torch.nn.functional.linear(x, self.dq_weight, self.bias)
        return torch.nn.functional.gelu(out, approximate=self.approximate)


class WOQ_Linear_Add_Add_Model(nn.Module):
    """Reference model for WOQ linear + add + add.
    Args:
        dq_weight: Dequantized weight, shape ``(out_features, in_features)``.
        bias:      Optional additive bias, shape ``(out_features,)``.
    """

    def __init__(self, dq_weight, bias=None):
        super().__init__()
        self.register_buffer("dq_weight", dq_weight)
        self.register_buffer("bias", bias)

    def forward(self, x, add_input, add_input_2):
        out = torch.nn.functional.linear(x, self.dq_weight, self.bias)
        return out + add_input + add_input_2


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_WOQLinear(WOQTestCase):
    qmin, qmax = -8, 7

    def quantize_weight(self, weight):
        """
        Quantize weight to int4 format with per-channel symmetric quantization.

        Args:
            weight: Original weight tensor (out_features, in_features)

        Returns:
            quantized_weight: Quantized weight (int8)
            scale: Scale tensor for dequantization (out_features, 1) - float32
            zero_point: Zero point tensor (out_features, 1) - int8, all zeros for symmetric
        """
        # Calculate per-channel max absolute value for symmetric quantization
        weight_absmax = weight.abs().max(dim=1, keepdim=True)[0]

        # Calculate scale for symmetric quantization.
        # Scale maps [-weight_absmax, weight_absmax] to [qmin, qmax]
        scale = weight_absmax / max(abs(self.qmin), abs(self.qmax))
        scale = torch.clamp(scale, min=1e-8).to(torch.float32)

        # Quantize the weight
        quantized_weight = torch.clamp(
            torch.round(weight / scale), self.qmin, self.qmax
        ).to(torch.int8)
        zero_point = torch.zeros_like(scale, dtype=torch.int8)
        return quantized_weight, scale, zero_point

    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=woq_bias_opt,
        input_dim_opt_list=input_dim_opt,
    )
    @torch.inference_mode()
    def test_woq_linear_accuracy(self):
        """Test accuracy of WOQ linear against PyTorch linear with dequantized weights."""
        # Get all pre-created tensors from hypothesis
        input = self.data.woq_input
        original_weight = self.data.woq_weight
        bias = self.data.woq_bias

        # Quantize weight
        quantized_weight, scale, _ = self.quantize_weight(original_weight)

        # Pack the quantized weight
        packed_weight = torch.ops.zentorch.zentorch_woq_repack_weight(
            quantized_weight
        )
        woq_dtype = DataTypes.get_torch_type(self.data.dtype)
        # Dequantize weight for reference (scale is already (out_features, 1))
        dq_weight = quantized_weight.to(woq_dtype) * scale

        # Run zentorch WOQ linear (expects scale as (out_features, 1))
        zentorch_result = torch.ops.zentorch.zentorch_woq_linear(
            input, packed_weight, scale.transpose(0, 1), None, bias
        )
        # vLLM's W4A16 kernel passes the transposed [K/8, N] view of the same bytes.
        zentorch_result_t = torch.ops.zentorch.zentorch_woq_linear(
            input, packed_weight.t(), scale.transpose(0, 1), None, bias
        )
        self.assertEqual(zentorch_result_t, zentorch_result, atol=0, rtol=0)
        # Run PyTorch linear with dequantized weight
        pytorch_result = torch.nn.functional.linear(input, dq_weight.to(woq_dtype), bias)

        # Compare results
        self.assertTrue(
            torch.allclose(zentorch_result, pytorch_result, rtol=1e-3, atol=1e-3),
            "Zentorch WOQ result does not match PyTorch DQ result.",
        )

    # N == K/8 (K = 128, N = 16) is the shape where a contiguous copy of the
    # transposed view has the strides of the [N, K/8] repack output.
    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=[128],
        out_features_opt_list=[16],
        bias_opt_list=woq_bias_opt,
        input_dim_opt_list=input_dim_opt,
    )
    @torch.inference_mode()
    def test_woq_linear_square_accuracy(self):
        """Both weight layouts against the dequant reference when N == K/8."""
        input = self.data.woq_input
        bias = self.data.woq_bias
        quantized_weight, scale, _ = self.quantize_weight(self.data.woq_weight)
        packed_weight = torch.ops.zentorch.zentorch_woq_repack_weight(
            quantized_weight
        )
        self.assertEqual(packed_weight.size(0), packed_weight.size(1))
        woq_dtype = DataTypes.get_torch_type(self.data.dtype)
        dq_weight = quantized_weight.to(woq_dtype) * scale
        pytorch_result = torch.nn.functional.linear(input, dq_weight.to(woq_dtype), bias)

        for name, weight in (("[N, K/8]", packed_weight), ("[K/8, N] view", packed_weight.t())):
            zentorch_result = torch.ops.zentorch.zentorch_woq_linear(
                input, weight, scale.transpose(0, 1), None, bias
            )
            self.assertTrue(
                torch.allclose(zentorch_result, pytorch_result, rtol=1e-3, atol=1e-3),
                f"Zentorch WOQ result with the {name} weight does not match PyTorch DQ result.",
            )

    @staticmethod
    def _quantize_weight_per_group_u4(weight, group_size):
        """Asymmetric per-group uint4 quantization of a [N, K] weight, as vLLM's
        uint4 W4A16 kernel passes it: values in [0, 15] (int8 [N, K]), float32
        scales and int8 zero points, both [G, N], and the [N, K] float32
        dequantized weight."""
        n, k = weight.shape
        w = weight.float().reshape(n, k // group_size, group_size)
        w_min, w_max = w.amin(dim=2), w.amax(dim=2)
        scale = ((w_max - w_min) / 15).clamp(min=1e-8)
        zero_point = torch.clamp(torch.round(-w_min / scale), 0, 15)
        q = torch.clamp(torch.round(w / scale.unsqueeze(2)) + zero_point.unsqueeze(2), 0, 15)
        dq_weight = ((q - zero_point.unsqueeze(2)) * scale.unsqueeze(2)).reshape(n, k)
        return (
            q.reshape(n, k).to(torch.int8),
            scale.t().contiguous(),
            zero_point.to(torch.int8).t().contiguous(),
            dq_weight,
        )

    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=woq_bias_opt,
        input_dim_opt_list=input_dim_opt,
        group_size_opt_list=[16, 32],
    )
    @torch.inference_mode()
    def test_woq_linear_asymmetric_accuracy(self):
        """uint4 weight with per-group zero points, both weight layouts against
        the dequant reference."""
        input = self.data.woq_input
        bias = self.data.woq_bias
        quantized_weight, scales, zero_points, dq_weight = self._quantize_weight_per_group_u4(
            self.data.woq_weight, self.data.group_size
        )
        packed_weight = torch.ops.zentorch.zentorch_woq_repack_weight(quantized_weight)
        woq_dtype = DataTypes.get_torch_type(self.data.dtype)
        pytorch_result = torch.nn.functional.linear(input, dq_weight.to(woq_dtype), bias)

        for name, weight in (("[N, K/8]", packed_weight), ("[K/8, N] view", packed_weight.t())):
            with self.subTest(weight=name):
                zentorch_result = torch.ops.zentorch.zentorch_woq_linear(
                    input, weight, scales, zero_points, bias
                )
                self.assertEqual(zentorch_result, pytorch_result, atol=1e-3, rtol=1e-3)

    def _woq_setup(self, bias=False):
        """Create packed weight, scales, and reference dq_weight from pre-created tensors."""
        input_t = self.data.woq_input
        original_weight = self.data.woq_weight
        bias_t = self.data.woq_bias if bias else None

        quantized_weight, scale, _ = self.quantize_weight(original_weight)
        packed_weight = torch.ops.zentorch.zentorch_woq_repack_weight(
            quantized_weight
        )
        woq_dtype = DataTypes.get_torch_type(self.data.dtype)
        scale_t = scale.transpose(0, 1).contiguous()
        dq_weight = quantized_weight.to(woq_dtype) * scale.to(woq_dtype)
        return input_t, packed_weight, scale_t, dq_weight, bias_t

    def _assert_woq_fused_output_sanity(self, result, op_name):
        """Assert fused WOQ op output has correct shape, dtype, and finite values."""
        # Derive expected shape from input shape plus out_features as trailing dim
        expected_shape = self.data.woq_input.shape[:-1] + (self.data.out_features,)
        woq_dtype = DataTypes.get_torch_type(self.data.dtype)
        self.assertEqual(result.shape, expected_shape, f"{op_name}: wrong output shape")
        self.assertEqual(result.dtype, woq_dtype, f"{op_name}: wrong output dtype")
        self.assertTrue(torch.isfinite(result).all(), f"{op_name}: output contains inf/nan")

    # Fused post-ops (GELU, binary) can have slightly larger numerical error than
    # plain WOQ linear; use rtol/atol 1e-2 for comparison with dq_output reference.
    _fused_rtol, _fused_atol = 1e-2, 1e-2

    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=woq_bias_opt,
        input_dim_opt_list=input_dim_opt,
    )
    @torch.inference_mode()
    def test_woq_linear_gelu_tanh_accuracy(self):
        """Test accuracy of WOQ linear + GELU(tanh) against dq linear + gelu(tanh)."""
        input_t, packed_weight, scale_t, dq_weight, bias_t = self._woq_setup(bias=self.data.with_bias)
        zentorch_result = torch.ops.zentorch.zentorch_woq_linear_gelu_tanh(
            input_t, packed_weight, scale_t, None, bias_t
        )
        woq_dtype = DataTypes.get_torch_type(self.data.dtype)

        ref_model = WOQ_Linear_Gelu_Model(
            dq_weight.to(woq_dtype), bias_t, approximate="tanh"
        )
        pytorch_result = compiled_frozen_reference(ref_model, input_t)

        self._assert_woq_fused_output_sanity(zentorch_result, "zentorch_woq_linear_gelu_tanh")
        self.assertTrue(
            torch.allclose(zentorch_result, pytorch_result, rtol=self._fused_rtol, atol=self._fused_atol),
            "zentorch_woq_linear_gelu_tanh does not match dq linear + gelu(tanh).",
        )

    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=woq_bias_opt,
        input_dim_opt_list=input_dim_opt,
    )
    @torch.inference_mode()
    def test_woq_linear_gelu_erf_accuracy(self):
        """Test accuracy of WOQ linear + GELU(erf) against dq linear + gelu(none)."""
        input_t, packed_weight, scale_t, dq_weight, bias_t = self._woq_setup(bias=self.data.with_bias)
        zentorch_result = torch.ops.zentorch.zentorch_woq_linear_gelu_erf(
            input_t, packed_weight, scale_t, None, bias_t
        )
        woq_dtype = DataTypes.get_torch_type(self.data.dtype)

        ref_model = WOQ_Linear_Gelu_Model(
            dq_weight.to(woq_dtype), bias_t, approximate="none"
        )
        pytorch_result = compiled_frozen_reference(ref_model, input_t)

        self._assert_woq_fused_output_sanity(zentorch_result, "zentorch_woq_linear_gelu_erf")
        self.assertTrue(
            torch.allclose(zentorch_result, pytorch_result, rtol=self._fused_rtol, atol=self._fused_atol),
            "zentorch_woq_linear_gelu_erf does not match dq linear + gelu(erf).",
        )

    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=woq_bias_opt,
        input_dim_opt_list=input_dim_opt,
    )
    @torch.inference_mode()
    def test_woq_linear_mul_add_accuracy(self):
        """Test accuracy of WOQ linear + mul + add against dq linear then (out * mul) + add."""
        input_t, packed_weight, scale_t, dq_weight, bias_t = self._woq_setup(bias=self.data.with_bias)
        mul_input = self.data.woq_mul_input
        add_input = self.data.woq_add_input
        zentorch_result = torch.ops.zentorch.zentorch_woq_linear_mul_add(
            input_t, packed_weight, scale_t, None, mul_input, add_input, bias_t
        )
        woq_dtype = DataTypes.get_torch_type(self.data.dtype)
        bias_ref = bias_t.float() if bias_t is not None else None
        dq_output = torch.nn.functional.linear(input_t.float(), dq_weight.float(), bias_ref)
        pytorch_result = (dq_output * mul_input.float() + add_input.float()).to(woq_dtype)
        self._assert_woq_fused_output_sanity(zentorch_result, "zentorch_woq_linear_mul_add")
        self.assertTrue(
            torch.allclose(zentorch_result, pytorch_result, rtol=self._fused_rtol, atol=self._fused_atol),
            "zentorch_woq_linear_mul_add does not match dq linear then (out * mul) + add.",
        )

    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=woq_bias_opt,
        input_dim_opt_list=input_dim_opt,
        time_out=20000,
    )
    @torch.inference_mode()
    def test_woq_linear_add_add_accuracy(self):
        """Test accuracy of WOQ linear + add + add against dq linear then out + add + add_2."""
        input_t, packed_weight, scale_t, dq_weight, bias_t = self._woq_setup(bias=self.data.with_bias)
        add_input = self.data.woq_add_input
        add_input_2 = self.data.woq_add_input_2
        zentorch_result = torch.ops.zentorch.zentorch_woq_linear_add_add(
            input_t, packed_weight, scale_t, None, add_input, add_input_2, bias_t
        )
        woq_dtype = DataTypes.get_torch_type(self.data.dtype)

        ref_model = WOQ_Linear_Add_Add_Model(dq_weight.to(woq_dtype), bias_t)
        pytorch_result = compiled_frozen_reference(
            ref_model, input_t, add_input, add_input_2
        )
        self._assert_woq_fused_output_sanity(zentorch_result, "zentorch_woq_linear_add_add")
        self.assertTrue(
            torch.allclose(zentorch_result, pytorch_result, rtol=self._fused_rtol, atol=self._fused_atol),
            "zentorch_woq_linear_add_add does not match dq linear then out + add + add_2.",
        )

    @torch.inference_mode()
    def test_woq_linear_rejects_strided_weight(self):
        n, k = 64, 256
        w_s4 = torch.randint(-8, 8, (n, 2 * k), dtype=torch.int8)
        packed = torch.ops.zentorch.zentorch_woq_repack_weight(w_s4)[:, ::2]
        scales = torch.ones(k // 64, n, dtype=torch.bfloat16)
        x = torch.randn(4, k, dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "transposed \\[K/8, N\\]"):
            torch.ops.zentorch.zentorch_woq_linear(x, packed, scales, None, None)

    @unittest.skipUnless(CHECKS_ENABLED, "Set ZENTORCH_ENABLE_CHECKS=1 before running")
    @torch.inference_mode()
    def test_woq_linear_rejects_bad_scales(self):
        n, k, groups = 64, 256, 4
        packed = torch.ops.zentorch.zentorch_woq_repack_weight(
            torch.randint(-8, 8, (n, k), dtype=torch.int8)
        )
        scales = torch.ones(groups, n, dtype=torch.bfloat16)
        x = torch.randn(4, k, dtype=torch.bfloat16)
        cases = (  # (expected error, weight_scales, weight_zero_points)
            ("weight_scales must be 2D", scales.reshape(-1), None),
            ("weight_scales must be contiguous", scales.t().contiguous().t(), None),
            ("weight_zero_points must be 2D", scales, torch.zeros(groups * n, dtype=torch.int8)),
            ("weight_zero_points must be contiguous", scales, torch.zeros(n, groups, dtype=torch.int8).t()),
            ("weight_zero_points sizes .* must match weight_scales sizes", scales,
             torch.zeros(groups, n // 2, dtype=torch.int8)),
        )
        for error, weight_scales, weight_zero_points in cases:
            with self.subTest(error=error), self.assertRaisesRegex(RuntimeError, error):
                torch.ops.zentorch.zentorch_woq_linear(
                    x, packed, weight_scales, weight_zero_points, None
                )

    @torch.inference_mode()
    def test_woq_linear_rejects_bad_input(self):
        """Checked regardless of ZENTORCH_ENABLE_CHECKS."""
        n, k = 64, 256
        w_s4 = torch.randint(-8, 8, (n, k), dtype=torch.int8)
        packed = torch.ops.zentorch.zentorch_woq_repack_weight(w_s4)
        scales = torch.ones(4, n, dtype=torch.bfloat16)
        x = torch.randn(4, k, dtype=torch.bfloat16)
        op = torch.ops.zentorch.zentorch_woq_linear
        with self.assertRaisesRegex(RuntimeError, "input K \\(264\\) must match the weight's K \\(256\\)"):
            op(torch.randn(4, k + 8, dtype=torch.bfloat16), packed, scales, None, None)
        with self.assertRaisesRegex(RuntimeError, "must be a divisor of K"):
            op(x, packed, torch.ones(3, n, dtype=torch.bfloat16), None, None)
        # A contiguous copy of the transposed view is read as [N, K/8].
        with self.assertRaisesRegex(RuntimeError, "contiguous copy of the transposed"):
            op(x, packed.t().contiguous(), scales, None, None)

    def _prepack(self, packed, group_size=0):
        prepacked = torch.ops.zentorch.zentorch_weight_prepack_for_s4_linear(
            packed, group_size, activation_dtype=torch.bfloat16
        )
        # The weight cache is keyed on the data pointer; keep the buffers alive.
        self._keepalive = getattr(self, "_keepalive", []) + [packed, prepacked]
        return prepacked

    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=woq_bias_opt,
        input_dim_opt_list=input_dim_opt,
    )
    @torch.inference_mode()
    def test_woq_linear_prepacked_accuracy(self):
        """A prepacked weight gives the plain weight's result."""
        input_t, packed, scale_t, dq_weight, bias_t = self._woq_setup(
            bias=self.data.with_bias
        )
        prepacked = self._prepack(packed)
        self.assertEqual(prepacked.shape, packed.shape)
        self.assertEqual(prepacked.stride(), packed.stride())
        self.assertEqual(prepacked.dtype, torch.int32)

        op = torch.ops.zentorch.zentorch_woq_linear
        plain = op(input_t, packed, scale_t, None, bias_t)
        out = op(input_t, prepacked, scale_t, None, bias_t, is_weight_prepacked=True)
        ref = torch.nn.functional.linear(input_t, dq_weight.to(input_t.dtype), bias_t)
        self.assertEqual(out, plain, atol=1e-2, rtol=1e-2)
        self.assertEqual(out, ref, atol=1e-2, rtol=1e-2)
        # vLLM stores the transposed view.
        out_t = op(
            input_t, prepacked.t(), scale_t, None, bias_t, is_weight_prepacked=True
        )
        self.assertEqual(out_t, out, atol=0, rtol=0)

    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=[True],
        input_dim_opt_list=input_dim_opt,
        time_out=20000,
    )
    @torch.inference_mode()
    def test_woq_linear_prepacked_fused(self):
        """The fused variants read a prepacked weight too."""
        input_t, packed, scale_t, _, bias_t = self._woq_setup(bias=True)
        prepacked = self._prepack(packed)
        add_1, add_2 = self.data.woq_add_input, self.data.woq_add_input_2
        for name, extra in (("gelu_erf", ()), ("add_add", (add_1, add_2))):
            op = getattr(torch.ops.zentorch, f"zentorch_woq_linear_{name}")
            with self.subTest(op=name):
                plain = op(input_t, packed, scale_t, None, *extra, bias_t)
                out = op(
                    input_t, prepacked, scale_t, None, *extra, bias_t,
                    is_weight_prepacked=True,
                )
                self.assertEqual(
                    out, plain, atol=self._fused_atol, rtol=self._fused_rtol
                )

    @torch.inference_mode()
    def test_woq_linear_prepacked_prefill_per_group(self):
        """Prefill-size M with a per-group scale."""
        if not torch.ops.zentorch.zentorch_is_avx512_supported():
            self.skipTest("AVX512 not supported")
        n, k, gs, m = 256, 512, 128, 512
        gen = torch.Generator().manual_seed(3)
        w = torch.randn(n, k // gs, gs, generator=gen)
        scale = (w.abs().amax(dim=2) / 8).clamp(min=1e-8)
        q = torch.clamp(torch.round(w / scale.unsqueeze(2)), -8, 7)
        dq = (q * scale.unsqueeze(2)).reshape(n, k)
        packed = torch.ops.zentorch.zentorch_woq_repack_weight(
            q.reshape(n, k).to(torch.int8)
        )
        prepacked = self._prepack(packed, gs)
        scale_t = scale.t().contiguous()
        x = torch.randn(m, k, generator=gen).to(torch.bfloat16)

        op = torch.ops.zentorch.zentorch_woq_linear
        plain = op(x, packed, scale_t, None, None)
        out = op(x, prepacked, scale_t, None, None, is_weight_prepacked=True)
        # Same kernel on the same bytes: bit-identical.
        self.assertEqual(out, plain, atol=0, rtol=0)
        # The outputs reach ~100, where bf16 alone rounds by up to 0.25.
        ref = torch.matmul(x.float(), dq.t())
        self.assertEqual(out.float(), ref, atol=2.5e-1, rtol=2e-2)

    @unittest.skipUnless(CHECKS_ENABLED, "Set ZENTORCH_ENABLE_CHECKS=1 before running")
    @torch.inference_mode()
    def test_woq_linear_prepacked_rejects_bad_args(self):
        n, k = 64, 256
        packed = torch.ops.zentorch.zentorch_woq_repack_weight(
            torch.randint(-8, 8, (n, k), dtype=torch.int8)
        )
        prepacked = self._prepack(packed)
        scales = torch.ones(k // 64, n, dtype=torch.float32)
        x = torch.randn(4, k, dtype=torch.bfloat16)
        op = torch.ops.zentorch.zentorch_woq_linear
        zp = torch.zeros(k // 64, n, dtype=torch.int8)
        with self.assertRaisesRegex(RuntimeError, "cannot have weight_zero_points"):
            op(x, prepacked, scales, zp, None, is_weight_prepacked=True)
        with self.assertRaisesRegex(RuntimeError, "needs a bfloat16 input"):
            op(x.float(), prepacked, scales, None, None, is_weight_prepacked=True)

    @torch.inference_mode()
    def test_woq_linear_prepacked_rejects(self):
        """The prepack op's checks run regardless of ZENTORCH_ENABLE_CHECKS."""
        n, k = 64, 256
        packed = torch.ops.zentorch.zentorch_woq_repack_weight(
            torch.randint(-8, 8, (n, k), dtype=torch.int8)
        )
        prepack = torch.ops.zentorch.zentorch_weight_prepack_for_s4_linear
        bf16 = torch.bfloat16
        with self.assertRaisesRegex(RuntimeError, "int32 \\[N, K/8\\]"):
            prepack(packed.view(torch.int8), 64, activation_dtype=bf16)
        with self.assertRaisesRegex(RuntimeError, "contiguous"):
            prepack(packed.t(), 64, activation_dtype=bf16)
        with self.assertRaisesRegex(RuntimeError, "activation_dtype"):
            prepack(packed, 64, activation_dtype=torch.float32)


if __name__ == "__main__":
    run_tests()
