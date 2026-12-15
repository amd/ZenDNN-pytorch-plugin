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
    RmsNormTestCase,
    supported_dtypes,
    has_zentorch,
    run_tests,
    zentorch,
)

# Apart from the int8 output's arguments, tensor validation runs only with
# ZENTORCH_ENABLE_CHECKS=1, which zentorch reads once at startup.
CHECKS_ENABLED = os.environ.get("ZENTORCH_ENABLE_CHECKS") == "1"

# The int8 output path takes bfloat16 input only.
supported_dtypes_bf16 = [d for d in supported_dtypes if d == "bfloat16"]


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_RMS_Norm(RmsNormTestCase):
    @staticmethod
    def _quantize_reference(output):
        # One symmetric scale per flattened row, floored to avoid a zero
        # division, then round-half-even. The kernel quantizes the fp32 norm
        # row, so the int8 values may differ from this by one.
        rows = output.reshape(-1, output.shape[-1]).float()
        scales = rows.abs().amax(dim=-1).div(127).clamp(min=1e-10)
        quantized = torch.round(rows / scales.unsqueeze(-1)).to(torch.int8)
        return quantized.reshape_as(output), scales

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=supported_dtypes,
    )
    def test_rms_norm(self, dtype):
        epsilon = 1e-6
        dtype_torch = getattr(torch, dtype)

        input = self.data.rms_input
        weight = self.data.rms_weight
        hidden_size = self.data.hidden_size

        # reference RMSNorm
        rms_norm = nn.RMSNorm(hidden_size, eps=epsilon).to(dtype_torch)
        rms_norm.weight = nn.Parameter(weight)
        ref_output = rms_norm(input)

        # zen RMSNorm returns normalized output in a new tensor
        zen_output = torch.ops.zentorch.zentorch_rms_norm(
            input, weight, epsilon
        )
        self.assertEqual(
            ref_output,
            zen_output,
            atol=1e-3,
            rtol=1e-2,
            msg=f"RMSNorm output mismatch for batch_size={self.data.batch_size}, "
            f"hidden_size={hidden_size}",
        )

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=supported_dtypes
    )
    def test_add_rms_norm(self, dtype):
        epsilon = 1e-6
        dtype_torch = getattr(torch, dtype)

        # Clone tensors because zentorch_add_rms_norm_ operates in-place
        input = self.data.rms_input.clone()
        weight = self.data.rms_weight
        residual = self.data.rms_residual.clone()
        hidden_size = self.data.hidden_size

        rms_norm = nn.RMSNorm(hidden_size, eps=epsilon).to(dtype_torch)
        rms_norm.weight = nn.Parameter(weight)
        ref_residual = input + residual
        ref_output = rms_norm(ref_residual)

        torch.ops.zentorch.zentorch_add_rms_norm_(
            input, weight, residual, epsilon
        )
        zen_output, zen_residual = input, residual
        self.assertEqual(
            ref_output,
            zen_output,
            atol=1e-3,
            rtol=1e-2,
            msg=f"Output mismatch for batch_size={self.data.batch_size}, "
            f"hidden_size={hidden_size}",
        )
        self.assertEqual(
            ref_residual,
            zen_residual,
            atol=1e-3,
            rtol=1e-2,
            msg=f"Residual mismatch for batch_size={self.data.batch_size}, "
            f"hidden_size={hidden_size}",
        )

    def _ref_rms_norm(self, dtype, input, weight, epsilon):
        rms_norm = nn.RMSNorm(self.data.hidden_size, eps=epsilon).to(
            getattr(torch, dtype)
        )
        rms_norm.weight = nn.Parameter(weight)
        return rms_norm(input)

    def _assert_close(self, ref, zen, what):
        self.assertEqual(
            ref,
            zen,
            atol=1e-3,
            rtol=1e-2,
            msg=f"{what} mismatch for batch_size={self.data.batch_size}, "
            f"hidden_size={self.data.hidden_size}",
        )

    def _ref_norm_add_norm(self, dtype, input, weight, weight_residual, residual):
        epsilon = 1e-6
        ref_residual = residual + self._ref_rms_norm(dtype, input, weight, epsilon)
        ref_output = self._ref_rms_norm(
            dtype, ref_residual, weight_residual, epsilon
        )
        return ref_output, ref_residual

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=supported_dtypes
    )
    def test_norm_add_norm_inplace(self, dtype):
        epsilon = 1e-6
        input = self.data.rms_input.clone()
        weight = self.data.rms_weight
        weight_residual = weight.flip(0)
        residual = self.data.rms_residual.clone()
        ref_output, ref_residual = self._ref_norm_add_norm(
            dtype, input, weight, weight_residual, residual
        )

        torch.ops.zentorch.zentorch_norm_add_norm_(
            input, weight, weight_residual, residual, epsilon
        )
        self._assert_close(ref_output, input, "NormAddNorm_ output")
        self._assert_close(ref_residual, residual, "NormAddNorm_ residual")

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=supported_dtypes
    )
    def test_norm_add_norm_out(self, dtype):
        epsilon = 1e-6
        input = self.data.rms_input
        input_before = input.clone()
        weight = self.data.rms_weight
        weight_residual = weight.flip(0)
        residual = self.data.rms_residual.clone()
        ref_output, ref_residual = self._ref_norm_add_norm(
            dtype, input, weight, weight_residual, residual
        )

        out = torch.empty_like(input)
        torch.ops.zentorch.zentorch_norm_add_norm.out(
            input, weight, weight_residual, residual, epsilon, out=out
        )
        self._assert_close(ref_output, out, "NormAddNorm.out output")
        self._assert_close(ref_residual, residual, "NormAddNorm.out residual")
        self.assertEqual(input, input_before, atol=0, rtol=0)

    @unittest.skipUnless(CHECKS_ENABLED, "Set ZENTORCH_ENABLE_CHECKS=1 before running")
    def test_norm_dtype_mismatch(self):
        # An fp32 input with a bf16 residual or out: the kernels would write
        # four-byte elements into a two-byte-per-element buffer.
        ops = torch.ops.zentorch
        eps = 1e-6
        input = torch.randn(4, 64)
        weight = torch.randn(64)
        fp32 = torch.randn(4, 64)
        bf16 = torch.randn(4, 64, dtype=torch.bfloat16)
        cases = {
            "add_rms_norm_ residual": lambda: ops.zentorch_add_rms_norm_(
                input.clone(), weight, bf16.clone(), eps
            ),
            "norm_add_norm_ residual": lambda: ops.zentorch_norm_add_norm_(
                input.clone(), weight, weight, bf16.clone(), eps
            ),
            "norm_add_norm.out residual": lambda: ops.zentorch_norm_add_norm.out(
                input, weight, weight, bf16.clone(), eps, out=fp32.clone()
            ),
            "norm_add_norm.out out": lambda: ops.zentorch_norm_add_norm.out(
                input, weight, weight, fp32.clone(), eps, out=bf16.clone()
            ),
        }
        for name, call in cases.items():
            with self.subTest(case=name), self.assertRaisesRegex(
                RuntimeError, "must have the dtype of 'input'"
            ):
                call()

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=supported_dtypes_bf16
    )
    def test_rms_norm_out_int8(self):
        # 3-D, so the outer dims are flattened into rows.
        input = torch.stack((self.data.rms_input, self.data.rms_residual))
        weight = self.data.rms_weight
        epsilon = 1e-6
        ref = torch.ops.zentorch.zentorch_rms_norm(input, weight, epsilon)
        ref_quantized, ref_scales = self._quantize_reference(ref)

        out = torch.empty_like(input, dtype=torch.int8)
        scales = torch.empty(2 * self.data.batch_size, dtype=torch.float32)
        torch.ops.zentorch.zentorch_rms_norm.out(
            input, weight, epsilon, output_dtype=torch.int8, out=out, scales=scales
        )
        self.assertEqual(ref_scales, scales, atol=1e-3, rtol=1e-2)
        self.assertEqual(ref_quantized, out, atol=1, rtol=0)

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=supported_dtypes
    )
    def test_rms_norm_out_float(self):
        input = self.data.rms_input
        weight = self.data.rms_weight
        epsilon = 1e-6
        out = torch.empty_like(input)
        torch.ops.zentorch.zentorch_rms_norm.out(input, weight, epsilon, out=out)
        self.assertEqual(
            torch.ops.zentorch.zentorch_rms_norm(input, weight, epsilon),
            out,
            atol=0,
            rtol=0,
        )

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=supported_dtypes_bf16
    )
    def test_add_rms_norm_out_int8(self):
        input = self.data.rms_input
        input_before = input.clone()
        residual = self.data.rms_residual.clone()
        weight = self.data.rms_weight
        epsilon = 1e-6
        ref_input = input.clone()
        ref_residual = residual.clone()
        torch.ops.zentorch.zentorch_add_rms_norm_(
            ref_input, weight, ref_residual, epsilon
        )
        ref_quantized, ref_scales = self._quantize_reference(ref_input)

        out = torch.empty_like(input, dtype=torch.int8)
        scales = torch.empty(self.data.batch_size, dtype=torch.float32)
        torch.ops.zentorch.zentorch_add_rms_norm.out(
            input,
            weight,
            residual,
            epsilon,
            output_dtype=torch.int8,
            out=out,
            scales=scales,
        )
        self.assertEqual(input_before, input, atol=0, rtol=0)
        self.assertEqual(ref_residual, residual, atol=0, rtol=0)
        self.assertEqual(ref_scales, scales, atol=1e-3, rtol=1e-2)
        self.assertEqual(ref_quantized, out, atol=1, rtol=0)

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=supported_dtypes_bf16
    )
    def test_rms_norm_out_rejects_bad_int8_args(self):
        # Checked without ZENTORCH_ENABLE_CHECKS: ZenDNN writes `out` and
        # `scales` through raw pointers.
        ops = torch.ops.zentorch
        eps = 1e-6
        bf16 = self.data.rms_input
        weight = self.data.rms_weight
        rows = self.data.batch_size
        int8 = torch.empty_like(bf16, dtype=torch.int8)
        cases = {
            "requires a scales tensor": lambda: ops.zentorch_rms_norm.out(
                bf16, weight, eps, output_dtype=torch.int8, out=int8
            ),
            "scales must be a contiguous float32 vector": lambda: (
                ops.zentorch_rms_norm.out(
                    bf16,
                    weight,
                    eps,
                    output_dtype=torch.int8,
                    out=int8,
                    scales=torch.empty(rows - 1),
                )
            ),
            "requires a bfloat16 input": lambda: ops.zentorch_rms_norm.out(
                bf16.float(),
                weight.float(),
                eps,
                output_dtype=torch.int8,
                out=int8,
                scales=torch.empty(rows),
            ),
            "out must be int8": lambda: ops.zentorch_add_rms_norm.out(
                bf16,
                weight,
                self.data.rms_residual.clone(),
                eps,
                output_dtype=torch.int8,
                out=bf16.clone(),
                scales=torch.empty(rows),
            ),
        }
        for message, call in cases.items():
            with self.subTest(case=message), self.assertRaisesRegex(
                RuntimeError, message
            ):
                call()

    @unittest.skipUnless(CHECKS_ENABLED, "Set ZENTORCH_ENABLE_CHECKS=1 before running")
    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=supported_dtypes_bf16
    )
    def test_rms_norm_out_rejects_bad_output_dtype_args(self):
        ops = torch.ops.zentorch
        eps = 1e-6
        bf16 = self.data.rms_input
        weight = self.data.rms_weight
        rows = self.data.batch_size
        cases = {
            "output_dtype must be the input dtype or int8": lambda: (
                ops.zentorch_rms_norm.out(
                    bf16,
                    weight,
                    eps,
                    output_dtype=torch.float16,
                    out=bf16.clone(),
                )
            ),
            "scales is only used when output_dtype is int8": lambda: (
                ops.zentorch_rms_norm.out(
                    bf16, weight, eps, out=bf16.clone(), scales=torch.empty(rows)
                )
            ),
        }
        for message, call in cases.items():
            with self.subTest(case=message), self.assertRaisesRegex(
                RuntimeError, message
            ):
                call()


if __name__ == "__main__":
    run_tests()
