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

# Tensor validation runs only with ZENTORCH_ENABLE_CHECKS=1, which zentorch
# reads once at startup.
CHECKS_ENABLED = os.environ.get("ZENTORCH_ENABLE_CHECKS") == "1"


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_RMS_Norm(RmsNormTestCase):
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


if __name__ == "__main__":
    run_tests()
