# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import unittest
import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: E402
    QLinearTestCase,
    Range,
    has_zentorch,
    run_tests,
    qlinear_dtypes,
    input_dim_opt,
    q_weight_list_opt,
    bias_opt,
    q_zero_points_dtype_opt,
    q_linear_dtype_opt,
    DYNAMIC_QLINEAR_K_OPT,
)


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_DynamicQLinear(QLinearTestCase):
    """Test zentorch_dynamic_qlinear with per-token source, per-channel weight scales."""

    def _qdq_src(self, src, dim=None):
        """Quantize-dequantize src to S8: q = round(src/scale), dq = q*scale."""
        abs_max = src.abs().amax(dim=dim, keepdim=True).clamp(min=1e-12)
        scale = abs_max / 127.0
        return torch.clamp(torch.round(src / scale), -128, 127) * scale

    @QLinearTestCase.hypothesis_params_qlinear_itr(
        input_dim_opt_list=input_dim_opt,
        q_weight_list_opt_list=q_weight_list_opt,
        bias_opt_list=bias_opt,
        # This test always uses y_scales["per_channel"], so constrain the drawn
        # granularity to per_channel to match the operator contract being validated.
        q_granularity_opt_list=["per_channel"],
        q_zero_points_dtype_opt_list=q_zero_points_dtype_opt,
        q_linear_dtype_opt_list=q_linear_dtype_opt,
        dtype_list=qlinear_dtypes,
        # Constrain K to [DYNAMIC_QLINEAR_K_OPT[0], DYNAMIC_QLINEAR_K_OPT[-1]] so
        # that the drawn K is always truncatable to a valid multiple of 4.
        kRange=Range(DYNAMIC_QLINEAR_K_OPT[0], DYNAMIC_QLINEAR_K_OPT[-1]),
    )
    @torch.inference_mode()
    def test_per_token_fp32(self, input_dim, q_weight_idx, bias_opt_idx, **kwargs):
        """Per-token dynamic quantization, fp32 input, using hypothesis-generated data.

        K is truncated to the nearest lower multiple of 4 because the underlying
        AOCL s8s8s32os32 kernel requires K % 4 == 0.
        """
        if not torch.ops.zentorch.zentorch_is_avx512_supported():
            self.skipTest("AVX512 not supported")

        input_2d = self.data.x_for_qlinear["float32"][input_dim]
        # y_int8[0]: shape [N, K], non-contiguous (created as [K, N] then .t())
        # y_int8[1]: shape [N, K], contiguous
        # Both variants are normalized by .contiguous() below, so either is safe.
        weight_int8 = self.data.y_int8[q_weight_idx]  # [N, K]

        # Align K to the nearest lower multiple of 4 (kernel requirement)
        k_orig = input_2d.shape[-1]
        k4 = (k_orig // 4) * 4
        if k4 < 4:
            self.skipTest(
                f"K={k_orig} rounds down to {k4}, which is too small; skipping"
            )
        # Trim input and weight to k4; .contiguous() ensures correct memory layout.
        input_2d = input_2d[..., :k4].contiguous()
        weight_int8 = weight_int8[:, :k4].contiguous()

        # per-channel scales shape [N]; dynamic_qlinear expects [1, N]
        weight_scales = self.data.y_scales["per_channel"].unsqueeze(0)  # [1, N]
        bias = self.data.bias_for_qlinear[bias_opt_idx]

        # Reference: dequantize weight, apply per-token qdq to input, then add bias.
        dq_weight = weight_int8.float() * self.data.y_scales["per_channel"].unsqueeze(1)
        input_flat = input_2d.float().reshape(-1, k4)
        ref = torch.matmul(self._qdq_src(input_flat, dim=1), dq_weight.t())
        if bias is not None:
            ref = ref + bias
        # Reshape reference from [B*M, N] back to the expected output shape
        # (..., N), preserving the input's batch/sequence dimensions.
        out_shape = input_2d.shape[:-1] + (weight_int8.shape[0],)
        ref = ref.reshape(out_shape)

        # Warm-up: first call primes weight packing; only the second call's output is verified.
        torch.ops.zentorch.zentorch_dynamic_qlinear(
            input_2d, weight_int8, weight_scales, bias,
        )
        out = torch.ops.zentorch.zentorch_dynamic_qlinear(
            input_2d, weight_int8, weight_scales, bias,
        )

        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(ref, out, atol=1e-2, rtol=1e-2)

        prepacked_weight = (
            torch.ops.zentorch.zentorch_weight_prepack_for_dynamic_qlinear(
                weight_int8, False, per_token_src_scale=True
            )
        )
        out_prepacked = torch.ops.zentorch.zentorch_dynamic_qlinear(
            input_2d, prepacked_weight, weight_scales, bias,
            is_weight_prepacked=True,
        )
        self.assertEqual(ref, out_prepacked, atol=1e-2, rtol=1e-2)
        self.assertEqual(out, out_prepacked, atol=0, rtol=0)

    @torch.inference_mode()
    def test_dynamic_qlinear_prepack_rejects_mxfp4(self):
        if not torch.ops.zentorch.zentorch_is_avx512_supported():
            self.skipTest("AVX512 not supported")

        k, n = 64, 32
        with self.assertRaisesRegex(
            RuntimeError, "prepacked E2M1 \\(MXFP4\\) weights are not supported"
        ):
            torch.ops.zentorch.zentorch_dynamic_qlinear(
                torch.randn(8, k, dtype=torch.bfloat16),
                torch.zeros(n, k // 2, dtype=torch.uint8),
                torch.ones(k // 32, n).to(torch.float8_e8m0fnu),
                None,
                is_weight_prepacked=True,
            )

    @QLinearTestCase.hypothesis_params_qlinear_itr(
        # input_scales takes a 2-D input.
        input_dim_opt_list=[2],
        q_weight_list_opt_list=q_weight_list_opt,
        bias_opt_list=[0],
        q_granularity_opt_list=["per_channel"],
        dtype_list=qlinear_dtypes,
        # The s8s8 kernel needs K % 4 == 0; K is truncated below.
        kRange=Range(DYNAMIC_QLINEAR_K_OPT[0], DYNAMIC_QLINEAR_K_OPT[-1]),
    )
    @torch.inference_mode()
    def test_prequantized_s8_input(self, q_weight_idx, **kwargs):
        """An S8 activation with scales must not be quantized again."""
        if not torch.ops.zentorch.zentorch_is_avx512_supported():
            self.skipTest("AVX512 not supported")

        src = self.data.x_for_qlinear["bfloat16"][2]
        k = src.shape[-1] // 4 * 4
        src = src[:, :k].contiguous()
        src_scales = src.float().abs().amax(dim=1, keepdim=True).div(127)
        src_scales.clamp_(min=1e-10)
        src_s8 = torch.round(src.float() / src_scales).to(torch.int8)
        weight_s8 = self.data.y_int8[q_weight_idx][:, :k].contiguous()
        weight_scales = self.data.y_scales["per_channel"].abs().add(0.01).unsqueeze(0)

        out = torch.ops.zentorch.zentorch_dynamic_qlinear(
            src_s8, weight_s8, weight_scales, None, input_scales=src_scales
        )
        reference = (
            (src_s8.float() * src_scales)
            @ (weight_s8.float() * weight_scales.squeeze(0).unsqueeze(1)).t()
        ).to(torch.bfloat16)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(reference, out, atol=2e-1, rtol=2e-2)


if __name__ == "__main__":
    run_tests()
