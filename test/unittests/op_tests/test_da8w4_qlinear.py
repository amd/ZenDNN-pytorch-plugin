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
    WOQTestCase,
    has_zentorch,
    run_tests,
    WOQ_INT4_BATCH_RANGE,
    WOQ_INT4_IN_FEATURES_MULT_OPT,
    WOQ_INT4_OUT_FEATURES_OPT,
    WOQ_INT4_GROUP_SIZE_OPT,
)


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_DA8W4_DynamicQuantLinear(WOQTestCase):
    """DA8W4 path of zentorch_dynamic_qlinear (inferred from the packed s4 weight):

    dynamic per-token s8 activation x symmetric per-group s4 weight. Uses the
    same per-group int4 shape sweep as the WOQ int4 tests
    (group_size in {128, 256}, in_features in {256, 512, 1024}); both satisfy
    the kernel's (K/G) % 4 == 0 and the reused WOQ-repack's K % 8 == 0. The s4
    weight is packed exactly as the vLLM integration does -- by reusing
    zentorch_woq_repack_weight (8 int4 / int32, contiguous [N, K/8]) -- and
    validated against a dequant reference.
    """

    def setUp(self):
        super().setUp()
        # ZenDNN caches the DA8W4 reordered weight by packed-weight buffer pointer;
        # keep each example's packed weight alive so reused buffers can't cause stale hits.
        self._packed_keepalive = []

    def _qdq_src(self, src, dim=None):
        """Quantize-dequantize src to S8: q = round(src/scale), dq = q*scale."""
        abs_max = src.abs().amax(dim=dim, keepdim=True).clamp(min=1e-12)
        scale = abs_max / 127.0
        return torch.clamp(torch.round(src / scale), -128, 127) * scale

    @staticmethod
    def _quantize_weight_per_group_s4(weight, group_size):
        """Symmetric per-group int4 quantization of a [N, K] weight.

        Returns (w_s4 [N, K] int8 in [-8, 7], scales [G, N] f32,
        dq_weight [N, K] f32).
        """
        n, k = weight.shape
        g = k // group_size
        w = weight.float().reshape(n, g, group_size)
        # int4 symmetric: map [-absmax, absmax] onto [-8, 7] (divide by 8).
        absmax = w.abs().amax(dim=2)  # [N, G]
        scale = (absmax / 8.0).clamp(min=1e-8)  # [N, G]
        qw = torch.clamp(torch.round(w / scale.unsqueeze(2)), -8, 7)  # [N, G, gs]
        w_s4 = qw.reshape(n, k).to(torch.int8)
        dq_weight = (qw * scale.unsqueeze(2)).reshape(n, k)  # [N, K] f32
        scales = scale.t().contiguous()  # [G, N]
        return w_s4, scales, dq_weight

    @WOQTestCase.hypothesis_params_woq_itr(
        # DA8W4 requires bf16 activations (f32 is rejected by the kernel).
        dtype_opt_list=["bfloat16"],
        batch_opt_list=WOQ_INT4_BATCH_RANGE,
        in_features_opt_list=WOQ_INT4_IN_FEATURES_MULT_OPT,
        out_features_opt_list=WOQ_INT4_OUT_FEATURES_OPT,
        group_size_opt_list=WOQ_INT4_GROUP_SIZE_OPT,
        bias_opt_list=[False, True],
        # Op-level (eager) test -- no compile; pin the compile knobs.
        freeze_list=[False],
        cpp_wrapper_opt_list=[False],
    )
    @torch.inference_mode()
    def test_da8w4_per_group(self, freeze_opt, cpp_wrapper):
        if not torch.ops.zentorch.zentorch_is_avx512_supported():
            self.skipTest("AVX512 not supported")

        weight = self.data.woq_weight  # [N, K] bf16
        group_size = self.data.group_size
        input_nd = self.data.woq_input  # [*, K] bf16
        bias = self.data.woq_bias  # [N] bf16 or None

        w_s4, weight_scales, dq_weight = self._quantize_weight_per_group_s4(
            weight, group_size
        )
        n, k = w_s4.shape

        # Pack the s4 weight using the WOQ repack (8 int4 per int32).
        packed = torch.ops.zentorch.zentorch_woq_repack_weight(w_s4)  # [N, K/8]
        # Keep the const weight alive so its buffer isn't reused by a later
        # example (see setUp) -- avoids stale weight-cache hits.
        self._packed_keepalive.append(packed)

        # Reference: per-token qdq the activation, matmul with the dequantized
        # per-group weight, add bias.
        input_flat = input_nd.float().reshape(-1, k)
        ref = torch.matmul(self._qdq_src(input_flat, dim=1), dq_weight.t())
        if bias is not None:
            ref = ref + bias.float()
        ref = ref.reshape(input_nd.shape[:-1] + (n,))

        # Warm-up primes the const-weight reorder cache; verify the 2nd call.
        # DA8W4 is inferred from the packed int32 [N, K/8] weight (no selector).
        torch.ops.zentorch.zentorch_dynamic_qlinear(
            input_nd,
            packed,
            weight_scales,
            bias,
        )
        out = torch.ops.zentorch.zentorch_dynamic_qlinear(
            input_nd,
            packed,
            weight_scales,
            bias,
        )

        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(ref, out.float(), atol=2e-2, rtol=2e-2)

        prepacked = torch.ops.zentorch.zentorch_weight_prepack_for_s4_linear(
            packed, group_size
        )
        self._packed_keepalive.append(prepacked)
        self.assertEqual(prepacked.shape, packed.shape)
        self.assertEqual(prepacked.stride(), packed.stride())
        self.assertEqual(prepacked.dtype, packed.dtype)

        # Blocking only reorders bytes, so plain and prepacked agree exactly.
        out_prepacked = torch.ops.zentorch.zentorch_dynamic_qlinear(
            input_nd, prepacked, weight_scales, bias, is_weight_prepacked=True
        )
        self.assertEqual(out, out_prepacked, atol=0, rtol=0)

        # A prefill-size M (WOQ_INT4_BATCH_RANGE stops at 8). With the weight
        # cache on, both paths run ZenDNN's INT4 custom kernel (the prepacked
        # weight is unreordered and cached) and agree exactly. With it off,
        # the prepacked weight runs AOCL-DLP's aocl_gemm_s8s4s32obf16 instead,
        # whose rounding differs, so each is checked against the reference.
        prefill = torch.randn(
            512, k, generator=torch.Generator().manual_seed(0)
        ).to(torch.bfloat16)
        prefill_ref = torch.matmul(self._qdq_src(prefill.float(), dim=1), dq_weight.t())
        if bias is not None:
            prefill_ref = prefill_ref + bias.float()
        prefill_plain = torch.ops.zentorch.zentorch_dynamic_qlinear(
            prefill, packed, weight_scales, bias
        )
        prefill_prepacked = torch.ops.zentorch.zentorch_dynamic_qlinear(
            prefill, prepacked, weight_scales, bias, is_weight_prepacked=True
        )
        self.assertEqual(prefill_ref, prefill_plain.float(), atol=2e-2, rtol=2e-2)
        if torch.ops.zentorch.zentorch_zendnn_weight_cache_enabled():
            self.assertEqual(prefill_plain, prefill_prepacked, atol=0, rtol=0)
        else:
            self.assertEqual(
                prefill_ref, prefill_prepacked.float(), atol=2e-2, rtol=2e-2
            )

    @torch.inference_mode()
    def test_single_packed_weight_feeds_both_ops(self):
        """One repack result feeds zentorch_woq_linear and dynamic_qlinear."""
        if not torch.ops.zentorch.zentorch_is_avx512_supported():
            self.skipTest("AVX512 not supported")

        n, k, group_size, m = 64, 256, 64, 8
        gen = torch.Generator().manual_seed(11)
        weight = torch.randn(n, k, generator=gen)
        x = torch.randn(m, k, generator=gen).to(torch.bfloat16)
        w_s4, scales, _ = self._quantize_weight_per_group_s4(weight, group_size)
        packed = torch.ops.zentorch.zentorch_woq_repack_weight(w_s4)
        self.assertEqual(packed.dtype, torch.int32)
        self.assertEqual(tuple(packed.shape), (n, k // 8))
        self._packed_keepalive.append(packed)

        # f32 scales, and the bf16 scales vLLM passes to both ops. Each
        # reference is built from the scales the ops take.
        for scale_dtype in (torch.float32, torch.bfloat16):
            with self.subTest(scale_dtype=scale_dtype):
                s = scales.to(scale_dtype)
                dq = (
                    w_s4.float().reshape(n, k // group_size, group_size)
                    * s.float().t().unsqueeze(2)
                ).reshape(n, k)
                # W4A16: bf16 activation x s4 weight, against the weight
                # dequantized to bf16, as the kernel computes it.
                out_woq = torch.ops.zentorch.zentorch_woq_linear(
                    x, packed, s, None, None
                )
                ref_woq = torch.nn.functional.linear(x, dq.to(torch.bfloat16))
                self.assertEqual(ref_woq, out_woq, atol=1e-3, rtol=1e-3)

                # DA8W4: dynamic s8 activation x the same s4 weight.
                out_da8w4 = torch.ops.zentorch.zentorch_dynamic_qlinear(
                    x, packed, s, None
                )
                ref_da8w4 = torch.matmul(self._qdq_src(x.float(), dim=1), dq.t())
                self.assertEqual(ref_da8w4, out_da8w4.float(), atol=2e-2, rtol=2e-2)

    @torch.inference_mode()
    def test_da8w4_prepack_rejects_bad_input(self):
        packed = torch.zeros(32, 16, dtype=torch.int32)  # N=32, K=128
        op = torch.ops.zentorch.zentorch_weight_prepack_for_s4_linear
        with self.assertRaisesRegex(RuntimeError, "invalid s4 group_size"):
            op(packed, 2)  # divides K, not a multiple of 4
        with self.assertRaisesRegex(RuntimeError, "invalid s4 group_size"):
            op(packed, 96)  # does not divide K
        # 0 means one group over K, as in ZenDNN.
        self.assertEqual(op(packed, 0), op(packed, 128), atol=0, rtol=0)
        with self.assertRaisesRegex(RuntimeError, "must be 2D"):
            op(packed.reshape(-1), 32)
        with self.assertRaisesRegex(RuntimeError, "int32 \\[N, K/8\\]"):
            op(packed.view(torch.int8), 32)  # the int8 [N, K/2] view
        with self.assertRaisesRegex(RuntimeError, "contiguous"):
            op(packed.t(), 32)


if __name__ == "__main__":
    run_tests()
