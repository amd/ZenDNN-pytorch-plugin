# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import os
import unittest
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: E402
    GROUP_MATMUL_DA8W4_GROUP_SIZE_VALUES,
    GROUP_MATMUL_DA8W4_HIDDEN_VALUES,
    GROUP_MATMUL_DA8W4_INTER_VALUES,
    GROUP_MATMUL_INT8_GATED_K_VALUES,
    GroupMatmulTestCase,
    GroupMatmulWeights,
    default_tolerance,
    dynamic_quant_dequant_per_token,
    has_zentorch,
    run_tests,
    supported_dtypes,
    _clear_weight_cache,
)

# zentorch_linear_gated_act takes bf16 inputs only.
supported_dtypes_bf16 = [d for d in supported_dtypes if d == "bfloat16"]

# "gelu" and "gelu_tanh" map to the same ZenDNN gelu_and_mul.
GATED_ACTIVATIONS = ("silu", "gelu", "gelu_tanh")

# The kernel keeps gate_up in fp32 and rounds only the [M, I] output to bf16,
# as the fp32 references below do (after the per-token activation
# quantize-dequantize for the dynamic-quant weights).
ATOL, RTOL = default_tolerance(torch.bfloat16)

# Input and `out` validation runs only with ZENTORCH_ENABLE_CHECKS=1, which
# zentorch reads once at startup.
CHECKS_ENABLED = os.environ.get("ZENTORCH_ENABLE_CHECKS") == "1"

DA8W4_SHAPES = {
    "hidden_list": GROUP_MATMUL_DA8W4_HIDDEN_VALUES,
    "inter_list": GROUP_MATMUL_DA8W4_INTER_VALUES,
    "group_size_list": GROUP_MATMUL_DA8W4_GROUP_SIZE_VALUES,
}


def gated_act_output_buffer(x, w13):
    """NaN-filled [M, I] output buffer for a [2I, K] gate/up weight."""
    return torch.full(
        (x.shape[0], w13.shape[0] // 2), float("nan"), dtype=x.dtype
    )


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_Linear_Gated_Act(GroupMatmulTestCase):
    """``zentorch_linear_gated_act`` and ``zentorch_linear_gated_act.out``
    tests."""

    def _run_op(self, x, w13, activation, out_variant=False, **kwargs):
        if not out_variant:
            return torch.ops.zentorch.zentorch_linear_gated_act(
                x, w13, activation=activation, **kwargs
            )
        output = gated_act_output_buffer(x, w13)
        torch.ops.zentorch.zentorch_linear_gated_act.out(
            x, w13, activation=activation, out=output, **kwargs
        )
        return output

    def _reference(self, x, w13, activation):
        return self._apply_gated_activation(x.float() @ w13.float().t(), activation)

    @GroupMatmulTestCase.hypothesis_params_group_matmul_itr(
        dtype_list=supported_dtypes_bf16, bias_opt_list=[False],
    )
    @torch.inference_mode()
    def test_linear_gated_act_accuracy(self, dtype):
        x = self.data.inputs[0]  # [M, K]
        w13 = self.data.w13_weights_gated[0]  # [2D, K]
        for activation in GATED_ACTIVATIONS:
            ref = self._reference(x, w13, activation)
            for out_variant in (False, True):
                with self.subTest(activation=activation, out_variant=out_variant):
                    _clear_weight_cache()
                    # ZenDNN's default weight cache may reorder a plain
                    # weight buffer in place, so each call gets its own copy.
                    output = self._run_op(x, w13.clone(), activation, out_variant)
                    self.assertFalse(torch.isnan(output).any())
                    self.assertEqual(output.float(), ref, atol=ATOL, rtol=RTOL)

    @GroupMatmulTestCase.hypothesis_params_group_matmul_itr(
        dtype_list=supported_dtypes_bf16, bias_opt_list=[False],
    )
    @torch.inference_mode()
    def test_linear_gated_act_prepacked_weight(self, dtype):
        x = self.data.inputs[0]
        w13 = self.data.w13_weights_gated[0]
        ref = self._reference(x, w13, "silu")
        prepacked = torch.ops.zentorch.zentorch_weight_prepack_for_linear(w13)
        for out_variant in (False, True):
            with self.subTest(out_variant=out_variant):
                output = self._run_op(
                    x, prepacked, "silu", out_variant, is_weight_prepacked=True
                )
                self.assertEqual(output.float(), ref, atol=ATOL, rtol=RTOL)

    @GroupMatmulTestCase.hypothesis_params_group_matmul_itr(
        dtype_list=supported_dtypes_bf16, bias_opt_list=[False],
    )
    @torch.inference_mode()
    def test_unsupported_activation(self, dtype):
        x = self.data.inputs[0]
        w13 = self.data.w13_weights_gated[0]
        # Checked regardless of ZENTORCH_ENABLE_CHECKS: "none" is a plain
        # matmul and "swigluoai" needs an interleaved gate/up weight.
        for bad_activation in ("relu", "none", "swigluoai"):
            with self.assertRaisesRegex(RuntimeError, "unsupported activation"):
                self._run_op(x, w13, bad_activation)

    @unittest.skipUnless(CHECKS_ENABLED, "Set ZENTORCH_ENABLE_CHECKS=1 before running")
    @GroupMatmulTestCase.hypothesis_params_group_matmul_itr(
        dtype_list=supported_dtypes_bf16, bias_opt_list=[False],
    )
    @torch.inference_mode()
    def test_linear_gated_act_invalid_inputs(self, dtype):
        x = self.data.inputs[0]
        w13 = self.data.w13_weights_gated[0]
        input_cases = {
            # The [M, I] output is written directly, which ZenDNN does not
            # support for fp32.
            "fp32 input": (x.float(), w13.float()),
            "weight dtype mismatch": (x, w13.float()),
            "odd output features": (x, w13[:-1]),
            "feature mismatch": (x[:, :-1], w13),
            "3-D input": (x.unsqueeze(0), w13),
        }
        for name, (x_, w13_) in input_cases.items():
            with self.subTest(case=name), self.assertRaises(RuntimeError):
                torch.ops.zentorch.zentorch_linear_gated_act(
                    x_, w13_, activation="silu"
                )

        output = gated_act_output_buffer(x, w13)
        out_cases = {
            "out shape": output[:, :-1].contiguous(),
            "out dtype": output.float(),
        }
        for name, out in out_cases.items():
            with self.subTest(case=name), self.assertRaises(RuntimeError):
                torch.ops.zentorch.zentorch_linear_gated_act.out(
                    x, w13, activation="silu", out=out
                )

    @GroupMatmulTestCase.hypothesis_params_group_matmul_itr(
        dtype_list=supported_dtypes_bf16,
        bias_opt_list=[False],
        k_list=GROUP_MATMUL_INT8_GATED_K_VALUES,
        weight_mode=GroupMatmulWeights.INT8,
    )
    @torch.inference_mode()
    def test_linear_gated_act_da8w8(self, dtype):
        x = self.data.inputs[0]
        w13 = self.data.w13_weights_gated[0]  # int8 [2D, K]
        w13_scale = self.data.w13_scales_gated[0]  # per-channel [2D]
        dq_w13 = w13.float() * w13_scale.unsqueeze(1)
        for activation in GATED_ACTIVATIONS:
            ref = self._apply_gated_activation(
                dynamic_quant_dequant_per_token(x) @ dq_w13.t(), activation
            )
            for out_variant in (False, True):
                with self.subTest(activation=activation, out_variant=out_variant):
                    _clear_weight_cache()
                    # ZenDNN's default weight cache may reorder a plain
                    # weight buffer in place, so each call gets its own copy.
                    output = self._run_op(
                        x,
                        w13.clone(),
                        activation,
                        out_variant,
                        weight_scales=w13_scale,
                    )
                    self.assertFalse(torch.isnan(output).any())
                    self.assertEqual(output.float(), ref, atol=ATOL, rtol=RTOL)

        # The frozen-graph weight prepack pass prepacks DA8W8 weights this way.
        # ZenDNN runs a prepacked DA8W8 weight on a route with no fused
        # gated-activation writer for the tight [M, I] output, so the fusion
        # pass leaves such a gate/up unfused.
        prepacked = torch.ops.zentorch.zentorch_weight_prepack_for_dynamic_qlinear(
            w13.clone(), False
        )
        _clear_weight_cache()
        with self.assertRaisesRegex(RuntimeError, "matmul_direct with gated activation"):
            self._run_op(
                x, prepacked, "silu", weight_scales=w13_scale, is_weight_prepacked=True
            )

    @GroupMatmulTestCase.hypothesis_params_group_matmul_itr(
        dtype_list=supported_dtypes_bf16, bias_opt_list=[False], **DA8W4_SHAPES,
    )
    @torch.inference_mode()
    def test_linear_gated_act_da8w4(self, dtype):
        quant = self.data.group_matmul_quant_moe_data
        x = quant["inputs"][0]
        w13 = quant["w13_packed"][0]
        w13_scale = quant["w13_scales"][0]  # per-group [G, 2I]
        for activation in GATED_ACTIVATIONS:
            ref = self._apply_gated_activation(
                dynamic_quant_dequant_per_token(x) @ quant["dq_w13"][0].t(), activation
            )
            # int8 [2I, K/2] is the layout the vLLM plugin passes.
            for container in (torch.int32, torch.int8):
                _clear_weight_cache()
                output = self._run_op(
                    x, w13.view(container).clone(), activation, weight_scales=w13_scale
                )
                self.assertFalse(torch.isnan(output).any(), activation)
                self.assertEqual(output.float(), ref, atol=ATOL, rtol=RTOL)

    @GroupMatmulTestCase.hypothesis_params_group_matmul_itr(
        dtype_list=supported_dtypes_bf16, bias_opt_list=[False], **DA8W4_SHAPES,
    )
    @torch.inference_mode()
    def test_linear_gated_act_invalid_quant_inputs(self, dtype):
        quant = self.data.group_matmul_quant_moe_data
        x = quant["inputs"][0]
        w13 = quant["w13_packed"][0].view(torch.int8)
        w13_scale = quant["w13_scales"][0]
        # Rejected regardless of ZENTORCH_ENABLE_CHECKS, as in
        # zentorch_dynamic_qlinear.
        cases = {
            "prepacked DA8W4": (x, w13, {"is_weight_prepacked": True}),
            "packing mismatch": (x[:, : x.shape[1] // 4].contiguous(), w13, {}),
        }
        if CHECKS_ENABLED:
            cases.update(
                {
                    # ZenDNN fuses the gated activation for dynamic-quant
                    # weights only with a bf16 destination.
                    "fp32 input": (x.float(), w13, {}),
                    "bf16 weight with weight_scales": (
                        x, torch.zeros(w13.shape[0], x.shape[1], dtype=x.dtype), {}
                    ),
                }
            )
        for name, (x_, w13_, kwargs) in cases.items():
            with self.subTest(case=name), self.assertRaises(RuntimeError):
                self._run_op(x_, w13_, "silu", weight_scales=w13_scale, **kwargs)

    @torch.inference_mode()
    def test_linear_gated_act_weight_reused_across_token_counts(self):
        # A prompt-sized call followed by decode-sized calls on the same
        # weight, as in serving, on a plain and on a prepacked weight (vLLM
        # prepacks by default). ZenDNN's weight cache must not serve a stale
        # reorder to the later calls. Its default cache may reorder a plain
        # weight buffer in place, but must leave a prepacked one unchanged.
        hidden, inter = 2048, 512
        w13 = torch.randn(2 * inter, hidden, dtype=torch.bfloat16) * 0.05
        for prepacked in (False, True):
            with self.subTest(prepacked=prepacked):
                weight = (
                    torch.ops.zentorch.zentorch_weight_prepack_for_linear(w13)
                    if prepacked
                    else w13.clone()
                )
                pristine = weight.clone()
                _clear_weight_cache()
                for m in (2048, 32, 1, 2048):
                    x = torch.randn(m, hidden, dtype=torch.bfloat16)
                    ref = self._reference(x, w13, "silu")
                    output = self._run_op(
                        x, weight, "silu", is_weight_prepacked=prepacked
                    )
                    self.assertEqual(output.float(), ref, atol=ATOL, rtol=RTOL)
                if prepacked:
                    self.assertEqual(weight, pristine, atol=0, rtol=0)


if __name__ == "__main__":
    run_tests()
