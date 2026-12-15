# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Compile a gated layer norm followed by dynamic_qlinear.

backend="zentorch" runs the int8 handoff during the compile post-pass. The
norm output is stored as int8 with per-token scales, and the linear writes the
original activation dtype. A second user of the norm output keeps the float
store.
"""

import copy
import os
import sys
import unittest
from itertools import product
from pathlib import Path

import torch
from parameterized import parameterized
from torch import nn
from torch._inductor import config as inductor_config

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: E402
    Zentorch_TestCase,
    _clear_weight_cache,
    counters,
    freeze_opt,
    has_zentorch,
    quantize_weight_per_group,
    reset_dynamo,
    run_tests,
    zentorch,
)

# bf16 is the quantized-norm path. fp32 stays a float activation.
dtypes = [torch.bfloat16, torch.float32]


def _prepack_enabled():
    """The freezing weight prepack pass runs unless one of these turns it off."""
    return (
        os.environ.get("ZENTORCH_WEIGHT_PREPACK", "1") == "1"
        and os.environ.get("ZENDNNL_MATMUL_ALGO", "1") == "1"
    )


def _norm(x, gate, weight, bias):
    cols = x.shape[-1] * 3
    out = torch.empty(x.shape[0], cols, dtype=x.dtype)
    torch.ops.zentorch.zentorch_gated_layer_norm.out(
        x, gate, weight, bias, 1e-6, silu_gate=True, concat=True, out=out
    )
    return out


class _GatedLnQlinear(nn.Module):
    """HSTU output block: gated layer norm, then the int8 output projection."""

    def __init__(self, dim, out_features, dtype, keep_activation=False, q_bias=False):
        super().__init__()
        self.keep_activation = keep_activation
        self.norm_weight = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.norm_bias = nn.Parameter(torch.zeros(dim, dtype=dtype))
        weight = torch.randint(-4, 5, (out_features, dim * 3), dtype=torch.int8)
        scales = torch.rand(out_features, dtype=torch.float32).add(0.05)
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scales", scales)
        # Positional, so the graph matches the 3-arg handoff pattern. A
        # keyword bias would not.
        if q_bias:
            self.q_bias = nn.Parameter(torch.randn(out_features, dtype=dtype) * 0.1)
        else:
            self.register_parameter("q_bias", None)

    def forward(self, x, gate):
        activation = _norm(x, gate, self.norm_weight, self.norm_bias)
        if self.q_bias is None:
            projected = torch.ops.zentorch.zentorch_dynamic_qlinear(
                activation, self.weight, self.weight_scales
            )
        else:
            projected = torch.ops.zentorch.zentorch_dynamic_qlinear(
                activation, self.weight, self.weight_scales, self.q_bias
            )
        if self.keep_activation:
            return projected, activation
        return projected


class _GatedLnDa8w4(nn.Module):
    """The gated layer norm read by a DA8W4 linear: int8 [N, K/2] with one
    quantization group, so its scales are per channel like DA8W8's."""

    def __init__(self, dim, out_features):
        super().__init__()
        self.norm_weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))
        self.norm_bias = nn.Parameter(torch.zeros(dim, dtype=torch.bfloat16))
        q, scales = quantize_weight_per_group(
            torch.randn(out_features, dim * 3), group_size=dim * 3
        )
        packed = torch.ops.zentorch.zentorch_woq_repack_weight(q).view(torch.int8)
        self.register_buffer("weight", packed)
        self.register_buffer("weight_scales", scales)

    def forward(self, x, gate):
        activation = _norm(x, gate, self.norm_weight, self.norm_bias)
        return torch.ops.zentorch.zentorch_dynamic_qlinear(
            activation, self.weight, self.weight_scales
        )


def _inductor_reference(model, inputs):
    """Unfused reference: Inductor does not run the zentorch int8 handoff.

    zentorch_compile installs its pass on the Inductor config and does not
    restore it, so a later backend="inductor" compile would run the handoff
    too and this reference would be int8 against int8.
    """
    reset_dynamo()
    with inductor_config.patch(joint_custom_post_pass=None):
        compiled = torch.compile(copy.deepcopy(model), backend="inductor", dynamic=True)
        return compiled(*inputs)


def _compile(model, inputs, freezing):
    from torch._inductor import config

    reset_dynamo()
    compiled = torch.compile(model, backend="zentorch", dynamic=True)
    counters["zentorch"].clear()
    previous = config.freezing
    config.freezing = freezing
    try:
        return compiled(*inputs)
    finally:
        config.freezing = previous


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_Gated_Ln_Int8_Handoff(Zentorch_TestCase):
    def setUp(self):
        super().setUp()
        if not zentorch._C.is_avx512_supported():
            self.skipTest("AVX512 not supported")

    def _inputs(self, dtype):
        torch.manual_seed(3)
        rows, dim = 8, 16
        x = torch.randn(rows, dim, dtype=dtype)
        gate = torch.randn(rows, dim, dtype=dtype)
        return x, gate

    def _assert_prepacked_when_frozen(self, dtype, freezing):
        # Freezing runs the weight prepack pass before the handoff, so the
        # handoff has to match a qlinear that already has is_weight_prepacked.
        # Without this the frozen cases could pass without ever exercising it.
        if freezing and dtype is torch.bfloat16 and _prepack_enabled():
            self.assertEqual(
                counters["zentorch"]["zentorch_weight_prepack_for_dynamic_qlinear"],
                1,
                "the frozen graph must reach the handoff prepacked",
            )

    @parameterized.expand(list(product(dtypes, freeze_opt)))
    @torch.inference_mode()
    def test_compile_hands_off_sole_consumer(self, dtype, freeze_opt):
        model = _GatedLnQlinear(16, 8, dtype).eval()
        x, gate = self._inputs(dtype)
        reference = _inductor_reference(model, (x, gate))
        output = _compile(model, (x, gate), freeze_opt)
        self.assertEqual(output.dtype, dtype)
        self.assertEqual(output.shape, reference.shape)
        # bf16 is rewritten to the int8 handoff. fp32 stays on the float path,
        # matching the Inductor reference exactly in structure.
        expected_handoffs = 1 if dtype is torch.bfloat16 else 0
        self.assertEqual(
            counters["zentorch"]["gated_ln_int8_handoff"], expected_handoffs
        )
        self._assert_prepacked_when_frozen(dtype, freeze_opt)
        # Inductor stores the norm as bf16 and quantizes that value again in
        # the GEMM. The handoff quantizes the fp32 norm row directly to int8,
        # so allow one quantization step.
        atol, rtol = (0.3, 5e-2) if dtype is torch.bfloat16 else (1e-2, 1e-2)
        torch.testing.assert_close(
            output.float(), reference.float(), atol=atol, rtol=rtol
        )

    @parameterized.expand(list(product(dtypes, freeze_opt)))
    @torch.inference_mode()
    def test_compile_hands_off_qlinear_bias(self, dtype, freeze_opt):
        model = _GatedLnQlinear(16, 8, dtype, q_bias=True).eval()
        x, gate = self._inputs(dtype)
        reference = _inductor_reference(model, (x, gate))
        output = _compile(model, (x, gate), freeze_opt)
        self.assertEqual(output.dtype, dtype)
        expected_handoffs = 1 if dtype is torch.bfloat16 else 0
        self.assertEqual(
            counters["zentorch"]["gated_ln_int8_handoff"], expected_handoffs
        )
        self._assert_prepacked_when_frozen(dtype, freeze_opt)
        atol, rtol = (0.3, 5e-2) if dtype is torch.bfloat16 else (1e-2, 1e-2)
        torch.testing.assert_close(
            output.float(), reference.float(), atol=atol, rtol=rtol
        )

    @parameterized.expand(list(product(dtypes, freeze_opt)))
    @torch.inference_mode()
    def test_compile_leaves_a_second_consumer(self, dtype, freeze_opt):
        model = _GatedLnQlinear(16, 8, dtype, keep_activation=True).eval()
        x, gate = self._inputs(dtype)
        reference_projected, reference_activation = _inductor_reference(
            model, (x, gate)
        )
        compiled_projected, compiled_activation = _compile(
            model, (x, gate), freeze_opt
        )
        self.assertEqual(counters["zentorch"]["gated_ln_int8_handoff"], 0)
        self.assertEqual(compiled_projected.dtype, dtype)
        self.assertEqual(compiled_activation.dtype, dtype)
        torch.testing.assert_close(
            compiled_projected.float(),
            reference_projected.float(),
            atol=1e-2,
            rtol=1e-2,
        )
        torch.testing.assert_close(
            compiled_activation.float(),
            reference_activation.float(),
            atol=1e-2,
            rtol=1e-2,
        )

    @parameterized.expand(freeze_opt)
    @torch.inference_mode()
    def test_compile_leaves_a_one_group_da8w4_reader(self, freeze_opt):
        _clear_weight_cache()
        torch.manual_seed(3)
        model = _GatedLnDa8w4(16, 64).eval()
        x, gate = self._inputs(torch.bfloat16)
        reference = model(x, gate)
        output = _compile(model, (x, gate), freeze_opt)
        self.assertEqual(counters["zentorch"]["gated_ln_int8_handoff"], 0)
        torch.testing.assert_close(output, reference, atol=0, rtol=0)


if __name__ == "__main__":
    run_tests()
