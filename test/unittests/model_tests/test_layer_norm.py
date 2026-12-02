# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import copy
import itertools
import os
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torch._inductor import config

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: 402
    Zentorch_TestCase,
    counters,
    has_zentorch,
    reset_dynamo,
    run_tests,
    supported_dtypes,
    update_supported_dtypes,
)

supported_dtypes = update_supported_dtypes(supported_dtypes, "zentorch_layer_norm")

_HIDDEN = 64
_TOL = {
    torch.float32: {"atol": 1e-5, "rtol": 1e-5},
    torch.bfloat16: {"atol": 4e-2, "rtol": 2e-2},
    torch.float16: {"atol": 1e-2, "rtol": 1e-2},
}


class LayerNormModel(torch.nn.Module):
    def __init__(self, dtype, affine=True, bias=True):
        super().__init__()
        self.ln = torch.nn.LayerNorm(
            _HIDDEN, eps=1e-6, elementwise_affine=affine, bias=bias
        ).to(dtype)
        if affine:
            torch.nn.init.normal_(self.ln.weight, 1.0, 0.1)
            if bias:
                torch.nn.init.normal_(self.ln.bias, 0.0, 0.1)

    def forward(self, x):
        return self.ln(x)


def _prepack_enabled():
    """The freezing weight prepack pass runs unless one of these turns it off."""
    return (
        os.environ.get("ZENTORCH_WEIGHT_PREPACK", "1") == "1"
        and os.environ.get("ZENDNNL_MATMUL_ALGO", "1") == "1"
    )


def _inputs(dtype, shape=(4, 7, _HIDDEN)):
    torch.manual_seed(0)
    return (torch.randn(shape).to(dtype),)


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_Layer_Norm_Model(Zentorch_TestCase):
    def compile_and_run(self, model, inputs, freeze=False, dynamic=None):
        model = model.eval()
        prev_freezing = config.freezing
        try:
            config.freezing = freeze
            with torch.inference_mode():
                expected = model(*inputs)
                reset_dynamo()
                counters.clear()
                actual = torch.compile(model, backend="zentorch", dynamic=dynamic)(
                    *inputs
                )
        finally:
            config.freezing = prev_freezing
        return expected, actual

    def check(self, model, dtype, count, inputs=None, **kwargs):
        inputs = inputs or _inputs(dtype)
        expected, actual = self.compile_and_run(model, inputs, **kwargs)
        self.assertEqual(
            counters["zentorch"]["zentorch_layer_norm"], count, "LayerNorm count"
        )
        self.assertEqual(actual.dtype, expected.dtype)
        torch.testing.assert_close(actual.float(), expected.float(), **_TOL[dtype])

    def test_layer_norm(self):
        # A LayerNorm with no dynamic_qlinear user stays on the aten path.
        for dtype, freeze in itertools.product(supported_dtypes, (False, True)):
            dtype = getattr(torch, dtype)
            with self.subTest(dtype=dtype, freeze=freeze):
                self.check(LayerNormModel(dtype), dtype, 0, freeze=freeze)

    def test_layer_norm_affine_variants(self):
        for dtype in supported_dtypes:
            dtype = getattr(torch, dtype)
            for affine, bias in ((True, True), (True, False), (False, False)):
                with self.subTest(dtype=dtype, affine=affine, bias=bias):
                    self.check(LayerNormModel(dtype, affine, bias), dtype, 0)

    def test_input_ranks(self):
        for shape in ((5, _HIDDEN), (2, 3, 4, _HIDDEN), (_HIDDEN,)):
            with self.subTest(shape=shape):
                inputs = _inputs(torch.float32, shape)
                self.check(LayerNormModel(torch.float32), torch.float32, 0, inputs)

    def test_dynamic_shapes(self):
        model = LayerNormModel(torch.float32)
        for rows in (3, 11, 40):
            with self.subTest(rows=rows):
                self.check(
                    model,
                    torch.float32,
                    0,
                    inputs=_inputs(torch.float32, (rows, 5, _HIDDEN)),
                    dynamic=True,
                )

    def test_two_layer_norms(self):
        class TwoLayerNorms(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ln1 = torch.nn.LayerNorm(_HIDDEN)
                self.ln2 = torch.nn.LayerNorm(_HIDDEN)

            def forward(self, x):
                return self.ln2(self.ln1(x))

        self.check(TwoLayerNorms(), torch.float32, 0)

    def test_layer_norm_output_with_other_users(self):
        # Neither consumer is dynamic_qlinear, so the norm is not rewritten.
        class Model(torch.nn.Module):
            def forward(self, x):
                y = F.layer_norm(x, (_HIDDEN,))
                return (y + 1) * y

        self.check(Model(), torch.float32, 0)

    def test_unsupported_patterns_are_left_alone(self):
        b = torch.randn(_HIDDEN)

        def two_dim_norm(x):
            return F.layer_norm(x, (7, _HIDDEN))

        strided_w = torch.randn(2 * _HIDDEN)[::2]

        def strided_weight(x):
            return F.layer_norm(x, (_HIDDEN,), strided_w, b)

        def hand_written(x):
            mean = x.mean(-1, keepdim=True)
            var = x.var(-1, unbiased=False, keepdim=True)
            return (x - mean) * torch.rsqrt(var + 1e-5)

        class Fn(torch.nn.Module):
            def __init__(self, fn):
                super().__init__()
                self.fn = fn

            def forward(self, x):
                return self.fn(x)

        # Normalizing over two dims is not supported: no op at all.
        self.check(Fn(two_dim_norm), torch.float32, 0)
        # No dynamic_qlinear user, so a strided weight is left on aten too.
        self.assertFalse(strided_w.is_contiguous())
        self.check(Fn(strided_weight), torch.float32, 0)
        # Only the decomposition of layer_norm is recognised.
        self.check(Fn(hand_written), torch.float32, 0)

    def test_autocast(self):
        model = LayerNormModel(torch.float32).eval()
        (x,) = _inputs(torch.float32)
        reset_dynamo()
        counters.clear()
        with torch.inference_mode(), torch.autocast("cpu"):
            actual = torch.compile(model, backend="zentorch")(x)
            self.assertEqual(counters["zentorch"]["zentorch_layer_norm"], 0)
            torch.testing.assert_close(
                actual.float(), model(x).float(), atol=4e-2, rtol=2e-2
            )

    def test_cpp_wrapper(self):
        # A lone LayerNorm is not rewritten, including when Inductor emits a
        # C++ wrapper.
        model = LayerNormModel(torch.float32).eval()
        inputs = _inputs(torch.float32)
        prev = config.cpp_wrapper
        try:
            config.cpp_wrapper = True
            expected, actual = self.compile_and_run(model, inputs)
        finally:
            config.cpp_wrapper = prev
        self.assertEqual(counters["zentorch"]["zentorch_layer_norm"], 0)
        torch.testing.assert_close(actual, expected, **_TOL[torch.float32])

    def test_replaced_when_followed_by_dynamic_qlinear(self):
        class LnThenQlinear(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.ln = torch.nn.LayerNorm(_HIDDEN, eps=1e-6).to(dtype)
                torch.nn.init.normal_(self.ln.weight, 1.0, 0.1)
                torch.nn.init.normal_(self.ln.bias, 0.0, 0.1)
                self.register_buffer(
                    "weight", torch.randint(-4, 5, (8, _HIDDEN), dtype=torch.int8)
                )
                self.register_buffer(
                    "weight_scales", torch.rand(8, dtype=torch.float32).add(0.05)
                )

            def forward(self, x):
                y = self.ln(x)
                return torch.ops.zentorch.zentorch_dynamic_qlinear(
                    y, self.weight, self.weight_scales
                )

        # Inductor, with the zentorch post-pass cleared, is the unfused
        # reference. fp32 is rewritten but stays on the float path. bf16 is
        # then handed off to int8. Freezing runs the weight prepack pass first,
        # so the handoff must also match a qlinear that is already prepacked.
        for (dtype, tol, handoffs), freeze in itertools.product(
            (
                (torch.float32, _TOL[torch.float32], 0),
                (torch.bfloat16, {"atol": 0.3, "rtol": 5e-2}, 1),
            ),
            (False, True),
        ):
            with self.subTest(dtype=dtype, freeze=freeze):
                model = LnThenQlinear(dtype).eval()
                inputs = _inputs(dtype)
                reset_dynamo()
                with config.patch(joint_custom_post_pass=None, freezing=freeze):
                    reference = torch.compile(
                        copy.deepcopy(model), backend="inductor"
                    )(*inputs)
                reset_dynamo()
                counters.clear()
                with torch.inference_mode(), config.patch(freezing=freeze):
                    actual = torch.compile(model, backend="zentorch")(*inputs)
                self.assertEqual(counters["zentorch"]["zentorch_layer_norm"], 1)
                self.assertEqual(counters["zentorch"]["ln_int8_handoff"], handoffs)
                if freeze and _prepack_enabled():
                    self.assertEqual(
                        counters["zentorch"][
                            "zentorch_weight_prepack_for_dynamic_qlinear"
                        ],
                        1,
                        "the frozen graph must reach the handoff prepacked",
                    )
                torch.testing.assert_close(actual.float(), reference.float(), **tol)


if __name__ == "__main__":
    run_tests()
