# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import itertools
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: 402
    Zentorch_TestCase,
    has_zentorch,
    run_tests,
    supported_dtypes,
    update_supported_dtypes,
)

supported_dtypes = update_supported_dtypes(supported_dtypes, "zentorch_layer_norm")

_TOL = {
    torch.float32: {"atol": 1e-5, "rtol": 1e-5},
    torch.bfloat16: {"atol": 3e-2, "rtol": 3e-2},
    torch.float16: {"atol": 1e-2, "rtol": 1e-2},
}


def zen_layer_norm(x, weight, bias, eps):
    out = torch.empty(x.shape, dtype=x.dtype)
    torch.ops.zentorch.zentorch_layer_norm.out(x, weight, bias, eps, out=out)
    return out


def ref_layer_norm(x, weight, bias, eps):
    """LayerNorm in float32, rounded to the input dtype once."""
    y = F.layer_norm(
        x.float(),
        (x.shape[-1],),
        None if weight is None else weight.float(),
        None if bias is None else bias.float(),
        eps,
    )
    return y.to(x.dtype)


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_Layer_Norm(Zentorch_TestCase):
    def run_case(
        self,
        shape,
        dtype,
        weight=True,
        bias=True,
        eps=1e-5,
        affine_dtype=None,
    ):
        torch.manual_seed(sum(shape) * 7)
        affine_dtype = affine_dtype or dtype
        dim = shape[-1]
        x = torch.randn(shape).mul(2).add(0.5).to(dtype)
        w = torch.randn(dim).mul(0.5).add(1).to(affine_dtype) if weight else None
        b = torch.randn(dim).mul(0.5).to(affine_dtype) if bias else None

        out = zen_layer_norm(x, w, b, eps)
        ref = ref_layer_norm(x, w, b, eps)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, dtype)
        torch.testing.assert_close(out.float(), ref.float(), **_TOL[dtype])
        return x, w, b, out

    def test_layer_norm(self):
        for dtype in supported_dtypes:
            for shape in ((7, 64), (3, 5, 96), (2, 3, 4, 128), (1, 768)):
                with self.subTest(dtype=dtype, shape=shape):
                    self.run_case(shape, getattr(torch, dtype))

    def test_affine_variants(self):
        for dtype in supported_dtypes:
            for weight, bias in itertools.product((False, True), repeat=2):
                with self.subTest(dtype=dtype, weight=weight, bias=bias):
                    self.run_case(
                        (9, 80),
                        getattr(torch, dtype),
                        weight=weight,
                        bias=bias,
                    )

    def test_tail_sizes(self):
        # Row lengths that are not a multiple of the vector width. dim=1 is
        # the degenerate zero-variance row; 2 is left out because a random
        # pair can be near-equal, which makes the variance too ill-conditioned
        # to compare a one-pass and a two-pass implementation.
        for dim in (1, 3, 15, 17, 31, 33, 100, 1000):
            with self.subTest(dim=dim):
                self.run_case((6, dim), torch.float32)
                self.run_case((6, dim), torch.bfloat16)

    def test_one_dimensional_input(self):
        self.run_case((128,), torch.float32)

    def test_eps(self):
        for eps in (1e-12, 1e-6, 1e-3):
            with self.subTest(eps=eps):
                self.run_case((8, 64), torch.float32, eps=eps)

    def test_mixed_affine_dtype(self):
        # bfloat16 activations with float32 weight / bias, as in mixed
        # precision checkpoints.
        self.run_case((8, 64), torch.bfloat16, affine_dtype=torch.float32)

    def test_matches_nn_layer_norm(self):
        ln = torch.nn.LayerNorm(256, eps=1e-6)
        torch.nn.init.normal_(ln.weight, 1, 0.1)
        torch.nn.init.normal_(ln.bias, 0, 0.1)
        x = torch.randn(4, 17, 256)
        out = zen_layer_norm(x, ln.weight.detach(), ln.bias.detach(), 1e-6)
        torch.testing.assert_close(out, ln(x), atol=1e-5, rtol=1e-5)

    def test_non_contiguous_input(self):
        base = torch.randn(10, 256)
        x = base[:, :128]
        w = torch.randn(128)
        self.assertFalse(x.is_contiguous())
        out = zen_layer_norm(x, w, None, 1e-5)
        torch.testing.assert_close(
            out, ref_layer_norm(x, w, None, 1e-5), atol=1e-5, rtol=1e-5
        )
        x_t = torch.randn(64, 8).t()
        torch.testing.assert_close(
            zen_layer_norm(x_t, None, None, 1e-5),
            ref_layer_norm(x_t, None, None, 1e-5),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_inputs_are_not_modified(self):
        x = torch.randn(5, 64)
        w = torch.randn(64)
        x0, w0 = x.clone(), w.clone()
        zen_layer_norm(x, w, None, 1e-5)
        torch.testing.assert_close(x, x0, atol=0, rtol=0)
        torch.testing.assert_close(w, w0, atol=0, rtol=0)

    def test_empty_input(self):
        out = zen_layer_norm(torch.randn(0, 64), None, None, 1e-5)
        self.assertEqual(out.shape, (0, 64))

    def test_meta(self):
        with FakeTensorMode():
            x = torch.empty(4, 6, 32, dtype=torch.bfloat16)
            out = torch.empty_like(x)
            torch.ops.zentorch.zentorch_layer_norm.out(
                x, torch.empty(32), torch.empty(32), 1e-5, out=out
            )
            self.assertEqual(out.shape, x.shape)
            self.assertEqual(out.dtype, x.dtype)

    def test_rejects_bad_inputs(self):
        x = torch.randn(4, 64)
        cases = {
            "scalar input": (torch.tensor(1.0), None, None, 1e-5),
            "int input": (x.int(), None, None, 1e-5),
            "weight size": (x, torch.ones(32), None, 1e-5),
            "weight rank": (x, torch.ones(2, 64), None, 1e-5),
            "weight dtype": (x, torch.ones(64, dtype=torch.int32), None, 1e-5),
            "weight non-contiguous": (x, torch.ones(128)[::2], None, 1e-5),
            "bias size": (x, None, torch.ones(32), 1e-5),
            "bias non-contiguous": (x, None, torch.ones(128)[::2], 1e-5),
            "eps 0": (x, None, None, 0.0),
            "eps negative": (x, None, None, -1e-5),
            "eps below float": (x, None, None, 1e-50),
            "eps above float": (x, None, None, 1e40),
            "empty normalized dim": (torch.randn(4, 0), None, None, 1e-5),
        }
        for name, args in cases.items():
            with self.subTest(name), self.assertRaises(RuntimeError):
                zen_layer_norm(*args)

    def test_compile(self):
        w, b = torch.randn(128), torch.randn(128)

        def f(x):
            return zen_layer_norm(x, w, b, 1e-5) * 2

        x = torch.randn(3, 33, 128)
        out = torch.compile(f, backend="inductor", dynamic=True)(x)
        torch.testing.assert_close(out, f(x), atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    run_tests()
