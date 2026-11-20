# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import importlib.util
import os
import unittest
import unittest.mock
import sys
from pathlib import Path

import torch
from torch._inductor import config as inductor_config

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import counters, has_zentorch, reset_dynamo, run_tests  # noqa: 402

if has_zentorch:
    from zentorch import _norm_fusions

_VLLM_AVAILABLE = importlib.util.find_spec("vllm") is not None
_EPS = 1e-6
_H = 256


def _norm_add_norm(x, r, w1, w2):
    # Gemma 4 sandwich norm. x is a graph input, so the fused op takes its
    # `.out` form.
    s = torch.ops.zentorch.zentorch_rms_norm(x, w1, _EPS) + r
    return s, torch.ops.zentorch.zentorch_rms_norm(s, w2, _EPS)


def _norm_add_rms_norm(x, r, w1, w2):
    # Gemma 3 sandwich norm, where the add + pre-norm is already fused. x * 2
    # has no other reader, so the fused op runs in place.
    h = torch.ops.zentorch.zentorch_rms_norm(x * 2, w1, _EPS)
    torch.ops.zentorch.zentorch_add_rms_norm_(h, w2, r, _EPS)
    return h, r


def _norm_add_norm_two_eps(x, r, w1, w2):
    # The fused op takes one epsilon, so norms with different ones stay apart.
    s = torch.ops.zentorch.zentorch_rms_norm(x, w1, _EPS) + r
    return s, torch.ops.zentorch.zentorch_rms_norm(s, w2, 1e-5)


def _rms_norm(x, r, w1, w2):
    return (torch.ops.zentorch.zentorch_rms_norm(x * 2, w1, _EPS),)


def _norm_add_norm_and_rms_norm(x, r, w1, w2):
    # A sandwich and a standalone norm in one graph.
    s = torch.ops.zentorch.zentorch_rms_norm(x, w1, _EPS) + r
    out = torch.ops.zentorch.zentorch_rms_norm(s, w2, _EPS)
    return s, out, torch.ops.zentorch.zentorch_rms_norm(x * 2, w2, _EPS)


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_Norm_Fusions(unittest.TestCase):
    """Compile each form with backend='zentorch', whose optimize pass runs the
    norm fusions, and check the counters and the numerics against eager."""

    def _check(
        self, fn, inplace=0, out=0, restored=0, restore=True, w_dtype=torch.bfloat16
    ):
        torch.manual_seed(0)
        x = 4 * torch.randn(16, _H, dtype=torch.bfloat16)
        r = torch.randn(16, _H, dtype=torch.bfloat16)
        w1 = 1 + 0.1 * torch.randn(_H, dtype=w_dtype)
        w2 = 1 + 0.1 * torch.randn(_H, dtype=w_dtype)
        ref = fn(x.clone(), r.clone(), w1, w2)

        reset_dynamo()
        counters.clear()
        compiled = torch.compile(fn, backend="zentorch")
        with inductor_config.patch(
            force_disable_caches=True,
            # As on vLLM's CPU path.
            enable_auto_functionalized_v2=False,
        ), unittest.mock.patch.object(
            # As when zentorch.vllm has registered its rms_norm provider.
            _norm_fusions, "restore_unfused_rms_norm", restore
        ):
            result = compiled(x.clone(), r.clone(), w1, w2)

        c = counters["zentorch"]
        self.assertEqual(
            {
                "inplace": c["zentorch_norm_add_norm_inplace"],
                "out": c["zentorch_norm_add_norm_out"],
                "restored": c["zentorch_rms_norm_restored"],
            },
            {"inplace": inplace, "out": out, "restored": restored},
        )
        for o, e in zip(result, ref, strict=True):
            torch.testing.assert_close(o, e)

    def test_norm_add_norm(self):
        self._check(_norm_add_norm, out=1)

    def test_norm_add_rms_norm(self):
        self._check(_norm_add_rms_norm, inplace=1)

    # GemmaRMSNorm hands an fp32 weight to a bf16 activation.
    def test_norm_add_norm_fp32_weight(self):
        self._check(_norm_add_norm, out=1, w_dtype=torch.float32)

    def test_norm_add_rms_norm_fp32_weight(self):
        self._check(_norm_add_rms_norm, inplace=1, w_dtype=torch.float32)

    @unittest.skipUnless(_VLLM_AVAILABLE, "the restore uses vLLM's native impl")
    def test_unfused_rms_norm_restored_fp32_weight(self):
        self._check(_rms_norm, restored=1, w_dtype=torch.float32)

    @unittest.skipUnless(_VLLM_AVAILABLE, "the restore uses vLLM's native impl")
    def test_sandwich_fused_and_rms_norm_restored(self):
        self._check(_norm_add_norm_and_rms_norm, out=1, restored=1)

    def test_different_eps_not_fused(self):
        # Without the vLLM provider, so the two norms stay as they are.
        self._check(_norm_add_norm_two_eps, restore=False)

    @unittest.skipUnless(_VLLM_AVAILABLE, "the restore uses vLLM's native impl")
    def test_unfused_rms_norm_restored(self):
        self._check(_rms_norm, restored=1)

    def test_direct_rms_norm_kept(self):
        # Without the vLLM provider, a zentorch_rms_norm is a direct call.
        self._check(_rms_norm, restore=False)

    def test_disabled(self):
        with unittest.mock.patch.dict(os.environ, {"ZENTORCH_NORM_FUSION": "0"}):
            self._check(_norm_add_norm)


if __name__ == "__main__":
    run_tests()
