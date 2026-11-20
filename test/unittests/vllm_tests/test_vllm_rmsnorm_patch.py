# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import os
import sys
import types
import unittest
import unittest.mock

import torch

from ._test_constants import VLLM_AVAILABLE

if VLLM_AVAILABLE:
    from zentorch import _norm_fusions
    from zentorch.vllm import _ir_rms_norm


class _FakeOp:
    """Records providers registered via ``register_impl``."""

    def __init__(self):
        self.impls = {}

    def register_impl(self, provider, **_):
        def deco(fn):
            self.impls[provider] = fn
            return fn

        return deco


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestRMSNormIRProvider(unittest.TestCase):
    def _register(self, norm_fusion):
        fused, rms = _FakeOp(), _FakeOp()
        ir = types.ModuleType("vllm.ir")
        ir.ops = types.SimpleNamespace(fused_add_rms_norm=fused, rms_norm=rms)
        vllm = types.ModuleType("vllm")
        vllm.ir = ir

        with unittest.mock.patch.dict(
            sys.modules, {"vllm": vllm, "vllm.ir": ir}
        ), unittest.mock.patch.dict(
            os.environ, {"ZENTORCH_NORM_FUSION": norm_fusion}
        ), unittest.mock.patch.object(
            _ir_rms_norm, "_ZENTORCH_IR_NORM_REGISTERED", False
        ), unittest.mock.patch.object(
            _norm_fusions, "restore_unfused_rms_norm", False
        ):
            self.assertTrue(_ir_rms_norm.register_zentorch_ir_norm_impls())
            self.assertTrue(_ir_rms_norm.register_zentorch_ir_norm_impls())  # idempotent
            restore = _norm_fusions.restore_unfused_rms_norm
        return fused, rms, restore

    def test_registers_zentorch_for_both_norms_by_default(self):
        fused, rms, restore = self._register(norm_fusion="1")
        self.assertIn("zentorch", fused.impls)
        self.assertIn("zentorch", rms.impls)
        self.assertTrue(restore)

    def test_plain_rms_norm_off_without_norm_fusion(self):
        # ZENTORCH_NORM_FUSION=0 leaves the non-residual op on native.
        fused, rms, restore = self._register(norm_fusion="0")
        self.assertIn("zentorch", fused.impls)
        self.assertNotIn("zentorch", rms.impls)
        self.assertFalse(restore)

    def test_rms_supports_args_gating(self):
        sa = _ir_rms_norm._rms_supports_args
        x, w = torch.randn(4, 8, dtype=torch.bfloat16), torch.ones(8)
        self.assertFalse(sa(x, w, 1e-6))                  # eager: native
        with unittest.mock.patch.object(
            torch.compiler, "is_compiling", return_value=True
        ):
            self._check_rms_supports_args(sa, x, w)

    def _check_rms_supports_args(self, sa, x, w):
        self.assertTrue(sa(x, w, 1e-6))                   # fp32 weight, bf16 act
        self.assertFalse(sa(x, w, 1e-6, 4))               # variance_size override
        self.assertFalse(sa(x, None, 1e-6))               # weightless
        self.assertFalse(sa(x, torch.ones(16), 1e-6))     # hidden-size mismatch
        self.assertFalse(sa(torch.randn(4, 16)[:, :8], w, 1e-6))  # strided slice
        self.assertFalse(sa(x.to(torch.float64), w, 1e-6))  # unsupported dtype
        self.assertFalse(sa(x, torch.tensor(1.0), 1e-6))  # scalar weight
        self.assertFalse(sa(x, torch.ones(4, 8), 1e-6))   # batched weight

    def test_supports_args_gating(self):
        sa = _ir_rms_norm._add_rms_supports_args
        x, r, w = torch.randn(4, 8), torch.randn(4, 8), torch.ones(8)
        self.assertTrue(sa(x, r, w, 1e-6))
        self.assertFalse(sa(x, r, w, 1e-6, 4))             # variance_size override
        self.assertFalse(sa(x, r, None, 1e-6))            # weightless
        self.assertFalse(sa(x, torch.randn(4, 16), w, 1e-6))  # shape mismatch
        self.assertFalse(sa(x, r, torch.ones(16), 1e-6))  # hidden-size mismatch
        self.assertFalse(sa(x, r, torch.tensor(1.0), 1e-6))  # scalar weight
        self.assertFalse(sa(x, r, torch.ones(4, 8), 1e-6))  # batched weight

    def test_rms_norm_provider_dispatch(self):
        _, rms, _ = self._register(norm_fusion="1")
        x = torch.randn(2, 3, 64, dtype=torch.bfloat16)
        w = 1 + 0.1 * torch.randn(64)
        op = torch.ops.zentorch.zentorch_rms_norm
        with unittest.mock.patch.object(
            torch.ops.zentorch, "zentorch_rms_norm", wraps=op
        ) as zt:
            out = rms.impls["zentorch"](x, w, 1e-6)
        zt.assert_called_once()
        self.assertEqual(zt.call_args.args[0].shape, (6, 64))
        self.assertEqual(out.shape, x.shape)
        torch.testing.assert_close(out, op(x.view(6, 64), w, 1e-6).view_as(x))

    def test_fused_add_rms_norm_provider_dispatch(self):
        fused, _, _ = self._register(norm_fusion="1")
        x = torch.randn(2, 3, 64, dtype=torch.bfloat16)
        r = torch.randn(2, 3, 64, dtype=torch.bfloat16)
        w = 1 + 0.1 * torch.randn(64, dtype=torch.bfloat16)
        op = torch.ops.zentorch.zentorch_add_rms_norm_
        ref_out, ref_residual = x.view(6, 64).clone(), r.view(6, 64).clone()
        op(ref_out, w, ref_residual, 1e-6)
        with unittest.mock.patch.object(
            torch.ops.zentorch, "zentorch_add_rms_norm_", wraps=op
        ) as zt:
            out, residual = fused.impls["zentorch"](x, r, w, 1e-6)
        zt.assert_called_once()
        self.assertIs(out, x)
        self.assertIs(residual, r)
        torch.testing.assert_close(residual, ref_residual.view_as(r))
        torch.testing.assert_close(out, ref_out.view_as(x))


if __name__ == "__main__":
    unittest.main()
