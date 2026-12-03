# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Tests for ``zentorch_gdn_rule.out`` (ZenDNN ``gdn`` on already convolved
q / k / v and precomputed gates: the ``chunk_gated_delta_rule`` contract).

The oracle is the fp32 delta rule on a ``[K][V]`` state: optionally
L2-normalised q / k, q scaled, ``S = exp(g) * S``, ``S += k (beta (v - k S))``
and ``o = q S``. q / k / v are strided views of one convolved row, as a
GDN layer splits it, q / k may have fewer heads than v, g is the log
decay and beta the write strength. Sequences are packed by
``query_start_loc`` with their slots in ``state_indices``; prefills averaging
100 tokens run ZenDNN's chunked form.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import torch
from parameterized import parameterized

sys.path.append(str(Path(__file__).parent.parent.parent.parent))
from unittest_utils import (  # noqa: E402
    Zentorch_TestCase,
    default_tolerance,
    has_zentorch,
    run_tests,
)

PAD_SLOT_ID = -1

# Shape, stride and dtype validation runs only with ZENTORCH_ENABLE_CHECKS=1,
# which zentorch reads once at startup.
CHECKS_ENABLED = os.environ.get("ZENTORCH_ENABLE_CHECKS") == "1"


def _skip_unless_native(test, H, HV, K, V):
    """The chunked form runs only in ZenDNN's native kernels, which pick it
    once a call's prefills average 16 (bf16), 24 (fp32) or 32 (fp16) tokens."""
    if not torch.ops.zentorch.zentorch_gdn_native_supported(H, HV, K, V):
        test.skipTest("ZenDNN's native GDN kernels do not cover this CPU")


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def _oracle(q, k, v, g, beta, ssm_state, idx, qsl, init, l2norm, scale):
    """Reference rule; updates ssm_state in place, returns out."""
    T, HV, V = v.shape
    H, K = q.shape[1], q.shape[2]
    out = torch.zeros(T, HV, V)
    for s in range(qsl.numel() - 1):
        slot, t0, t1 = int(idx[s]), int(qsl[s]), int(qsl[s + 1])
        if slot == PAD_SLOT_ID or t1 == t0:
            continue
        qs, ks = q[t0:t1].float(), k[t0:t1].float()
        if l2norm:
            qs, ks = _l2norm(qs), _l2norm(ks)
        qs = qs * (scale or K ** -0.5)
        start = init is not None and bool(init[s])
        S = ssm_state[slot].float() if start else torch.zeros(HV, K, V)
        r = HV // H
        for t in range(t1 - t0):
            for hv in range(HV):
                h = hv // r
                S[hv] *= g[t0 + t, hv].float().exp()
                delta = (v[t0 + t, hv].float() - ks[t, h] @ S[hv]) * beta[t0 + t, hv].float()
                S[hv] += torch.outer(ks[t, h], delta)
                out[t0 + t, hv] = qs[t, h] @ S[hv]
        ssm_state[slot] = S.to(ssm_state.dtype)
    return out


def _inputs(H, HV, K, V, lens, dt, g_dt=torch.float32, beta_dt=None, seed=0,
            grow=False):
    """q / k / v as views of one [T, C] row; g as the layer computes it (a
    decay, g <= 0) or, with grow, of either sign and mostly growing."""
    torch.manual_seed(seed)
    qsl = torch.tensor([0] + lens, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    T = int(qsl[-1])
    row = torch.randn(T, 2 * H * K + HV * V, dtype=dt)
    q, k, v = row.split([H * K, H * K, HV * V], dim=-1)
    g = torch.rand(T, HV) * 0.15 - 0.05 if grow else -torch.rand(T, HV) * 2
    g = g.to(g_dt)
    beta = torch.rand(T, HV).to(beta_dt or dt)
    return (q.view(T, H, K), k.view(T, H, K), v.view(T, HV, V), g, beta, qsl)


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_Zentorch_GDN_Rule(Zentorch_TestCase):
    @parameterized.expand([
        ("small_f32", 2, 4, 32, 32, [5, 3, 9], torch.float32, {}),
        ("small_bf16_beta", 2, 4, 32, 32, [5, 3, 9], torch.bfloat16, {}),
        ("equal_heads_no_init", 4, 4, 16, 48, [7, 1], torch.float32, {"null_init": True}),
        # Gates in the activation type and an fp16 state.
        ("fp16_gates_state", 2, 4, 32, 32, [6, 2], torch.float16,
         {"g_dt": torch.float16, "state_dt": torch.float16}),
        # q / k without in-kernel L2 norm (scaled down to keep the state bounded)
        # and an explicit scale.
        ("no_l2norm_scale", 2, 4, 32, 32, [6, 4], torch.float32,
         {"l2norm": False, "scale": 0.1}),
        # Qwen3.5 / Qwen3.6 (HV / H = 2) and d3-ultra (HV / H = 3) heads,
        # chunked form.
        ("qwen36_chunked", 16, 32, 128, 128, [70, 130], torch.bfloat16, {"chunked": True}),
        ("d3_ultra_chunked", 16, 48, 128, 128, [100, 100], torch.bfloat16,
         {"chunked": True}),
        ("qwen36_chunked_f32", 16, 32, 128, 128, [70, 130], torch.float32,
         {"chunked": True}),
        # g > 0 grows the state, which the layer's own gates never do.
        ("growing_gates", 2, 4, 32, 32, [5, 3, 9], torch.float32, {"grow": True}),
        ("growing_gates_chunked", 16, 32, 128, 128, [70, 130], torch.float32,
         {"grow": True, "chunked": True}),
        ("growing_gates_chunked_bf16", 16, 32, 128, 128, [100, 100], torch.bfloat16,
         {"grow": True, "chunked": True}),
    ])
    def test_matches_oracle(self, _name, H, HV, K, V, lens, dt, opt):
        if opt.get("chunked"):
            _skip_unless_native(self, H, HV, K, V)
        q, k, v, g, beta, qsl = _inputs(H, HV, K, V, lens, dt, opt.get("g_dt", torch.float32),
                                        grow=opt.get("grow", False))
        l2norm, scale = opt.get("l2norm", True), opt.get("scale", 0.0)
        if not l2norm:
            q, k = q * 0.1, k * 0.1
        T, n = v.shape[0], len(lens)
        slots = n + 2
        # Shuffled, distinct slots; one sequence padded when there are three.
        idx = torch.randperm(slots).to(torch.int32)[:n]
        if n > 2:
            idx[1] = PAD_SLOT_ID
        init = None if opt.get("null_init") else torch.tensor([i % 2 == 0 for i in range(n)])
        state_dt = opt.get("state_dt", torch.float32)
        ssm_state = (torch.randn(slots, HV, K, V) * 0.5).to(state_dt)
        ref_state = ssm_state.clone()
        ref_out = _oracle(q, k, v, g, beta, ref_state, idx, qsl, init, l2norm, scale)

        out = torch.zeros(T, HV, V, dtype=dt)
        torch.ops.zentorch.zentorch_gdn_rule.out(
            q, k, v, g, beta, ssm_state, idx, qsl, init, l2norm, scale, out=out,
        )
        out_atol, out_rtol = default_tolerance(dt)
        state_atol, state_rtol = default_tolerance(dt, state_dt)
        # Growing gates scale the state and the output up: tolerances relative
        # to their magnitude.
        out_atol *= max(1.0, ref_out.abs().max().item())
        state_atol *= max(1.0, ref_state.abs().max().item())
        self.assertEqual(out.float(), ref_out, atol=out_atol, rtol=out_rtol)
        self.assertEqual(
            ssm_state.float(), ref_state.float(), atol=state_atol, rtol=state_rtol
        )

    @parameterized.expand([
        ("recurrent", 2, 4, 32, 32, [5, 3, 9]),
        ("chunked", 16, 32, 128, 128, [70, 130]),
    ])
    def test_update_state_false_reads_shared_slot(self, _name, H, HV, K, V, lens):
        if _name == "chunked":
            _skip_unless_native(self, H, HV, K, V)
        atol, rtol = default_tolerance(torch.bfloat16)
        q, k, v, g, beta, qsl = _inputs(H, HV, K, V, lens, torch.bfloat16)
        T, n = v.shape[0], len(lens)
        ssm_state = torch.randn(1, HV, K, V) * 0.5
        before = ssm_state.clone()
        idx, init = torch.zeros(n, dtype=torch.int32), torch.ones(n, dtype=torch.bool)
        # Every sequence continues from the one slot as if alone.
        ref_out = torch.zeros(T, HV, V)
        for i in range(n):
            alone = torch.full((n,), PAD_SLOT_ID, dtype=torch.int32)
            alone[i] = 0
            o = _oracle(q, k, v, g, beta, before.clone(), alone, qsl, init, True, 0.0)
            ref_out[qsl[i]:qsl[i + 1]] = o[qsl[i]:qsl[i + 1]]
        out = torch.zeros(T, HV, V, dtype=torch.bfloat16)
        torch.ops.zentorch.zentorch_gdn_rule.out(
            q, k, v, g, beta, ssm_state, idx, qsl, init, update_state=False, out=out,
        )
        self.assertEqual(out.float(), ref_out, atol=atol, rtol=rtol)
        self.assertEqual(ssm_state, before, atol=0, rtol=0)

        # Without initial states no slot is read or written.
        out0 = torch.zeros_like(out)
        torch.ops.zentorch.zentorch_gdn_rule.out(
            q, k, v, g, beta, torch.empty(0, HV, K, V), torch.zeros(n, dtype=torch.int32),
            qsl, None, update_state=False, out=out0,
        )
        ref0 = _oracle(q, k, v, g, beta, torch.zeros(n, HV, K, V),
                       torch.arange(n, dtype=torch.int32), qsl, None, True, 0.0)
        self.assertEqual(out0.float(), ref0, atol=atol, rtol=rtol)

    def _call_with(self, **kw):
        H, HV, K, V = 2, 4, 32, 32
        q, k, v, g, beta, qsl = _inputs(H, HV, K, V, [5, 3], torch.float32)
        T = v.shape[0]
        x = {"q": q, "k": k, "v": v, "g": g, "beta": beta,
             "ssm_state": torch.zeros(2, HV, K, V), "idx": torch.arange(2, dtype=torch.int32),
             "qsl": qsl, "init": None, "out": torch.zeros(T, HV, V)}
        x.update({key: f(x) if callable(f) else f for key, f in kw.items()})
        torch.ops.zentorch.zentorch_gdn_rule.out(
            x["q"], x["k"], x["v"], x["g"], x["beta"], x["ssm_state"], x["idx"],
            x["qsl"], x["init"], out=x["out"],
        )

    def test_rejects_index_tensors_of_the_wrong_type(self):
        """Checked on every call: ZenDNN takes the index tensors untyped."""
        self._call_with()
        for bad in (
            {"qsl": lambda x: x["qsl"].long()},
            {"qsl": torch.tensor([0], dtype=torch.int32)},
            {"idx": lambda x: x["idx"].long()},
            {"idx": torch.zeros(1, dtype=torch.int32)},
            {"init": torch.ones(2, dtype=torch.int32)},
        ):
            with self.assertRaises(RuntimeError, msg=str(list(bad))):
                self._call_with(**bad)

    @unittest.skipUnless(CHECKS_ENABLED, "Set ZENTORCH_ENABLE_CHECKS=1 before running")
    def test_rejects_invalid_inputs(self):
        K, V = 32, 32
        for bad in (
            {"k": lambda x: x["k"].to(torch.bfloat16)},       # mixed activations
            {"out": lambda x: x["out"].to(torch.bfloat16)},
            {"q": lambda x: x["q"].transpose(1, 2).contiguous().transpose(1, 2)},
            {"k": lambda x: x["k"][:, :1]},                    # q / k heads differ
            {"v": lambda x: torch.randn(x["v"].shape[0], 3, V),  # HV % H != 0
             "out": lambda x: torch.zeros(x["v"].shape[0], 3, V),
             "ssm_state": torch.zeros(2, 3, K, V)},
            {"ssm_state": torch.zeros(2, 4, V, K + 1)},
            {"ssm_state": torch.zeros(2, 4, K, V, dtype=torch.float64)},
            {"g": lambda x: x["g"].double()},
            {"qsl": lambda x: torch.tensor([0, 5, x["v"].shape[0] + 1], dtype=torch.int32)},
        ):
            with self.assertRaises(RuntimeError, msg=str(list(bad))):
                self._call_with(**bad)


if __name__ == "__main__":
    run_tests()
