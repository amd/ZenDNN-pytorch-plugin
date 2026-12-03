# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Tests for ``zentorch_gdn_core.out`` (ZenDNN ``gdn``: conv1d + gating + delta
rule, optionally followed by the gated RMSNorm).

The oracle is a plain fp32 torch transcription of vLLM's CPU GDN core: causal
conv1d (+SiLU, rounded to the input dtype) over the conv state, L2-normalised
q / k, ``g = -exp(A_log) * softplus(a + dt_bias)``, ``beta = sigmoid(b)`` and
the delta rule on a ``[K][V]`` fp32 state; the norm is vLLM's gated RMSNorm
(norm before gate, one group) on the core output, rounded to bf16 first for
bf16 inputs and kept fp32 for fp16 ones. One batch mixes decode sequences
(first) and prefill sequences, as vLLM orders them, and passes vLLM's metadata
as is: ``has_initial_state`` covers every sequence and only the prefills read
it. bf16 and fp16 activations, on ZenDNN's native kernels and, for head dims
off their 16 grid, its reference kernel.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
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


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def _oracle(qkv, b, a, A_log, dt_bias, w, bias, conv_state, ssm_state, idx, qsl,
            init, H, K, num_decodes, num_seqs):
    """Reference core; updates conv_state / ssm_state in place, returns out."""
    T, HV, V = qkv.size(0), A_log.numel(), ssm_state.size(-1)
    width = w.size(1)
    out = torch.zeros(T, HV, V)
    for s in range(num_seqs):
        slot, t0, t1 = int(idx[s]), int(qsl[s]), int(qsl[s + 1])
        if slot == PAD_SLOT_ID or t1 == t0:
            continue
        # Decodes always continue from their slot; prefills read the flag.
        start = s < num_decodes or (init is not None and bool(init[s]))
        hist = conv_state[slot].float() if start else torch.zeros(width - 1, w.size(0))
        xx = torch.cat([hist, qkv[t0:t1].float()])
        conv = sum(w[:, j].float() * xx[j:j + t1 - t0] for j in range(width))
        conv = F.silu(conv + bias.float()).to(qkv.dtype).float()
        conv_state[slot] = xx[-(width - 1):].to(conv_state.dtype)
        q, k, v = conv.split([H * K, H * K, HV * V], dim=-1)
        q = _l2norm(q.view(-1, H, K)) * K ** -0.5
        k = _l2norm(k.view(-1, H, K))
        v = v.view(-1, HV, V)
        g = -A_log.float().exp() * F.softplus(a[t0:t1, :HV].float() + dt_bias.float())
        beta = torch.sigmoid(b[t0:t1, :HV].float())
        S = ssm_state[slot].float() if start else torch.zeros(HV, K, V)
        r = HV // H
        for t in range(t1 - t0):
            for hv in range(HV):
                h = hv // r
                S[hv] *= g[t, hv].exp()
                delta = (v[t, hv] - k[t, h] @ S[hv]) * beta[t, hv]
                S[hv] += torch.outer(k[t, h], delta)
                out[t0 + t, hv] = q[t, h] @ S[hv]
        ssm_state[slot] = S.to(ssm_state.dtype)
    return out


def _norm_oracle(out, z, w, eps, gate, dt):
    """vLLM's gated RMSNorm on the core output, rounded to dt first unless dt
    is fp16."""
    o = out if dt == torch.float16 else out.to(dt).float()
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps) * w.float()
    act = torch.sigmoid if gate == "sigmoid" else F.silu
    return (o * act(z.float())).to(dt).float()


F16 = {"dtype": torch.float16}
BF16_STATE = {"state_dt": torch.bfloat16}
# Cases named for the native kernels, or for their chunked prefill, skip where
# the native kernels do not cover them. ZenDNN picks the chunked form itself
# once a call's prefills average 16 (bf16), 24 (fp32) or 32 (fp16) tokens,
# and only in its native kernels.
NATIVE = {"native": True}
CHUNKED = {"native": True, "chunked": True}


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_Zentorch_GDN_Core(Zentorch_TestCase):
    @parameterized.expand([
        ("small_kv", 2, 4, 32, 32, [1, 1, 1], [5, 3], {}),
        ("small_ds_conv", 2, 4, 32, 32, [1, 1], [4, 2], {"ds_conv": True}),
        ("small_strided_idx", 2, 4, 32, 32, [1, 1], [6], {"strided": True}),
        ("decode_only", 2, 4, 32, 32, [1] * 5, [], {}),
        ("prefill_only", 2, 4, 16, 48, [], [7, 1, 9], {}),
        ("qwen36", 16, 32, 128, 128, [1, 1], [3], NATIVE),
        # Prefills averaging 100 tokens run ZenDNN's chunked form.
        ("qwen36_chunked", 16, 32, 128, 128, [1] * 4, [70, 130], CHUNKED),
        # A bf16 SSM state, as mamba_ssm_cache_dtype=bfloat16 gives.
        ("bf16_state", 2, 4, 32, 32, [1, 1, 1], [5, 3], BF16_STATE),
        ("qwen36_bf16_state", 16, 32, 128, 128, [1, 1], [3],
         {**BF16_STATE, **NATIVE, "norm": "swish"}),
        ("qwen36_bf16_state_chunked", 16, 32, 128, 128, [1] * 4, [70, 130],
         {**BF16_STATE, **CHUNKED, "norm": "swish"}),
        # False decode flags must not reset the decodes.
        ("decode_flags_unread", 2, 4, 32, 32, [1] * 3, [4, 2], {"decode_flag": False}),
        ("null_initial_state", 2, 4, 32, 32, [1, 1], [5, 3], {"null_init": True}),
        # vLLM's metadata keeps trailing empty requests: query_start_loc
        # repeats its last offset and has_initial_state has extra flags.
        ("vllm_padded_metadata", 2, 4, 32, 32, [1, 1], [6, 2], {"pad_tail": 2}),
        # The fused gated RMSNorm (gate 'swish' = SiLU, or sigmoid), with an
        # fp32 norm weight and with one of the activation type.
        ("norm_swish", 2, 4, 32, 32, [1, 1], [5, 3], {"norm": "swish"}),
        ("norm_sigmoid_ds", 2, 4, 32, 32, [1, 1], [4], {"norm": "sigmoid", "ds_conv": True}),
        # fp16 activations, conv weights and conv state, held to fp16-level
        # tolerances.
        ("fp16_small_kv", 2, 4, 32, 32, [1, 1, 1], [5, 3], F16),
        ("fp16_ds_conv_strided", 2, 4, 32, 32, [1, 1], [4, 2],
         {**F16, "ds_conv": True, "strided": True}),
        ("fp16_decode_only", 2, 4, 32, 32, [1] * 5, [], F16),
        ("fp16_prefill_only", 2, 4, 16, 48, [], [7, 1, 9], F16),
        ("fp16_qwen36", 16, 32, 128, 128, [1, 1], [3],
         {**F16, **NATIVE, "norm": "swish"}),
        ("fp16_qwen36_chunked", 16, 32, 128, 128, [1] * 4, [70, 130],
         {**F16, **CHUNKED}),
        ("fp16_qwen36_chunked_norm", 16, 32, 128, 128, [1] * 2, [70, 130],
         {**F16, **CHUNKED, "norm": "swish", "norm_w_dt": torch.float16}),
        ("fp16_f16_state_norm", 2, 4, 32, 32, [1, 1, 1], [6, 2],
         {**F16, "state_dt": torch.float16, "norm": "sigmoid"}),
        ("fp16_padded_metadata", 2, 4, 32, 32, [1, 1], [6, 2],
         {**F16, "pad_tail": 2, "decode_flag": False}),
        # fp32 activations (the vLLM patch keeps them on vLLM's forward_cpu).
        ("fp32_small_kv_norm", 2, 4, 32, 32, [1, 1, 1], [5, 3],
         {"dtype": torch.float32, "norm": "swish"}),
        ("fp32_qwen36_chunked", 16, 32, 128, 128, [1] * 2, [70, 130],
         {"dtype": torch.float32, **CHUNKED}),
        # Head dims off ZenDNN's 16 grid: its reference kernel, which the vLLM
        # patch relies on for fp16 layers the native kernels do not cover.
        ("reference_kernel", 2, 4, 40, 24, [1, 1], [5, 3], {"norm": "swish"}),
        ("fp16_reference_kernel", 2, 4, 40, 24, [1, 1, 1], [6, 2],
         {**F16, "norm": "sigmoid"}),
    ])
    def test_matches_oracle(self, _name, H, HV, K, V, dec, pre, opt):
        torch.manual_seed(0)
        width, dt = 4, opt.get("dtype", torch.bfloat16)
        if opt.get("native") and not torch.ops.zentorch.zentorch_gdn_native_supported(
            H, HV, K, V, width
        ):
            self.skipTest("ZenDNN's native GDN kernels do not cover this CPU")
        D = 2 * H * K + HV * V
        lens = dec + pre
        n = len(lens)
        pad_tail = opt.get("pad_tail", 0)
        qsl = torch.tensor([0] + lens + [0] * pad_tail, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        T = int(qsl[-1])
        slots = n + 3
        # Shuffled, distinct slots; one decode and one prefill sequence padded.
        perm = torch.randperm(slots).to(torch.int32)[:n]
        if len(dec) > 2:
            perm[1] = PAD_SLOT_ID
        if len(pre) > 2:
            perm[len(dec) + 1] = PAD_SLOT_ID
        idx = perm
        if opt.get("strided"):
            table = torch.zeros(n, 3, dtype=torch.int32)
            table[:, 0] = perm
            idx = table[:, 0]  # vLLM's block_table[:, 0] column view
        decode_flag = opt.get("decode_flag", True)
        init = torch.tensor(
            [decode_flag] * len(dec)
            + [i % 2 == 0 for i in range(len(pre))]
            + [True] * pad_tail
        )
        if opt.get("null_init"):
            init = None

        # Rows padded like vLLM's qkvz / ba split views.
        qkvz = torch.randn(T, D + HV * V, dtype=dt)
        qkv = qkvz[:, :D]
        ba = torch.randn(T, 2 * HV, dtype=dt) * 2
        b, a = ba[:, :HV], ba[:, HV:]
        A_log = torch.rand(HV) - 0.5
        dt_bias = (torch.rand(HV) - 0.5).to(dt)
        w = (torch.rand(D, width) - 0.5).to(dt)
        bias = (torch.rand(D) * 0.2 - 0.1).to(dt)
        if opt.get("ds_conv"):
            conv_store = torch.randn(slots, D, width - 1, dtype=dt)
            conv_state = conv_store.transpose(-1, -2)
        else:
            conv_state = torch.randn(slots, width - 1, D, dtype=dt)
        # vLLM allocates [slots, HV, V, K] and reads it as [slots, HV, K, V].
        state_dt = opt.get("state_dt", torch.float32)
        ssm_state = (torch.randn(slots, HV, V, K) * 0.5).view(slots, HV, K, V)
        ssm_state = ssm_state.to(state_dt)

        ref_conv, ref_ssm = conv_state.clone(), ssm_state.clone()
        ref_out = _oracle(qkv, b, a, A_log, dt_bias, w, bias, ref_conv, ref_ssm, perm,
                          qsl, init, H, K, len(dec), n)

        gate = opt.get("norm")
        norm = {}
        if gate:
            # z rows padded like vLLM's view into the fused qkvz projection.
            z = qkvz[:, D:].view(T, HV, V)
            norm_w = (torch.rand(V) + 0.5).to(opt.get("norm_w_dt", torch.float32))
            ref_out = _norm_oracle(ref_out, z, norm_w, 1e-6, gate, dt)
            norm = {"z": z, "norm_weight": norm_w, "norm_eps": 1e-6, "norm_gate": gate}

        bf16_chunked_norm = bool(gate) and opt.get("chunked") and dt == torch.bfloat16
        pools = (conv_state.clone(), ssm_state.clone()) if bf16_chunked_norm else ()
        out = torch.zeros(T, HV, V, dtype=dt)
        torch.ops.zentorch.zentorch_gdn_core.out(
            qkv, b, a, A_log, dt_bias, w, bias, conv_state, ssm_state, idx, qsl,
            init, len(dec), len(pre), H, K, True, PAD_SLOT_ID, **norm, out=out,
        )
        out_atol, out_rtol = default_tolerance(dt)
        state_atol, state_rtol = default_tolerance(dt, state_dt)
        if bf16_chunked_norm:
            # The norm scales each head to unit RMS. Over these prefills some
            # heads' core output has an RMS near 1e-3, where the core
            # differences that the chunked form's bf16 GEMM operands leave
            # (~1e-4) come out of the norm at up to 0.094. The fused norm
            # itself matches the norm on ZenDNN's own core.
            core = torch.zeros_like(out)
            torch.ops.zentorch.zentorch_gdn_core.out(
                qkv, b, a, A_log, dt_bias, w, bias, *pools, idx, qsl, init,
                len(dec), len(pre), H, K, True, PAD_SLOT_ID, out=core,
            )
            unfused = _norm_oracle(core.float(), z, norm_w, 1e-6, gate, dt)
            self.assertEqual(out.float(), unfused, atol=out_atol, rtol=out_rtol)
            out_atol = 0.125
        self.assertEqual(out.float(), ref_out, atol=out_atol, rtol=out_rtol)
        self.assertEqual(
            ssm_state.float(), ref_ssm.float(), atol=state_atol, rtol=state_rtol
        )
        self.assertEqual(conv_state, ref_conv, atol=0, rtol=0)

    @parameterized.expand([("native", 32, 32), ("reference_kernel", 40, 24)])
    def test_fp16_readout_past_fp16_range_goes_through_the_norm(self, _name, K, V):
        """An fp16 readout beyond fp16's range, as the state of a long prompt
        can give, reaches the fused norm in fp32 instead of overflowing."""
        H, HV, width, T = 2, 4, 4, 3
        D = 2 * H * K + HV * V
        dt = torch.float16
        # The conv passes the current token through, so q and k are uniform
        # after the SiLU and the L2 norm; b = -20 and A_log = -20 leave the
        # state as it is (beta and the decay rate ~2e-9).
        qkv = torch.ones(T, D, dtype=dt)
        b = torch.full((T, HV), -20.0, dtype=dt)
        a = torch.zeros(T, HV, dtype=dt)
        A_log, dt_bias = torch.full((HV,), -20.0), torch.zeros(HV, dtype=dt)
        w = torch.zeros(D, width, dtype=dt)
        w[:, -1] = 1
        bias = torch.zeros(D, dtype=dt)
        conv_state = torch.zeros(1, width - 1, D, dtype=dt)
        # Every state entry 1e5: the readout q S is 1e5, past fp16's 65504.
        ssm_state = torch.full((1, HV, K, V), 1e5)
        idx = torch.zeros(1, dtype=torch.int32)
        qsl = torch.tensor([0, T], dtype=torch.int32)
        init = torch.ones(1, dtype=torch.bool)
        z, norm_w = torch.ones(T, HV, V, dtype=dt), torch.ones(V)

        ref_conv, ref_ssm = conv_state.clone(), ssm_state.clone()
        core = _oracle(qkv, b, a, A_log, dt_bias, w, bias, ref_conv, ref_ssm, idx, qsl,
                       init, H, K, 0, 1)
        self.assertGreater(core.abs().min().item(), torch.finfo(dt).max)
        ref_out = _norm_oracle(core, z, norm_w, 1e-6, "silu", dt)

        out = torch.zeros(T, HV, V, dtype=dt)
        torch.ops.zentorch.zentorch_gdn_core.out(
            qkv, b, a, A_log, dt_bias, w, bias, conv_state, ssm_state, idx, qsl,
            init, 0, 1, H, K, True, PAD_SLOT_ID, z=z, norm_weight=norm_w,
            norm_gate="silu", out=out,
        )
        self.assertTrue(torch.isfinite(out).all())
        atol, rtol = default_tolerance(dt)
        self.assertEqual(out.float(), ref_out, atol=atol, rtol=rtol)

    def test_rejects_index_tensors_of_the_wrong_type(self):
        """Checked on every call: ZenDNN takes the index tensors untyped."""
        H, HV, K, V, width = 2, 4, 32, 32, 4
        D = 2 * H * K + HV * V
        dt = torch.bfloat16

        def call(idx=None, qsl=None, init=None):
            torch.ops.zentorch.zentorch_gdn_core.out(
                torch.randn(2, D, dtype=dt), torch.randn(2, HV, dtype=dt),
                torch.randn(2, HV, dtype=dt), torch.rand(HV), torch.rand(HV, dtype=dt),
                torch.rand(D, width, dtype=dt), None,
                torch.randn(2, width - 1, D, dtype=dt), torch.randn(2, HV, K, V),
                torch.tensor([0, 1], dtype=torch.int32) if idx is None else idx,
                torch.tensor([0, 1, 2], dtype=torch.int32) if qsl is None else qsl,
                torch.ones(2, dtype=torch.bool) if init is None else init,
                1, 1, H, K, out=torch.zeros(2, HV, V, dtype=dt),
            )

        call()
        for bad in (
            {"idx": torch.tensor([0, 1])},                       # int64 slot ids
            {"idx": torch.tensor([0], dtype=torch.int32)},       # too few slots
            {"qsl": torch.tensor([0, 1, 2])},                    # int64 offsets
            {"qsl": torch.tensor([0, 1], dtype=torch.int32)},    # too few offsets
            {"init": torch.ones(2, dtype=torch.int32)},          # not bool
        ):
            with self.assertRaises(RuntimeError, msg=str(list(bad))):
                call(**bad)

    @unittest.skipUnless(CHECKS_ENABLED, "Set ZENTORCH_ENABLE_CHECKS=1 before running")
    def test_rejects_mismatched_conv_state_dtype(self):
        H, HV, K, V, width = 2, 4, 32, 32, 4
        D = 2 * H * K + HV * V
        dt = torch.bfloat16
        with self.assertRaisesRegex(RuntimeError, "Float"):
            torch.ops.zentorch.zentorch_gdn_core.out(
                torch.randn(1, D, dtype=dt), torch.randn(1, HV, dtype=dt),
                torch.randn(1, HV, dtype=dt), torch.rand(HV), torch.rand(HV, dtype=dt),
                torch.rand(D, width, dtype=dt), None,
                torch.randn(2, width - 1, D, dtype=torch.float32),
                torch.randn(2, HV, K, V), torch.tensor([0], dtype=torch.int32),
                torch.tensor([0, 1], dtype=torch.int32), None,
                1, 0, H, K, out=torch.zeros(1, HV, V, dtype=dt),
            )

    @unittest.skipUnless(CHECKS_ENABLED, "Set ZENTORCH_ENABLE_CHECKS=1 before running")
    def test_rejects_multi_token_decode(self):
        H, HV, K, V, width = 2, 4, 32, 32, 4
        D = 2 * H * K + HV * V
        dt = torch.bfloat16
        with self.assertRaisesRegex(RuntimeError, "one token each"):
            torch.ops.zentorch.zentorch_gdn_core.out(
                torch.randn(3, D, dtype=dt), torch.randn(3, HV, dtype=dt),
                torch.randn(3, HV, dtype=dt), torch.rand(HV), torch.rand(HV, dtype=dt),
                torch.rand(D, width, dtype=dt), None,
                torch.randn(2, width - 1, D, dtype=dt),
                torch.randn(2, HV, K, V), torch.tensor([0, 1], dtype=torch.int32),
                torch.tensor([0, 2, 3], dtype=torch.int32), None,
                1, 1, H, K, out=torch.zeros(3, HV, V, dtype=dt),
            )

    @unittest.skipUnless(CHECKS_ENABLED, "Set ZENTORCH_ENABLE_CHECKS=1 before running")
    def test_rejects_incomplete_or_unknown_norm(self):
        H, HV, K, V, width = 2, 4, 32, 32, 4
        D = 2 * H * K + HV * V
        dt = torch.float16

        def call(**norm):
            torch.ops.zentorch.zentorch_gdn_core.out(
                torch.randn(1, D, dtype=dt), torch.randn(1, HV, dtype=dt),
                torch.randn(1, HV, dtype=dt), torch.rand(HV), torch.rand(HV, dtype=dt),
                torch.rand(D, width, dtype=dt), None,
                torch.randn(2, width - 1, D, dtype=dt),
                torch.randn(2, HV, K, V), torch.tensor([0], dtype=torch.int32),
                torch.tensor([0, 1], dtype=torch.int32), None,
                1, 0, H, K, **norm, out=torch.zeros(1, HV, V, dtype=dt),
            )

        z, w = torch.randn(1, HV, V, dtype=dt), torch.ones(V)
        call()
        call(z=z, norm_weight=w, norm_gate="silu")
        for bad in (
            {"z": z},
            {"norm_weight": w},
            {"z": z, "norm_weight": w, "norm_gate": "gelu"},
            {"z": z.to(torch.bfloat16), "norm_weight": w},
            {"z": z, "norm_weight": torch.ones(V + 1)},
        ):
            with self.assertRaises(RuntimeError):
                call(**bad)

    def test_native_supported_query(self):
        ops = torch.ops.zentorch
        cpu = bool(ops.zentorch_gdn_native_supported())
        # Qwen3.6 / Qwen3.8 layers: native wherever the CPU is.
        for shape in [(16, 32, 128, 128, 4), (16, 48, 128, 128, 4)]:
            self.assertEqual(bool(ops.zentorch_gdn_native_supported(*shape)), cpu)
        # Head dims off the 16 grid or above 256, conv width above 8.
        for shape in [(2, 2, 40, 32, 4), (1, 1, 32, 272, 4), (1, 2, 32, 32, 9)]:
            self.assertFalse(ops.zentorch_gdn_native_supported(*shape))


if __name__ == "__main__":
    run_tests()
