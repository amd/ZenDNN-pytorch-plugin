# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************
"""zentorch_fused_moe with expert_map (expert parallelism).

Each EP rank holds E_local of the E_global experts and receives GLOBAL topk ids.
expert_map maps a global id to a local index, or to -1 when the expert lives
on another rank. The sum of the per-rank outputs must equal the unsharded
(all experts on one rank) output.
"""

import os
import unittest
import sys
from pathlib import Path

import torch
from torch.testing import FileCheck

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: 402
    GroupMatmulTestCase,
    has_zentorch,
    reset_dynamo,
    run_tests,
)

# Imported under another name so pytest doesn't collect it as a test.
from unittest_utils import (  # noqa: 402
    test_with_freeze_opt_and_cpp_wrapper as _run_compiled,
)

T, H, I, E_GLOBAL, K, RANKS = 16, 256, 128, 8, 2, 2
E_LOCAL = E_GLOBAL // RANKS

# expert_map needs the routed path, which ZENTORCH_MOE_ROUTED=0 turns off.
ROUTED = int(os.environ.get("ZENTORCH_MOE_ROUTED", "1")) != 0


def _new_output(x, w2):
    # NaN, not zeros: callers pass an uninitialized output, so the op must
    # write every element, including rows whose experts are all remote.
    return torch.full((x.shape[0], w2.shape[1]), float("nan"), dtype=x.dtype)


def _fused_moe(x, w13, w2, topk_w, topk_id, expert_map=None):
    # The MoE weight cache is keyed by weight address. Tests allocate and free
    # weight clones, so a later clone can land on a freed address and hit a
    # stale packed entry; flush before every call (vLLM weights are persistent).
    torch.ops.zentorch.zentorch_flush_moe_weight_cache()
    out = _new_output(x, w2)
    if expert_map is None:
        torch.ops.zentorch.zentorch_fused_moe(
            out, x, w13, w2, None, None, topk_w, topk_id, False, "silu"
        )
    else:
        torch.ops.zentorch.zentorch_fused_moe(
            out, x, w13, w2, None, None, topk_w, topk_id, False, "silu",
            None, None, expert_map,
        )
    return out


def _reference(x, w13, w2, topk_w, topk_id):
    """fp32 reference over all experts: silu(x W1^T) * (x W3^T) W2^T."""
    xf = x.float()
    out = torch.zeros(x.shape[0], w2.shape[1])
    for t in range(x.shape[0]):
        for k in range(topk_id.shape[1]):
            e = int(topk_id[t, k])
            gu = xf[t] @ w13[e].float().t()
            h = torch.nn.functional.silu(gu[:I]) * gu[I:]
            out[t] += float(topk_w[t, k]) * (h @ w2[e].float().t())
    return out


def _rank_map(rank):
    m = torch.full((E_GLOBAL,), -1, dtype=torch.int32)
    lo = rank * E_LOCAL
    m[lo:lo + E_LOCAL] = torch.arange(E_LOCAL, dtype=torch.int32)
    return m


class _RankMoeModule(torch.nn.Module):
    """One EP rank's MoE call with a non-None expert_map, for torch.compile."""

    def __init__(self, w13, w2, topk_w, topk_id, expert_map):
        super().__init__()
        self.register_buffer("w13", w13)
        self.register_buffer("w2", w2)
        self.register_buffer("topk_w", topk_w)
        self.register_buffer("topk_id", topk_id)
        self.register_buffer("expert_map", expert_map)

    def forward(self, x):
        out = torch.empty(x.shape[0], self.w2.shape[1], dtype=x.dtype)
        torch.ops.zentorch.zentorch_fused_moe(
            out, x, self.w13, self.w2, None, None, self.topk_w, self.topk_id,
            False, "silu", None, None, self.expert_map,
        )
        return out


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_FusedMoe_ExpertMap(GroupMatmulTestCase):
    def setUp(self):
        # Seeds, flushes the MoE weight cache; tearDown clears the weight cache.
        super().setUp()
        torch.manual_seed(0)
        self.x = torch.randn(T, H, dtype=torch.bfloat16)
        self.w13 = torch.randn(E_GLOBAL, 2 * I, H, dtype=torch.bfloat16) * 0.05
        self.w2 = torch.randn(E_GLOBAL, H, I, dtype=torch.bfloat16) * 0.05
        self.topk_id = torch.stack(
            [torch.randperm(E_GLOBAL)[:K] for _ in range(T)]
        ).to(torch.int32)
        self.topk_w = torch.softmax(torch.randn(T, K), dim=-1).float()

    def _local(self, rank):
        lo = rank * E_LOCAL
        return (self.w13[lo:lo + E_LOCAL].clone(),
                self.w2[lo:lo + E_LOCAL].clone())

    def test_capability_op(self):
        self.assertEqual(
            torch.ops.zentorch.zentorch_fused_moe_has_expert_map(), ROUTED
        )

    @unittest.skipIf(not ROUTED, "expert_map needs ZENTORCH_MOE_ROUTED=1")
    @torch.inference_mode()
    def test_rank_sum_equals_unsharded(self):
        # zentorch may reorder weights in place (cache keyed by address), so
        # compute the reference first and give every op call its own clone.
        ref = _reference(self.x, self.w13, self.w2, self.topk_w, self.topk_id)
        # ZenDNN may pack weights in place, keyed by address: keep every
        # weight tensor alive for the whole test so no address is reused.
        keep = [self.w13.clone(), self.w2.clone()]
        full = _fused_moe(self.x, keep[0], keep[1], self.topk_w, self.topk_id)
        torch.testing.assert_close(full.float(), ref, atol=2e-2, rtol=2e-2)

        total = torch.zeros(T, H)
        for r in range(RANKS):
            # Each rank owns its own (contiguous) local weight copy, taken
            # from the pristine weights.
            w13_r, w2_r = self._local(r)
            keep += [w13_r, w2_r]
            part = _fused_moe(self.x, w13_r, w2_r, self.topk_w, self.topk_id,
                              _rank_map(r))
            total += part.float()
        torch.testing.assert_close(total, full.float(), atol=2e-2, rtol=2e-2)

    @unittest.skipIf(not ROUTED, "expert_map needs ZENTORCH_MOE_ROUTED=1")
    @torch.inference_mode()
    def test_rank_sum_compiled_cpp_wrapper(self):
        # Compiled (cpp_wrapper) per-rank calls with a non-None expert_map go
        # through the v2 AOTI shim and must still sum to the unsharded output.
        keep = [self.w13.clone(), self.w2.clone()]
        full = _fused_moe(self.x, keep[0], keep[1], self.topk_w, self.topk_id)

        total = torch.zeros(T, H)
        for r in range(RANKS):
            w13_r, w2_r = self._local(r)
            model = _RankMoeModule(w13_r, w2_r, self.topk_w, self.topk_id,
                                   _rank_map(r)).eval()
            keep.append(model)
            reset_dynamo()
            torch.ops.zentorch.zentorch_flush_moe_weight_cache()
            compiled = torch.compile(model, backend="zentorch")
            part, cpp_code = _run_compiled(compiled, (self.x,),
                                           freeze_opt=False, cpp_wrapper=True)
            FileCheck().check("aoti_torch_cpu_zentorch_fused_moe_v2").run(
                cpp_code
            )
            total += part.float()
        torch.testing.assert_close(total, full.float(), atol=2e-2, rtol=2e-2)

    @unittest.skipIf(not ROUTED, "expert_map needs ZENTORCH_MOE_ROUTED=1")
    @torch.inference_mode()
    def test_token_with_no_local_expert_is_zero(self):
        # Rank 0 owns experts 0..3; route every token only to experts 4..7.
        topk_id = torch.stack(
            [torch.tensor([4, 5]), torch.tensor([6, 7])] * (T // 2)
        ).to(torch.int32)
        w13_r, w2_r = self._local(0)
        out = _fused_moe(self.x, w13_r, w2_r, self.topk_w, topk_id,
                         _rank_map(0))
        torch.testing.assert_close(out, torch.zeros_like(out))

    @torch.inference_mode()
    def test_rank_with_no_local_experts_is_zero(self):
        # EP degree > global expert count: this rank holds no experts, its
        # weights have a leading dim of 0 and its map is all -1.
        w13_r = torch.empty(0, 2 * I, H, dtype=torch.bfloat16)
        w2_r = torch.empty(0, H, I, dtype=torch.bfloat16)
        no_local = torch.full((E_GLOBAL,), -1, dtype=torch.int32)
        out = _fused_moe(self.x, w13_r, w2_r, self.topk_w, self.topk_id,
                         no_local)
        torch.testing.assert_close(out, torch.zeros_like(out))

    @torch.inference_mode()
    def test_bad_expert_map_dtype(self):
        w13_r, w2_r = self._local(0)
        with self.assertRaisesRegex(RuntimeError, "contiguous 1-D int32"):
            _fused_moe(self.x, w13_r, w2_r, self.topk_w, self.topk_id,
                       _rank_map(0).to(torch.int64))

    @torch.inference_mode()
    def test_bad_expert_map_shape(self):
        w13_r, w2_r = self._local(0)
        with self.assertRaisesRegex(RuntimeError, "contiguous 1-D int32"):
            _fused_moe(self.x, w13_r, w2_r, self.topk_w, self.topk_id,
                       _rank_map(0).reshape(2, E_GLOBAL // 2))
        strided = _rank_map(0).repeat_interleave(2)[::2]
        self.assertFalse(strided.is_contiguous())
        with self.assertRaisesRegex(RuntimeError, "contiguous 1-D int32"):
            _fused_moe(self.x, w13_r, w2_r, self.topk_w, self.topk_id,
                       strided)

    @unittest.skipIf(not ROUTED, "expert_map needs ZENTORCH_MOE_ROUTED=1")
    @torch.inference_mode()
    def test_expert_map_value_out_of_range(self):
        # Global expert 0 maps to local index E_LOCAL, past this rank's
        # weights; ZenDNN rejects it (memory_bad_index).
        w13_r, w2_r = self._local(0)
        bad = _rank_map(0)
        bad[0] = E_LOCAL
        topk_id = torch.tensor([[0, 1] for _ in range(T)], dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "failed with status"):
            _fused_moe(self.x, w13_r, w2_r, self.topk_w, topk_id, bad)

    @torch.inference_mode()
    def test_legacy_path_rejects_expert_map(self):
        # fp32 weights never take the routed path.
        w13_r, w2_r = self._local(0)
        with self.assertRaisesRegex(RuntimeError, "needs the routed path"):
            _fused_moe(self.x.float(), w13_r.float(), w2_r.float(),
                       self.topk_w, self.topk_id, _rank_map(0))


if __name__ == "__main__":
    run_tests()
