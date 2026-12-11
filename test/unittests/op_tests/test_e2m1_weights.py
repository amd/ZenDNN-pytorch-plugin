# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: E402
    GROUP_MATMUL_MXFP4_GROUP_SIZE_VALUES,
    GROUP_MATMUL_MXFP4_HIDDEN_VALUES,
    GROUP_MATMUL_MXFP4_INTER_VALUES,
    WOQ_MXFP4_GROUP_SIZE_OPT,
    WOQ_MXFP4_IN_FEATURES_OPT,
    WOQ_MXFP4_OUT_FEATURES_OPT,
    MXFP4_GROUP,
    WOQ_INT4_BATCH_RANGE,
    GroupMatmulTestCase,
    WOQTestCase,
    dynamic_quant_dequant_per_token,
    e2m1_weight,
    e8m0,
    has_zentorch,
    input_dim_opt,
    run_tests,
)

# Drawn per example, so the kernel is exercised on shapes it has to serve
# rather than one pair; see the MXFP4 lists for the divisibility they respect.
MXFP4_SHAPES = {
    "hidden_list": GROUP_MATMUL_MXFP4_HIDDEN_VALUES,
    "inter_list": GROUP_MATMUL_MXFP4_INTER_VALUES,
    "group_size_list": GROUP_MATMUL_MXFP4_GROUP_SIZE_VALUES,
}
# gpt-oss routes through swiglu_oai with per-expert biases, so both gated
# activations the MoE op accepts for MXFP4 are covered.
GATED_ACTS = ("silu", "swigluoai")

# ZenDNN's MXFP4 kernel serves group 32 only, so this stands for any other.
OTHER_GROUP = 16
# EnvReader takes 0 or 1 only, so the native validators are on for "1" alone.
CHECKS_ENABLED = os.environ.get("ZENTORCH_ENABLE_CHECKS") == "1"

# EnvReader reads ZENTORCH_MOE_ROUTED once per process, so each path runs in
# its own interpreter on the same saved inputs.
FUSED_MOE_ARM = """
import sys, torch, zentorch
a = torch.load(sys.argv[1], weights_only=True)
outs = []
for ids, wts in zip(a["topk_ids"], a["topk_weights"], strict=True):
    out = torch.full_like(a["x"], float("nan"))
    torch.ops.zentorch.zentorch_fused_moe(
        out, a["x"], a["w13"], a["w2"], a["w13_bias"], a["w2_bias"],
        wts, ids, False, a["act"], a["w13_scales"], a["w2_scales"],
    )
    outs.append(out)
torch.save(torch.stack(outs), sys.argv[2])
"""
ROUTED_GENERIC_LOG = "[ROUTED_MOE] path=generic"


def fresh_weight_caches():
    # ZenDNN caches packed weights by pointer, and a freed test weight's address
    # comes back holding new codes; serving weights are const, so only tests hit it.
    torch.ops.zentorch.zentorch_flush_moe_weight_cache()
    torch.ops.zentorch.zentorch_clear_weight_cache()


def relative_error(out, ref):
    return ((out.float() - ref).norm() / ref.norm().clamp(min=1e-12)).item()


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_GroupMatmulE2M1(GroupMatmulTestCase):
    """E2M1 (MXFP4) weights in zentorch_group_matmul and fused_moe: uint8 codes
    with float8_e8m0fnu per-group scales. Accuracy cases take their dims from
    the shared group-matmul strategy; the refusal cases below keep one fixed
    shape, since what they assert does not vary with it."""

    K, N = 256, 128

    def setUp(self):
        super().setUp()
        fresh_weight_caches()
        self.gen = torch.Generator().manual_seed(0)

    def _drawn_dims(self):
        moe = self.data.group_matmul_quant_moe_data
        return moe["num_experts"], moe["M"], moe["hidden"], moe["inter"]

    def _experts(self, rows, group_size=MXFP4_GROUP, n=None, k=None):
        fresh_weight_caches()
        n, k = n or self.N, k or self.K
        inputs = [torch.randn(m, k, generator=self.gen).to(torch.bfloat16) for m in rows]
        weights = [e2m1_weight(self.gen, n, k, group_size) for _ in rows]
        return inputs, weights

    def _biases(self, count, n):
        return [
            torch.randn(n, generator=self.gen).to(torch.bfloat16)
            for _ in range(count)
        ]

    @staticmethod
    def _group_matmul(
        inputs, codes, scales, n, w2=(), w2_scales=(), act="none", bias=None
    ):
        outputs = [torch.empty(x.shape[0], n, dtype=x.dtype) for x in inputs]
        torch.ops.zentorch.zentorch_group_matmul.out(
            outputs,
            inputs,
            list(codes),
            list(w2),
            None,
            None,
            None,
            act,
            list(bias) if bias else [None] * len(inputs),
            [None] * (len(inputs) if w2 else 0),
            list(scales),
            list(w2_scales),
            [],
        )
        return outputs

    def _check_matches_reference(self, rows, n=None, k=None, with_bias=False):
        inputs, weights = self._experts(rows, n=n, k=k)
        codes, scales, dequant = zip(*weights, strict=True)
        bias = self._biases(len(rows), n or self.N) if with_bias else None
        outputs = self._group_matmul(inputs, codes, scales, n or self.N, bias=bias)
        for e, (x, out) in enumerate(zip(inputs, outputs, strict=True)):
            ref = dynamic_quant_dequant_per_token(x) @ dequant[e].t()
            if with_bias:
                ref = ref + bias[e].float()
            self.assertLess(relative_error(out, ref), 2e-2, f"expert {e}")

    @GroupMatmulTestCase.hypothesis_params_group_matmul_itr(
        dtype_list=["bfloat16"],
        **MXFP4_SHAPES,
    )
    @torch.inference_mode()
    def test_mxfp4_decode_and_prompt(self, dtype, with_bias):
        """Single-row groups are the decode shape and the wider ones a prompt;
        both run per drawn shape, with and without per-expert bias."""
        E, M, k, n = self._drawn_dims()
        self._check_matches_reference(
            [1 + i % 3 for i in range(E)], n, k, with_bias
        )
        self._check_matches_reference(
            [M + 8 * i for i in range(E)], n, k, with_bias
        )

    @torch.inference_mode()
    def test_inactive_prepack_tail(self):
        """A weight list longer than the inputs is the prepack tail. MXFP4
        packs its scales, so the tail's scales are passed with it; without
        them ZenDNN warms what it can and packs the rest on first use. What
        the warm packed for an idle expert is only visible once that expert is
        active, so each variant warms cold and then activates all four on the
        packed copies."""
        inputs, weights = self._experts([2, 3, 1, 4])
        codes, scales, dequant = zip(*weights, strict=True)

        def check(active, passed):
            outputs = self._group_matmul(active, codes, passed, self.N)
            for e, (x, out) in enumerate(zip(active, outputs, strict=True)):
                ref = dynamic_quant_dequant_per_token(x) @ dequant[e].t()
                self.assertLess(relative_error(out, ref), 2e-2, f"expert {e}")

        for tail_scales_passed in (True, False):
            with self.subTest(tail_scales_passed=tail_scales_passed):
                fresh_weight_caches()
                check(inputs[:2], scales if tail_scales_passed else scales[:2])
                check(inputs, scales)

    @torch.inference_mode()
    def test_group_size_other_than_mxfp4_is_refused(self):
        """Anything the kernel cannot serve fails the call rather than
        computing with the wrong block size."""
        inputs, weights = self._experts([2, 3], OTHER_GROUP)
        codes, scales, _ = zip(*weights, strict=True)
        with self.assertRaisesRegex(RuntimeError, "execution failed"):
            self._group_matmul(inputs, codes, scales, self.N)

    @torch.inference_mode()
    def test_w2_dtype_must_be_e2m1(self):
        rows, inter = [2, 3], self.N // 2
        inputs, weights = self._experts(rows)
        codes, scales, _ = zip(*weights, strict=True)
        w2_codes, w2_scales, _ = zip(
            *[e2m1_weight(self.gen, self.K, inter) for _ in rows], strict=True
        )
        # Same K_in as an E2M1 w2, so only the dtype is wrong.
        w2_int8 = [w2_codes[0], w2_codes[1].view(torch.int8)]
        with self.assertRaisesRegex(RuntimeError, r"w2_weights\[1\] dtype"):
            self._group_matmul(
                inputs, codes, scales, self.K, w2_int8, w2_scales, act="silu"
            )

    def _check_fused_moe(
        self, E, topk_ids, experts=None, act="silu", with_bias=False, H=None, inter=None
    ):
        """Runs one call against an fp32 reference. `experts` reuses an earlier
        call's weights, and so the copies ZenDNN packed for them."""
        H, inter = H or self.K, inter or 128
        tokens, topk = topk_ids.shape
        if experts is None:
            fresh_weight_caches()
            experts = (
                [e2m1_weight(self.gen, 2 * inter, H) for _ in range(E)],
                [e2m1_weight(self.gen, H, inter) for _ in range(E)],
            )
        w13, w2 = experts
        x = torch.randn(tokens, H, generator=self.gen).to(torch.bfloat16)
        topk_weights = torch.rand(tokens, topk, generator=self.gen).softmax(-1)
        w13_bias = w2_bias = None
        if with_bias:
            w13_bias = torch.stack(self._biases(E, 2 * inter))
            w2_bias = torch.stack(self._biases(E, H))

        out = torch.full_like(x, float("nan"))
        torch.ops.zentorch.zentorch_fused_moe(
            out,
            x,
            torch.stack([w[0] for w in w13]),
            torch.stack([w[0] for w in w2]),
            w13_bias,
            w2_bias,
            topk_weights,
            topk_ids.to(torch.int32),
            False,
            act,
            torch.stack([w[1] for w in w13]),
            torch.stack([w[1] for w in w2]),
        )
        ref = torch.zeros(tokens, H)
        for t in range(tokens):
            for j in range(topk):
                e = int(topk_ids[t, j])
                gate_up = dynamic_quant_dequant_per_token(x[t : t + 1]) @ w13[e][2].t()
                if with_bias:
                    gate_up = gate_up + w13_bias[e].float()
                h = self._apply_gated_activation(gate_up, act)
                y = dynamic_quant_dequant_per_token(h) @ w2[e][2].t()
                if with_bias:
                    y = y + w2_bias[e].float()
                ref[t] += float(topk_weights[t, j]) * y[0]
        self.assertLess(
            relative_error(out, ref), 5e-2, f"act={act} with_bias={with_bias}"
        )
        return experts

    @GroupMatmulTestCase.hypothesis_params_group_matmul_itr(
        dtype_list=["bfloat16"],
        **MXFP4_SHAPES,
    )
    @torch.inference_mode()
    def test_fused_moe_matches_reference(self, dtype, with_bias):
        """The [E, ...] path vLLM takes. silu reads [gate | up] halves while
        swiglu_oai reads them interleaved, and gpt-oss carries both biases."""
        E, _, H, inter = self._drawn_dims()
        tokens, topk = 6, 2
        topk_ids = torch.stack(
            [torch.randperm(E, generator=self.gen)[:topk] for _ in range(tokens)]
        )
        for act in GATED_ACTS:
            self._check_fused_moe(
                E, topk_ids, act=act, with_bias=with_bias, H=H, inter=inter
            )

    @torch.inference_mode()
    def test_fused_moe_with_idle_experts(self):
        """Routing that leaves experts idle, then reads them, on the default
        (routed) path. The active set is not a prefix, so a w13/w2 slice paired
        with the wrong expert shows up. The legacy E2M1 scale tail is covered
        by test_fused_moe_routed_matches_legacy."""
        E = 6
        for act in GATED_ACTS:
            with self.subTest(act=act):
                warm = self._check_fused_moe(
                    E,
                    torch.tensor([[3, 5] for _ in range(4)]),
                    act=act,
                    with_bias=True,
                )
                self._check_fused_moe(
                    E,
                    torch.tensor([[0, 2], [1, 4], [3, 5], [0, 5]]),
                    warm,
                    act=act,
                    with_bias=True,
                )

    def _fused_moe_arm(self, inputs, workdir, routed):
        out_path = os.path.join(workdir, f"out_routed{int(routed)}.pt")
        env = dict(
            os.environ,
            ZENTORCH_MOE_ROUTED=str(int(routed)),
            ZENDNNL_API_LOG_LEVEL="3",
        )
        # The temp dir as cwd keeps a source-tree zentorch from shadowing the
        # installed one.
        run = subprocess.run(
            [sys.executable, "-c", FUSED_MOE_ARM, inputs, out_path],
            env=env,
            cwd=workdir,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        self.assertEqual(run.returncode, 0, run.stderr[-4000:])
        return torch.load(out_path, weights_only=True), run.stdout + run.stderr

    def test_fused_moe_routed_matches_legacy(self):
        """The routed API must give the legacy path's exact answer on gpt-oss's
        call, swiglu_oai with both biases. The first call leaves four experts
        idle, so legacy builds its E2M1 scale tail, and the second reads what it
        packed for them. Its log line proves ZenDNN's routed API served the
        call rather than the legacy grouping."""
        E, H, inter, tokens, topk = 6, 256, 128, 8, 2
        w13 = [e2m1_weight(self.gen, 2 * inter, H) for _ in range(E)]
        w2 = [e2m1_weight(self.gen, H, inter) for _ in range(E)]
        routings = [
            torch.tensor([[3, 5] for _ in range(tokens)]),
            torch.tensor(
                [
                    [[0, 2], [1, 4], [3, 5], [0, 5]][i % 4]
                    for i in range(tokens // 4 * 4)
                ]
            ),
            torch.stack(
                [torch.randperm(E, generator=self.gen)[:topk] for _ in range(tokens)]
            ),
        ]
        call = {
            "x": torch.randn(tokens, H, generator=self.gen).to(torch.bfloat16),
            "w13": torch.stack([w[0] for w in w13]),
            "w2": torch.stack([w[0] for w in w2]),
            "w13_bias": torch.stack(self._biases(E, 2 * inter)),
            "w2_bias": torch.stack(self._biases(E, H)),
            "topk_weights": torch.rand(
                len(routings), tokens, topk, generator=self.gen
            ).softmax(-1),
            "topk_ids": torch.stack(routings).to(torch.int32),
            "w13_scales": torch.stack([w[1] for w in w13]),
            "w2_scales": torch.stack([w[1] for w in w2]),
        }
        with tempfile.TemporaryDirectory() as workdir:
            inputs = os.path.join(workdir, "inputs.pt")
            for act in GATED_ACTS:
                with self.subTest(act=act):
                    torch.save({**call, "act": act}, inputs)
                    routed, routed_log = self._fused_moe_arm(inputs, workdir, True)
                    legacy, legacy_log = self._fused_moe_arm(inputs, workdir, False)
                    self.assertIn(ROUTED_GENERIC_LOG, routed_log)
                    self.assertNotIn(ROUTED_GENERIC_LOG, legacy_log)
                    self.assertFalse(routed.isnan().any())
                    self.assertTrue(torch.equal(routed, legacy))

    @torch.inference_mode()
    def test_requires_bf16_input(self):
        inputs, weights = self._experts([2, 3])
        codes, scales, _ = zip(*weights, strict=True)
        for dtype in (torch.float32, torch.float16):
            with self.assertRaisesRegex(RuntimeError, "E2M1 weights need bfloat16"):
                self._group_matmul([x.to(dtype) for x in inputs], codes, scales, self.N)

    @torch.inference_mode()
    def test_k_must_match_two_codes_per_byte(self):
        inputs, weights = self._experts([2, 3])
        codes, scales, _ = zip(*weights, strict=True)
        short = [c[:, : self.K // 2 - 16].contiguous() for c in codes]
        with self.assertRaisesRegex(RuntimeError, r"must match input\[0\] K"):
            self._group_matmul(inputs, short, scales, self.N)

    @torch.inference_mode()
    def test_missing_scale_fails(self):
        """E2M1 widened the scale list's upper bound to the expert count, so a
        list short of the active count must still be refused."""
        inputs, weights = self._experts([2, 3, 1])
        codes, scales, _ = zip(*weights, strict=True)
        with self.assertRaisesRegex(RuntimeError, r"weight_scales\[1\] is required"):
            self._group_matmul(inputs, codes, [scales[0], None, scales[2]], self.N)
        with self.assertRaisesRegex(RuntimeError, "weight_scales"):
            self._group_matmul(inputs, codes, scales[:2], self.N)

    @torch.inference_mode()
    def test_short_w2_scale_list_fails(self):
        rows, inter = [2, 3, 1, 2], self.N // 2
        inputs, weights = self._experts(rows)
        codes, scales, _ = zip(*weights, strict=True)
        w2 = [e2m1_weight(self.gen, self.K, inter) for _ in rows]
        w2_codes, w2_scales, _ = zip(*w2, strict=True)
        with self.assertRaisesRegex(RuntimeError, "w2_scales"):
            self._group_matmul(
                inputs, codes, scales, self.K, w2_codes, w2_scales[:2], act="silu"
            )

    @unittest.skipUnless(CHECKS_ENABLED, "Set ZENTORCH_ENABLE_CHECKS=1 before running")
    @torch.inference_mode()
    def test_scale_dtype_and_shape_are_checked(self):
        inputs, weights = self._experts([2, 3])
        codes, scales, _ = zip(*weights, strict=True)
        with self.assertRaisesRegex(
            RuntimeError, r"E2M1 weight_scales\[1\] must be float8_e8m0fnu"
        ):
            self._group_matmul(inputs, codes, [scales[0], scales[1].float()], self.N)
        with self.assertRaisesRegex(RuntimeError, r"E2M1 weight_scales\[1\] must be 2D"):
            self._group_matmul(inputs, codes, [scales[0], scales[1][0]], self.N)
        with self.assertRaisesRegex(RuntimeError, r"N \(\d+\) must match the weight rows"):
            self._group_matmul(inputs, codes, [scales[0], scales[1][:, :-32]], self.N)
        three_groups = e8m0(torch.full((3, self.N), 127))
        with self.assertRaisesRegex(RuntimeError, "must divide the contraction dim"):
            self._group_matmul(inputs, codes, [scales[0], three_groups], self.N)

        # A tail scale is packed with its weight, so it is checked like an
        # active one, on both projections.
        rows, inter = [2, 3, 1, 4], self.N // 2
        tail_inputs, tail_weights = self._experts(rows)
        tail_codes, tail_scales, _ = zip(*tail_weights, strict=True)
        w2_codes, w2_scales, _ = zip(
            *[e2m1_weight(self.gen, self.K, inter) for _ in rows], strict=True
        )
        active = tail_inputs[:2]
        with self.assertRaisesRegex(RuntimeError, r"E2M1 weight_scales\[3\] N"):
            self._group_matmul(
                active, tail_codes, [*tail_scales[:3], tail_scales[3][:, :-32]], self.N
            )
        with self.assertRaisesRegex(RuntimeError, r"E2M1 w2_scales\[3\] N"):
            self._group_matmul(
                active, tail_codes, tail_scales, self.K, w2_codes,
                [*w2_scales[:3], w2_scales[3][:, :-32]], act="silu",
            )


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_DynamicQLinearE2M1(WOQTestCase):
    """E2M1 weights in zentorch_dynamic_qlinear, the dense-linear entry. The
    accuracy case draws its shapes, input rank and bias from the shared WOQ
    strategy; the refusal cases keep one fixed shape."""

    K, N = 256, 128

    def setUp(self):
        super().setUp()
        fresh_weight_caches()
        self.gen = torch.Generator().manual_seed(1)

    def _input(self, *lead):
        return torch.randn(*lead, self.K, generator=self.gen).to(torch.bfloat16)

    @WOQTestCase.hypothesis_params_woq_itr(
        # MXFP4 needs a bf16 activation, and the block is fixed at 32.
        dtype_opt_list=["bfloat16"],
        batch_opt_list=WOQ_INT4_BATCH_RANGE,
        in_features_opt_list=WOQ_MXFP4_IN_FEATURES_OPT,
        out_features_opt_list=WOQ_MXFP4_OUT_FEATURES_OPT,
        group_size_opt_list=WOQ_MXFP4_GROUP_SIZE_OPT,
        input_dim_opt_list=input_dim_opt,
        bias_opt_list=[False, True],
        # Op-level (eager) test -- no compile; pin the compile knobs.
        freeze_list=[False],
        cpp_wrapper_opt_list=[False],
    )
    @torch.inference_mode()
    def test_matches_reference(self, freeze_opt, cpp_wrapper):
        x = self.data.woq_input
        n, k = self.data.woq_weight.shape
        bias = self.data.woq_bias
        codes, scale, dequant = e2m1_weight(self.gen, n, k, self.data.group_size)

        out = torch.ops.zentorch.zentorch_dynamic_qlinear(x, codes, scale, bias)
        self.assertEqual(out.shape, (*x.shape[:-1], n))
        self.assertEqual(out.dtype, torch.bfloat16)
        ref = dynamic_quant_dequant_per_token(x.reshape(-1, k)) @ dequant.t()
        if bias is not None:
            ref = ref + bias.float()
        self.assertLess(relative_error(out.reshape(-1, n), ref), 2e-2)

    @torch.inference_mode()
    def test_requires_bf16_input(self):
        codes, scale, _ = e2m1_weight(self.gen, self.N, self.K)
        for dtype in (torch.float32, torch.float16):
            with self.assertRaisesRegex(RuntimeError, "E2M1 weights need bfloat16"):
                torch.ops.zentorch.zentorch_dynamic_qlinear(
                    self._input(2).to(dtype), codes, scale
                )

    @torch.inference_mode()
    def test_k_must_match_two_codes_per_byte(self):
        codes, scale, _ = e2m1_weight(self.gen, self.N, self.K)
        with self.assertRaisesRegex(RuntimeError, "must be K/2"):
            torch.ops.zentorch.zentorch_dynamic_qlinear(
                self._input(2), codes[:, :-16].contiguous(), scale
            )

    @torch.inference_mode()
    def test_prepacked_weight_is_refused(self):
        codes, scale, _ = e2m1_weight(self.gen, self.N, self.K)
        with self.assertRaisesRegex(RuntimeError, "prepacked weights"):
            torch.ops.zentorch.zentorch_dynamic_qlinear(
                self._input(2), codes, scale, is_weight_prepacked=True
            )

    @torch.inference_mode()
    def test_scale_shape_is_checked(self):
        """Checked regardless of ZENTORCH_ENABLE_CHECKS: the descriptor takes
        its N from the weight, so a narrower scale is read past its end."""
        codes, scale, _ = e2m1_weight(self.gen, self.N, self.K)
        x = self._input(2)
        with self.assertRaisesRegex(RuntimeError, r"must be \[G, N\] with N"):
            torch.ops.zentorch.zentorch_dynamic_qlinear(
                x, codes, scale[:, :-32].contiguous()
            )
        with self.assertRaisesRegex(RuntimeError, r"must be \[G, N\] with N"):
            torch.ops.zentorch.zentorch_dynamic_qlinear(x, codes, scale[0].contiguous())

    @unittest.skipUnless(CHECKS_ENABLED, "Set ZENTORCH_ENABLE_CHECKS=1 before running")
    @torch.inference_mode()
    def test_scale_dtype_is_checked(self):
        codes, scale, _ = e2m1_weight(self.gen, self.N, self.K)
        for dtype in (torch.float32, torch.bfloat16):
            with self.assertRaisesRegex(
                RuntimeError, "E2M1 weight_scales must be float8_e8m0fnu"
            ):
                torch.ops.zentorch.zentorch_dynamic_qlinear(
                    self._input(2), codes, scale.float().to(dtype)
                )


if __name__ == "__main__":
    run_tests()
