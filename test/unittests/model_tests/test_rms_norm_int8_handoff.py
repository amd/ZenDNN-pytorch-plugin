# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Compile RMSNorms followed by DA8W8 dynamic_qlinear and linear_gated_act readers.

backend="zentorch" runs the int8 handoff during the compile post-pass. A bf16
norm whose only reader is a DA8W8 linear, alone or fused with its gated
activation, stores int8 with one scale per row, and the linear writes the
original activation dtype. A norm with another reader, a DA8W4 or MXFP4
reader, or one the sandwich fusion has already taken, keeps the float store.
"""

import copy
import os
import sys
import unittest
import unittest.mock as mock
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch._inductor import config as inductor_config
from torch.testing import FileCheck

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: E402
    RMS_HIDDEN_SIZE_RANGE,
    Range,
    RmsNormTestCase,
    _clear_weight_cache,
    counters,
    e2m1_weight,
    freeze_opt,
    has_zentorch,
    quantize_weight_per_group,
    reset_dynamo,
    run_tests,
    test_with_freeze_opt_and_cpp_wrapper,
    zentorch,
)

ops = torch.ops.zentorch
OUT = 16
# MXFP4 packs N by 32.
LOW_BIT_OUT = 64
EPS = 1e-6


class _NormModel(nn.Module):
    """A plain and a residual add RMSNorm in front of DA8W8 readers.

    "linear": each norm's only reader is a linear. "gated": the add norm's only
    reader is a merged gate/up linear followed by silu(gate) * up. "shared":
    the plain norm feeds two linears and the add norm's output is also
    returned.
    """

    def __init__(self, norm_weight, reader):
        super().__init__()
        self.reader = reader
        dim, dtype = norm_weight.numel(), norm_weight.dtype
        self.norm_weight = nn.Parameter(norm_weight)
        self.post_norm_weight = nn.Parameter(norm_weight.flip(0))
        generator = torch.Generator().manual_seed(0)

        def int8(*shape):
            return torch.randint(-4, 5, shape, dtype=torch.int8, generator=generator)

        def scales(numel, dtype=torch.float32):
            return torch.rand(numel, generator=generator).add(0.05).to(dtype)

        self.register_buffer("q_weight", int8(OUT, dim))
        self.register_buffer("q_scales", scales(OUT))
        self.register_buffer("q_bias", torch.randn(OUT, generator=generator).to(dtype))
        # Scales in the model dtype; bf16 ones are cast to float32 for the
        # norm's float32 scales.
        self.register_buffer("up_weight", int8(OUT, dim))
        self.register_buffer("up_scales", scales(OUT, dtype))
        self.register_buffer("w13", int8(2 * OUT, dim))
        self.register_buffer("w13_scale", scales(2 * OUT))

    def forward(self, x, hidden, residual):
        normed = ops.zentorch_rms_norm(x, self.norm_weight, EPS)
        # Mutating .clone()s of the inputs instead fails Inductor's
        # auto_functionalized decomposition under freezing.
        hidden, residual = hidden * 2, residual * 2
        ops.zentorch_add_rms_norm_(hidden, self.post_norm_weight, residual, EPS)
        # Positional bias, as the handoff pattern expects.
        q = ops.zentorch_dynamic_qlinear(
            normed, self.q_weight, self.q_scales, self.q_bias
        )
        if self.reader == "gated":
            gate_up = ops.zentorch_dynamic_qlinear(hidden, self.w13, self.w13_scale)
            up = F.silu(gate_up[:, :OUT]) * gate_up[:, OUT:]
        else:
            up = ops.zentorch_dynamic_qlinear(hidden, self.up_weight, self.up_scales)
        k = extra = None
        if self.reader == "shared":
            k = ops.zentorch_dynamic_qlinear(normed, self.up_weight, self.up_scales)
            extra = hidden
        return q, up, residual, k, extra


class _SandwichModel(_NormModel):
    """Both sandwich forms, each second norm read by a DA8W8 linear:
    zentorch_rms_norm -> add -> zentorch_rms_norm (Gemma 4) and
    zentorch_rms_norm -> zentorch_add_rms_norm_ (Gemma 3)."""

    def __init__(self, norm_weight):
        super().__init__(norm_weight, "sandwich")

    def forward(self, x, hidden, residual):
        residual = ops.zentorch_rms_norm(x, self.norm_weight, EPS) + residual
        normed = ops.zentorch_rms_norm(residual, self.post_norm_weight, EPS)
        q = ops.zentorch_dynamic_qlinear(normed, self.q_weight, self.q_scales)
        normed = ops.zentorch_rms_norm(hidden * 2, self.norm_weight, EPS)
        ops.zentorch_add_rms_norm_(normed, self.post_norm_weight, residual, EPS)
        up = ops.zentorch_dynamic_qlinear(normed, self.up_weight, self.up_scales)
        return q, up, residual


class _BranchModel(_NormModel):
    """Gemma 4's MoE layer: the add after the attention norm feeds the dense
    MLP's norm, read by a DA8W8 linear, and then the experts' norm, read by a
    bf16 op. Only one of them can be the sandwich's second norm."""

    def __init__(self, norm_weight):
        super().__init__(norm_weight, "branch")

    def forward(self, x, hidden, residual):
        residual = ops.zentorch_rms_norm(x, self.norm_weight, EPS) + residual
        dense = ops.zentorch_rms_norm(residual, self.post_norm_weight, EPS)
        q = ops.zentorch_dynamic_qlinear(dense, self.q_weight, self.q_scales)
        experts = ops.zentorch_rms_norm(residual, self.norm_weight, EPS)
        return q, torch.tanh(experts), residual


class _LowBitReaderModel(nn.Module):
    """A plain and an add RMSNorm whose only readers are linears the handoff
    must leave alone: DA8W4 int8 [N, K/2] with one group, whose scales are
    per channel like DA8W8's, and MXFP4."""

    def __init__(self, norm_weight):
        super().__init__()
        dim = norm_weight.numel()
        self.norm_weight = nn.Parameter(norm_weight)
        self.post_norm_weight = nn.Parameter(norm_weight.flip(0))
        generator = torch.Generator().manual_seed(0)
        q, scales = quantize_weight_per_group(
            torch.randn(LOW_BIT_OUT, dim, generator=generator), group_size=dim
        )
        packed = ops.zentorch_woq_repack_weight(q).view(torch.int8)
        self.register_buffer("w4", packed)
        self.register_buffer("w4_scales", scales)
        codes, block_scales, _ = e2m1_weight(generator, LOW_BIT_OUT, dim)
        self.register_buffer("fp4", codes)
        self.register_buffer("fp4_scales", block_scales)

    def forward(self, x, hidden, residual):
        normed = ops.zentorch_rms_norm(x, self.norm_weight, EPS)
        hidden, residual = hidden * 2, residual * 2
        ops.zentorch_add_rms_norm_(hidden, self.post_norm_weight, residual, EPS)
        da8w4 = ops.zentorch_dynamic_qlinear(normed, self.w4, self.w4_scales)
        mxfp4 = ops.zentorch_dynamic_qlinear(hidden, self.fp4, self.fp4_scales)
        return da8w4, mxfp4, residual


_MODELS = {"sandwich": _SandwichModel, "branch": _BranchModel}


def _compile(model, inputs, freezing):
    reset_dynamo()
    compiled = torch.compile(model, backend="zentorch", dynamic=True)
    counters["zentorch"].clear()
    # vLLM pins auto-functionalization to v1, the only form whose add norm is
    # handed off. A cached compile skips the zentorch passes and the counters.
    with inductor_config.patch(
        freezing=freezing,
        enable_auto_functionalized_v2=False,
        force_disable_caches=True,
    ):
        return compiled(*inputs)


def _sandwiches():
    return (
        counters["zentorch"]["zentorch_norm_add_norm_inplace"]
        + counters["zentorch"]["zentorch_norm_add_norm_out"]
    )


def _assert_close_up_to_int8_rounding(actual, expected, share=0.05):
    # The reference quantizes the bf16-rounded norm and the handoff the fp32 row,
    # so some elements land one int8 step apart. Their effect grows with the
    # hidden size, so bound it by the largest output: up to 256 it stays under
    # 2% for a linear.
    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        atol=share * expected.abs().max().item(),
        rtol=0,
    )


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_RMS_Norm_Int8_Handoff(RmsNormTestCase):
    def setUp(self):
        super().setUp()
        if not zentorch._C.is_avx512_supported():
            self.skipTest("AVX512 not supported")

    def _run(self, reader, freeze_opt, dim=None):
        dim = dim or self.data.hidden_size
        x = self.data.rms_input[:, :dim].contiguous()
        residual = self.data.rms_residual[:, :dim].contiguous()
        weight = self.data.rms_weight[:dim].clone()
        if reader in _MODELS:
            model = _MODELS[reader](weight).eval()
        else:
            model = _NormModel(weight, reader).eval()
        inputs = (x, x.flip(-1), residual)
        # A new weight can reuse a freed one's address, and ZenDNN keys its
        # weight cache by address.
        _clear_weight_cache()
        # Eager runs no compile passes, so it is the unfused reference. The
        # int8 group matmul repacks its weight buffers in place, so it runs on
        # a copy.
        reference = copy.deepcopy(model)(*inputs)
        return reference, _compile(model, inputs, freeze_opt)

    # The first example also pays for a cold compile, past the default
    # deadline. is_avx512_supported implies bf16.
    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=["float32", "bfloat16"],
        freeze_list=freeze_opt,
        time_out=60000,
    )
    @torch.inference_mode()
    def test_hands_off_norms_read_by_one_linear(self, dtype, freeze_opt):
        reference, outputs = self._run("linear", freeze_opt)
        handoffs = 1 if dtype == "bfloat16" else 0
        self.assertEqual(counters["zentorch"]["rms_norm_int8_handoff"], handoffs)
        self.assertEqual(counters["zentorch"]["add_rms_norm_int8_handoff"], handoffs)
        if handoffs and freeze_opt:
            self.assertEqual(
                counters["zentorch"]["zentorch_weight_prepack_for_dynamic_qlinear"],
                2,
                "the frozen graph must reach the handoff prepacked",
            )
        for expected, actual in zip(reference[:2], outputs[:2], strict=True):
            self.assertEqual(actual.dtype, expected.dtype)
            _assert_close_up_to_int8_rounding(actual, expected)
        torch.testing.assert_close(outputs[2], reference[2], atol=0, rtol=0)

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=["bfloat16"],
        freeze_list=freeze_opt,
        time_out=60000,
    )
    @torch.inference_mode()
    def test_int8_norms_call_their_shims_under_cpp_wrapper(self, freeze_opt):
        from zentorch._linear_gated_act_fusion import _zendnn_weight_cache_off

        # The fused gate/up kernel runs an int8 group matmul, which needs a
        # hidden size divisible by 4.
        dim = self.data.hidden_size - self.data.hidden_size % 4
        x = self.data.rms_input[:, :dim].contiguous()
        inputs = (x, x.flip(-1), self.data.rms_residual[:, :dim].contiguous())
        for reader in ("linear", "gated"):
            with self.subTest(reader=reader), mock.patch.dict(
                os.environ, {"ZENTORCH_FUSED_FFN": "2"}
            ):
                _clear_weight_cache()
                model = _NormModel(self.data.rms_weight[:dim].clone(), reader).eval()
                reference = copy.deepcopy(model)(*inputs)
                reset_dynamo()
                compiled = torch.compile(model, backend="zentorch", dynamic=True)
                counters["zentorch"].clear()
                with inductor_config.patch(
                    enable_auto_functionalized_v2=False, force_disable_caches=True
                ):
                    outputs, code = test_with_freeze_opt_and_cpp_wrapper(
                        compiled, inputs, freeze_opt, cpp_wrapper=True
                    )
                self.assertEqual(counters["zentorch"]["rms_norm_int8_handoff"], 1)
                self.assertEqual(counters["zentorch"]["add_rms_norm_int8_handoff"], 1)
                FileCheck().check("aoti_torch_cpu_zentorch_rms_norm_out(").run(code)
                FileCheck().check("aoti_torch_cpu_zentorch_add_rms_norm_out(").run(
                    code
                )
                # A prepacked gate/up is fused only with the ZenDNN weight
                # cache on.
                if reader == "gated" and not (
                    freeze_opt and _zendnn_weight_cache_off()
                ):
                    FileCheck().check(
                        "aoti_torch_cpu_zentorch_linear_gated_act_out_v2("
                    ).run(code)
                FileCheck().check_not("custom_op_wrapper").run(code)
                _assert_close_up_to_int8_rounding(outputs[0], reference[0])
                _assert_close_up_to_int8_rounding(
                    outputs[1], reference[1], share=0.1 if reader == "gated" else 0.05
                )
                torch.testing.assert_close(outputs[2], reference[2], atol=0, rtol=0)

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=["bfloat16"],
        freeze_list=freeze_opt,
        time_out=60000,
    )
    @torch.inference_mode()
    def test_keeps_norms_with_other_readers(self, freeze_opt):
        reference, outputs = self._run("shared", freeze_opt)
        self.assertEqual(counters["zentorch"]["rms_norm_int8_handoff"], 0)
        self.assertEqual(counters["zentorch"]["add_rms_norm_int8_handoff"], 0)
        torch.testing.assert_close(outputs, reference, atol=0, rtol=0)

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=["bfloat16"],
        freeze_list=freeze_opt,
        time_out=60000,
    )
    @torch.inference_mode()
    def test_switched_off_keeps_float_norms(self, freeze_opt):
        # vLLM registers the zentorch add norm even with ZENTORCH_NORM_FUSION=0.
        for switch in ("ZENTORCH_RMSNORM_QUANT_FUSION", "ZENTORCH_NORM_FUSION"):
            with self.subTest(switch=switch):
                with mock.patch.dict(os.environ, {switch: "0"}):
                    reference, outputs = self._run("linear", freeze_opt)
                self.assertEqual(counters["zentorch"]["rms_norm_int8_handoff"], 0)
                self.assertEqual(counters["zentorch"]["add_rms_norm_int8_handoff"], 0)
                torch.testing.assert_close(outputs, reference, atol=0, rtol=0)

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=["bfloat16"],
        freeze_list=freeze_opt,
        # MXFP4 blocks are 32 wide.
        hidden_size_Range=Range(32, RMS_HIDDEN_SIZE_RANGE.get_max()),
        time_out=60000,
    )
    @torch.inference_mode()
    def test_keeps_norms_read_by_da8w4_and_mxfp4(self, freeze_opt):
        dim = self.data.hidden_size - self.data.hidden_size % 32
        x = self.data.rms_input[:, :dim].contiguous()
        residual = self.data.rms_residual[:, :dim].contiguous()
        model = _LowBitReaderModel(self.data.rms_weight[:dim].clone()).eval()
        inputs = (x, x.flip(-1), residual)
        reference = copy.deepcopy(model)(*inputs)
        outputs = _compile(model, inputs, freeze_opt)
        self.assertEqual(counters["zentorch"]["rms_norm_int8_handoff"], 0)
        self.assertEqual(counters["zentorch"]["add_rms_norm_int8_handoff"], 0)
        torch.testing.assert_close(outputs, reference, atol=0, rtol=0)

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=["bfloat16"],
        freeze_list=freeze_opt,
        time_out=60000,
    )
    @torch.inference_mode()
    def test_hands_off_add_norm_read_by_gated_act(self, freeze_opt):
        from zentorch._linear_gated_act_fusion import _zendnn_weight_cache_off

        # The fused gate/up kernel runs an int8 group matmul, which needs a
        # hidden size divisible by 4.
        dim = self.data.hidden_size - self.data.hidden_size % 4
        with mock.patch.dict(os.environ, {"ZENTORCH_FUSED_FFN": "2"}):
            reference, outputs = self._run("gated", freeze_opt, dim)
        # A prepacked gate/up is fused only with the ZenDNN weight cache on.
        # Fused or not, the add norm's reader is a DA8W8 gate/up linear.
        fused = int(not (freeze_opt and _zendnn_weight_cache_off()))
        self.assertEqual(counters["zentorch"]["zentorch_linear_gated_act"], fused)
        self.assertEqual(counters["zentorch"]["add_rms_norm_int8_handoff"], 1)
        self.assertEqual(counters["zentorch"]["rms_norm_int8_handoff"], 1)
        _assert_close_up_to_int8_rounding(outputs[0], reference[0])
        _assert_close_up_to_int8_rounding(outputs[1], reference[1], share=0.1)
        torch.testing.assert_close(outputs[2], reference[2], atol=0, rtol=0)

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=["bfloat16"],
        freeze_list=freeze_opt,
        time_out=60000,
    )
    @torch.inference_mode()
    def test_fuses_sandwiches_before_the_handoff(self, freeze_opt):
        reference, outputs = self._run("sandwich", freeze_opt)
        self.assertEqual(counters["zentorch"]["rms_norm_int8_handoff"], 0)
        self.assertEqual(counters["zentorch"]["add_rms_norm_int8_handoff"], 0)
        self.assertEqual(_sandwiches(), 2)
        for expected, actual in zip(reference[:2], outputs[:2], strict=True):
            _assert_close_up_to_int8_rounding(actual, expected)
        torch.testing.assert_close(outputs[2], reference[2])

    @RmsNormTestCase.hypothesis_params_rms_norm_itr(
        dtype_list=["bfloat16"],
        freeze_list=freeze_opt,
        time_out=60000,
    )
    @torch.inference_mode()
    def test_hands_off_the_norm_a_sandwich_leaves(self, freeze_opt):
        reference, outputs = self._run("branch", freeze_opt)
        # The sandwich takes the later norm, the experts' one, and leaves the
        # dense MLP's norm to the handoff.
        self.assertEqual(_sandwiches(), 1)
        self.assertEqual(counters["zentorch"]["rms_norm_int8_handoff"], 1)
        _assert_close_up_to_int8_rounding(outputs[0], reference[0])
        torch.testing.assert_close(outputs[1:], reference[1:])


if __name__ == "__main__":
    run_tests()
