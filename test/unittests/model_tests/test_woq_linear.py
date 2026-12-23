# ******************************************************************************
# Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""zentorch_woq_linear called directly in a torch.compile(backend="zentorch")
model, as vLLM's ZentorchWNA16LinearKernel does for GPTQ W4A16 layers on CPU.
Covers the WOQ-linear fusion passes, their .out lowerings and the AOTI shims.
"""

import unittest
import torch
from torch.testing import FileCheck
from torch import nn
from torch._inductor import config as inductor_config
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: 402
    WOQTestCase,
    has_zentorch,
    reset_dynamo,
    run_tests,
    counters,
    woq_dtypes,
    batch_opt,
    in_features_opt,
    out_features_opt,
    freeze_opt,
    cpp_wrapper_opt,
    test_with_freeze_opt_and_cpp_wrapper,
)


def _quantize_weight(weight, group_size=None, qmin=-8, qmax=7):
    """Symmetric int4 quantization, per group of ``group_size`` input features
    (per channel when None). Returns the int8 weight [N, K], the float32 scale
    [N, G] and the dequantized weight [N, K]."""
    n, k = weight.shape
    gs = k if group_size is None else group_size
    w = weight.float().reshape(n, k // gs, gs)
    scale = (w.abs().amax(dim=2) / max(abs(qmin), abs(qmax))).clamp(min=1e-8)
    q = torch.clamp(torch.round(w / scale.unsqueeze(2)), qmin, qmax)
    dq = (q * scale.unsqueeze(2)).reshape(n, k)
    return q.reshape(n, k).to(torch.int8), scale.to(torch.float32), dq


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class WOQ_Linear_Direct_Model(nn.Module):
    """Calls torch.ops.zentorch.zentorch_woq_linear directly, the same way
    vLLM's ZentorchWNA16LinearKernel.apply_weights() does for GPTQ W4A16.

    ``dq_weight`` gives a pure-PyTorch reference via ``reference()``.
    """

    def __init__(
        self, weight, bias=None, group_size=None, transposed=True, prepacked=False
    ):
        super().__init__()
        # The seeded self.data tensors, so a dumped failure replays the same weight.
        q_weight, scale, dq_weight = _quantize_weight(weight, group_size)
        packed = torch.ops.zentorch.zentorch_woq_repack_weight(q_weight)
        if prepacked:
            packed = torch.ops.zentorch.zentorch_weight_prepack_for_s4_linear(
                packed, group_size or 0, activation_dtype=torch.bfloat16
            )
        self.prepacked = prepacked
        # The [N, K/8] repack output, or vLLM's transposed [K/8, N] view of it.
        # Not a contiguous copy of the view: the op reads that as [N, K/8].
        self.register_buffer(
            "packed_weight", packed.transpose(0, 1) if transposed else packed
        )
        # [N, G] -> [G, N], the layout the op takes.
        self.register_buffer("scale", scale.transpose(0, 1).contiguous())
        self.register_buffer("bias", bias)
        self.dq_weight = dq_weight.to(weight.dtype)

    def forward(self, x):
        return torch.ops.zentorch.zentorch_woq_linear(
            x,
            self.packed_weight,
            self.scale,
            None,
            self.bias,
            is_weight_prepacked=self.prepacked,
        )

    def reference(self, x):
        return torch.nn.functional.linear(x, self.dq_weight, self.bias)


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class WOQ_Linear_Gelu_Erf_Model(nn.Module):
    """Direct WOQ linear + GELU(erf) -- should fuse into
    zentorch_woq_linear_gelu_erf."""

    def __init__(self, weight, bias=None, group_size=None, prepacked=False):
        super().__init__()
        self.woq = WOQ_Linear_Direct_Model(
            weight, bias, group_size, prepacked=prepacked
        )

    def forward(self, x):
        return torch.nn.functional.gelu(self.woq(x), approximate="none")

    def reference(self, x):
        return torch.nn.functional.gelu(self.woq.reference(x), approximate="none")


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class WOQ_Linear_Add_Add_Model(nn.Module):
    """Direct WOQ linear + add + add -- should fuse into
    zentorch_woq_linear_add_add."""

    def __init__(self, weight, bias=None, group_size=None, prepacked=False):
        super().__init__()
        self.woq = WOQ_Linear_Direct_Model(
            weight, bias, group_size, prepacked=prepacked
        )

    def forward(self, x, add_input, add_input_2):
        return self.woq(x) + add_input + add_input_2

    def reference(self, x, add_input, add_input_2):
        return self.woq.reference(x) + add_input + add_input_2


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class WOQ_Linear_Mul_Add_Model(nn.Module):
    """Direct WOQ linear + mul + add -- should fuse into
    zentorch_woq_linear_mul_add."""

    def __init__(self, weight, bias=None, group_size=None, prepacked=False):
        super().__init__()
        self.woq = WOQ_Linear_Direct_Model(
            weight, bias, group_size, prepacked=prepacked
        )

    def forward(self, x, mul_input, add_input):
        return self.woq(x) * mul_input + add_input

    def reference(self, x, mul_input, add_input):
        return self.woq.reference(x) * mul_input + add_input


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_WOQ_Linear_Direct_Call(WOQTestCase):
    """zentorch_woq_linear called directly inside a compiled model -- the
    real (vLLM) entry point -- rather than through pattern matching on a
    decomposed dequant graph."""

    def _assert_woq(
        self,
        model,
        args,
        counter_key,
        description,
        freeze_opt=False,
        cpp_wrapper=False,
        check_fusion_counter=True,
        check_out_variant=False,
        rtol=1e-2,
        atol=1e-2,
    ):
        ref_out = model.reference(*args)
        # An eager call first, then the compiled call on the same weight.
        self.assertTrue(
            torch.allclose(model(*args), ref_out, rtol=rtol, atol=atol),
            f"Eager {description} output should match the reference.",
        )
        reset_dynamo()
        compiled = torch.compile(model, backend="zentorch")
        counters.clear()
        if check_fusion_counter:
            self.assertEqual(counters["zentorch"].get(counter_key, 0), 0)
        if check_out_variant:
            self.assertEqual(counters["zentorch"].get(f"{counter_key}_out", 0), 0)
        compiled_out, cpp_code = test_with_freeze_opt_and_cpp_wrapper(
            compiled, args, freeze_opt, cpp_wrapper
        )
        if check_fusion_counter:
            self.assertEqual(
                counters["zentorch"][counter_key],
                1,
                f"{description} should be replaced by exactly one {counter_key}",
            )
        if check_out_variant:
            self.assertEqual(
                counters["zentorch"][f"{counter_key}_out"],
                1,
                f"{description} should lower to the {counter_key} out variant",
            )
        self.assertTrue(
            torch.allclose(compiled_out, ref_out, rtol=rtol, atol=atol),
            f"Compiled {description} output should match the reference.",
        )
        # Pillar 2 (codegen): op lowers to its AOTI out C-shim.
        if cpp_wrapper:
            FileCheck().check(f"aoti_torch_cpu_{counter_key}_out").run(cpp_code)

    # Caches off: the `.out` lowering counter is skipped on an FxGraphCache hit.
    @inductor_config.patch(force_disable_caches=True)
    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=[False, True],
        freeze_list=freeze_opt,
        cpp_wrapper_opt_list=cpp_wrapper_opt,
        group_size_opt_list=[None, 16, 32],
        time_out=60000,
    )
    @torch.inference_mode()
    def test_woq_linear_direct_call(self, freeze_opt, cpp_wrapper):
        # No fusion: the base op is called directly, so only the .out
        # lowering counter applies. Both weight layouts go through the
        # lowering, freezing and cpp_wrapper.
        for transposed in (True, False):
            with self.subTest(transposed=transposed):
                model = WOQ_Linear_Direct_Model(
                    self.data.woq_weight,
                    self.data.woq_bias,
                    self.data.group_size,
                    transposed=transposed,
                ).eval()
                self._assert_woq(
                    model,
                    (self.data.woq_input,),
                    "zentorch_woq_linear",
                    "direct zentorch_woq_linear call",
                    freeze_opt=freeze_opt,
                    cpp_wrapper=cpp_wrapper,
                    check_fusion_counter=False,
                    check_out_variant=True,
                )

    @inductor_config.patch(force_disable_caches=True)
    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=[False, True],
        freeze_list=freeze_opt,
        cpp_wrapper_opt_list=cpp_wrapper_opt,
        group_size_opt_list=[None, 16, 32],
        time_out=60000,
    )
    @torch.inference_mode()
    def test_woq_linear_gelu_erf_fusion(self, freeze_opt, cpp_wrapper):
        model = WOQ_Linear_Gelu_Erf_Model(
            self.data.woq_weight, self.data.woq_bias, self.data.group_size
        ).eval()
        self._assert_woq(
            model,
            (self.data.woq_input,),
            "zentorch_woq_linear_gelu_erf",
            "WOQ linear + GELU(erf)",
            freeze_opt=freeze_opt,
            cpp_wrapper=cpp_wrapper,
            check_out_variant=True,
        )

    # bias=False falls back to plain zentorch_woq_linear and skips the
    # fusion under test (matches the pre-existing binary-binary test's pin).
    @inductor_config.patch(force_disable_caches=True)
    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=[True],
        freeze_list=freeze_opt,
        cpp_wrapper_opt_list=cpp_wrapper_opt,
        group_size_opt_list=[None, 16, 32],
        time_out=60000,
    )
    @torch.inference_mode()
    def test_woq_linear_add_add_fusion(self, freeze_opt, cpp_wrapper):
        model = WOQ_Linear_Add_Add_Model(
            self.data.woq_weight, self.data.woq_bias, self.data.group_size
        ).eval()
        self._assert_woq(
            model,
            (self.data.woq_input, self.data.woq_add_input, self.data.woq_add_input_2),
            "zentorch_woq_linear_add_add",
            "WOQ linear + add + add",
            freeze_opt=freeze_opt,
            cpp_wrapper=cpp_wrapper,
            check_out_variant=True,
            # Looser than the 1e-2 default: two chained post-ops compound
            # bf16 rounding (cf. op_tests/test_woq_linear.py's _fused_rtol).
            rtol=3e-2,
            atol=3e-2,
        )

    # Pinned bias_opt_list to [True] -- see test_woq_linear_add_add_fusion.
    @inductor_config.patch(force_disable_caches=True)
    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=[True],
        freeze_list=freeze_opt,
        cpp_wrapper_opt_list=cpp_wrapper_opt,
        group_size_opt_list=[None, 16, 32],
        time_out=60000,
    )
    @torch.inference_mode()
    def test_woq_linear_mul_add_fusion(self, freeze_opt, cpp_wrapper):
        model = WOQ_Linear_Mul_Add_Model(
            self.data.woq_weight, self.data.woq_bias, self.data.group_size
        ).eval()
        self._assert_woq(
            model,
            (self.data.woq_input, self.data.woq_mul_input, self.data.woq_add_input),
            "zentorch_woq_linear_mul_add",
            "WOQ linear + mul + add",
            freeze_opt=freeze_opt,
            cpp_wrapper=cpp_wrapper,
            check_out_variant=True,
            # Looser tolerance -- see test_woq_linear_add_add_fusion.
            rtol=3e-2,
            atol=3e-2,
        )

    # A prepacked weight (vLLM's W4A16 load-time prepack) through the fusion
    # passes: the flag is forwarded to the fused op and its .out lowering.
    @inductor_config.patch(force_disable_caches=True)
    @WOQTestCase.hypothesis_params_woq_itr(
        dtype_opt_list=woq_dtypes,
        batch_opt_list=batch_opt,
        in_features_opt_list=in_features_opt,
        out_features_opt_list=out_features_opt,
        bias_opt_list=[True],
        freeze_list=freeze_opt,
        cpp_wrapper_opt_list=cpp_wrapper_opt,
        group_size_opt_list=[None, 16, 32],
        time_out=60000,
    )
    @torch.inference_mode()
    def test_woq_linear_prepacked_fusion(self, freeze_opt, cpp_wrapper):
        weight, bias, gs = self.data.woq_weight, self.data.woq_bias, self.data.group_size
        cases = (
            (WOQ_Linear_Gelu_Erf_Model, (self.data.woq_input,),
             "zentorch_woq_linear_gelu_erf", "prepacked WOQ linear + GELU(erf)"),
            (WOQ_Linear_Add_Add_Model,
             (self.data.woq_input, self.data.woq_add_input, self.data.woq_add_input_2),
             "zentorch_woq_linear_add_add", "prepacked WOQ linear + add + add"),
        )
        for model_cls, args, counter_key, description in cases:
            with self.subTest(op=counter_key):
                model = model_cls(weight, bias, gs, prepacked=True).eval()
                self._assert_woq(
                    model,
                    args,
                    counter_key,
                    description,
                    freeze_opt=freeze_opt,
                    cpp_wrapper=cpp_wrapper,
                    check_out_variant=True,
                    rtol=3e-2,
                    atol=3e-2,
                )


if __name__ == "__main__":
    run_tests()
