# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import copy
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn
from torch._inductor import config as inductor_config
from torch.testing import FileCheck

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: 402
    GROUP_MATMUL_DA8W4_GROUP_SIZE_VALUES,
    GROUP_MATMUL_DA8W4_HIDDEN_VALUES,
    GROUP_MATMUL_DA8W4_INTER_VALUES,
    GROUP_MATMUL_INT8_GATED_K_VALUES,
    MXFP4_GROUP,
    AddmmTestCase,
    GroupMatmulTestCase,
    GroupMatmulWeights,
    _clear_weight_cache,
    counters,
    cpp_wrapper_opt,
    default_tolerance,
    dynamic_quant_dequant_per_token,
    e2m1_weight,
    freeze_opt,
    has_zentorch,
    reset_dynamo,
    run_tests,
    supported_dtypes,
    test_with_freeze_opt_and_cpp_wrapper,
)

# zentorch_linear_gated_act takes bf16 inputs only.
supported_dtypes_bf16 = [d for d in supported_dtypes if d == "bfloat16"]

FUSED = "zentorch_linear_gated_act"

QUANT_ATOL, QUANT_RTOL = default_tolerance(torch.bfloat16)

# A prepacked gate/up is fused only with the ZenDNN weight cache on.
if has_zentorch:
    from zentorch._linear_gated_act_fusion import _zendnn_weight_cache_off

    WEIGHT_CACHE_OFF = _zendnn_weight_cache_off()
else:
    WEIGHT_CACHE_OFF = False

DA8W4_SHAPES = {
    "hidden_list": GROUP_MATMUL_DA8W4_HIDDEN_VALUES,
    "inter_list": GROUP_MATMUL_DA8W4_INTER_VALUES,
    "group_size_list": GROUP_MATMUL_DA8W4_GROUP_SIZE_VALUES,
}

# "gelu" (erf) and "gelu_tanh" map to the same ZenDNN gelu_and_mul.
ACTIVATION_FNS = {
    "silu": F.silu,
    "gelu": F.gelu,
    "gelu_tanh": lambda t: F.gelu(t, approximate="tanh"),
}


def _param(out_features, in_features, dtype):
    weight = torch.randn(out_features, in_features, dtype=dtype) / in_features**0.5
    return nn.Parameter(weight, requires_grad=False)


class Custom_Model_Linear_Gated_Act(nn.Module):
    """Merged gate/up zentorch_linear_unary, act(gate) * up and the down
    projection, as vLLM's CPU path emits them."""

    def __init__(
        self, hidden, inter, dtype, activation="silu", bias=False, post_op="none"
    ):
        super().__init__()
        self.inter = inter
        self.activation = ACTIVATION_FNS[activation]
        self.w13 = _param(2 * inter, hidden, dtype)
        self.b13 = (
            nn.Parameter(torch.randn(2 * inter, dtype=dtype), requires_grad=False)
            if bias
            else None
        )
        self.w2 = _param(hidden, inter, dtype)
        self.linear_kwargs = {"is_weight_prepacked": False, "post_op": post_op}

    def prepack_weights(self):
        self.w13 = nn.Parameter(
            torch.ops.zentorch.zentorch_weight_prepack_for_linear(self.w13.data),
            requires_grad=False,
        )
        self.linear_kwargs["is_weight_prepacked"] = True

    def gate_up_proj(self, inp):
        return torch.ops.zentorch.zentorch_linear_unary(
            inp, self.w13, self.b13, **self.linear_kwargs
        )

    def down_proj(self, hidden_states):
        return torch.ops.zentorch.zentorch_linear_unary(hidden_states, self.w2)

    def forward(self, inp):
        gate_up = self.gate_up_proj(inp)
        gate, up = gate_up[..., : self.inter], gate_up[..., self.inter :]
        return self.down_proj(self.activation(gate) * up)


class Custom_Model_Linear_Gated_Act_Gate_Multiplier(Custom_Model_Linear_Gated_Act):
    def forward(self, inp):
        gate_up = self.gate_up_proj(inp)
        gate, up = gate_up[..., : self.inter], gate_up[..., self.inter :]
        return self.down_proj(self.activation(gate * 0.5) * up)


class Custom_Model_Linear_Gated_Act_Escaping_Gate_Up(Custom_Model_Linear_Gated_Act):
    def forward(self, inp):
        gate_up = self.gate_up_proj(inp)
        gate, up = gate_up[..., : self.inter], gate_up[..., self.inter :]
        return self.down_proj(self.activation(gate) * up), gate_up


class Custom_Model_Linear_Gated_Act_Up_Times_Act(Custom_Model_Linear_Gated_Act):
    def forward(self, inp):
        gate_up = self.gate_up_proj(inp)
        gate, up = gate_up[..., : self.inter], gate_up[..., self.inter :]
        return self.down_proj(up * self.activation(gate))


class Custom_Model_Linear_Gated_Act_Unequal_Split(Custom_Model_Linear_Gated_Act):
    def __init__(self, hidden, inter, dtype):
        super().__init__(hidden, inter, dtype)
        self.w13 = _param(3 * inter, hidden, dtype)

    def forward(self, inp):
        gate_up = self.gate_up_proj(inp)
        gate, up = gate_up[..., : self.inter], gate_up[..., self.inter : 2 * self.inter]
        return self.down_proj(self.activation(gate) * up)


class Custom_Model_Torch_Linear_Gated_Act(nn.Module):
    """Merged gate/up nn.Linear, lowered to zentorch_linear_unary by zentorch."""

    def __init__(self, hidden, inter, dtype):
        super().__init__()
        self.inter = inter
        self.gate_up_proj = nn.Linear(hidden, 2 * inter, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(inter, hidden, bias=False, dtype=dtype)

    def forward(self, inp):
        gate_up = self.gate_up_proj(inp)
        return self.down_proj(
            F.silu(gate_up[..., : self.inter]) * gate_up[..., self.inter :]
        )


class Custom_Model_QLinear_Gated_Act(nn.Module):
    """DA8W8 / DA8W4 / MXFP4 gate/up zentorch_dynamic_qlinear, act(gate) * up
    and a down projection, as vLLM's Zen path emits them."""

    def __init__(self, hidden, w13, w13_scale, dtype, bias=None):
        super().__init__()
        self.inter = w13.shape[0] // 2
        self.prepacked = False
        # Own copies: ZenDNN's default weight cache may reorder a plain weight
        # buffer in place, and the test data is reused across cases.
        self.w13 = nn.Parameter(w13.clone(), requires_grad=False)
        self.w13_scale = nn.Parameter(w13_scale.clone(), requires_grad=False)
        self.b13 = None if bias is None else nn.Parameter(bias, requires_grad=False)
        self.w2 = _param(hidden, self.inter, dtype)

    def prepack_weights(self):
        """Prepack an int32 [2I, K/8] DA8W4 gate/up weight (call after deepcopy)."""
        group_size = self.w13.shape[1] * 8 // self.w13_scale.shape[0]
        self.w13 = nn.Parameter(
            torch.ops.zentorch.zentorch_weight_prepack_for_s4_linear(
                self.w13.data, group_size
            ),
            requires_grad=False,
        )
        self.prepacked = True

    def forward(self, inp):
        gate_up = torch.ops.zentorch.zentorch_dynamic_qlinear(
            inp, self.w13, self.w13_scale, self.b13,
            is_weight_prepacked=self.prepacked,
        )
        gate, up = gate_up[..., : self.inter], gate_up[..., self.inter :]
        return torch.ops.zentorch.zentorch_linear_unary(F.silu(gate) * up, self.w2)

    def reference(self, inp, dq_w13, fused):
        """The compiled graph's result in fp32. The fused kernel keeps gate_up
        in fp32; unfused, zentorch_dynamic_qlinear rounds it to the model dtype.
        Either way act(gate) * up is computed in fp32 and rounded once (eager
        rounds act(gate) as well)."""
        gate_up = dynamic_quant_dequant_per_token(inp) @ dq_w13.t()
        if self.b13 is not None:
            gate_up = gate_up + self.b13.float()
        if not fused:
            gate_up = gate_up.to(inp.dtype).float()
        gate, up = gate_up[..., : self.inter], gate_up[..., self.inter :]
        hidden = (F.silu(gate) * up).to(inp.dtype)
        return hidden.float() @ self.w2.float().t()


class Linear_Gated_Act_Fusion_Mixin:
    """ZENTORCH_FUSED_FFN=2 setup and the compile-and-compare check shared by
    the gated-activation fusion tests."""

    def setUp(self):
        super().setUp()
        self._original_fused_ffn = os.environ.get("ZENTORCH_FUSED_FFN")
        os.environ["ZENTORCH_FUSED_FFN"] = "2"

    def tearDown(self):
        if self._original_fused_ffn is None:
            os.environ.pop("ZENTORCH_FUSED_FFN", None)
        else:
            os.environ["ZENTORCH_FUSED_FFN"] = self._original_fused_ffn
        super().tearDown()

    def _check_fusion(
        self, model, model_input, expected, freeze_opt=False, cpp_wrapper=False,
        prepacked=False, atol=2e-2, rtol=2e-2, reference=None,
    ):
        """Compiles ``model`` and checks the fusion count and the output, against
        ``reference`` (fp32) if given, else against eager."""
        # ZenDNN may reorder constant weights in place on first use, so the
        # zentorch run gets its own copy of the weights.
        zentorch_model = copy.deepcopy(model)
        if prepacked:
            # Packed after the copy: deepcopy clones a Parameter's elements and
            # drops the padding a packed weight carries past them.
            model.prepack_weights()
            zentorch_model.prepack_weights()
        # Weight cache entries are keyed by data pointer, and a new weight can
        # reuse the address of a freed one.
        _clear_weight_cache()
        native_output = model(model_input)
        reset_dynamo()
        _clear_weight_cache()
        zentorch_graph = torch.compile(zentorch_model, backend="zentorch")
        counters.clear()
        self.assertEqual(counters["zentorch"][FUSED], 0)
        zentorch_output, cpp_code = test_with_freeze_opt_and_cpp_wrapper(
            zentorch_graph, (model_input,), freeze_opt, cpp_wrapper
        )
        self.assertEqual(counters["zentorch"][FUSED], expected)
        if reference is None:
            self.assertEqual(native_output, zentorch_output, atol=atol, rtol=rtol)
        else:
            self.assertEqual(zentorch_output.float(), reference, atol=atol, rtol=rtol)
        # The fused op lowers to its AOTI out C-shim under cpp_wrapper.
        if cpp_wrapper and expected:
            FileCheck().check("aoti_torch_cpu_zentorch_linear_gated_act_out").run(
                cpp_code
            )


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_Linear_Gated_Act_Fusion_Model(Linear_Gated_Act_Fusion_Mixin, AddmmTestCase):

    # Caches off: a cached compile skips the zentorch passes and the counter.
    @inductor_config.patch(force_disable_caches=True)
    @AddmmTestCase.hypothesis_params_addmm_itr(
        dtype_list=supported_dtypes_bf16,
        freeze_list=freeze_opt,
        cpp_wrapper_opt_list=cpp_wrapper_opt,
        # cold cpp_wrapper compile exceeds the default deadline; see
        # test_with_freeze_opt_and_cpp_wrapper in zentorch_test_utils.
        time_out=60000,
    )
    @torch.inference_mode()
    def test_linear_gated_act_fusion_model(self, dtype, freeze_opt, cpp_wrapper):
        for activation in ACTIVATION_FNS:
            with self.subTest(activation=activation):
                model = Custom_Model_Linear_Gated_Act(
                    self.data.k, self.data.n, torch.bfloat16, activation
                )
                # Freezing prepacks the gate/up weight.
                fused = not (freeze_opt and WEIGHT_CACHE_OFF)
                self._check_fusion(
                    model, self.data.x, int(fused), freeze_opt, cpp_wrapper
                )
                if freeze_opt:
                    # The fusion runs after the weight prepack pass, so the
                    # gate/up linear is prepacked too, not only the down one.
                    self.assertEqual(
                        counters["zentorch"]["zentorch_weight_prepack_for_linear"], 2
                    )

    @inductor_config.patch(force_disable_caches=True)
    @AddmmTestCase.hypothesis_params_addmm_itr(
        dtype_list=supported_dtypes_bf16, freeze_list=freeze_opt,
    )
    @torch.inference_mode()
    def test_linear_gated_act_prepacked_weight_fusion_model(self, dtype, freeze_opt):
        model = Custom_Model_Linear_Gated_Act(self.data.k, self.data.n, torch.bfloat16)
        self._check_fusion(
            model, self.data.x, int(not WEIGHT_CACHE_OFF), freeze_opt, prepacked=True
        )

    @inductor_config.patch(force_disable_caches=True)
    @AddmmTestCase.hypothesis_params_addmm_itr(dtype_list=supported_dtypes_bf16)
    @torch.inference_mode()
    def test_linear_gated_act_dynamic_tokens_fusion_model(self, dtype):
        model = Custom_Model_Linear_Gated_Act(self.data.k, self.data.n, torch.bfloat16)
        model_input = self.data.x.clone()
        torch._dynamo.mark_dynamic(model_input, 0)
        self._check_fusion(model, model_input, 1)

    @inductor_config.patch(force_disable_caches=True)
    @AddmmTestCase.hypothesis_params_addmm_itr(
        dtype_list=supported_dtypes_bf16, freeze_list=freeze_opt,
    )
    @torch.inference_mode()
    def test_torch_linear_gated_act_fusion_model(self, dtype, freeze_opt):
        model = Custom_Model_Torch_Linear_Gated_Act(
            self.data.k, self.data.n, torch.bfloat16
        )
        fused = not (freeze_opt and WEIGHT_CACHE_OFF)
        self._check_fusion(model, self.data.x, int(fused), freeze_opt)

    @inductor_config.patch(force_disable_caches=True)
    @AddmmTestCase.hypothesis_params_addmm_itr(
        dtype_list=supported_dtypes_bf16, freeze_list=freeze_opt,
    )
    @torch.inference_mode()
    def test_linear_gated_act_skip_non_matching_model(self, dtype, freeze_opt):
        k, n, bf16 = self.data.k, self.data.n, torch.bfloat16
        models = {
            "gate multiplier": Custom_Model_Linear_Gated_Act_Gate_Multiplier(k, n, bf16),
            "escaping gate_up": Custom_Model_Linear_Gated_Act_Escaping_Gate_Up(k, n, bf16),
            "up * act(gate) order": Custom_Model_Linear_Gated_Act_Up_Times_Act(k, n, bf16),
            "unequal split": Custom_Model_Linear_Gated_Act_Unequal_Split(k, n, bf16),
            "linear post-op": Custom_Model_Linear_Gated_Act(k, n, bf16, post_op="relu"),
            # The [M, I] output is written directly, which ZenDNN does not
            # support with a gate/up bias at prompt-sized M.
            "gate/up bias": Custom_Model_Linear_Gated_Act(k, n, bf16, bias=True),
        }
        for name, model in models.items():
            with self.subTest(case=name):
                self._check_fusion(model, self.data.x, 0, freeze_opt)

    @inductor_config.patch(force_disable_caches=True)
    @AddmmTestCase.hypothesis_params_addmm_itr(dtype_list=supported_dtypes_bf16)
    @torch.inference_mode()
    def test_linear_gated_act_skip_3d_input_model(self, dtype):
        # zentorch_linear_gated_act takes a 2-D input.
        model = Custom_Model_Linear_Gated_Act(self.data.k, self.data.n, torch.bfloat16)
        self._check_fusion(model, self.data.x3d, 0)

    @inductor_config.patch(force_disable_caches=True)
    @AddmmTestCase.hypothesis_params_addmm_itr(
        dtype_list=["float32"], freeze_list=freeze_opt,
    )
    @torch.inference_mode()
    def test_linear_gated_act_skip_fp32_model(self, dtype, freeze_opt):
        # The [M, I] output is written directly, which ZenDNN does not support
        # for fp32.
        model = Custom_Model_Linear_Gated_Act(self.data.k, self.data.n, torch.float32)
        self._check_fusion(model, self.data.x, 0, freeze_opt)

    @inductor_config.patch(force_disable_caches=True)
    @AddmmTestCase.hypothesis_params_addmm_itr(
        dtype_list=supported_dtypes_bf16,
        # compiles the model once per ZENTORCH_FUSED_FFN mode with caches
        # disabled, which can exceed the default deadline.
        time_out=60000,
    )
    @torch.inference_mode()
    def test_linear_gated_act_fused_ffn_mode_model(self, dtype):
        from zentorch._utils import fused_ffn_mode

        # Unset selects the graph fusion (mode 2); 0 and 1 leave it out.
        for mode, expected in ((None, 1), ("0", 0), ("1", 0)):
            with self.subTest(mode=mode), mock.patch.dict(os.environ):
                if mode is None:
                    os.environ.pop("ZENTORCH_FUSED_FFN")
                else:
                    os.environ["ZENTORCH_FUSED_FFN"] = mode
                model = Custom_Model_Linear_Gated_Act(
                    self.data.k, self.data.n, torch.bfloat16
                )
                self._check_fusion(model, self.data.x, expected)
        with (
            mock.patch.dict(os.environ, {"ZENTORCH_FUSED_FFN": "3"}),
            self.assertRaisesRegex(ValueError, "must be 0, 1 or 2"),
        ):
            fused_ffn_mode()


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_QLinear_Gated_Act_Fusion_Model(
    Linear_Gated_Act_Fusion_Mixin, GroupMatmulTestCase
):

    # Caches off: a cached compile skips the zentorch passes and the counter.
    @inductor_config.patch(force_disable_caches=True)
    @GroupMatmulTestCase.hypothesis_params_group_matmul_itr(
        dtype_list=supported_dtypes_bf16,
        bias_opt_list=[False],
        k_list=GROUP_MATMUL_INT8_GATED_K_VALUES,
        weight_mode=GroupMatmulWeights.INT8,
        cpp_wrapper_opt_list=cpp_wrapper_opt,
        # cold cpp_wrapper compile exceeds the default deadline; see
        # test_with_freeze_opt_and_cpp_wrapper in zentorch_test_utils.
        time_out=60000,
    )
    @torch.inference_mode()
    def test_qlinear_gated_act_da8w8_fusion_model(self, dtype, cpp_wrapper):
        x = self.data.inputs[0]
        w13 = self.data.w13_weights_gated[0]
        w13_scale = self.data.w13_scales_gated[0]
        dq_w13 = w13.float() * w13_scale.float().unsqueeze(1)
        for freeze in freeze_opt:
            with self.subTest(freeze_opt=freeze):
                model = Custom_Model_QLinear_Gated_Act(
                    x.shape[-1], w13, w13_scale, torch.bfloat16
                )
                # With freezing, the DA8W8 gate/up weight is prepacked before
                # the fusion runs; a prepacked one is fused only with the ZenDNN
                # weight cache on.
                fused = not (freeze and WEIGHT_CACHE_OFF)
                self._check_fusion(
                    model, x, int(fused), freeze, cpp_wrapper,
                    atol=QUANT_ATOL, rtol=QUANT_RTOL,
                    reference=model.reference(x, dq_w13, fused),
                )
                self.assertEqual(
                    counters["zentorch"]["zentorch_weight_prepack_for_dynamic_qlinear"],
                    1 if freeze else 0,
                )

    @inductor_config.patch(force_disable_caches=True)
    @GroupMatmulTestCase.hypothesis_params_group_matmul_itr(
        dtype_list=supported_dtypes_bf16, bias_opt_list=[False], **DA8W4_SHAPES,
        # Four cold compiles per example exceed the default deadline.
        time_out=60000,
    )
    @torch.inference_mode()
    def test_qlinear_gated_act_da8w4_fusion_model(self, dtype):
        from zentorch import _linear_gated_act_fusion as fusion

        quant = self.data.group_matmul_quant_moe_data
        x = quant["inputs"][0]
        dq_w13 = quant["dq_w13"][0]

        def model(container):
            return Custom_Model_QLinear_Gated_Act(
                x.shape[-1],
                quant["w13_packed"][0].view(container),
                quant["w13_scales"][0],
                torch.bfloat16,
            )

        for freeze in freeze_opt:
            with self.subTest(weight="plain", freeze_opt=freeze):
                # int8 [2I, K/2] is the layout the vLLM plugin passes.
                m = model(torch.int8)
                self._check_fusion(
                    m, x, 1, freeze, atol=QUANT_ATOL, rtol=QUANT_RTOL,
                    reference=m.reference(x, dq_w13, fused=True),
                )
        # The plugin prepacks the int32 [2I, K/8] weight.
        fused = not WEIGHT_CACHE_OFF
        with self.subTest(weight="prepacked"):
            m = model(torch.int32)
            self._check_fusion(
                m, x, int(fused), prepacked=True, atol=QUANT_ATOL, rtol=QUANT_RTOL,
                reference=m.reference(x, dq_w13, fused),
            )
        # With the weight cache off a prepacked gate/up stays unfused, with a
        # warning. ZenDNN reads its cache settings once per process, so the
        # query is mocked here; test_zendnn_weight_cache_off_detected covers
        # the settings themselves.
        with self.subTest(weight="prepacked, cache off"), mock.patch.object(
            fusion, "_zendnn_weight_cache_off", return_value=True
        ), mock.patch.object(fusion, "_warn_prepacked_gate_up_unfused") as warn:
            m = model(torch.int32)
            self._check_fusion(
                m, x, 0, prepacked=True, atol=QUANT_ATOL, rtol=QUANT_RTOL,
                reference=m.reference(x, dq_w13, fused=False),
            )
            warn.assert_called()

    def test_zendnn_weight_cache_off_detected(self):
        """Each way of turning ZenDNN's matmul weight cache off is detected."""
        cache_vars = (
            "ZENDNNL_MATMUL_WEIGHT_CACHE",
            "ZENDNNL_LRU_CACHE_CAPACITY",
            "ZENDNNL_CACHE_OFF",
            "ZENDNNL_CONFIG_FILE",
        )
        base = {k: v for k, v in os.environ.items() if k not in cache_vars}
        code = (
            "import zentorch\n"
            "from zentorch._linear_gated_act_fusion import _zendnn_weight_cache_off\n"
            "print(_zendnn_weight_cache_off())\n"
        )
        cases = {
            "default": ({}, "False"),
            "ZENDNNL_CACHE_OFF=1": ({"ZENDNNL_CACHE_OFF": "1"}, "True"),
            "ZENDNNL_MATMUL_WEIGHT_CACHE=0": ({"ZENDNNL_MATMUL_WEIGHT_CACHE": "0"}, "True"),
            "ZENDNNL_LRU_CACHE_CAPACITY=0": ({"ZENDNNL_LRU_CACHE_CAPACITY": "0"}, "True"),
        }
        for name, (env, expected) in cases.items():
            with self.subTest(setting=name):
                result = subprocess.run(
                    [sys.executable, "-c", code], env={**base, **env},
                    capture_output=True, text=True, timeout=300,
                )
                self.assertEqual(result.returncode, 0, msg=result.stderr[-2000:])
                self.assertEqual(result.stdout.strip().splitlines()[-1], expected)

    @inductor_config.patch(force_disable_caches=True)
    @GroupMatmulTestCase.hypothesis_params_group_matmul_itr(
        dtype_list=supported_dtypes_bf16,
        bias_opt_list=[False],
        k_list=GROUP_MATMUL_INT8_GATED_K_VALUES,
        weight_mode=GroupMatmulWeights.INT8,
        # Three cold compiles in the first example exceed the default deadline.
        time_out=60000,
    )
    @torch.inference_mode()
    def test_qlinear_gated_act_skip_unsupported_model(self, dtype):
        x = self.data.inputs[0]
        w13 = self.data.w13_weights_gated[0]
        w13_scale = self.data.w13_scales_gated[0]
        hidden = x.shape[-1]
        dq_w13 = w13.float() * w13_scale.float().unsqueeze(1)
        # MXFP4 needs K to be a multiple of its block, which the drawn K is not.
        gen = torch.Generator().manual_seed(0)
        mx_codes, mx_scale, mx_dq = e2m1_weight(gen, 2 * MXFP4_GROUP, 2 * MXFP4_GROUP)
        mx_x = torch.randn(x.shape[0], 2 * MXFP4_GROUP, generator=gen).to(torch.bfloat16)
        # The [M, I] output is written directly, which ZenDNN does not support
        # for fp32, or with a gate/up bias at prompt-sized M; and
        # zentorch_linear_gated_act has no MXFP4 route at all.
        cases = {
            "fp32": (
                Custom_Model_QLinear_Gated_Act(hidden, w13, w13_scale, torch.float32),
                x.float(),
                dq_w13,
            ),
            "gate/up bias": (
                Custom_Model_QLinear_Gated_Act(
                    hidden, w13, w13_scale, torch.bfloat16,
                    bias=self.data.w13_bias_gated[0],
                ),
                x,
                dq_w13,
            ),
            "mxfp4": (
                Custom_Model_QLinear_Gated_Act(
                    mx_x.shape[-1], mx_codes, mx_scale, torch.bfloat16
                ),
                mx_x,
                mx_dq,
            ),
        }
        for name, (model, model_input, dq) in cases.items():
            with self.subTest(case=name):
                self._check_fusion(
                    model, model_input, 0, atol=QUANT_ATOL, rtol=QUANT_RTOL,
                    reference=model.reference(model_input, dq, fused=False),
                )


if __name__ == "__main__":
    run_tests()
