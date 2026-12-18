# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Model test for the qlinear pattern-matcher pass (`replace_with_zentorch_qops`).

The pass folds a PT2E `dequantize -> zentorch_addmm/mm` chain into a single
`zentorch_qlinear`. A Linear is quantized with X86InductorQuantizer and run
through the real compile flow with
`backend="inductor"` (int8-GEMM reference) and `backend="zentorch"`, asserting
the counter, numeric parity (Pillar 1), and -- on cpp_wrapper runs -- the
qlinear AOTI shim with no `aten.full`-derived `*full*` kernel (Pillar 2).
"""

import copy
import os
import unittest
import unittest.mock
import torch
from torch.testing import FileCheck
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: 402
    QLinearTestCase,
    counters,
    has_zentorch,
    zentorch,
    run_tests,
    reset_dynamo,
    freeze_opt,
    cpp_wrapper_opt,
    bias_opt,
    test_with_freeze_opt_and_cpp_wrapper,
)

if has_zentorch:
    from zentorch._optimize import _weight_prepack_pass_enabled


def quantize_linear_pt2e(model, example_inputs):
    """PT2E-quantize a Linear with the X86InductorQuantizer recipe the pass
    matches: uint8 per-tensor activations and int8 per-channel weights. A
    bfloat16 Linear makes both dequants set out_dtype to bfloat16.
    """
    from torchao.quantization.pt2e import move_exported_model_to_eval
    from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e, convert_pt2e

    from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (
        X86InductorQuantizer,
        get_default_x86_inductor_quantization_config,
    )

    quantizer = X86InductorQuantizer()
    quantizer.set_global(
        get_default_x86_inductor_quantization_config(
            is_qat=False, is_dynamic=False, reduce_range=False
        )
    )

    with torch.no_grad():
        exported_model = torch.export.export(
            model, example_inputs, strict=True
        ).module()

    prepared_model = prepare_pt2e(exported_model, quantizer)
    move_exported_model_to_eval(prepared_model)

    with torch.no_grad():
        prepared_model(*[torch.randn_like(t) for t in example_inputs])

    return convert_pt2e(prepared_model)


class Model(torch.nn.Module):
    def __init__(self, in_features, out_features, bias):
        super().__init__()
        self.linear = torch.nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        return self.linear(x)


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
@unittest.skipIf(
    has_zentorch and not zentorch._C.is_avx512_supported(),
    "INT8 qlinear kernels require AVX512",
)
class Test_Qlinear_Pattern_Matcher_Model(QLinearTestCase):
    @torch.inference_mode()
    @QLinearTestCase.hypothesis_params_qlinear_itr(
        input_dim_opt_list=[2, 3],
        dtype_list=["float32", "bfloat16"],
        bias_opt_list=bias_opt,
        freeze_list=freeze_opt,
        cpp_wrapper_opt_list=cpp_wrapper_opt,
        time_out=60000,  # headroom for cold cpp_wrapper compiles
    )
    def test_qlinear_pattern_matcher_model(
        self, dtype, input_dim, bias_opt_idx, freeze_opt, cpp_wrapper
    ):
        torch_dtype = self.data.get_torch_type(dtype)
        M, N = max(2, self.data.m), max(2, self.data.n)
        B = max(2, self.data.b)
        # 3-D exercises the view-wrapped roots.
        shape = (B, M) if input_dim == 2 else (B, max(2, self.data.p), M)

        model = Model(M, N, bias=bool(bias_opt_idx))
        if dtype == "bfloat16":
            model = model.to(torch.bfloat16)
        model.eval()

        example = torch.randn(*shape, dtype=torch_dtype)
        native_qmodel = quantize_linear_pt2e(model, (example,))
        zentorch_qmodel = copy.deepcopy(native_qmodel)

        inputs = torch.randn(*shape, dtype=torch_dtype)

        # Reference: inductor int8 GEMM (eager would use a diverging kernel).
        reset_dynamo()
        native_output = torch.compile(native_qmodel, backend="inductor")(inputs)

        counters.clear()
        self.assertEqual(counters["zentorch"]["zentorch_qlinear"], 0)

        reset_dynamo()
        zentorch_compiled = torch.compile(zentorch_qmodel, backend="zentorch")
        # Helper returns (output, generated C++ or None).
        zentorch_output, cpp_code = test_with_freeze_opt_and_cpp_wrapper(
            zentorch_compiled, (inputs,), freeze_opt, cpp_wrapper
        )

        self.assertEqual(counters["zentorch"]["zentorch_qlinear"], 1)
        # TODO: align with ZenDNN library on tensor gen and tolerances.
        self.assertEqual(native_output, zentorch_output, atol=1e-2, rtol=1e-2)

        # Scalar qparams must stay interned constants, never an aten.full that
        # Inductor materialises into a per-call *full* kernel.
        if cpp_wrapper:
            FileCheck().check("aoti_torch_cpu_zentorch_qlinear").run(cpp_code)
            self.assertNotRegex(cpp_code, r"fused\w*full")

    # f32 activations into a bf16-quantized Linear: the input dequant casts to
    # bf16, so the qlinear output must follow out_dtype, not the input dtype.
    @torch.inference_mode()
    @QLinearTestCase.hypothesis_params_qlinear_itr(
        input_dim_opt_list=[2, 3],
        dtype_list=["bfloat16"],
        bias_opt_list=bias_opt,
    )
    def test_qlinear_f32_input_bf16_dequant(self, input_dim, bias_opt_idx):
        M, N = max(2, self.data.m), max(2, self.data.n)
        B = max(2, self.data.b)
        shape = (B, M) if input_dim == 2 else (B, max(2, self.data.p), M)

        model = Model(M, N, bias=bool(bias_opt_idx)).to(torch.bfloat16).eval()
        example = torch.randn(*shape, dtype=torch.bfloat16)
        native_qmodel = quantize_linear_pt2e(model, (example,))
        zentorch_qmodel = copy.deepcopy(native_qmodel)

        inputs = torch.randn(*shape, dtype=torch.float32)

        reset_dynamo()
        native_output = torch.compile(native_qmodel, backend="inductor")(inputs)

        counters.clear()
        reset_dynamo()
        zentorch_output = torch.compile(zentorch_qmodel, backend="zentorch")(inputs)

        self.assertEqual(counters["zentorch"]["zentorch_qlinear"], 1)
        self.assertEqual(zentorch_output.dtype, torch.bfloat16)
        self.assertEqual(native_output, zentorch_output, atol=1e-2, rtol=1e-2)


class QuantizedInputQLinear(torch.nn.Module):
    """zentorch_qlinear on an already-quantized activation, as a direct caller
    would pass it: int8 or uint8 input with a per-tensor zero point."""

    def __init__(self, weight, weight_scales, input_scales, input_zero_points):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scales", weight_scales)
        self.register_buffer("input_scales", input_scales)
        self.register_buffer("input_zero_points", input_zero_points)

    def forward(self, x):
        return torch.ops.zentorch.zentorch_qlinear(
            x,
            self.weight,
            self.input_scales,
            self.input_zero_points,
            self.weight_scales,
            None,
            None,
            None,
            None,
            torch.float32,
        )


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
@unittest.skipIf(
    has_zentorch and not torch.ops.zentorch.zentorch_is_avx512_supported(),
    "INT8 qlinear kernels require AVX512",
)
class Test_Qlinear_Weight_Prepack_Guard(QLinearTestCase):
    """ZenDNN rejects an AOCL-DLP prepacked weight for a signed int8 input with
    a zero point, and the format is chosen at run time, so the freezing prepack
    pass leaves that qlinear plain; a uint8 input with a zero point is still
    prepacked."""

    def setUp(self):
        super().setUp()
        env = unittest.mock.patch.dict(os.environ, {"ZENTORCH_WEIGHT_PREPACK": "1"})
        env.start()
        self.addCleanup(env.stop)
        # ZENDNNL_MATMUL_ALGO is not pinned: ZenDNN reads it once per process.
        if not _weight_prepack_pass_enabled():
            self.skipTest("ZENDNNL_MATMUL_ALGO turns the weight prepack pass off")

    def _run(self, input_dtype, zero_point, freeze, expect_prepack):
        gen = torch.Generator().manual_seed(7)
        m, k, n = 4, 64, 32
        weight = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=gen)
        weight_scales = torch.rand(n, generator=gen) * 0.01 + 0.001
        input_scales = torch.tensor([0.05])
        input_zero_points = torch.tensor([zero_point], dtype=torch.int32)
        info = torch.iinfo(input_dtype)
        x = torch.randint(info.min, info.max + 1, (m, k), dtype=input_dtype, generator=gen)
        ref = ((x.float() - zero_point) * input_scales) @ (
            weight.float() * weight_scales[:, None]
        ).t()

        model = QuantizedInputQLinear(
            weight, weight_scales, input_scales, input_zero_points
        ).eval()
        counters.clear()
        reset_dynamo()
        output, _ = test_with_freeze_opt_and_cpp_wrapper(
            torch.compile(model, backend="zentorch"), (x,), freeze, False
        )
        self.assertEqual(
            counters["zentorch"]["zentorch_weight_prepack_for_dynamic_qlinear"],
            1 if expect_prepack else 0,
        )
        self.assertEqual(output, ref, atol=1e-2, rtol=1e-2)

    @torch.inference_mode()
    def test_int8_input_with_zero_point_is_not_prepacked(self):
        for freeze in (False, True):
            with self.subTest(freeze=freeze):
                self._run(torch.int8, 3, freeze, expect_prepack=False)

    @torch.inference_mode()
    def test_uint8_input_with_zero_point_is_prepacked_when_frozen(self):
        for freeze in (False, True):
            with self.subTest(freeze=freeze):
                self._run(torch.uint8, 128, freeze, expect_prepack=freeze)


if __name__ == "__main__":
    run_tests()
