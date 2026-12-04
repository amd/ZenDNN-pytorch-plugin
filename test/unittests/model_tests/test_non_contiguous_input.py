# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import copy
import unittest
import torch
from torch import nn
from torch._inductor import config as inductor_config
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: 402
    AddmmTestCase,
    has_zentorch,
    reset_dynamo,
    run_tests,
    supported_dtypes,
    update_supported_dtypes,
    freeze_opt,
    default_tolerance,
    test_with_freeze_opt,
    counters,
    zentorch,
)

linear_dtypes = update_supported_dtypes(supported_dtypes, "zentorch_linear")
mm_dtypes = update_supported_dtypes(supported_dtypes, "zentorch_mm")
addmm_dtypes = update_supported_dtypes(supported_dtypes, "zentorch_addmm")
baddbmm_dtypes = update_supported_dtypes(supported_dtypes, "zentorch_baddbmm")

# The linear and matmul ops do not copy the input; on the compiled path the
# lowering or layout constraint makes it contiguous. The linear-family ops and
# baddbmm reject a non-contiguous input (baddbmm also self and batch2) even
# with ZENTORCH_ENABLE_CHECKS=0, so the compiled tests also show that no
# non-contiguous input reaches them.


def non_contiguous_2d(x):
    """Non-contiguous [m, k] tensors; all but `expanded` hold the values of x."""
    m, k = x.shape
    return {
        "transposed": x.t().contiguous().t(),
        "row_strided": torch.cat([x, x], dim=1)[:, :k],
        "column_strided": x.repeat_interleave(2, dim=1)[:, ::2],
        "expanded": x[:1].expand(m, k),
    }


def non_contiguous_3d(x):
    """Non-contiguous [b, m, k] tensors; all but `expanded` hold the values of x."""
    b, m, k = x.shape
    return {
        "transposed": x.transpose(1, 2).contiguous().transpose(1, 2),
        "row_strided": torch.cat([x, x], dim=2)[:, :, :k],
        "expanded": x[:, :1].expand(b, m, k),
    }


class Custom_Model_Linear(nn.Module):
    def __init__(self, k, n, dtype):
        super().__init__()
        self.linear = nn.Linear(k, n, dtype=dtype)

    def forward(self, x):
        return self.linear(x)


class Custom_Model_Linear_Transpose_In_Graph(nn.Module):
    def __init__(self, k, n, dtype):
        super().__init__()
        self.linear = nn.Linear(k, n, dtype=dtype)

    def forward(self, x):
        return self.linear(x.transpose(-1, -2))


class Custom_Model_MM(nn.Module):
    def forward(self, x, y):
        return torch.mm(x, y)


class Custom_Model_Addmm(nn.Module):
    def forward(self, bias, x, y):
        return torch.addmm(bias, x, y)


class Custom_Model_Baddbmm(nn.Module):
    def forward(self, bias, x, y):
        return torch.baddbmm(bias, x, y)


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_Non_Contiguous_Input(AddmmTestCase):
    def _check_compiled(self, model, inputs, counter, dtype, freeze_opt):
        # zentorch_compile sets joint_custom_post_pass and never restores it,
        # so without the patch the reference would run zentorch's pass too.
        reset_dynamo()
        with inductor_config.patch(joint_custom_post_pass=None):
            inductor_graph = torch.compile(copy.deepcopy(model), backend="inductor")
            inductor_output = test_with_freeze_opt(inductor_graph, inputs, freeze_opt)
        # vLLM marks the token dimension dynamic, so the layout constraints
        # also see symbolic sizes and strides.
        for dynamic in (False, True):
            with self.subTest(dynamic=dynamic):
                reset_dynamo()
                compiled_graph = torch.compile(
                    model, backend="zentorch", dynamic=dynamic
                )
                counters.clear()
                self.assertEqual(counters["zentorch"][counter], 0)
                compiled_output = test_with_freeze_opt(
                    compiled_graph, inputs, freeze_opt
                )
                self.assertEqual(counters["zentorch"][counter], 1)
                atol, rtol = default_tolerance(self.data.get_torch_type(dtype))
                self.assertEqual(
                    inductor_output, compiled_output, atol=atol, rtol=rtol
                )

    @AddmmTestCase.hypothesis_params_addmm_itr(
        dtype_list=linear_dtypes, freeze_list=freeze_opt, time_out=60000
    )
    @torch.inference_mode()
    def test_linear_non_contiguous_input_model(self, dtype, freeze_opt):
        model = Custom_Model_Linear(
            self.data.k, self.data.n, self.data.get_torch_type(dtype)
        ).eval()
        inputs = {
            **non_contiguous_2d(self.data.x),
            **{f"{k}_3d": v for k, v in non_contiguous_3d(self.data.x3d).items()},
        }
        for name, x in inputs.items():
            with self.subTest(input=name):
                self._check_compiled(model, (x,), "zentorch_linear", dtype, freeze_opt)

    @AddmmTestCase.hypothesis_params_addmm_itr(
        dtype_list=linear_dtypes, freeze_list=freeze_opt, time_out=60000
    )
    @torch.inference_mode()
    def test_linear_transpose_in_graph_model(self, dtype, freeze_opt):
        model = Custom_Model_Linear_Transpose_In_Graph(
            self.data.m, self.data.n, self.data.get_torch_type(dtype)
        ).eval()
        for x in (self.data.x, self.data.x3d):
            with self.subTest(dim=x.dim()):
                self._check_compiled(model, (x,), "zentorch_linear", dtype, freeze_opt)

    @AddmmTestCase.hypothesis_params_addmm_itr(
        dtype_list=mm_dtypes, freeze_list=freeze_opt, time_out=60000
    )
    @torch.inference_mode()
    def test_mm_non_contiguous_input_model(self, dtype, freeze_opt):
        model = Custom_Model_MM().eval()
        for name, x in non_contiguous_2d(self.data.x).items():
            with self.subTest(input=name):
                self._check_compiled(
                    model, (x, self.data.y), "zentorch_mm", dtype, freeze_opt
                )

    @AddmmTestCase.hypothesis_params_addmm_itr(
        dtype_list=addmm_dtypes, freeze_list=freeze_opt, time_out=60000
    )
    @torch.inference_mode()
    def test_addmm_non_contiguous_input_model(self, dtype, freeze_opt):
        model = Custom_Model_Addmm().eval()
        biases = {
            "bias_2d": self.data.input,
            "bias_2d_expanded": self.data.input1d.expand(self.data.m, self.data.n),
            "bias_1d": self.data.input1d,
        }
        for name, x in non_contiguous_2d(self.data.x).items():
            for bias_name, bias in biases.items():
                with self.subTest(input=name, bias=bias_name):
                    self._check_compiled(
                        model,
                        (bias, x, self.data.y),
                        "zentorch_addmm",
                        dtype,
                        freeze_opt,
                    )

    @AddmmTestCase.hypothesis_params_addmm_itr(
        dtype_list=baddbmm_dtypes, freeze_list=freeze_opt, time_out=60000
    )
    @torch.inference_mode()
    def test_baddbmm_non_contiguous_input_model(self, dtype, freeze_opt):
        model = Custom_Model_Baddbmm().eval()
        b, m, n = self.data.input3d.shape
        biases = {
            "bias": self.data.input3d,
            "bias_expanded": self.data.input3d[:1].expand(b, m, n),
        }
        # batch1 (the activation) and batch2 are varied one at a time.
        operands = {
            f"batch1_{k}": (v, self.data.y3d)
            for k, v in non_contiguous_3d(self.data.x3d).items()
        }
        operands.update(
            {
                f"batch2_{k}": (self.data.x3d, v)
                for k, v in non_contiguous_3d(self.data.y3d).items()
            }
        )
        for name, (x, y) in operands.items():
            for bias_name, bias in biases.items():
                with self.subTest(input=name, bias=bias_name):
                    self._check_compiled(
                        model,
                        (bias, x, y),
                        "zentorch_baddbmm",
                        dtype,
                        freeze_opt,
                    )

    @AddmmTestCase.hypothesis_params_addmm_itr(dtype_list=linear_dtypes)
    @torch.inference_mode()
    def test_linear_eager_non_contiguous_input_fails_check(self, dtype):
        weight = torch.randn(self.data.n, self.data.k).type(
            self.data.get_torch_type(dtype)
        )
        for name, x in non_contiguous_2d(self.data.x).items():
            with self.subTest(input=name), self.assertRaisesRegex(
                RuntimeError, "input must be contiguous"
            ):
                torch.ops.zentorch.zentorch_linear_unary(x, weight)

    @AddmmTestCase.hypothesis_params_addmm_itr(dtype_list=baddbmm_dtypes)
    @torch.inference_mode()
    def test_baddbmm_eager_non_contiguous_input_fails_check(self, dtype):
        operands = {
            "self": self.data.input3d,
            "batch1": self.data.x3d,
            "batch2": self.data.y3d,
        }
        for operand, tensor in operands.items():
            for name, non_contiguous in non_contiguous_3d(tensor).items():
                args = dict(operands, **{operand: non_contiguous})
                with self.subTest(operand=operand, input=name), self.assertRaisesRegex(
                    RuntimeError, f"{operand} must be contiguous"
                ):
                    torch.ops.zentorch.zentorch_baddbmm(*args.values())

    def _assert_eager_non_contiguous_input_fails_check(self, x, run_op):
        for name, non_contiguous in non_contiguous_2d(x).items():
            with self.subTest(input=name), self.assertRaisesRegex(
                RuntimeError, "input must be contiguous"
            ):
                run_op(non_contiguous)

    @torch.inference_mode()
    def test_qlinear_eager_non_contiguous_input_fails_check(self):
        if not zentorch._C.is_avx512_supported():
            self.skipTest("AVX512 not supported")
        m, k, n = 8, 64, 32
        weight = torch.randint(-128, 127, (n, k), dtype=torch.int8)
        self._assert_eager_non_contiguous_input_fails_check(
            torch.randn(m, k),
            lambda x: torch.ops.zentorch.zentorch_qlinear(
                x,
                weight,
                torch.tensor([0.1]),
                torch.tensor([0], dtype=torch.int32),
                torch.ones(n),
                torch.zeros(n, dtype=torch.int32),
                None,
                None,
                None,
                torch.float32,
            ),
        )

    @torch.inference_mode()
    def test_qlinear_mul_add_eager_non_contiguous_input_fails_check(self):
        if not zentorch._C.is_avx512_supported():
            self.skipTest("AVX512 not supported")
        m, k, n = 8, 64, 32
        weight = torch.randint(-128, 127, (n, k), dtype=torch.int8)
        binary_input = torch.randn(m, n)
        self._assert_eager_non_contiguous_input_fails_check(
            torch.randn(m, k),
            lambda x: torch.ops.zentorch.zentorch_qlinear_mul_add(
                x,
                weight,
                torch.tensor([0.1]),
                torch.tensor([0], dtype=torch.int32),
                torch.ones(n),
                torch.zeros(n, dtype=torch.int32),
                binary_input,
                binary_input,
                None,
                None,
                None,
                torch.float32,
            ),
        )

    @torch.inference_mode()
    def test_dynamic_qlinear_eager_non_contiguous_input_fails_check(self):
        if not zentorch._C.is_avx512_supported():
            self.skipTest("AVX512 not supported")
        m, k, n = 8, 64, 32
        weight = torch.randint(-128, 127, (n, k), dtype=torch.int8)
        self._assert_eager_non_contiguous_input_fails_check(
            torch.randn(m, k),
            lambda x: torch.ops.zentorch.zentorch_dynamic_qlinear(
                x, weight, torch.ones(1, n), None
            ),
        )

    @torch.inference_mode()
    def test_woq_linear_eager_non_contiguous_input_fails_check(self):
        self.skip_if_bfloat16_unsupported_hardware()
        m, k, n = 8, 64, 32
        packed_weight = torch.ops.zentorch.zentorch_woq_repack_weight(
            torch.randint(-8, 7, (n, k), dtype=torch.int8)
        ).t()
        scales = torch.ones(1, n)
        add_input = torch.randn(m, n, dtype=torch.bfloat16)
        ops = {
            "woq_linear": lambda x: torch.ops.zentorch.zentorch_woq_linear(
                x, packed_weight, scales, None
            ),
            "woq_linear_add": lambda x: torch.ops.zentorch.zentorch_woq_linear_add(
                x, packed_weight, scales, None, add_input
            ),
            "woq_linear_add_add": (
                lambda x: torch.ops.zentorch.zentorch_woq_linear_add_add(
                    x, packed_weight, scales, None, add_input, add_input
                )
            ),
        }
        for op_name, run_op in ops.items():
            with self.subTest(op=op_name):
                self._assert_eager_non_contiguous_input_fails_check(
                    torch.randn(m, k, dtype=torch.bfloat16), run_op
                )

    @torch.inference_mode()
    def test_linear_gated_act_eager_non_contiguous_input_fails_check(self):
        self.skip_if_bfloat16_unsupported_hardware()
        m, k, n = 8, 64, 32
        w13 = torch.randn(2 * n, k, dtype=torch.bfloat16)
        self._assert_eager_non_contiguous_input_fails_check(
            torch.randn(m, k, dtype=torch.bfloat16),
            lambda x: torch.ops.zentorch.zentorch_linear_gated_act(
                x, w13, activation="silu"
            ),
        )


if __name__ == "__main__":
    run_tests()
