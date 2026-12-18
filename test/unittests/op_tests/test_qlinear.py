# ******************************************************************************
# Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import os
import subprocess
import textwrap
import unittest
import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: 402
    QLinearTestCase,
    DataTypes,
    has_zentorch,
    zentorch,
    run_tests,
    qlinear_dtypes,
    input_dim_opt,
    q_weight_list_opt,
    bias_opt,
    q_granularity_opt,
    q_zero_points_dtype_opt,
    q_linear_dtype_opt,
    get_comp_zero_points,
    _clear_weight_cache,
)
from quant_utils import qdq_linear  # noqa: 402


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
class Test_Qlinear(QLinearTestCase):

    def get_and_compare_qlinear_output(
        self,
        ref_output,
        input,
        weight,
        input_scales,
        input_zero_points,
        weight_scales,
        weight_zero_points,
        bias=None,
        output_scales=None,
        output_zero_points=None,
        output_dtype=None,
    ):
        zen_output = torch.ops.zentorch.zentorch_qlinear(
            input,
            weight,
            input_scales,
            input_zero_points,
            weight_scales,
            weight_zero_points,
            bias=bias,
            output_scales=output_scales,
            output_zero_points=output_zero_points,
            output_dtype=output_dtype,
        )
        self.assertEqual(ref_output, zen_output, atol=1e-2, rtol=1e-2)

        if input_zero_points is not None or weight_zero_points is not None:
            return

        prepacked_weight = (
            torch.ops.zentorch.zentorch_weight_prepack_for_dynamic_qlinear(
                weight, input_zero_points is not None, per_token_src_scale=False
            )
        )
        zen_output_prepacked = torch.ops.zentorch.zentorch_qlinear(
            input,
            prepacked_weight,
            input_scales,
            input_zero_points,
            weight_scales,
            weight_zero_points,
            bias=bias,
            output_scales=output_scales,
            output_zero_points=output_zero_points,
            output_dtype=output_dtype,
            is_weight_prepacked=True,
        )
        self.assertEqual(ref_output, zen_output_prepacked, atol=1e-2, rtol=1e-2)

    @QLinearTestCase.hypothesis_params_qlinear_itr(
        input_dim_opt_list=input_dim_opt,
        q_weight_list_opt_list=q_weight_list_opt,
        bias_opt_list=bias_opt,
        q_granularity_opt_list=q_granularity_opt,
        q_zero_points_dtype_opt_list=q_zero_points_dtype_opt,
        q_linear_dtype_opt_list=q_linear_dtype_opt,
        dtype_list=qlinear_dtypes,
    )
    @torch.inference_mode()
    def test_qlinear_unsupported_hardware(self):
        if zentorch._C.is_avx512_supported():
            self.skipTest(
                "Skipping hardware test, as AVX512 instructions are supported."
            )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][2],
                self.data.y_int8[0],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"]["uint8"]
                ),
                self.data.y_scales["per_channel"],
                get_comp_zero_points(self.data.y_zero_points["per_channel"]),
                bias=self.data.bias_for_qlinear[0],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][2].dtype,
            )
        self.assertTrue(
            "Zentorch's INT8 kernels require the CPU to support AVX512 instructions."
            in str(context.exception)
        )

    def test_qlinear_rejected_call_raises(self):
        """ZenDNN rejects an AOCL-DLP prepacked weight (algo 1) for an int8
        input with a zero point; the op must raise. The algo is read once per
        process, hence the subprocess, and ZenDNN makes that check only with
        its diagnostics on."""
        if not torch.ops.zentorch.zentorch_is_avx512_supported():
            self.skipTest("INT8 qlinear kernels require AVX512")
        script = textwrap.dedent(
            """
            import torch
            import zentorch  # noqa: F401

            gen = torch.Generator().manual_seed(5)
            x = torch.randint(-128, 128, (4, 64), dtype=torch.int8, generator=gen)
            w = torch.randint(-127, 128, (32, 64), dtype=torch.int8, generator=gen)
            ops = torch.ops.zentorch
            w = ops.zentorch_weight_prepack_for_dynamic_qlinear(
                w, True, per_token_src_scale=False
            )
            ops.zentorch_qlinear(
                x, w, torch.tensor([0.05]), torch.tensor([3], dtype=torch.int32),
                torch.rand(32, generator=gen) * 0.01 + 0.001,
                None, None, None, None, torch.float32, is_weight_prepacked=True,
            )
            """
        )
        env = dict(
            os.environ,
            ZENDNNL_MATMUL_ALGO="1",
            USE_ZENDNN_MATMUL_DIRECT="1",
            ZENDNNL_DIAGNOSTICS_ENABLE="1",
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertNotEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("matmul_direct failed", proc.stderr)

    @QLinearTestCase.hypothesis_params_qlinear_itr(
        input_dim_opt_list=input_dim_opt,
        q_weight_list_opt_list=q_weight_list_opt,
        bias_opt_list=bias_opt,
        q_granularity_opt_list=q_granularity_opt,
        q_zero_points_dtype_opt_list=q_zero_points_dtype_opt,
        q_linear_dtype_opt_list=q_linear_dtype_opt,
        dtype_list=qlinear_dtypes,
    )
    @torch.inference_mode()
    def test_qlinear_incorrect_dtypes(
        self,
        dtype,
        input_dim,
        q_weight_idx,
        bias_opt_idx,
        q_granularity_val,
        q_zero_points_dtype,
    ):

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim].to(
                    torch.float16
                ),  # unsupported dtype
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val],
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "unsupported dtype for input tensor, only "
            "float32/bfloat16/uint8/int8 is supported" in str(context.exception)
        )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y,  # unsupported dtype
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val],
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "unsupported dtype for weight tensor, only int8 is supported"
            in str(context.exception)
        )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val],
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.input1d.to(torch.float16),  # unsupported dtype
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "unsupported dtype for bias tensor, only float32 or bfloat16 "
            "is supported" in str(context.exception)
        )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"].to(torch.float16),
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val],
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue("unsupported dtype for input_scales" in str(context.exception))

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                self.data.x_zero_points["per_tensor"]["float32"]["uint8"].to(
                    torch.float
                ),
                self.data.y_scales[q_granularity_val],
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "unsupported dtype for input_zero_points" in str(context.exception)
        )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val].to(torch.float16),
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue("unsupported dtype for weight_scales" in str(context.exception))

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val],
                self.data.y_zero_points[q_granularity_val].to(torch.float),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "unsupported dtype for weight_zero_points" in str(context.exception)
        )

    @QLinearTestCase.hypothesis_params_qlinear_itr(
        input_dim_opt_list=input_dim_opt,
        q_weight_list_opt_list=q_weight_list_opt,
        bias_opt_list=bias_opt,
        q_granularity_opt_list=q_granularity_opt,
        q_zero_points_dtype_opt_list=q_zero_points_dtype_opt,
        q_linear_dtype_opt_list=q_linear_dtype_opt,
        dtype_list=qlinear_dtypes,
    )
    @torch.inference_mode()
    def test_qlinear_incorrect_sizes(
        self,
        dtype,
        input_dim,
        q_weight_idx,
        bias_opt_idx,
        q_granularity_val,
        q_zero_points_dtype,
    ):

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x1[0],  # incorrect size
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val],
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "shapes incompatible for matrix multiplication" in str(context.exception)
        )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y1[0].to(torch.int8),  # incorrect size
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val],
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "shapes incompatible for matrix multiplication" in str(context.exception)
        )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x3d,  # unsupported dims
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val],
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "unsupported dims for input_scales "
            "with respect to input tensor" in str(context.exception)
        )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(self.data.y3d),  # unsupported dims
                self.data.y_scales[q_granularity_val],
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "only scalar and 1-d input_zero_points are supported"
            in str(context.exception)
        )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y3d,  # unsupported dims
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "unsupported dims for weight_scales "
            "with respect to weight tensor" in str(context.exception)
        )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val],
                get_comp_zero_points(self.data.y3d),  # unsupported dims
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "only scalar and 1-d weight_zero_points are supported"
            in str(context.exception)
        )

        # Skip qlinear test for n=1 because when self.data.y_scales["per_channel"].numel() == 1,
        # it refers to per-tensor input scales, which is a valid configuration, and thus we skip
        # this test for this valid scenario.
        if self.data.y_scales["per_channel"].numel() != 1:
            with self.assertRaises(RuntimeError) as context:
                torch.ops.zentorch.zentorch_qlinear(
                    self.data.x_for_qlinear["float32"][input_dim],
                    self.data.y_int8[q_weight_idx],
                    self.data.y_scales[
                        "per_channel"
                    ],  # per-channel scales not supported
                    get_comp_zero_points(
                        self.data.x_zero_points["per_tensor"]["float32"][
                            q_zero_points_dtype
                        ]
                    ),
                    self.data.y_scales[q_granularity_val],
                    get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                    bias=self.data.bias_for_qlinear[bias_opt_idx],
                    output_scales=None,
                    output_zero_points=None,
                    output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
                )
            self.assertTrue(
                "unsupported number of elements for input_scales "
                "with respect to input tensor" in str(context.exception)
            )

        # Skip qlinear test for n=1 because when self.data.y_zero_points["per_channel"].numel() == 1,
        # it refers to per-tensor input zero points, which is also a valid configuration, and therefore
        #  we skip this test for this valid scenario.
        if self.data.y_zero_points["per_channel"].numel() != 1:
            with self.assertRaises(RuntimeError) as context:
                torch.ops.zentorch.zentorch_qlinear(
                    self.data.x_for_qlinear["float32"][input_dim],
                    self.data.y_int8[q_weight_idx],
                    self.data.x_scales["per_tensor"],
                    self.data.y_zero_points["per_channel"].to(
                        torch.int32
                    ),  # wrong num of zero points
                    self.data.y_scales[q_granularity_val],
                    get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                    bias=self.data.bias_for_qlinear[bias_opt_idx],
                    output_scales=None,
                    output_zero_points=None,
                    output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
                )
            self.assertTrue(
                "only supporting per-tensor quantization for input"
                in str(context.exception)
            )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.wrong_scales_per_channel,  # incorrect number of elements
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "unsupported number of elements for weight_scales "
            "with respect to weight tensor" in str(context.exception)
        )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val],
                self.data.wrong_zero_points_per_channel.to(
                    torch.int32
                ),  # incorrect number of elements
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "only supporting per-tensor and per-channel quantization for weight"
            in str(context.exception)
        )

        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear["float32"][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"]["float32"][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val],
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.input3d,  # unsupported dims for bias,
                output_scales=None,
                output_zero_points=None,
                output_dtype=self.data.x_for_qlinear["float32"][input_dim].dtype,
            )
        self.assertTrue(
            "unsupported dimensions for input/bias/self" in str(context.exception)
        )

    @QLinearTestCase.hypothesis_params_qlinear_itr(
        input_dim_opt_list=input_dim_opt,
        q_weight_list_opt_list=q_weight_list_opt,
        bias_opt_list=bias_opt,
        q_granularity_opt_list=q_granularity_opt,
        q_zero_points_dtype_opt_list=q_zero_points_dtype_opt,
        q_linear_dtype_opt_list=q_linear_dtype_opt,
        dtype_list=qlinear_dtypes,
    )
    @torch.inference_mode()
    def test_qlinear_output_dtype_support(
        self,
        dtype,
        input_dim,
        q_weight_idx,
        bias_opt_idx,
        q_granularity_val,
        q_zero_points_dtype,
        input_dtype,
    ):
        with self.assertRaises(RuntimeError) as context:
            torch.ops.zentorch.zentorch_qlinear(
                self.data.x_for_qlinear[input_dtype][input_dim],
                self.data.y_int8[q_weight_idx],
                self.data.x_scales["per_tensor"],
                get_comp_zero_points(
                    self.data.x_zero_points["per_tensor"][input_dtype][
                        q_zero_points_dtype
                    ]
                ),
                self.data.y_scales[q_granularity_val],
                get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
                bias=self.data.bias_for_qlinear[bias_opt_idx],
                output_scales=None,
                output_zero_points=None,
                output_dtype=torch.float16,  # unsupported output dtype
            )
        self.assertTrue(
            "output_dtype received is not yet supported, only "
            "float32/bfloat16/uint8/int8 is supported" in str(context.exception)
        )

    @QLinearTestCase.hypothesis_params_qlinear_itr(
        input_dim_opt_list=input_dim_opt,
        q_weight_list_opt_list=q_weight_list_opt,
        bias_opt_list=bias_opt,
        q_granularity_opt_list=q_granularity_opt,
        q_zero_points_dtype_opt_list=q_zero_points_dtype_opt,
        q_linear_dtype_opt_list=q_linear_dtype_opt,
        dtype_list=qlinear_dtypes,
        q_linear_output_dtype_opt_list=q_linear_dtype_opt,
    )
    @torch.inference_mode()
    def test_qlinear_accuracy(
        self,
        dtype,
        input_dim,
        q_weight_idx,
        bias_opt_idx,
        q_granularity_val,
        q_zero_points_dtype,
        input_dtype,
        output_dtype,
    ):
        self.skip_if_does_not_support_arg_combination_for_qlinear(
            bias_opt_idx, input_dtype, output_dtype
        )

        actual_output_dtype = DataTypes.get_torch_type(output_dtype)

        # simulated qlinear
        qdq_linear_output = qdq_linear(
            self.data.x_for_qlinear[input_dtype][input_dim],
            self.data.y_int8[q_weight_idx],
            self.data.bias_for_qlinear[bias_opt_idx],
            self.data.x_scales["per_tensor"],
            self.data.x_zero_points["per_tensor"][input_dtype][q_zero_points_dtype],
            self.data.y_scales[q_granularity_val],
            self.data.y_zero_points[q_granularity_val],
            None,
            actual_output_dtype,
            self.data.output_scales["per_tensor"][output_dtype]["positive_scales"],
            self.data.output_zero_points["per_tensor"][output_dtype],
        )
        # zentorch qlinear: only pass output_zero_points for uint8 (asymmetric)
        if output_dtype == "uint8":
            output_zero_points = get_comp_zero_points(
                self.data.output_zero_points["per_tensor"][output_dtype]
            )
        else:
            output_zero_points = None
        # bf16 qlinear comparsion requires slightly higher tolerance as compared to fp32
        self.get_and_compare_qlinear_output(
            qdq_linear_output,
            self.data.x_for_qlinear[input_dtype][input_dim],
            self.data.y_int8[q_weight_idx],
            self.data.x_scales["per_tensor"],
            get_comp_zero_points(
                self.data.x_zero_points["per_tensor"][input_dtype][q_zero_points_dtype]
            ),
            self.data.y_scales[q_granularity_val],
            get_comp_zero_points(self.data.y_zero_points[q_granularity_val]),
            bias=self.data.bias_for_qlinear[bias_opt_idx],
            output_scales=self.data.output_scales["per_tensor"][output_dtype][
                "positive_scales"
            ],
            output_zero_points=output_zero_points,
            output_dtype=actual_output_dtype,
        )

    @QLinearTestCase.hypothesis_params_qlinear_itr(
        input_dim_opt_list=input_dim_opt,
        q_weight_list_opt_list=q_weight_list_opt,
        bias_opt_list=bias_opt,
        q_granularity_opt_list=q_granularity_opt,
        q_zero_points_dtype_opt_list=q_zero_points_dtype_opt,
        q_linear_dtype_opt_list=q_linear_dtype_opt,
        dtype_list=qlinear_dtypes,
        q_linear_output_dtype_opt_list=q_linear_dtype_opt,
    )
    @torch.inference_mode()
    def test_qlinear_square_weight_accuracy(
        self,
        dtype,
        input_dim,
        q_weight_idx,
        bias_opt_idx,
        q_granularity_val,
        q_zero_points_dtype,
        input_dtype,
        output_dtype,
    ):
        # A square weight has the same shape as its transpose, so only the
        # values show whether input @ weight^T was computed.
        self.skip_if_does_not_support_arg_combination_for_qlinear(
            bias_opt_idx, input_dtype, output_dtype
        )

        actual_output_dtype = DataTypes.get_torch_type(output_dtype)
        weight = self.data.y_int8_square[0]
        bias = self.data.bias_for_qlinear_square[bias_opt_idx]
        if output_dtype == "uint8":
            output_zero_points = get_comp_zero_points(
                self.data.output_zero_points["per_tensor"][output_dtype]
            )
        else:
            output_zero_points = None

        qdq_linear_output = qdq_linear(
            self.data.x_for_qlinear[input_dtype][input_dim],
            weight,
            bias,
            self.data.x_scales["per_tensor"],
            self.data.x_zero_points["per_tensor"][input_dtype][q_zero_points_dtype],
            self.data.y_scales_square[q_granularity_val],
            self.data.y_zero_points_square[q_granularity_val],
            None,
            actual_output_dtype,
            self.data.output_scales["per_tensor"][output_dtype]["positive_scales"],
            self.data.output_zero_points["per_tensor"][output_dtype],
        )
        layouts = {
            "row_major": weight,
            "column_major": weight.t().contiguous().t(),
        }
        for layout, layout_weight in layouts.items():
            with self.subTest(layout=layout):
                # ZenDNN caches weights by data pointer.
                _clear_weight_cache()
                self.get_and_compare_qlinear_output(
                    qdq_linear_output,
                    self.data.x_for_qlinear[input_dtype][input_dim],
                    layout_weight,
                    self.data.x_scales["per_tensor"],
                    get_comp_zero_points(
                        self.data.x_zero_points["per_tensor"][input_dtype][
                            q_zero_points_dtype
                        ]
                    ),
                    self.data.y_scales_square[q_granularity_val],
                    get_comp_zero_points(
                        self.data.y_zero_points_square[q_granularity_val]
                    ),
                    bias=bias,
                    output_scales=self.data.output_scales["per_tensor"][
                        output_dtype
                    ]["positive_scales"],
                    output_zero_points=output_zero_points,
                    output_dtype=actual_output_dtype,
                )


if __name__ == "__main__":
    run_tests()
