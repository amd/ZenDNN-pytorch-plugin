# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""DA8W8 load-time weight prepack: env opt-out, marker, and counter."""

import os
import types
import unittest
import unittest.mock

import torch
import zentorch  # noqa: F401 - ensures zentorch native extension is loaded

from ._test_constants import VLLM_AVAILABLE

_PREPACK_OP_AVAILABLE = hasattr(
    torch.ops.zentorch, "zentorch_weight_prepack_for_dynamic_qlinear"
)
# The op is registered in both library modes; zentorch._C is not.
_AVX512_SUPPORTED = torch.ops.zentorch.zentorch_is_avx512_supported()


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
@unittest.skipUnless(_AVX512_SUPPORTED, "AVX512 not supported")
class TestDa8w8PrepackPatch(unittest.TestCase):
    """process + apply with the prepack env unset, on, and off."""

    @staticmethod
    def _kernel_and_layer(out_features, in_features):
        """A kernel bound to a layer, skipping the platform asserts in __init__."""
        from zentorch.vllm._da8w8_prepack_patch import _do_patch_da8w8_prepack
        from vllm.model_executor.kernels.linear.scaled_mm.zentorch import (
            ZentorchInt8ScaledMMLinearKernel,
        )

        _do_patch_da8w8_prepack()
        kernel = object.__new__(ZentorchInt8ScaledMMLinearKernel)
        kernel.config = types.SimpleNamespace(
            is_static_input_scheme=False, input_symmetric=True, is_channelwise=True
        )
        kernel.layer_param_names = ("weight", "weight_scale", None, None, None)

        gen = torch.Generator().manual_seed(1234)
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            torch.randint(
                -8, 8, (out_features, in_features), dtype=torch.int8, generator=gen
            ).contiguous(),
            requires_grad=False,
        )
        layer.weight_scale = torch.nn.Parameter(
            torch.rand(
                out_features, 1, dtype=torch.bfloat16, generator=gen
            ) * 0.02 + 0.01,
            requires_grad=False,
        )
        return kernel, layer

    @unittest.skipUnless(_PREPACK_OP_AVAILABLE, "prepack op not registered")
    def test_prepack_on_and_off(self):
        from zentorch._utils import counters

        out_features, in_features, batch = 64, 128, 4
        gen = torch.Generator().manual_seed(1234)
        x = torch.randn(batch, in_features, dtype=torch.bfloat16, generator=gen)

        # Weight cache is keyed on the data pointer, so keep weights alive.
        keepalive = []
        results = []
        pre = "VLLM_ZENTORCH_WEIGHT_PREPACK"
        # None leaves the variable unset: the default-on path users get. vLLM
        # parses the value as bool(int(...)), so "2" is on, as for bf16 prepack.
        cases = ((None, 1), ("1", 1), ("2", 1), ("0", 0))
        for value, prepacked in cases:
            counters.clear()
            kernel, layer = self._kernel_and_layer(out_features, in_features)
            with unittest.mock.patch.dict(os.environ):
                if value is None:
                    os.environ.pop(pre, None)
                else:
                    os.environ[pre] = value
                kernel.process_weights_after_loading(layer)
                results.append(kernel.apply_weights(layer, x, None))
            keepalive.append(layer.weight)
            self.assertEqual(
                bool(getattr(layer, "_zentorch_weight_prepacked", False)),
                bool(prepacked),
                msg=f"{pre}={value}",
            )
            self.assertEqual(
                counters["zentorch"]["zentorch_weight_prepack_for_dynamic_qlinear"],
                prepacked,
                msg=f"{pre}={value}",
            )

        # Blocking only reorders bytes, so every path agrees exactly.
        for other in results[1:]:
            torch.testing.assert_close(results[0], other, atol=0, rtol=0)

    def test_reload_of_prepacked_layer_is_rejected(self):
        from vllm.model_executor.kernels.linear.scaled_mm.zentorch import (
            ZentorchInt8ScaledMMLinearKernel,
        )
        from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO
        from vllm.model_executor.model_loader.reload.types import LayerReloadingInfo

        from zentorch.vllm._da8w8_prepack_patch import _do_patch_da8w8_prepack

        _do_patch_da8w8_prepack()
        kernel = object.__new__(ZentorchInt8ScaledMMLinearKernel)
        kernel.layer_param_names = ("weight", "weight_scale", None, None, None)
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            torch.zeros(4, 8, dtype=torch.int8), requires_grad=False
        )
        layer._zentorch_weight_prepacked = True
        LAYERWISE_INFO[layer] = LayerReloadingInfo(
            restore_metadata=({}, {}),
            restore_device=torch.device("cpu"),
            kernel_tensors=({"weight": layer.weight}, {}),
        )
        try:
            with self.assertRaisesRegex(RuntimeError, "VLLM_ZENTORCH_WEIGHT_PREPACK=0"):
                kernel.process_weights_after_loading(layer)
        finally:
            LAYERWISE_INFO.pop(layer, None)


if __name__ == "__main__":
    unittest.main()
