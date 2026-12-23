# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""_da8w4_prepack_patch.py: the int32 [N, K/8] DA8W4 layout and the DA8W4 and
W4A16 load-time prepack (gates, marker, counter, param rebind, reload, fused MLP
guard)."""

import os
import types
import unittest
import unittest.mock

import torch
import zentorch  # noqa: F401 - ensures zentorch native extension is loaded

from ._test_constants import VLLM_AVAILABLE

_PREPACK_OP_AVAILABLE = hasattr(
    torch.ops.zentorch, "zentorch_weight_prepack_for_s4_linear"
)
_COUNTER = "zentorch_weight_prepack_for_s4_linear"
_WOQ_COUNTER = "zentorch_weight_prepack_for_s4_linear_w4a16"
_PREPACK = "VLLM_ZENTORCH_WEIGHT_PREPACK"


def _pack_ct_weight(w_s4):
    """Pack an int8 [N, K] s4 matrix as a compressed-tensors int32 [N, K/8].

    Symmetric int4 checkpoints store each value with a bias of 8 (uint4b8).
    """
    packed = torch.zeros(w_s4.size(0), w_s4.size(1) // 8, dtype=torch.int32)
    nibbles = ((w_s4.to(torch.int32) + 8) & 0xF).reshape(w_s4.size(0), -1, 8)
    for i in range(8):
        packed |= nibbles[:, :, i] << (4 * i)
    return packed


def _kernel_and_layer(out_features=64, in_features=256, group_size=64, repacked=False):
    """A ZentorchWNA16LinearKernel bound to a compressed-tensors W4 layer.

    With ``repacked`` the layer is in the state vLLM leaves it after its DA8W4
    repack, so ``process_weights_after_loading`` returns early; that is also the
    state of a layer the fused MLP patch packed and then left to vLLM's sweep.
    Returns ``(kernel, layer, dq)`` with ``dq`` the dequantized [N, K] weight.
    """
    if not torch.ops.zentorch.zentorch_is_avx512_supported():
        raise unittest.SkipTest("AVX512 not supported")
    from zentorch.vllm._da8w4_prepack_patch import _do_patch_da8w4_prepack
    from vllm.model_executor.kernels.linear.mixed_precision.zentorch import (
        ZentorchWNA16LinearKernel,
    )
    from vllm.scalar_type import scalar_types

    _do_patch_da8w4_prepack()
    kernel = object.__new__(ZentorchWNA16LinearKernel)
    kernel.config = types.SimpleNamespace(
        weight_type=scalar_types.uint4b8,
        zero_points=False,
        act_type=torch.bfloat16,
        group_size=group_size,
        partition_weight_shape=(in_features, out_features),
    )
    kernel.w_q_name = "weight_packed"
    kernel.w_s_name = "weight_scale"
    kernel.w_zp_name = None

    gen = torch.Generator().manual_seed(21)
    w_s4 = torch.randint(
        -8, 8, (out_features, in_features), dtype=torch.int8, generator=gen
    )
    scale = (
        torch.rand(out_features, in_features // group_size, generator=gen) * 0.02
        + 0.01
    ).to(torch.bfloat16)
    layer = torch.nn.Module()
    if repacked:
        layer._zentorch_processed_weights = True
        layer._zentorch_da8w4 = True
        layer._zentorch_da8w4_packed = torch.ops.zentorch.zentorch_woq_repack_weight(
            w_s4
        )
        layer._zentorch_da8w4_scale = scale.t().contiguous()
    else:
        layer.weight_packed = torch.nn.Parameter(
            _pack_ct_weight(w_s4), requires_grad=False
        )
        layer.weight_packed.input_dim = 1
        layer.weight_packed.packed_dim = 1
        layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    dq = (
        w_s4.float().reshape(out_features, in_features // group_size, group_size)
        * scale.float().unsqueeze(2)
    ).reshape(out_features, in_features)
    return kernel, layer, dq


def _process(kernel, layer, prepack="1", w4a8="1"):
    # VLLM_RELOAD_MODE=direct turns the prepack off.
    env = {_PREPACK: prepack, "VLLM_CPU_INT4_W4A8": w4a8, "VLLM_RELOAD_MODE": "layerwise"}
    with unittest.mock.patch.dict(os.environ, env):
        kernel.process_weights_after_loading(layer)


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
@unittest.skipUnless(_PREPACK_OP_AVAILABLE, "s4 prepack op not registered")
class TestDa8w4PrepackPatch(unittest.TestCase):
    def test_da8w4_keeps_int32(self):
        kernel, layer, dq = _kernel_and_layer()
        x = torch.randn(4, 256, dtype=torch.bfloat16)
        # Prepack off: the plain int32 weight reaches vLLM's stock apply_weights.
        _process(kernel, layer, prepack="0")
        self.assertTrue(layer._zentorch_da8w4)
        self.assertFalse(getattr(layer, "_zentorch_weight_prepacked", False))
        self.assertEqual(layer._zentorch_da8w4_packed.dtype, torch.int32)
        self.assertEqual(tuple(layer._zentorch_da8w4_packed.shape), (64, 256 // 8))
        self.assertTrue(layer._zentorch_da8w4_packed.is_contiguous())

        out = kernel.apply_weights(layer, x, None)
        xf = x.float()
        s = xf.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
        ref = (torch.clamp(torch.round(xf / s), -128, 127) * s) @ dq.t()
        torch.testing.assert_close(out.float(), ref, atol=5e-2, rtol=5e-2)

    def test_w4a16_keeps_transposed_view(self):
        """With prepack off, the W4A16 path and its [K/8, N] view stay vLLM's."""
        kernel, layer, dq = _kernel_and_layer()
        x = torch.randn(4, 256, dtype=torch.bfloat16)
        _process(kernel, layer, prepack="0", w4a8="0")
        # The original returns early for a processed layer.
        _process(kernel, layer, prepack="0", w4a8="0")
        self.assertFalse(getattr(layer, "_zentorch_weight_prepacked", False))
        self.assertFalse(getattr(layer, "_zentorch_da8w4", False))
        self.assertEqual(layer._zentorch_woq_packed.dtype, torch.int32)
        self.assertEqual(tuple(layer._zentorch_woq_packed.shape), (256 // 8, 64))

        out = kernel.apply_weights(layer, x, None)
        ref = x.float() @ dq.t()
        torch.testing.assert_close(out.float(), ref, atol=5e-2, rtol=5e-2)

    def test_w4a16_prepack_on_and_off(self):
        """A symmetric W4A16 layer is prepacked; the result matches the plain one.

        N=1 (e.g. a one-label score head) is the case where the [K/8, N] view
        counts as contiguous.
        """
        from zentorch._utils import counters

        x = torch.randn(4, 256, dtype=torch.bfloat16)
        keepalive = []
        for n in (64, 1):
            with self.subTest(n=n):
                results = []
                for prepack, prepacked in (("1", 1), ("0", 0)):
                    counters.clear()
                    kernel, layer, dq = _kernel_and_layer(out_features=n)
                    _process(kernel, layer, prepack=prepack, w4a8="0")
                    packed = layer._zentorch_woq_packed
                    keepalive.append(packed)
                    self.assertEqual(
                        bool(getattr(layer, "_zentorch_weight_prepacked", False)),
                        bool(prepacked),
                        msg=prepack,
                    )
                    self.assertEqual(counters["zentorch"][_WOQ_COUNTER], prepacked)
                    # Same [K/8, N] view as vLLM's, backed by the loaded param.
                    self.assertEqual(tuple(packed.shape), (256 // 8, n))
                    self.assertEqual(packed.stride(), (1, 256 // 8))
                    # vLLM 0.33 empties the loaded param instead.
                    if layer.weight_packed.numel() != 0:
                        self.assertEqual(
                            layer.weight_packed.data_ptr(), packed.data_ptr()
                        )
                    results.append(kernel.apply_weights(layer, x, None))
                torch.testing.assert_close(
                    results[0], results[1], atol=1e-2, rtol=1e-2
                )
                torch.testing.assert_close(
                    results[0].float(), x.float() @ dq.t(), atol=5e-2, rtol=5e-2
                )

    def test_w4a16_asymmetric_layer_is_not_prepacked(self):
        """The prepack is symmetric only: a layer with zero points stays plain."""
        from zentorch._utils import counters

        kernel, layer, _ = _kernel_and_layer()
        _process(kernel, layer, prepack="0", w4a8="0")
        layer._zentorch_woq_zero_point = torch.zeros(4, 64, dtype=torch.int8)
        counters.clear()
        _process(kernel, layer, w4a8="0")
        self.assertFalse(getattr(layer, "_zentorch_weight_prepacked", False))
        self.assertEqual(counters["zentorch"][_WOQ_COUNTER], 0)

    def test_w4a16_non_bf16_activation_is_not_prepacked(self):
        """The prepack is for a bf16 activation: a float32 layer stays plain."""
        from zentorch._utils import counters

        kernel, layer, _ = _kernel_and_layer()
        kernel.config.act_type = torch.float32
        counters.clear()
        _process(kernel, layer, w4a8="0")
        self.assertFalse(getattr(layer, "_zentorch_weight_prepacked", False))
        self.assertEqual(counters["zentorch"][_WOQ_COUNTER], 0)

    def test_w4a16_group_size_not_multiple_of_4_is_not_prepacked(self):
        """vLLM accepts any divisor of K; the prepack op needs K or a multiple of 4."""
        from zentorch._utils import counters

        kernel, layer, _ = _kernel_and_layer(group_size=2)
        counters.clear()
        _process(kernel, layer, w4a8="0")
        self.assertFalse(getattr(layer, "_zentorch_weight_prepacked", False))
        self.assertEqual(counters["zentorch"][_WOQ_COUNTER], 0)

    def test_w4a16_layerwise_reload_of_prepacked_layer_raises(self):
        kernel, layer, _ = _kernel_and_layer()
        _process(kernel, layer, w4a8="0")
        self.assertTrue(layer._zentorch_weight_prepacked)
        with unittest.mock.patch(
            "zentorch.vllm._da8w4_prepack_patch.layer_is_reloading",
            return_value=True,
        ), self.assertRaisesRegex(RuntimeError, "Layerwise reload is not supported"):
            _process(kernel, layer, w4a8="0")

    def test_prepack_on_and_off(self):
        from zentorch._utils import counters

        x = torch.randn(
            4, 128, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(1)
        )
        # Weight cache is keyed on the data pointer, so keep weights alive.
        keepalive = []
        results = []
        for prepack, prepacked in (("1", 1), ("0", 0)):
            counters.clear()
            kernel, layer, _ = _kernel_and_layer(64, 128, 32, repacked=True)
            _process(kernel, layer, prepack=prepack)
            results.append(kernel.apply_weights(layer, x, None))
            keepalive.append(layer._zentorch_da8w4_packed)
            self.assertEqual(
                bool(getattr(layer, "_zentorch_weight_prepacked", False)),
                bool(prepacked),
                msg=prepack,
            )
            self.assertEqual(counters["zentorch"][_COUNTER], prepacked, msg=prepack)
            # The blocked weight keeps the packed shape.
            self.assertEqual(tuple(layer._zentorch_da8w4_packed.shape), (64, 128 // 8))

        # Blocking only reorders bytes, so both paths agree exactly.
        torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)

    def test_prepacked_non_contiguous_input(self):
        """A non-contiguous x (eager mode) gives the same result as a contiguous one."""
        kernel, layer, _ = _kernel_and_layer(64, 128, 32, repacked=True)
        _process(kernel, layer)
        self.assertTrue(layer._zentorch_weight_prepacked)
        x_t = torch.randn(
            128, 4, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(1)
        ).t()
        self.assertFalse(x_t.is_contiguous())
        torch.testing.assert_close(
            kernel.apply_weights(layer, x_t, None),
            kernel.apply_weights(layer, x_t.contiguous(), None),
            atol=0,
            rtol=0,
        )

    def test_prepack_rebinds_loaded_param(self):
        """The prepacked weight replaces the loaded param's storage (no second copy)."""
        kernel, layer, _ = _kernel_and_layer()
        _process(kernel, layer)
        self.assertTrue(layer._zentorch_weight_prepacked)
        if layer.weight_packed.numel() == 0:
            self.skipTest("this vLLM empties the loaded param instead")
        self.assertEqual(
            layer.weight_packed.data_ptr(), layer._zentorch_da8w4_packed.data_ptr()
        )

    def test_per_channel_scale_prepacks(self):
        """One group over K (scale [1, N]) is a valid group size."""
        kernel, layer, _ = _kernel_and_layer(64, 128, 128, repacked=True)
        _process(kernel, layer)
        self.assertTrue(layer._zentorch_weight_prepacked)

    def test_second_process_call_does_not_prepack_twice(self):
        from zentorch._utils import counters

        kernel, layer, _ = _kernel_and_layer(64, 128, 32, repacked=True)
        counters.clear()
        _process(kernel, layer)
        _process(kernel, layer)
        self.assertEqual(counters["zentorch"][_COUNTER], 1)

    def test_vllm_prepacked_layer_is_left_alone(self):
        """A layer vLLM already prepacked (vllm#57873) is not prepacked again."""
        from zentorch._utils import counters

        kernel, layer, _ = _kernel_and_layer(64, 128, 32, repacked=True)
        packed = layer._zentorch_da8w4_packed
        layer._zentorch_weight_prepacked = True
        counters.clear()
        _process(kernel, layer)
        self.assertIs(layer._zentorch_da8w4_packed, packed)
        self.assertEqual(counters["zentorch"][_COUNTER], 0)

    def test_non_da8w4_layer_is_left_alone(self):
        from zentorch._utils import counters

        kernel, layer, _ = _kernel_and_layer(64, 128, 32, repacked=True)
        layer._zentorch_da8w4 = False
        counters.clear()
        _process(kernel, layer)
        self.assertFalse(getattr(layer, "_zentorch_weight_prepacked", False))
        self.assertEqual(counters["zentorch"][_COUNTER], 0)

    def test_direct_reload_mode_skips_prepack(self):
        """VLLM_RELOAD_MODE=direct reruns process on checkpoint bytes, so no prepack."""
        from zentorch._utils import counters

        try:
            import vllm.model_executor.model_loader.reload.direct  # noqa: F401
        except ImportError:
            self.skipTest("this vLLM has no direct reload")
        kernel, layer, _ = _kernel_and_layer(64, 128, 32, repacked=True)
        counters.clear()
        with unittest.mock.patch(
            "vllm.model_executor.model_loader.reload.direct.direct_reload_enabled",
            return_value=True,
        ):
            _process(kernel, layer)
        self.assertFalse(getattr(layer, "_zentorch_weight_prepacked", False))
        self.assertEqual(counters["zentorch"][_COUNTER], 0)

    def test_layerwise_reload_of_prepacked_layer_raises(self):
        kernel, layer, _ = _kernel_and_layer(64, 128, 32, repacked=True)
        _process(kernel, layer)
        self.assertTrue(layer._zentorch_weight_prepacked)
        with unittest.mock.patch(
            "zentorch.vllm._da8w4_prepack_patch.layer_is_reloading",
            return_value=True,
        ), self.assertRaisesRegex(RuntimeError, "Layerwise reload is not supported"):
            _process(kernel, layer)

    def test_int8_weight_is_not_prepacked(self):
        """Without the s4 layout patch the weight is int8 [N, K/2]: skip, do not raise."""
        from zentorch._utils import counters

        kernel, layer, _ = _kernel_and_layer(64, 128, 32, repacked=True)
        packed_int8 = layer._zentorch_da8w4_packed.view(torch.int8)
        layer._zentorch_da8w4_packed = packed_int8
        counters.clear()
        _process(kernel, layer)
        self.assertFalse(getattr(layer, "_zentorch_weight_prepacked", False))
        self.assertIs(layer._zentorch_da8w4_packed, packed_int8)
        self.assertEqual(counters["zentorch"][_COUNTER], 0)

    def test_fused_mlp_skips_prepacked_layer(self):
        """The fused MLP reads plain weights, so it passes on a prepacked one."""
        from zentorch.vllm._fused_mlp_patch import _unwrap_proj_weight

        da8w4 = torch.nn.Module()
        da8w4.scheme = types.SimpleNamespace(num_bits=4)
        da8w4._zentorch_da8w4 = True
        da8w4._zentorch_da8w4_packed = torch.zeros(8, 2, dtype=torch.int32)
        da8w4._zentorch_da8w4_scale = torch.ones(2, 8, dtype=torch.bfloat16)
        da8w8 = torch.nn.Module()
        da8w8.scheme = types.SimpleNamespace(num_bits=8)
        da8w8.weight = torch.nn.Parameter(
            torch.zeros(8, 16, dtype=torch.int8), requires_grad=False
        )
        da8w8.weight_scale = torch.nn.Parameter(
            torch.ones(8, 1, dtype=torch.float32), requires_grad=False
        )
        for name, layer in (("DA8W4", da8w4), ("DA8W8", da8w8)):
            with self.subTest(regime=name):
                self.assertNotEqual(_unwrap_proj_weight(layer), (None, None))
                layer._zentorch_weight_prepacked = True
                self.assertEqual(_unwrap_proj_weight(layer), (None, None))


if __name__ == "__main__":
    unittest.main()
