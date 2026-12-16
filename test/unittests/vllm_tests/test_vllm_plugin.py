# ******************************************************************************
# Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Runtime, registration, wiring, and platform tests for zentorch.vllm."""

import sys
import types
import unittest
import unittest.mock

import torch

from ._test_constants import VLLM_AVAILABLE, vllm
from ._test_utils import load_source_vllm_module


EXPECTED_PATCHES = [
    "Int8MoE",
    "FusedMLP",
    "CPUSdpa",
    "DecoderPrefillSdpa",
    "GatedDeltaNet",
    "CPUSamplingWarmup",
    "Da8w8Prepack",
    "Da8w4Prepack",
]

# Backports and shims that vLLM now does natively; they must stay gone.
REMOVED_PATCHES = [
    "CppIndirectAssert",
    "CPURunnerShutdown",
    "CpuZeroBlockIds",
    "TorchcodecImportGuard",
    "CPUProfiler",
    "CompilationConfigRepr",
    "GptOssMoEWeightRemap",
    "GptOssMoELoader",
    "Gemma4HeteroConfig",
    "Qwen3VLTextConfig",
    "MixtralMoELoader",
    "RMSNorm",
    "FusedMoE",
    "Wna16MoE",
    "MMEncoderSdpa",
    "Wna16CanImplement",
    "SWBlockSize",
    "WhisperW4A16",
    "WhisperTruncation",
    "GptOssStreamedExpert",
    "Da8w4Kernel",
    "TorchAO",
]


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestVersionContract(unittest.TestCase):
    """Accept only released vLLM 0.33.0 to 0.35.0 on PyTorch 2.14.x."""

    def test_base_version_strips_suffixes(self):
        from zentorch.vllm import _base_version

        self.assertEqual(_base_version("0.27.0rc1+cpu"), "0.27.0rc1")
        self.assertEqual(
            _base_version("0.27.0.dev1+gabc.d20260101.cpu"),
            "0.27.0.dev1",
        )
        self.assertEqual(_base_version("0.27.1+cpu"), "0.27.1")
        self.assertEqual(_base_version("0.27.0"), "0.27.0")

    def test_is_supported_vllm_accepts_validated_window(self):
        from zentorch.vllm import is_supported_vllm

        for version in [
            "0.33.0",
            "0.33.0+cpu",
            "0.33.1",
            "0.33.1+cpu",
            "0.34.0",
            "0.34.0+cpu",
            "0.35.0",
            "0.35.0+cpu",
        ]:
            self.assertTrue(
                is_supported_vllm(version),
                f"{version} should be supported",
            )

    def test_is_supported_vllm_rejects_other_versions(self):
        from zentorch.vllm import is_supported_vllm

        for version in [
            None,
            "",
            "0.26.0",
            "0.27.0+cpu",
            "0.31.0",
            "0.32.0",
            "0.32.0+cpu",
            "0.32.1+cpu",
            "0.33.0rc1+cpu",
            "0.33.0rc3",
            "0.33.0.dev12+gabc1234.cpu",
            "0.34.0rc4+cpu",
            "0.35.0rc2",
            "0.35.0rc2+cpu",
            "0.35.1",
            "0.35.1+cpu",
            "0.36.0",
            "1.0.0",
            "not-a-version",
        ]:
            self.assertFalse(
                is_supported_vllm(version),
                f"{version} should NOT be supported",
            )

    def test_is_supported_torch_requires_214(self):
        from zentorch.vllm import is_supported_torch

        for version, expected in [
            ("2.13.0+cpu", False),
            ("2.13.1", False),
            ("2.14.0+cpu", True),
            ("2.14.0", True),
            ("2.14.1+cpu", True),
            ("2.15.0+cpu", False),
        ]:
            with unittest.mock.patch.object(torch, "__version__", version):
                self.assertEqual(
                    is_supported_torch(),
                    expected,
                    f"torch {version} -> {expected}",
                )

    def test_installed_vllm_is_supported(self):
        from zentorch.vllm import is_supported_vllm

        self.assertTrue(
            is_supported_vllm(vllm.__version__),
            f"Installed vLLM {vllm.__version__} must be supported",
        )


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestRegisterContract(unittest.TestCase):
    """register() gates on vLLM, PyTorch, and AVX-512."""

    @staticmethod
    def _fresh_source_module():
        spec, plugin = load_source_vllm_module()
        with unittest.mock.patch.dict(
            sys.modules, {"zentorch.vllm": plugin}
        ):
            spec.loader.exec_module(plugin)
        plugin._INITIALIZED = False
        return plugin

    @staticmethod
    def _register_with(
        plugin,
        vllm_version,
        torch_ok=True,
        avx512=True,
    ):
        fake_vllm = types.ModuleType("vllm")
        fake_vllm.__version__ = vllm_version
        with (
            unittest.mock.patch.dict(sys.modules, {"vllm": fake_vllm}),
            unittest.mock.patch.object(
                plugin, "is_supported_torch", return_value=torch_ok
            ),
            unittest.mock.patch.object(
                plugin, "_apply_all_patches"
            ) as apply_all,
            unittest.mock.patch.object(
                plugin, "zentorch_device_supported", return_value=avx512
            ),
        ):
            result = plugin.register()
        return result, apply_all

    def test_accepts_supported_runtime(self):
        plugin = self._fresh_source_module()
        result, apply_all = self._register_with(plugin, "0.33.0+cpu")
        self.assertEqual(result, "zentorch.vllm._platform.ZenCPUPlatform")
        apply_all.assert_called_once_with()

    def test_accepts_supported_runtime_034(self):
        plugin = self._fresh_source_module()
        result, apply_all = self._register_with(plugin, "0.34.0+cpu")
        self.assertEqual(result, "zentorch.vllm._platform.ZenCPUPlatform")
        apply_all.assert_called_once_with()

    def test_accepts_supported_runtime_035(self):
        plugin = self._fresh_source_module()
        result, apply_all = self._register_with(plugin, "0.35.0+cpu")
        self.assertEqual(result, "zentorch.vllm._platform.ZenCPUPlatform")
        apply_all.assert_called_once_with()

    def test_rejects_old_vllm(self):
        plugin = self._fresh_source_module()
        result, apply_all = self._register_with(plugin, "0.32.0+cpu")
        self.assertIsNone(result)
        apply_all.assert_not_called()

    def test_rejects_future_vllm(self):
        plugin = self._fresh_source_module()
        result, apply_all = self._register_with(plugin, "0.35.1+cpu")
        self.assertIsNone(result)
        apply_all.assert_not_called()

    def test_rejects_unsupported_torch(self):
        plugin = self._fresh_source_module()
        result, apply_all = self._register_with(
            plugin, "0.33.0+cpu", torch_ok=False
        )
        self.assertIsNone(result)
        apply_all.assert_not_called()

    def test_falls_back_without_avx512(self):
        plugin = self._fresh_source_module()
        result, apply_all = self._register_with(
            plugin, "0.33.0+cpu", avx512=False
        )
        self.assertIsNone(result)
        apply_all.assert_not_called()

    def test_patches_applied_only_once(self):
        plugin = self._fresh_source_module()
        fake_vllm = types.ModuleType("vllm")
        fake_vllm.__version__ = "0.33.0+cpu"
        with (
            unittest.mock.patch.dict(sys.modules, {"vllm": fake_vllm}),
            unittest.mock.patch.object(
                plugin, "is_supported_torch", return_value=True
            ),
            unittest.mock.patch.object(
                plugin, "_apply_all_patches"
            ) as apply_all,
            unittest.mock.patch.object(
                plugin, "zentorch_device_supported", return_value=True
            ),
        ):
            first = plugin.register()
            second = plugin.register()
        self.assertEqual(first, "zentorch.vllm._platform.ZenCPUPlatform")
        self.assertEqual(second, "zentorch.vllm._platform.ZenCPUPlatform")
        apply_all.assert_called_once_with()

    def test_register_returns_platform_for_installed_vllm(self):
        from zentorch.vllm import is_supported_vllm, register

        if not is_supported_vllm(vllm.__version__):
            self.skipTest(f"Installed vLLM {vllm.__version__} is not supported")

        with unittest.mock.patch(
            "zentorch.vllm.zentorch_device_supported", return_value=True
        ):
            self.assertEqual(
                register(), "zentorch.vllm._platform.ZenCPUPlatform"
            )


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestPatchWiring(unittest.TestCase):
    """register() wires only the supported Zen-specific hooks."""

    def test_expected_patches_are_wired(self):
        from zentorch.vllm import _PATCHES

        names = [name for name, _ in _PATCHES]
        self.assertEqual(names, EXPECTED_PATCHES)

    def test_removed_backports_are_gone(self):
        from zentorch import vllm as plugin

        names = {name for name, _ in plugin._PATCHES}
        for removed in REMOVED_PATCHES:
            self.assertNotIn(removed, names)

        self.assertFalse(hasattr(plugin, "manager"))
        self.assertFalse(hasattr(plugin, "PatchManager"))
        self.assertFalse(hasattr(plugin, "vllm_version"))

    def test_core_module_deleted(self):
        with self.assertRaises(ImportError):
            import zentorch.vllm._core  # noqa: F401

    def test_apply_all_records_applied_patches(self):
        import os

        from zentorch import vllm as plugin

        if not plugin.is_supported_vllm(vllm.__version__):
            self.skipTest(f"Installed vLLM {vllm.__version__} is not supported")

        plugin._INITIALIZED = False
        # FusedMLP is applied only under ZENTORCH_FUSED_FFN=1 (not the default).
        with (
            unittest.mock.patch(
                "zentorch.vllm.zentorch_device_supported", return_value=True
            ),
            unittest.mock.patch.dict(os.environ, {"ZENTORCH_FUSED_FFN": "1"}),
        ):
            plugin.register()

        self.assertIn("FusedMLP", plugin.APPLIED_PATCHES)
        self.assertLessEqual(set(plugin.APPLIED_PATCHES), set(EXPECTED_PATCHES))


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestFusedMLPPatch(unittest.TestCase):
    """FusedMLP dense-MLP fusion is wired in and opt-in via ZENTORCH_FUSED_FFN."""

    def test_wired_in_patches(self):
        from zentorch.vllm import _PATCHES

        self.assertIn("FusedMLP", [name for name, _ in _PATCHES])

    def test_enabled_via_env_arms_hook(self):
        import os

        from zentorch.vllm import _fused_mlp_patch as fmp

        with (
            unittest.mock.patch.dict(os.environ, {"ZENTORCH_FUSED_FFN": "1"}),
            unittest.mock.patch.object(
                fmp, "patch_now_or_on_import", return_value=True
            ) as arm,
        ):
            self.assertTrue(fmp._apply_fused_mlp_patch_impl())
            arm.assert_called_once_with(
                fmp._TARGET_MODULE, fmp._do_patch_fused_mlp
            )

    def test_not_armed_for_other_modes(self):
        import os

        from zentorch.vllm import _fused_mlp_patch as fmp

        # None: unset, which selects the graph fusion (mode 2).
        for mode in (None, "0", "2"):
            with (
                self.subTest(mode=mode),
                unittest.mock.patch.dict(os.environ),
                unittest.mock.patch.object(fmp, "patch_now_or_on_import") as arm,
            ):
                if mode is None:
                    os.environ.pop("ZENTORCH_FUSED_FFN", None)
                else:
                    os.environ["ZENTORCH_FUSED_FFN"] = mode
                self.assertFalse(fmp._apply_fused_mlp_patch_impl())
                arm.assert_not_called()

    def _make_mlp(self, hidden, intermediate, with_expert_gate):
        class SiluAndMul(torch.nn.Module):
            def forward(self, x):
                d = x.shape[-1] // 2
                return torch.nn.functional.silu(x[..., :d]) * x[..., d:]

        class ReplicatedGate(torch.nn.Linear):
            def forward(self, x):
                return super().forward(x), None

        mlp = torch.nn.Module()
        mlp.gate_up_proj = torch.nn.Linear(hidden, 2 * intermediate, bias=False)
        mlp.down_proj = torch.nn.Linear(intermediate, hidden, bias=False)
        mlp.act_fn = SiluAndMul()
        mlp.expert_gate = (
            ReplicatedGate(hidden, 1, bias=False) if with_expert_gate else None
        )
        return mlp

    def _check_fused_matches_reference(self, with_expert_gate):
        from zentorch.vllm import _fused_mlp_patch as fmp

        torch.manual_seed(0)
        hidden, intermediate, tokens = 64, 32, 8
        mlp = self._make_mlp(hidden, intermediate, with_expert_gate)
        x = torch.randn(tokens, hidden)
        with torch.no_grad():
            ref = mlp.down_proj(mlp.act_fn(mlp.gate_up_proj(x)))
            if with_expert_gate:
                ref = torch.sigmoid(mlp.expert_gate(x)[0]) * ref

            fmp.dispatch_cpu_fused_mlp(mlp, mlp.act_fn, remove_weights=True)
            self.assertIsNotNone(mlp.cpu_mlp_forward)
            out = mlp.cpu_mlp_forward(x)
        torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)

    def test_fused_forward_applies_shared_expert_gate(self):
        self._check_fused_matches_reference(with_expert_gate=True)

    def test_fused_forward_without_expert_gate(self):
        self._check_fused_matches_reference(with_expert_gate=False)

    def _make_w4_proj(self, in_features, out_features, group_size):
        """A compressed-tensors W4A16 layer as loaded, before any processing."""
        from compressed_tensors.compressors import pack_to_int32
        from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
            MPLinearLayerConfig,
        )
        from vllm.model_executor.kernels.linear.mixed_precision.zentorch import (
            ZentorchWNA16LinearKernel,
        )
        from vllm.scalar_type import scalar_types

        w = torch.randn(out_features, in_features // group_size, group_size) * 0.1
        scale = (w.abs().amax(dim=2, keepdim=True) / 8).clamp(min=1e-8)
        q = torch.clamp(torch.round(w / scale), -8, 7).to(torch.int8)
        proj = torch.nn.Module()
        proj.weight_packed = torch.nn.Parameter(
            pack_to_int32(q.reshape(out_features, in_features), 4),
            requires_grad=False,
        )
        proj.weight_packed.input_dim = 1
        proj.weight_packed.packed_dim = 1
        proj.weight_scale = torch.nn.Parameter(
            scale.squeeze(2).to(torch.bfloat16), requires_grad=False
        )
        config = MPLinearLayerConfig(
            full_weight_shape=(in_features, out_features),
            partition_weight_shape=(in_features, out_features),
            weight_type=scalar_types.uint4b8,
            act_type=torch.bfloat16,
            group_size=group_size,
            zero_points=False,
        )
        kernel = ZentorchWNA16LinearKernel(
            config, "weight_packed", "weight_scale", "weight_zero_point"
        )
        proj.scheme = types.SimpleNamespace(num_bits=4, kernel=kernel)
        return proj

    def test_fused_forward_da8w4(self):
        import os

        from zentorch._C import clear_weight_cache
        from zentorch.vllm import _fused_mlp_patch as fmp

        hidden, intermediate, tokens = 128, 64, 4

        def make_mlp(group_size):
            torch.manual_seed(0)
            mlp = self._make_mlp(hidden, intermediate, with_expert_gate=False)
            mlp.gate_up_proj = self._make_w4_proj(
                hidden, 2 * intermediate, group_size or hidden
            )
            mlp.down_proj = self._make_w4_proj(
                intermediate, hidden, group_size or intermediate
            )
            return mlp

        def linear_forward(mlp, x):
            # vLLM's post-load sweep, then the unfused linear path.
            for proj in (mlp.gate_up_proj, mlp.down_proj):
                proj.scheme.kernel.process_weights_after_loading(proj)
            gate_up, down = mlp.gate_up_proj, mlp.down_proj
            h = gate_up.scheme.kernel.apply_weights(gate_up, x)
            return down.scheme.kernel.apply_weights(down, mlp.act_fn(h))

        x = torch.randn(tokens, hidden).to(torch.bfloat16)
        # (group size, VLLM_CPU_INT4_W4A8, fused); None is per-channel.
        cases = ((32, "1", True), (None, "1", False), (32, "0", False))
        for group_size, w4a8, fused in cases:
            with (
                self.subTest(group_size=group_size, w4a8=w4a8),
                unittest.mock.patch.dict(os.environ, {"VLLM_CPU_INT4_W4A8": w4a8}),
                # vLLM reports the zentorch ops only on a detected Zen CPU.
                unittest.mock.patch(
                    "vllm.model_executor.kernels.linear.zentorch_utils.has_zentorch_op",
                    return_value=True,
                ),
                torch.no_grad(),
            ):
                clear_weight_cache()
                mlp = make_mlp(group_size)
                ref = linear_forward(make_mlp(group_size), x)
                fmp.dispatch_cpu_fused_mlp(mlp, mlp.act_fn, remove_weights=True)
                if fused:
                    out = mlp.cpu_mlp_forward(x)
                else:
                    self.assertIsNone(mlp.cpu_mlp_forward)
                    out = linear_forward(mlp, x)
                torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestPlatformConfiguration(unittest.TestCase):
    """ZenCPUPlatform identity."""

    def test_platform_device_name_and_type(self):
        from zentorch.vllm._platform import ZenCPUPlatform

        self.assertEqual(ZenCPUPlatform.device_name, "cpu")
        self.assertEqual(ZenCPUPlatform.device_type, "cpu")

    def test_platform_is_zen_cpu(self):
        from zentorch.vllm._platform import ZenCPUPlatform

        instance = ZenCPUPlatform.__new__(ZenCPUPlatform)
        self.assertTrue(ZenCPUPlatform.is_zen_cpu(instance))

    def test_fp16_offered_only_with_zentorch_fp16_kernels(self):
        """Without AVX512-FP16 (e.g. Turin) an fp16 model would start and then
        fail in zentorch_matmul, so fp16 must not be offered there."""
        from zentorch.vllm._platform import ZenCPUPlatform

        instance = ZenCPUPlatform.__new__(ZenCPUPlatform)
        for fp16_ok in (False, True):
            with unittest.mock.patch.object(
                torch.ops.zentorch,
                "zentorch_is_fp16_supported",
                return_value=fp16_ok,
            ):
                self.assertEqual(
                    torch.float16 in instance.supported_dtypes, fp16_ok
                )
                self.assertIn(torch.bfloat16, instance.supported_dtypes)


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestZentorchOptimizePass(unittest.TestCase):
    """zentorch optimize_pass must be importable and callable."""

    def test_optimize_pass_is_callable(self):
        from zentorch._compile_backend import optimize_pass

        self.assertIsNotNone(optimize_pass)
        self.assertTrue(callable(optimize_pass))


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for test_case in (
        TestVersionContract,
        TestRegisterContract,
        TestPatchWiring,
        TestFusedMLPPatch,
        TestPlatformConfiguration,
        TestZentorchOptimizePass,
    ):
        suite.addTests(loader.loadTestsFromTestCase(test_case))
    return unittest.TextTestRunner(verbosity=2).run(suite)


if __name__ == "__main__":
    run_tests()
