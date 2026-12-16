# ****************************************************************************
# Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ****************************************************************************

"""
Application tests: prove each patch actually lands on the REAL installed vLLM.

The other suites check register() wiring and per-patch behavior against mocks;
this one imports the genuine vLLM target after register() and asserts the patch's
idempotency marker is present on it. Meaningful only where a supported vLLM is
installed (e.g. the build-verify env) -- it skips cleanly otherwise, and running
it in each supported-version env is how "does it apply on this vLLM variant" is
answered.
"""

import importlib
import unittest
import unittest.mock


from ._test_constants import VLLM_AVAILABLE, vllm


# (patch_name, target_module, target_attr_or_None, marker_attr, required_attr)
# required_attr: the method the patch wraps. When the real target lacks it the
# patch is INAPPLICABLE on this build (the patch itself no-ops), so the test skips
# with a reason instead of failing. None => the patch must always apply.
_PATCH_TARGETS = [
    ("CPUSdpa", "vllm.v1.attention.backends.cpu_attn",
     "CPUAttentionBackendImpl", "_zentorch_sdpa_patched", "forward"),
    ("Int8MoE",
     "vllm.model_executor.layers.quantization.compressed_tensors."
     "compressed_tensors_moe.compressed_tensors_moe_w8a8_int8",
     "CompressedTensorsW8A8Int8MoEMethod", "_zentorch_int8_moe_patched", None),
    ("GatedDeltaNet",
     "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
     "QwenGatedDeltaNetAttention", "_zentorch_gdn_patched", "forward_cpu"),
    ("Da8w8Prepack",
     "vllm.model_executor.kernels.linear.scaled_mm.zentorch",
     "ZentorchInt8ScaledMMLinearKernel", "_zentorch_da8w8_prepack_patched",
     "process_weights_after_loading"),
    ("Da8w4Prepack",
     "vllm.model_executor.kernels.linear.mixed_precision.zentorch",
     "ZentorchWNA16LinearKernel", "_zentorch_da8w4_prepack_patched",
     "process_weights_after_loading"),
]


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestPatchApplication(unittest.TestCase):
    """Each patch's marker is present on the real vLLM target after register()."""

    @classmethod
    def setUpClass(cls):
        import zentorch.vllm as zv

        if not zv.is_supported_vllm(vllm.__version__):
            raise unittest.SkipTest(
                f"vLLM {vllm.__version__} outside the supported window"
            )

        # Reset hook state so register() re-installs/re-applies in this process.
        import zentorch.vllm._import_hook as ih

        ih._handled.clear()
        ih._fns.clear()

        # AVX-512 gates register(); mock it True so patch INSTALLATION proceeds
        # on any CI (only kernel EXECUTION needs the hardware).
        zv._INITIALIZED = False
        with unittest.mock.patch(
            "zentorch.vllm.zentorch_device_supported", return_value=True
        ):
            platform = zv.register()
        assert platform is not None, "register() returned None under the AVX-512 mock"

    def _assert_applied(self, name, modname, attr, marker, required_attr=None):
        try:
            mod = importlib.import_module(modname)  # fires the deferred hook
        except Exception as exc:  # feature absent on this build -> not applicable
            self.skipTest(f"{name}: {modname} not importable ({exc})")
        target = getattr(mod, attr) if attr else mod
        # Skip instead of fail when this vLLM build has none of the methods
        # the patch wraps (the patch no-ops). required_attr may be one name or
        # a tuple of alternatives, e.g. Whisper 0.29 `_preprocess_hf_mm_data`
        # vs later `_get_hf_mm_inputs`; any one of them is enough to apply.
        if required_attr is not None:
            needed = (
                required_attr
                if isinstance(required_attr, tuple)
                else (required_attr,)
            )
            if not any(hasattr(target, hook) for hook in needed):
                self.skipTest(
                    f"{name}: {modname}.{attr or ''} lacks {needed} on this "
                    f"vLLM -- patch inapplicable"
                )
        self.assertTrue(
            getattr(target, marker, False),
            f"{name}: patch did NOT apply -- {modname}.{attr or ''} lacks {marker}",
        )

    def test_applies_RMSNorm(self):
        """The platform's ``import_ir_kernels`` registers zentorch IR providers
        for the residual ``fused_add_rms_norm`` and, unless
        ``ZENTORCH_NORM_FUSION=0``, the non-residual ``rms_norm`` (and raises
        both above native).

        vLLM calls ``import_ir_kernels`` while building its kernel config, so the
        test calls it directly instead of building a full config.
        """
        from vllm import ir
        from zentorch._norm_fusions import norm_fusion_enabled

        from zentorch.vllm._platform import ZenCPUPlatform

        ZenCPUPlatform.import_ir_kernels()

        self.assertIn(
            "zentorch", ir.ops.fused_add_rms_norm.impls,
            "RMSNorm: zentorch IR provider not registered for fused_add_rms_norm",
        )
        if norm_fusion_enabled():
            self.assertIn(
                "zentorch", ir.ops.rms_norm.impls,
                "RMSNorm: zentorch IR provider not registered for rms_norm",
            )
        else:
            self.assertNotIn(
                "zentorch", ir.ops.rms_norm.impls,
                "RMSNorm: ZENTORCH_NORM_FUSION=0 should leave rms_norm native",
            )

    def test_applies_CPUSamplingWarmup(self):
        """The vllm#64522 backport lands below vLLM 0.35 and stays out from 0.35 on."""
        from zentorch.vllm import _sampling_warmup_patch as sw

        warmup = importlib.import_module(sw._WARMUP_MODULE)
        applied = getattr(warmup.warmup_kernels, "_zentorch_drives_registry", False)
        self.assertEqual(applied, not sw.vllm_has_upstream_warmup())

    def test_wna16_zen_cpu_backend_is_native(self):
        """vLLM provides the native ZEN_CPU WNA16 MoE backend."""
        oracle = importlib.import_module(
            "vllm.model_executor.layers.fused_moe.oracle.int_wna16"
        )
        self.assertTrue(
            hasattr(oracle.WNA16MoEBackend, "ZEN_CPU"),
            "supported vLLM must provide the native ZEN_CPU WNA16 backend",
        )

    def test_sliding_window_alignment_is_native(self):
        """vLLM aligns CPU sliding-window blocks to 32 itself (what the removed
        SWBlockSize patch used to do); guard against that regressing."""
        from vllm.v1.attention.backend import MultipleOf
        from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend

        supported_sizes = CPUAttentionBackend.get_supported_kernel_block_sizes()
        self.assertTrue(
            any(
                isinstance(size, MultipleOf) and size.base == 32
                for size in supported_sizes
            )
        )


# One independently-skippable test method per marker-based patch.
def _make_test(name, modname, attr, marker, required_attr):
    def test(self):
        self._assert_applied(name, modname, attr, marker, required_attr)

    test.__name__ = f"test_applies_{name}"
    return test


for _n, _m, _a, _mk, _req in _PATCH_TARGETS:
    setattr(TestPatchApplication, f"test_applies_{_n}",
            _make_test(_n, _m, _a, _mk, _req))


if __name__ == "__main__":
    unittest.main()
