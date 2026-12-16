# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Tests for the CPU sampling-kernel warmup patch (vllm-project/vllm#64522)."""

import os
import sys
import types
import unittest
import unittest.mock

from ._test_constants import VLLM_AVAILABLE


def _fail(*args, **kwargs):
    raise AssertionError("worker callback must not run")


def _patch_module():
    from zentorch.vllm import _sampling_warmup_patch

    return _sampling_warmup_patch


def _runner(last_pp_rank=True, pooling=False):
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    return types.SimpleNamespace(
        jit_warmup_registry=JitWarmupRegistry(vllm_config=None),
        is_last_pp_rank=last_pp_rank,
        is_pooling_model=pooling,
    )


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestSamplingWarmupPatch(unittest.TestCase):
    def test_wired_in_patches(self):
        from zentorch import vllm as zv

        self.assertIs(
            dict(zv._PATCHES)["CPUSamplingWarmup"],
            _patch_module()._apply_sampling_warmup_patch,
        )

    def test_apply_defers_to_warmup_module(self):
        patch = _patch_module()
        with (
            unittest.mock.patch.dict(os.environ, {"ZENTORCH_SAMPLING_WARMUP": "1"}),
            unittest.mock.patch.object(
                patch, "vllm_has_upstream_warmup", return_value=False
            ),
            unittest.mock.patch.object(
                patch, "patch_now_or_on_import", return_value=True
            ) as hook,
        ):
            self.assertTrue(patch._apply_sampling_warmup_patch())
        hook.assert_called_once_with(patch._WARMUP_MODULE, patch._patch_warmup_kernels)

    def test_apply_survives_partially_initialized_modules(self):
        """vLLM resolves the platform plugin mid-import of shm / triton_utils."""
        patch = _patch_module()
        with (
            unittest.mock.patch.dict(os.environ, {"ZENTORCH_SAMPLING_WARMUP": "1"}),
            unittest.mock.patch.object(
                patch, "vllm_has_upstream_warmup", return_value=False
            ),
            unittest.mock.patch.dict(
                sys.modules,
                {
                    "vllm.triton_utils": types.ModuleType("vllm.triton_utils"),
                    patch._SHM_MODULE: types.ModuleType(patch._SHM_MODULE),
                },
            ),
            unittest.mock.patch.object(
                patch, "patch_now_or_on_import", return_value=True
            ) as hook,
        ):
            self.assertTrue(patch._apply_sampling_warmup_patch())
        hook.assert_called_once()

    def test_disabled_via_env(self):
        patch = _patch_module()
        with (
            unittest.mock.patch.dict(os.environ, {"ZENTORCH_SAMPLING_WARMUP": "0"}),
            unittest.mock.patch.object(patch, "patch_now_or_on_import") as hook,
        ):
            self.assertFalse(patch._apply_sampling_warmup_patch())
        hook.assert_not_called()

    def test_skipped_when_vllm_has_the_fix(self):
        patch = _patch_module()
        with (
            unittest.mock.patch.dict(os.environ, {"ZENTORCH_SAMPLING_WARMUP": "1"}),
            unittest.mock.patch.object(
                patch, "vllm_has_upstream_warmup", return_value=True
            ),
            unittest.mock.patch.object(patch, "patch_now_or_on_import") as hook,
        ):
            self.assertFalse(patch._apply_sampling_warmup_patch())
        hook.assert_not_called()

    def test_upstream_fix_version_boundary(self):
        patch = _patch_module()
        for version, expected in [
            ("0.33.0+cpu", False),
            ("0.34.0+cpu", False),
            ("0.35.0rc2+cpu", True),
            ("0.35.0", True),
            ("0.35.0+cpu", True),
            (None, False),
        ]:
            fake_vllm = types.ModuleType("vllm")
            if version is not None:
                fake_vllm.__version__ = version
            with unittest.mock.patch.dict(sys.modules, {"vllm": fake_vllm}):
                self.assertEqual(patch.vllm_has_upstream_warmup(), expected, version)


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestAsyncTensorH2DCopy(unittest.TestCase):
    """Fresh numpy-backed tensors are copied so Triton sees aligned pointers."""

    @classmethod
    def setUpClass(cls):
        import vllm.v1.worker.cpu.shm as shm

        cls.holder = types.ModuleType("vllm._zentorch_h2d_holder")
        cls.holder.async_tensor_h2d = shm.async_tensor_h2d
        with unittest.mock.patch.dict(sys.modules, {cls.holder.__name__: cls.holder}):
            _patch_module()._align_async_tensor_h2d()
        cls.h2d = staticmethod(shm.async_tensor_h2d)

    def test_numpy_input_does_not_alias(self):
        import numpy as np
        import torch

        unaligned = np.arange(64, dtype=np.int32)[1:]
        out = self.h2d(unaligned)

        self.assertNotEqual(out.data_ptr(), torch.from_numpy(unaligned).data_ptr())
        self.assertEqual(out.data_ptr() % 16, 0)
        self.assertTrue(torch.equal(out, torch.from_numpy(unaligned)))

    def test_numpy_input_honours_dtype(self):
        import numpy as np
        import torch

        out = self.h2d(np.arange(5, dtype=np.int32), dtype=torch.int64)
        self.assertEqual(out.dtype, torch.int64)
        self.assertEqual(out.tolist(), [0, 1, 2, 3, 4])

    def test_out_list_and_tensor_paths_unchanged(self):
        import numpy as np
        import torch

        dst = torch.zeros(4, dtype=torch.int32)
        self.assertIs(self.h2d(np.arange(4, dtype=np.int32), out=dst), dst)
        self.assertEqual(dst.tolist(), [0, 1, 2, 3])

        self.assertEqual(self.h2d([1, 2, 3], dtype=torch.int32).tolist(), [1, 2, 3])

        src = torch.arange(3)
        self.assertIs(self.h2d(src), src)

    def test_every_holder_is_rebound(self):
        import vllm.utils.torch_utils as torch_utils

        for mod in (torch_utils, self.holder):
            self.assertIs(mod.async_tensor_h2d, self.h2d, mod.__name__)
        self.assertTrue(self.h2d._zentorch_aligned)

    def test_idempotent(self):
        import vllm.v1.worker.cpu.shm as shm

        _patch_module()._align_async_tensor_h2d()
        self.assertIs(shm.async_tensor_h2d, self.h2d)

    def test_noop_without_shm(self):
        patch = _patch_module()
        with unittest.mock.patch.dict(sys.modules, {patch._SHM_MODULE: None}):
            patch._align_async_tensor_h2d()


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestRegisterTopKTopP(unittest.TestCase):
    """The top-k/top-p kernel joins the runner's JIT warmup registry."""

    @classmethod
    def setUpClass(cls):
        from vllm.triton_utils import HAS_TRITON

        if not HAS_TRITON:
            raise unittest.SkipTest("sampling kernels need Triton")

    def _registered(self, runner):
        _patch_module()._register_top_k_top_p(runner)
        return len(runner.jit_warmup_registry)

    def test_registers_on_last_pp_rank(self):
        self.assertEqual(self._registered(_runner()), 1)

    def test_skips_pooling_and_non_last_rank(self):
        self.assertEqual(self._registered(_runner(pooling=True)), 0)
        self.assertEqual(self._registered(_runner(last_pp_rank=False)), 0)

    def test_skips_without_triton(self):
        with unittest.mock.patch("vllm.triton_utils.HAS_TRITON", False):
            self.assertEqual(self._registered(_runner()), 0)


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestCPUWorkerDrivesRegistry(unittest.TestCase):
    """The CPU worker warms the registry, top-k/top-p included, before warmup_kernels."""

    @classmethod
    def setUpClass(cls):
        from vllm.platforms import current_platform

        if not current_platform.is_cpu():
            raise unittest.SkipTest("CPU worker only")
        if _patch_module().vllm_has_upstream_warmup():
            raise unittest.SkipTest("vLLM drives the registry itself (vllm#64522)")
        import vllm.v1.worker.cpu.shm  # noqa: F401  loaded by every CPU worker
        import vllm.v1.worker.gpu.warmup as warmup

        assert _patch_module()._patch_warmup_kernels()
        cls.warmup = warmup

    def test_real_compile_or_warm_up_model(self):
        from vllm.triton_utils import HAS_TRITON
        from vllm.v1.worker import cpu_worker

        calls = []
        runner = _runner()
        runner.kv_caches = [object()]
        registry = runner.jit_warmup_registry
        registry.warmup = lambda: calls.append(("registry", len(registry)))
        worker = types.SimpleNamespace(
            model_runner=runner,
            vllm_config=types.SimpleNamespace(
                kernel_config=types.SimpleNamespace(enable_jit_warmup=True)
            ),
            use_v2_model_runner=True,
            execute_model=_fail,
            sample_tokens=_fail,
            model_config=types.SimpleNamespace(seed=0),
            parallel_config=types.SimpleNamespace(data_parallel_index=0),
            compilation_config=types.SimpleNamespace(
                compilation_time=0.0, encoder_compilation_time=0.0
            ),
        )
        with (
            unittest.mock.patch.object(
                self.warmup,
                "_zentorch_orig_warmup_kernels",
                lambda runner, execute, sample: calls.append("kernels"),
            ),
            unittest.mock.patch.object(
                cpu_worker, "set_random_seed", lambda seed, dp_index: None
            ),
        ):
            cpu_worker.CPUWorker.compile_or_warm_up_model(worker)

        self.assertEqual(calls, [("registry", int(HAS_TRITON)), "kernels"])
        self.assertTrue(
            sys.modules[_patch_module()._SHM_MODULE].async_tensor_h2d._zentorch_aligned
        )

    def test_idempotent(self):
        patched = self.warmup.warmup_kernels
        self.assertTrue(_patch_module()._patch_warmup_kernels())
        self.assertIs(self.warmup.warmup_kernels, patched)
        self.assertTrue(patched._zentorch_drives_registry)


if __name__ == "__main__":
    unittest.main()
