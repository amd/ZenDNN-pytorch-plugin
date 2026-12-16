# ****************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ****************************************************************************

"""Warm up the remaining CPU sampling kernels before serving.

Backport of vllm-project/vllm#64522 for vLLM 0.33-0.34 (0.35 ships it). On the Triton CPU model
runner, three gaps leave Triton compiles for the first requests after the server
reports ready, adding seconds to their TTFT:

- the top-k/top-p kernel is never registered for warmup on CPU,
- the CPU worker never drives the JIT warmup registry (only the GPU-only
  ``kernel_warmup()`` does),
- ``async_tensor_h2d`` returns tensors that alias numpy views, whose pointer
  alignment varies per batch, and Triton specializes on alignment.

All three are closed from ``warmup_kernels``, which the CPU worker imports
lazily right before warmup. vLLM resolves the platform plugin from inside the
imports of ``cpu.shm`` and ``triton_utils``, so those modules can be partially
initialized when the plugin registers and must not be touched before then.

From vLLM 0.35 the patch is not applied. Drop it once the supported window
starts at 0.35. Opt out with ZENTORCH_SAMPLING_WARMUP=0.
"""

from __future__ import annotations

import os
import sys

from zentorch._logging import get_logger
from zentorch.vllm._import_hook import patch_now_or_on_import

logger = get_logger(__name__)

# First vLLM release that contains vllm-project/vllm#64522.
_UPSTREAM_FIX_VERSION = "0.35.0"

_SHM_MODULE = "vllm.v1.worker.cpu.shm"
_WARMUP_MODULE = "vllm.v1.worker.gpu.warmup"


def _align_async_tensor_h2d() -> None:
    """Copy fresh numpy-backed tensors so Triton always sees aligned pointers.

    shm rebinds ``torch_utils.async_tensor_h2d`` and the MRV2 modules import it by
    name, so every loaded vLLM module still holding the stock function is rebound.
    """
    import numpy as np
    import torch

    shm = sys.modules.get(_SHM_MODULE)
    if shm is None or getattr(shm.async_tensor_h2d, "_zentorch_aligned", False):
        return
    stock = shm.async_tensor_h2d

    def async_tensor_h2d(data, device=None, dtype=None, out=None):
        if out is None and isinstance(data, np.ndarray):
            return torch.from_numpy(data).to(dtype=dtype, copy=True)
        return stock(data, device, dtype, out)

    async_tensor_h2d._zentorch_aligned = True
    for name, module in list(sys.modules.items()):
        if (
            name.startswith("vllm")
            and getattr(module, "__dict__", {}).get("async_tensor_h2d") is stock
        ):
            module.async_tensor_h2d = async_tensor_h2d
    logger.info("[zentorch] Patched CPU async_tensor_h2d to copy numpy inputs")


def _register_top_k_top_p(model_runner) -> None:
    """Add the top-k/top-p kernel to the runner's JIT warmup registry."""
    from vllm.triton_utils import HAS_TRITON

    if not HAS_TRITON or not model_runner.is_last_pp_rank:
        return
    if model_runner.is_pooling_model:
        return
    from vllm.v1.sample.ops.topk_topp_triton import _topk_topp

    with model_runner.jit_warmup_registry.activate():
        _topk_topp.register_warmup()


def _patch_warmup_kernels() -> bool:
    """Warm the JIT registry, top-k/top-p included, before ``warmup_kernels``."""
    warmup = sys.modules[_WARMUP_MODULE]
    if getattr(warmup.warmup_kernels, "_zentorch_drives_registry", False):
        return True

    warmup._zentorch_orig_warmup_kernels = warmup.warmup_kernels

    def warmup_kernels(model_runner, *args, **kwargs):
        _align_async_tensor_h2d()
        _register_top_k_top_p(model_runner)
        model_runner.jit_warmup_registry.warmup()
        return warmup._zentorch_orig_warmup_kernels(model_runner, *args, **kwargs)

    warmup_kernels._zentorch_drives_registry = True
    warmup.warmup_kernels = warmup_kernels
    logger.info("[zentorch] Patched warmup_kernels -> CPU sampling kernel warmup")
    return True


def vllm_has_upstream_warmup() -> bool:
    """True when the loaded vLLM already contains vllm-project/vllm#64522."""
    from packaging import version as pkg_version

    ver = getattr(sys.modules.get("vllm"), "__version__", None)
    if not ver:
        return False
    try:
        parsed = pkg_version.parse(ver.split("+")[0])
    except pkg_version.InvalidVersion:
        return False
    # 0.35 pre-releases carry the fix too.
    return pkg_version.parse(parsed.base_version) >= pkg_version.parse(
        _UPSTREAM_FIX_VERSION
    )


def _apply_sampling_warmup_patch() -> bool:
    if os.environ.get("ZENTORCH_SAMPLING_WARMUP", "1") == "0":
        logger.debug("[zentorch] CPU sampling warmup patch disabled")
        return False
    if vllm_has_upstream_warmup():
        logger.debug(
            "[zentorch] vLLM warms the CPU sampling kernels itself (vllm#64522); "
            "skipping the sampling warmup patch"
        )
        return False
    return patch_now_or_on_import(_WARMUP_MODULE, _patch_warmup_kernels)
