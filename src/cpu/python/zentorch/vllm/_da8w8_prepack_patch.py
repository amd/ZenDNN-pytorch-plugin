# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Load-time DA8W8 weight prepack (vllm-project/vllm#57873).

Gated on vLLM's ``VLLM_ZENTORCH_WEIGHT_PREPACK`` (default on). Drop this patch
only once vllm#57873 calls the prepack op with
``input_zero_points_defined=False, per_token_src_scale=True``, rebinds
``.data`` so the packed tail is kept, and reads ``VLLM_ZENTORCH_WEIGHT_PREPACK``.
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger

from zentorch._utils import counters
from zentorch.vllm._import_hook import patch_now_or_on_import

logger = init_logger(__name__)

_TARGET_MODULE = "vllm.model_executor.kernels.linear.scaled_mm.zentorch"


def _prepack_enabled() -> bool:
    """Same knob as vLLM's bf16 Zen prepack; ``VLLM_ZENTORCH_WEIGHT_PREPACK=0`` opts out."""
    from vllm import envs

    return bool(envs.VLLM_ZENTORCH_WEIGHT_PREPACK)


def _layer_is_reloading(layer: torch.nn.Module) -> bool:
    """True while vLLM layerwise reload is copying into saved kernel tensors."""
    try:
        from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO
    except ImportError:
        return False
    info = LAYERWISE_INFO.get(layer)
    return info is not None and info.kernel_tensors is not None


def _do_patch_da8w8_prepack() -> bool:
    """Wrap process/apply on ZentorchInt8ScaledMMLinearKernel."""
    try:
        from vllm.model_executor.kernels.linear.scaled_mm.zentorch import (
            ZentorchInt8ScaledMMLinearKernel as _Kernel,
        )
    except ImportError:
        logger.warning(
            "[zentorch] ZentorchInt8ScaledMMLinearKernel not importable; "
            "skip DA8W8 prepack"
        )
        return False

    if getattr(_Kernel, "_zentorch_da8w8_prepack_patched", False):
        return True

    if not hasattr(_Kernel, "process_weights_after_loading") or not hasattr(
        _Kernel, "apply_weights"
    ):
        logger.warning(
            "[zentorch] ZentorchInt8ScaledMMLinearKernel is missing the methods "
            "this patch wraps; skip DA8W8 prepack"
        )
        return False

    _orig_process = _Kernel.process_weights_after_loading

    def _patched_process(self, layer):
        # Reload copy_() writes only the [N, K] view into the packed storage.
        if getattr(layer, "_zentorch_weight_prepacked", False) and _layer_is_reloading(
            layer
        ):
            raise RuntimeError(
                "Layerwise reload is not supported for a zentorch-prepacked "
                "DA8W8 weight. Set VLLM_ZENTORCH_WEIGHT_PREPACK=0 before "
                "loading the model to reload its weights."
            )
        # Prepack the contiguous int8 weight the original just produced.
        _orig_process(self, layer)
        # vllm#57873 sets this itself; the blocked weight still looks like int8 [N, K].
        if getattr(layer, "_zentorch_weight_prepacked", False):
            return
        if not _prepack_enabled():
            return

        w_q_name = self.layer_param_names[0]
        blocked = torch.ops.zentorch.zentorch_weight_prepack_for_dynamic_qlinear(
            getattr(layer, w_q_name).data,
            input_zero_points_defined=False,
            per_token_src_scale=True,
        )
        # Rebind so the larger packed storage is kept.
        getattr(layer, w_q_name).data = blocked
        layer._zentorch_weight_prepacked = True
        counters["zentorch"]["zentorch_weight_prepack_for_dynamic_qlinear"] += 1
        logger.info_once(
            "[zen_cpu] Prepacked DA8W8 weight for zentorch_dynamic_qlinear"
        )

    _Kernel.process_weights_after_loading = _patched_process

    _orig_apply = _Kernel.apply_weights

    def _patched_apply(self, layer, x, bias=None):
        if not getattr(layer, "_zentorch_weight_prepacked", False):
            return _orig_apply(self, layer, x, bias)

        w_q_name, w_s_name = self.layer_param_names[0], self.layer_param_names[1]
        # The op rejects a non-contiguous input; .contiguous() is free otherwise.
        return torch.ops.zentorch.zentorch_dynamic_qlinear(
            x.contiguous(),
            getattr(layer, w_q_name),
            getattr(layer, w_s_name),
            bias,
            is_weight_prepacked=True,
            zentorch_op_name="zentorch::zentorch_dynamic_qlinear",
        )

    _Kernel.apply_weights = _patched_apply

    _Kernel._zentorch_da8w8_prepack_patched = True
    logger.info(
        "[zentorch] Patched ZentorchInt8ScaledMMLinearKernel with DA8W8 "
        "load-time weight prepack"
    )
    return True


def _apply_da8w8_prepack_patch() -> bool:
    """Register the DA8W8 prepack patch, deferring until vLLM imports it."""
    return patch_now_or_on_import(_TARGET_MODULE, _do_patch_da8w8_prepack)
