# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Gates shared by the DA8W8 and DA8W4 load-time weight prepack patches."""

from __future__ import annotations

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


def prepack_enabled() -> bool:
    """Same knob as vLLM's bf16 Zen prepack; ``VLLM_ZENTORCH_WEIGHT_PREPACK=0`` opts out.

    Off with ``VLLM_RELOAD_MODE=direct``: a direct reload writes the checkpoint
    back into the weight's storage and reruns ``process_weights_after_loading``,
    which does not prepack a layer again.
    """
    from vllm import envs

    if not envs.VLLM_ZENTORCH_WEIGHT_PREPACK:
        return False
    try:
        from vllm.model_executor.model_loader.reload.direct import (
            direct_reload_enabled,
        )
    except ImportError:
        return True
    if direct_reload_enabled():
        logger.info_once(
            "[zen_cpu] Direct weight reload is enabled: skipping the zentorch "
            "load-time weight prepack"
        )
        return False
    return True


def layer_is_reloading(layer: torch.nn.Module) -> bool:
    """True while vLLM layerwise reload is copying into saved kernel tensors."""
    try:
        from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO
    except ImportError:
        return False
    info = LAYERWISE_INFO.get(layer)
    return info is not None and info.kernel_tensors is not None
