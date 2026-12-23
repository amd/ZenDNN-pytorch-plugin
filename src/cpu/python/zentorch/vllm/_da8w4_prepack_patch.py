# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""DA8W4 weight layout, and DA8W4 and W4A16 load-time prepack, for
``ZentorchWNA16LinearKernel``.

Layout: vLLM views the ``zentorch_woq_repack_weight`` result as int8
``[N, K/2]``; this patch keeps it as the int32 ``[N, K/8]`` that
``zentorch_weight_prepack_for_s4_linear`` takes. Temporary: drop that part once
vLLM stores the repack result as is.

Prepack: same gate as the DA8W8 prepack, ``VLLM_ZENTORCH_WEIGHT_PREPACK``
(default on), and skipped for a layer vLLM already prepacked
(``_zentorch_weight_prepacked``, vllm-project/vllm#57873). It wraps
``process_weights_after_loading``, not
``_maybe_process_da8w4_weights``: the fused MLP patch calls the second one
itself and then joins the gate and up weights as plain packed s4, so only the
layers left to vLLM's sweep are prepacked.

W4A16 (symmetric layers only, no zero points) is prepacked with the same op
(``activation_dtype=torch.bfloat16``) behind the same gate and read by
``zentorch_woq_linear(..., is_weight_prepacked=True)``.

Temporary: drop the prepack part once the oldest vLLM zentorch supports
prepacks DA8W4 and W4A16 itself (planned for vllm-project/vllm#57873).
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger

from zentorch._utils import counters
from zentorch.vllm._import_hook import patch_now_or_on_import
from zentorch.vllm._weight_prepack_common import (
    layer_is_reloading,
    prepack_enabled,
)

logger = init_logger(__name__)

_TARGET_MODULE = "vllm.model_executor.kernels.linear.mixed_precision.zentorch"


def _do_patch_da8w4_prepack() -> bool:
    """Wrap the DA8W4 pack, process and apply methods of ZentorchWNA16LinearKernel."""
    try:
        from vllm.model_executor.kernels.linear.mixed_precision.zentorch import (
            ZentorchWNA16LinearKernel as _Kernel,
        )
    except ImportError:
        logger.warning(
            "[zentorch] ZentorchWNA16LinearKernel not importable; "
            "skip DA8W4 prepack"
        )
        return False

    if getattr(_Kernel, "_zentorch_da8w4_prepack_patched", False):
        return True

    if not all(
        hasattr(_Kernel, name)
        for name in (
            "_maybe_process_da8w4_weights",
            "process_weights_after_loading",
            "apply_weights",
        )
    ):
        logger.warning(
            "[zentorch] ZentorchWNA16LinearKernel is missing the methods "
            "this patch wraps; skip DA8W4 prepack"
        )
        return False

    _orig_da8w4 = _Kernel._maybe_process_da8w4_weights

    def _patched_da8w4(self, layer):
        if not _orig_da8w4(self, layer):
            return False
        packed = layer._zentorch_da8w4_packed
        if packed.dtype == torch.int8:
            # Same bytes: int8 [N, K/2] -> int32 [N, K/8].
            layer._zentorch_da8w4_packed = packed.view(torch.int32)
        return True

    _Kernel._maybe_process_da8w4_weights = _patched_da8w4

    _orig_process = _Kernel.process_weights_after_loading

    def _rebind_loaded_param(self, layer, packed, prepacked):
        # vLLM 0.34 backs the kernel tensor by the loaded param; rebind the
        # param too, as the DA8W8 patch does, or it keeps the plain bytes alive.
        w_q = getattr(layer, self.w_q_name, None)
        if isinstance(w_q, torch.nn.Parameter) and w_q.data_ptr() == packed.data_ptr():
            w_q.data = prepacked
            return w_q.data
        return prepacked

    def _prepack_w4a16(self, layer):
        packed = getattr(layer, "_zentorch_woq_packed", None)
        if packed is None or packed.dtype != torch.int32:
            return
        if getattr(layer, "_zentorch_woq_zero_point", None) is not None:
            return  # The prepack is symmetric only.
        # vLLM's W4A16 path takes any activation dtype; the prepack is bf16 only.
        if getattr(self.config, "act_type", None) != torch.bfloat16:
            return
        # vLLM stores the transposed [K/8, N] view of the repacked [N, K/8].
        # is_contiguous() ignores size-1 dims, so it can't tell the two apart
        # for N == 1.
        base = packed.t()
        if not base.is_contiguous():
            return
        # The scale is [G, N], so one group is K / G. vLLM accepts any divisor
        # of K; the prepack op needs K or a multiple of 4 (W4A8's rule, the
        # stricter of the W4A8 and W4A16 ones), so other layers stay plain.
        k = base.size(1) * 8
        group_size = k // layer._zentorch_woq_scale.size(0)
        if group_size != k and group_size % 4 != 0:
            return
        prepacked = torch.ops.zentorch.zentorch_weight_prepack_for_s4_linear(
            base, group_size, activation_dtype=torch.bfloat16
        )
        prepacked = prepacked.t()
        layer._zentorch_woq_packed = _rebind_loaded_param(self, layer, packed, prepacked)
        layer._zentorch_weight_prepacked = True
        counters["zentorch"]["zentorch_weight_prepack_for_s4_linear_w4a16"] += 1
        logger.info_once("[zen_cpu] Prepacked W4A16 weight for zentorch_woq_linear")

    def _patched_process(self, layer):
        # Reload would copy the checkpoint weight over a blocked buffer.
        if getattr(layer, "_zentorch_weight_prepacked", False) and layer_is_reloading(
            layer
        ):
            raise RuntimeError(
                "Layerwise reload is not supported for a zentorch-prepacked "
                "DA8W4 or W4A16 weight."
            )
        # The original returns early for a layer it already processed.
        _orig_process(self, layer)
        if getattr(layer, "_zentorch_weight_prepacked", False):
            return
        if not getattr(layer, "_zentorch_da8w4", False):
            if getattr(layer, "_zentorch_processed_weights", False) and prepack_enabled():
                _prepack_w4a16(self, layer)
            return
        if not prepack_enabled():
            return

        packed = layer._zentorch_da8w4_packed
        # The K below assumes int32 [N, K/8].
        if packed.dtype != torch.int32:
            logger.warning_once(
                "[zen_cpu] DA8W4 weight is %s, not int32 [N, K/8]; skip prepack",
                packed.dtype,
            )
            return
        # The scale is [G, N], so one group is K / G.
        group_size = (packed.size(1) * 8) // layer._zentorch_da8w4_scale.size(0)
        prepacked = torch.ops.zentorch.zentorch_weight_prepack_for_s4_linear(
            packed, group_size
        )
        layer._zentorch_da8w4_packed = _rebind_loaded_param(
            self, layer, packed, prepacked
        )
        layer._zentorch_weight_prepacked = True
        counters["zentorch"]["zentorch_weight_prepack_for_s4_linear"] += 1
        logger.info_once(
            "[zen_cpu] Prepacked DA8W4 weight for zentorch_dynamic_qlinear"
        )

    _Kernel.process_weights_after_loading = _patched_process

    _orig_apply = _Kernel.apply_weights

    def _patched_apply(self, layer, x, bias=None):
        if not getattr(layer, "_zentorch_weight_prepacked", False):
            return _orig_apply(self, layer, x, bias)
        if not getattr(layer, "_zentorch_da8w4", False):
            # W4A16: the stock zentorch_woq_linear call, plus is_weight_prepacked.
            return torch.ops.zentorch.zentorch_woq_linear.default(
                x.contiguous(),
                layer._zentorch_woq_packed,
                layer._zentorch_woq_scale,
                None,
                bias,
                is_weight_prepacked=True,
            )

        # Same call as the stock kernel, plus is_weight_prepacked.
        x = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        # The op rejects a non-contiguous input; .contiguous() is free otherwise.
        return torch.ops.zentorch.zentorch_dynamic_qlinear.default(
            x.contiguous(),
            layer._zentorch_da8w4_packed,
            layer._zentorch_da8w4_scale,
            bias.contiguous() if bias is not None else None,
            is_weight_prepacked=True,
            zentorch_op_name="zentorch::zentorch_dynamic_qlinear",
        )

    _Kernel.apply_weights = _patched_apply

    _Kernel._zentorch_da8w4_prepack_patched = True
    logger.info(
        "[zentorch] Patched ZentorchWNA16LinearKernel with the DA8W4 int32 "
        "layout and the DA8W4 and W4A16 load-time weight prepack"
    )
    return True


def _apply_da8w4_prepack_patch() -> bool:
    """Register the DA8W4 patch, deferring until vLLM imports it."""
    return patch_now_or_on_import(_TARGET_MODULE, _do_patch_da8w4_prepack)
