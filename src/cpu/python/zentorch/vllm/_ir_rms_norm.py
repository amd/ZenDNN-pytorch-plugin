# ****************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ****************************************************************************

"""Register zentorch providers for the vLLM IR norm ops.

RMSNorm/GemmaRMSNorm dispatch to ``vllm.ir.ops.rms_norm`` /
``fused_add_rms_norm`` (impl picked by IrOpPriorityConfig), not through
``nn.Module.forward``. We register ``zentorch`` providers for the residual
``fused_add_rms_norm`` (in-place) and, while the norm fusion is enabled, the
non-residual ``rms_norm``: ``zentorch._norm_fusions`` (run by ``optimize``)
fuses the sandwich norms over these ops and returns the other ``rms_norm`` sites
to native math. ``ZENTORCH_NORM_FUSION=0`` leaves ``rms_norm`` on native.
"""

import torch
from torch import Tensor

from zentorch import _norm_fusions
from zentorch._logging import get_logger
from zentorch._norm_fusions import norm_fusion_enabled

logger = get_logger(__name__)

_ZENTORCH_IR_NORM_REGISTERED = False

_SUPPORTED_ACT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


# supports_args signature must match the native op's exactly (param names +
# defaults); vLLM validates this at registration time.
def _add_rms_supports_args(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> bool:
    return (
        variance_size is None
        and weight is not None
        and x.dim() >= 2
        and x.is_contiguous()
        and x_residual.is_contiguous()
        and weight.is_contiguous()
        and x.dtype in _SUPPORTED_ACT_DTYPES
        and x.shape == x_residual.shape
        and x.dtype == x_residual.dtype
        and weight.dim() == 1
        and weight.shape[0] == x.shape[-1]
    )


def _rms_supports_args(
    x: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> bool:
    # The kernel takes batch from size(0) and norm_size from size(-1), so the
    # impl flattens to 2D; that is only valid when x is contiguous. It reads
    # one row of norm_size scales for every row, so the weight must be 1-D;
    # native broadcasts a scalar or batched weight instead. gamma_dt is
    # passed independently of src_dt, so a weight dtype differing from the
    # activation is supported and must be allowed here: GemmaRMSNorm hands an
    # fp32 weight to a bf16 activation, and rounding it down to bf16 would lose
    # most of the signal (its values sit near 1.0, where the bf16 ulp is 2**-8).
    # Only while compiling: the provider is there for the norm fusion to match,
    # and an eager call gains nothing from it.
    return (
        torch.compiler.is_compiling()
        and variance_size is None
        and weight is not None
        and x.dim() >= 2
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.dtype in _SUPPORTED_ACT_DTYPES
        and weight.dtype in _SUPPORTED_ACT_DTYPES
        and weight.dim() == 1
        and weight.shape[0] == x.shape[-1]
    )


def _register_plain_rms_norm(ir) -> bool:
    """Register the ``zentorch`` provider on the non-residual ``rms_norm``."""
    rms_norm_op = ir.ops.rms_norm
    _norm_fusions.restore_unfused_rms_norm = True

    if "zentorch" in rms_norm_op.impls:
        return True

    @rms_norm_op.register_impl(
        "zentorch",
        supports_args=_rms_supports_args,
        supported=True,
    )
    def rms_norm(
        x: Tensor,
        weight: Tensor | None,
        epsilon: float,
        variance_size: int | None = None,
    ) -> Tensor:
        x_2d = x.view(-1, x.shape[-1])
        out = torch.ops.zentorch.zentorch_rms_norm(x_2d, weight, epsilon)
        return out.view(x.shape)

    logger.info("[zentorch] Registered zentorch IR impl for rms_norm")
    return True


def _register_fused_add_rms_norm(ir) -> bool:
    """Register the in-place ``zentorch`` provider on ``fused_add_rms_norm``."""
    fused_add_rms_norm_op = ir.ops.fused_add_rms_norm

    if "zentorch" in fused_add_rms_norm_op.impls:
        return True

    @fused_add_rms_norm_op.register_impl(
        "zentorch",
        supports_args=_add_rms_supports_args,
        supported=True,
        inplace=True,
    )
    def fused_add_rms_norm(
        x: Tensor,
        x_residual: Tensor,
        weight: Tensor | None,
        epsilon: float,
        variance_size: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        x_2d = x.view(-1, x.shape[-1])
        residual_2d = x_residual.view(-1, x_residual.shape[-1])
        # In-place: writes normalized x back into x_2d and the updated
        # residual (x + x_residual) back into residual_2d.
        torch.ops.zentorch.zentorch_add_rms_norm_(
            x_2d, weight, residual_2d, epsilon
        )
        return x, x_residual

    return True


def register_zentorch_ir_norm_impls() -> bool:
    """Register the ``zentorch`` providers on the vLLM IR norm ops.

    ``fused_add_rms_norm`` always; ``rms_norm`` unless
    ``ZENTORCH_NORM_FUSION=0``. Idempotent; returns True once registered.
    """
    global _ZENTORCH_IR_NORM_REGISTERED
    if _ZENTORCH_IR_NORM_REGISTERED:
        return True

    from vllm import ir

    plain_rms_norm = norm_fusion_enabled()
    _register_fused_add_rms_norm(ir)
    if plain_rms_norm:
        _register_plain_rms_norm(ir)

    _ZENTORCH_IR_NORM_REGISTERED = True
    logger.info(
        "[zentorch] Registered zentorch IR impl for fused_add_rms_norm; "
        "rms_norm %s",
        "also registered" if plain_rms_norm else "left on native provider",
    )
    return True
