# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************
"""Shared helpers for zentorch's vLLM fused-MoE integrations."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Callable

import torch

from zentorch._logging import get_logger

logger = get_logger(__name__)

_SELECT_EXPERTS = None

# Home of vLLM's CPU ``select_experts``, oldest release first. 0.30 keeps
# ``experts.cpu_moe`` but moves the function to the CPU router.
_SELECT_EXPERTS_MODULES = (
    "vllm.model_executor.layers.fused_moe.cpu_fused_moe",  # <= 0.27.1
    "vllm.model_executor.layers.fused_moe.experts.cpu_moe",  # 0.28 - 0.29
    "vllm.model_executor.layers.fused_moe.router.cpu_router",  # >= 0.30
)


def import_select_experts():
    """Return vLLM's CPU ``select_experts`` from the first module that has it."""
    global _SELECT_EXPERTS
    if _SELECT_EXPERTS is None:
        for name in _SELECT_EXPERTS_MODULES:
            if importlib.util.find_spec(name) is None:
                continue
            select_experts = getattr(
                importlib.import_module(name), "select_experts", None
            )
            if select_experts is not None:
                _SELECT_EXPERTS = select_experts
                break
    if _SELECT_EXPERTS is None:
        raise ImportError(
            "vLLM CPU select_experts not found in "
            + ", ".join(_SELECT_EXPERTS_MODULES)
        )
    return _SELECT_EXPERTS


def run_select_experts(
    hidden_states,
    router_logits,
    moe_config,
    *,
    num_expert_group=None,
    e_score_correction_bias=None,
    routed_scaling_factor=None,
    topk_group=None,
    custom_routing_fn=None,
    renormalize=None,
):
    """Run top-k routing for zentorch's monolithic MoE experts.

    Custom routers (Gemma4) supply ``custom_routing_function``; invoke it here
    because monolithic experts own routing instead of the modular router.
    """
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType

    if (
        moe_config.routing_method == RoutingMethodType.Custom
        and custom_routing_fn is None
    ):
        raise RuntimeError(
            "zentorch fused MoE: RoutingMethodType.Custom requires the "
            "model's custom_routing_function (e.g. Gemma4)."
        )
    if renormalize is None:
        renormalize = moe_config.routing_method in (
            RoutingMethodType.Renormalize,
            RoutingMethodType.RenormalizeNaive,
            RoutingMethodType.Custom,
        )

    return import_select_experts()(
        hidden_states=hidden_states,
        router_logits=router_logits,
        use_grouped_topk=num_expert_group is not None,
        top_k=moe_config.experts_per_token,
        renormalize=renormalize,
        topk_group=topk_group,
        num_expert_group=num_expert_group,
        custom_routing_function=custom_routing_fn,
        scoring_func="softmax",
        routed_scaling_factor=(
            routed_scaling_factor if routed_scaling_factor is not None else 1.0
        ),
        e_score_correction_bias=e_score_correction_bias,
    )


def allocate_expert_biases(
    layer,
    moe,
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    params_dtype,
    extra_weight_attrs: dict,
) -> None:
    """Allocate ``w13_bias`` / ``w2_bias`` when the INT8 method never did.

    The compressed-tensors INT8 method skips per-expert biases, so
    gpt-oss-style checkpoints have nowhere to land them.
    """
    if not getattr(moe, "has_bias", False):
        return
    if getattr(layer, "w13_bias", None) is not None:
        return

    from vllm.model_executor.utils import set_weight_attrs

    bias_attrs = {
        k: v for k, v in extra_weight_attrs.items() if k != "intermediate_size_full"
    }
    w13_num_shards = 2 if moe.is_act_and_mul else 1
    w13_bias = torch.nn.Parameter(
        torch.zeros(
            num_experts,
            w13_num_shards * intermediate_size_per_partition,
            dtype=params_dtype,
        ),
        requires_grad=False,
    )
    layer.register_parameter("w13_bias", w13_bias)
    set_weight_attrs(w13_bias, bias_attrs)

    w2_bias = torch.nn.Parameter(
        torch.zeros(num_experts, hidden_size, dtype=params_dtype),
        requires_grad=False,
    )
    layer.register_parameter("w2_bias", w2_bias)
    set_weight_attrs(w2_bias, bias_attrs)


def permute_swigluoai_w13(layer) -> bool:
    """Reorder w13 half-split -> interleaved for ZenDNN's gated activation.

    Returns False when the layer does not use SwiGLU-OAI.
    """
    act = getattr(layer, "activation", None)
    act = getattr(act, "value", act)
    if not (isinstance(act, str) and act.lower() == "swigluoai"):
        return False

    weight = layer.w13_weight
    two_i = weight.size(1)
    i = two_i // 2
    device = weight.device
    perm = torch.stack(
        [
            torch.arange(0, i, device=device),
            torch.arange(i, two_i, device=device),
        ],
        dim=1,
    ).flatten()

    has_w13_bias = getattr(layer, "w13_bias", None) is not None
    logger.info(
        "[zentorch][swigluoai-permute] Reordering w13_weight half-split "
        "-> interleaved: "
        "E=%d, 2I=%d, I=%d, has_w13_bias=%s",
        weight.size(0),
        two_i,
        i,
        has_w13_bias,
    )

    def _reorder(tensor, dim):
        return torch.nn.Parameter(
            tensor.data.index_select(dim, perm).contiguous(), requires_grad=False
        )

    layer.w13_weight = _reorder(weight, 1)
    layer.w13_weight_scale = _reorder(layer.w13_weight_scale, 1)
    if has_w13_bias:
        layer.w13_bias = _reorder(layer.w13_bias, 1)
    return True


def run_moe_patch_apply(
    mod,
    *,
    target,
    flag: str,
    register_fn: Callable,
    success_log: str,
    fail_log: str,
    missing_log: str | None = None,
    missing_ok: bool = False,
    missing_debug: bool = False,
    extra_guard: Callable[[], str | None] | None = None,
) -> bool:
    """Shared apply() skeleton for the INT8 MoE module patch.

    Resolves ``target`` (the class or module that carries ``flag``), returns
    early if it is already patched, optionally runs ``extra_guard``, then
    calls ``register_fn(mod)``. ``target is None`` means this module is not
    the one to patch: ``missing_ok=True`` is a skip (the other candidate),
    otherwise a failure.
    ``extra_guard`` returns a warning string to abort, or ``None`` to proceed.
    """
    try:
        if target is None:
            if missing_log:
                if missing_debug:
                    logger.debug(missing_log)
                else:
                    logger.warning(missing_log)
            return missing_ok
        if getattr(target, flag, False):
            return True
        if extra_guard is not None:
            reason = extra_guard()
            if reason is not None:
                logger.warning(reason)
                return False
        register_fn(mod)
        setattr(target, flag, True)
        logger.info(success_log)
        return True
    except Exception:
        logger.warning(fail_log, exc_info=True)
        return False


def schedule_module_patches(targets: dict[str, Callable]) -> bool:
    """Patch already-imported modules; otherwise defer via ``patch_now_or_on_import``.

    ``targets`` maps a fully-qualified module name to ``(module) -> bool``.
    """
    from zentorch.vllm._import_hook import patch_now_or_on_import

    ok = True
    for name, apply_fn in targets.items():

        def _do(name=name, apply_fn=apply_fn) -> bool:
            return apply_fn(sys.modules[name])

        ok = patch_now_or_on_import(name, _do) and ok
    return ok
