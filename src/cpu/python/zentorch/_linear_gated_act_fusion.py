# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Fuse a merged gate/up linear with its split-halves gated activation.

    gate_up = zentorch_linear_unary(x, w13)              # bf16, no bias / post-op
            | zentorch_dynamic_qlinear(x, w13, scales)   # DA8W8/DA8W4, no bias
    h = act(gate_up[..., :I]) * gate_up[..., I:]       # act: SiLU, erf or tanh GELU

becomes ``h = zentorch_linear_gated_act(x, w13, scales, activation=act)``.
"""

import functools
import itertools

import torch
from torch._inductor import config
from torch._inductor.fx_passes.mkldnn_fusion import (
    _gelu_fusion_1,
    _gelu_fusion_2,
    _silu_fusion,
)
from torch._inductor.pattern_matcher import (
    Arg,
    CallFunction,
    KeywordArg,
    PatternMatcherPass,
    register_graph_pattern,
    stable_topological_sort,
)
from ._logging import get_logger
from ._unary_fusions import create_pattern
from ._utils import counters

logger = get_logger(__name__)

aten = torch.ops.aten
zentorch = torch.ops.zentorch

pass_pattern = PatternMatcherPass()

# Decomposed activations Inductor emits, with the number of times each reads
# its (upcast) input. "gelu" (erf) and "gelu_tanh" both map to the same ZenDNN
# gelu_and_mul, whose GELU form depends on the ZenDNN route.
_ACTIVATIONS = {
    "silu": (_silu_fusion, 2),
    "gelu": (_gelu_fusion_1, 2),
    "gelu_tanh": (_gelu_fusion_2, 4),
}


# zentorch_linear_gated_act writes the [M, I] output directly, which ZenDNN
# supports only with a fused gated-activation writer: none exists for fp32 at
# any M, or with a gate/up bias at prompt-sized M. So the gate/up linears are
# matched without a bias, and only in the bf16 form (an fp32 round trip
# around the activation); fp32 and biased gate/up projections stay unfused.
def _linear(with_op_name):
    # The weight prepack pass passes zentorch_op_name explicitly (e.g. for a
    # frozen nn.Linear), and a pattern only matches the exact kwargs it lists.
    op_name = {"zentorch_op_name": KeywordArg("zentorch_op_name")} if with_op_name else {}
    return CallFunction(
        zentorch.zentorch_linear_unary,
        KeywordArg("x"),
        KeywordArg("weight"),
        is_weight_prepacked=KeywordArg("is_weight_prepacked"),
        post_op="none",
        _users=2,
        **op_name,
    )


def _qlinear(with_op_name):
    op_name = {"zentorch_op_name": KeywordArg("zentorch_op_name")} if with_op_name else {}
    return CallFunction(
        zentorch.zentorch_dynamic_qlinear,
        KeywordArg("x"),
        KeywordArg("weight"),
        KeywordArg("weight_scales"),
        is_weight_prepacked=KeywordArg("is_weight_prepacked"),
        _users=2,
        **op_name,
    )


def _half(linear):
    # aten.slice.Tensor(gate_up, dim, start, end); bounds checked in
    # _is_gate_up_halves.
    return CallFunction(aten.slice.Tensor, linear, Arg(), Arg(), Arg())


def _zendnn_weight_cache_off():
    # ZenDNN's resolved setting covers ZENDNNL_CACHE_OFF and
    # ZENDNNL_CONFIG_FILE as well as the per-cache env vars.
    return not torch.ops.zentorch.zentorch_zendnn_weight_cache_enabled()


# lru_cache: warn once per process, not once per matched gate/up linear.
@functools.lru_cache(None)
def _warn_prepacked_gate_up_unfused():
    logger.warning(
        "ZenDNN matmul weight cache is off: prepacked gate/up linears are "
        "left unfused from their gated activation."
    )


def _is_gate_up_halves(match):
    # ZenDNN fuses a prepacked gate/up weight by unreordering it into its
    # custom-kernel layout and caching that copy, which it cannot do with the
    # weight cache off.
    if match.kwargs["is_weight_prepacked"] and _zendnn_weight_cache_off():
        _warn_prepacked_gate_up_unfused()
        return False
    # zentorch_linear_gated_act has no MXFP4 route, and uint8 is not one of the
    # containers it infers a regime from, so it would read E2M1 codes as s8.
    if match.kwargs["weight"].meta["val"].dtype == torch.uint8:
        return False
    up = match.output_node().args[1]
    gate = next(n for n in match.nodes if n.target == aten.slice.Tensor and n is not up)
    gate_up = gate.args[0].meta["val"]
    _, gate_dim, gate_start, gate_end = gate.args
    _, up_dim, up_start, _ = up.args
    # The width checks assume static gate/up widths (nn.Parameter weights). A
    # symbolic width would make bool() add a shape guard or fail; wrap the
    # checks in statically_known_true (torch.fx.experimental.symbolic_shapes) then.
    return (
        # zentorch_linear_gated_act takes a 2-D input; other ranks stay unfused.
        gate_up.dim() == 2
        and gate_dim in (1, -1)
        and up_dim in (1, -1)
        and gate_start == 0
        and up_start == gate_end
        and 2 * gate.meta["val"].shape[-1] == gate_up.shape[-1]
        and 2 * up.meta["val"].shape[-1] == gate_up.shape[-1]
    )


def _replace(
    match,
    *_slice_bounds,
    x,
    weight,
    is_weight_prepacked,
    weight_scales=None,
    activation,
    zentorch_op_name=None,
):
    # zentorch_op_name names the matched gate/up linear; the fused op keeps
    # its own.
    def repl(x, weight, weight_scales):
        counters["zentorch"]["zentorch_linear_gated_act"] += 1
        return zentorch.zentorch_linear_gated_act(
            x,
            weight,
            weight_scales,
            activation=activation,
            is_weight_prepacked=is_weight_prepacked,
        )

    match.replace_by_example(repl, [x, weight, weight_scales])


@functools.lru_cache(None)
def _register_patterns():
    for name, (act, act_users) in _ACTIVATIONS.items():
        handler = functools.partial(_replace, activation=name)
        # The gate/up projection nodes a pattern starts from, whose output
        # the gate and up slices split. zentorch_linear_unary for bf16 weights and
        # zentorch_dynamic_qlinear for DA8W8/DA8W4 weights.
        for anchor, with_op_name in itertools.product(
            (_linear, _qlinear), (False, True)
        ):
            linear = anchor(with_op_name)
            # The gate slice feeds the fp32 upcast, which the activation reads
            # act_users times.
            h = create_pattern(_half(linear), act, with_prims=True, users=act_users)
            # Only act(gate) * up: vLLM's SiluAndMul / GeluAndMul emit this
            # order. up * act(gate) is not matched.
            register_graph_pattern(
                CallFunction(aten.mul, h, _half(linear)),
                pass_dict=pass_pattern,
                extra_check=_is_gate_up_halves,
            )(handler)


def zentorch_linear_gated_act_fusion(fx_graph):
    logger.info("Fusing gate/up linear + gated activation in fx graph.")
    GraphTransformObserver = functools.partial(
        torch.fx.passes.graph_transform_observer.GraphTransformObserver,
        subsystem="zentorch_linear_gated_act_fusion",
    )
    if config.pattern_matcher:
        assert fx_graph.owning_module is not None, "Graph has no owning module"
        _register_patterns()
        GraphTransformObserver(fx_graph.owning_module, "pass_pattern").apply_graph_pass(
            pass_pattern.apply
        )
    stable_topological_sort(fx_graph)
    fx_graph.lint()
    return fx_graph
