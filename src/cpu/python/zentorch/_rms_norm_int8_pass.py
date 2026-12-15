# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************
"""Store int8 from an RMSNorm whose only reader is a DA8W8 linear.

The norm is zentorch_rms_norm, or zentorch_add_rms_norm_ in the
auto_functionalized (v1) form vLLM produces; vLLM keeps
enable_auto_functionalized_v2 off. The reader is zentorch_dynamic_qlinear or
zentorch_linear_gated_act with an int8 [N, K] weight and one scale per output
channel (DA8W8). The norm is retraced as zentorch_rms_norm.out or
zentorch_add_rms_norm.out with output_dtype=int8, which stores int8 and one
float32 scale per row, and the reader takes them through input_scales. DA8W4
and MXFP4 stay on the bf16 path.

This is the RMSNorm counterpart of handoff_gated_ln_int8 and runs right after
it. Both run after every pass that rewrites zentorch_dynamic_qlinear (qlinear
fusion, qkv fusion, prepack, gated activation fusion), so none of those has to
carry input_scales, and a gate/up linear fused with its activation is handed
off as zentorch_linear_gated_act. zentorch_norm_fusions runs before both, so
a norm it fused into a sandwich keeps its bf16 output.
"""

import operator
import os

import torch
from torch._inductor import config
from torch._inductor.pattern_matcher import (
    Arg,
    CallFunction,
    CallFunctionVarArgs,
    Ignored,
    MULTIPLE,
    Match,
    MultiOutputPattern,
    PatternMatcherPass,
    fwd_only,
    register_graph_pattern,
    stable_topological_sort,
)
from torch.fx.graph import Graph

from ._logging import get_logger
from ._norm_fusions import norm_fusion_enabled
from ._utils import counters, is_da8w8_weight, node_val

logger = get_logger(__name__)

zt_ops = torch.ops.zentorch
af_op = torch.ops.higher_order.auto_functionalized
af_v2_op = torch.ops.higher_order.auto_functionalized_v2
rms_norm_op = zt_ops.zentorch_rms_norm.default
add_rms_norm_op = zt_ops.zentorch_add_rms_norm_.default
qlinear_op = zt_ops.zentorch_dynamic_qlinear.default
gated_act_op = zt_ops.zentorch_linear_gated_act.default

pass_pattern = PatternMatcherPass(pass_name="handoff_rms_norm_int8")


def _arg(node, index, name):
    if len(node.args) > index:
        return node.args[index]
    return node.kwargs.get(name)


def _is_af(node, op):
    return node.target is af_op and node.args[0] is op


def _norm_node(match):
    for node in match.nodes:
        if node.target is rms_norm_op or _is_af(node, add_rms_norm_op):
            return node
    return None


def _consumer_node(match):
    for node in match.nodes:
        if node.target in (qlinear_op, gated_act_op):
            return node
    return None


def _norm_inputs(norm):
    """(input, weight, residual or None, epsilon)."""
    if norm.target is rms_norm_op:
        return (
            _arg(norm, 0, "input"),
            _arg(norm, 1, "weight"),
            None,
            _arg(norm, 2, "epsilon"),
        )
    kwargs = norm.kwargs
    return kwargs["input"], kwargs["weight"], kwargs["residual"], kwargs["epsilon"]


def can_handoff_rms_norm_int8(match: Match) -> bool:
    """A bf16 norm whose reader is a DA8W8 linear that does not already
    take a quantized activation. The pattern makes it the only reader."""
    norm, consumer = _norm_node(match), _consumer_node(match)
    if norm is None or consumer is None:
        return False
    x, weight, residual, epsilon = _norm_inputs(norm)
    if not isinstance(epsilon, float):
        return False
    x_val, weight_val = node_val(x), node_val(weight)
    if x_val is None or x_val.dtype != torch.bfloat16:
        return False
    # The int8 kernel takes an f32 or bf16 scale.
    if weight_val is None or weight_val.dtype not in (torch.float32, torch.bfloat16):
        return False
    if residual is not None and node_val(residual) is None:
        return False
    # The norm weight is [K].
    return consumer.kwargs.get("input_scales") is None and is_da8w8_weight(
        node_val(_arg(consumer, 1, "weight")),
        node_val(_arg(consumer, 2, "weight_scales")),
        weight_val.shape[-1],
    )


def _int8_norm(x, weight, residual, epsilon, op_name):
    """The .out norm storing int8 and one float32 scale per row. Returns
    (int8, scales, updated residual or None)."""
    # new_empty stays on the example tensor's fake mode. torch.empty does
    # not, and the functionalized norm then rejects the bases.
    stored = x.new_empty(x.shape, dtype=torch.int8)
    rows = 1
    for size in x.shape[:-1]:
        rows *= size
    scales = x.new_empty(rows, dtype=torch.float32)
    kwargs = {
        "input": x,
        "weight": weight,
        "epsilon": epsilon,
        "output_dtype": torch.int8,
        "zentorch_op_name": op_name,
    }
    if residual is None:
        out = af_v2_op(
            zt_ops.zentorch_rms_norm.out,
            **kwargs,
            _out_base_index=0,
            _scales_base_index=1,
            _all_bases=[stored, scales],
        )
        return out[1], out[2], None
    out = af_v2_op(
        zt_ops.zentorch_add_rms_norm.out,
        **kwargs,
        _residual_base_index=0,
        _out_base_index=1,
        _scales_base_index=2,
        _all_bases=[residual, stored, scales],
    )
    return out[2], out[3], out[1]


def _handoff(match: Match, *args, **kwargs):
    del args, kwargs
    norm, consumer = _norm_node(match), _consumer_node(match)
    x, weight, residual, epsilon = _norm_inputs(norm)
    is_add = residual is not None
    op_name = norm.kwargs.get(
        "zentorch_op_name",
        "zentorch::zentorch_add_rms_norm" if is_add else "zentorch::zentorch_rms_norm",
    )
    activation = consumer.args[0]
    # Every tensor the replacement reads except the activation, which it
    # recomputes as int8.
    inputs = list(
        dict.fromkeys(
            value
            for value in (
                x,
                weight,
                residual,
                *consumer.args,
                *consumer.kwargs.values(),
            )
            if isinstance(value, torch.fx.Node) and value is not activation
        )
    )

    def repl(*tensors):
        env = dict(zip(inputs, tensors, strict=True))

        def bound(value):
            return env.get(value, value) if isinstance(value, torch.fx.Node) else value

        quantized, scales, new_residual = _int8_norm(
            bound(x), bound(weight), bound(residual), epsilon, op_name
        )
        c_args = [bound(value) for value in consumer.args]
        c_kwargs = {key: bound(value) for key, value in consumer.kwargs.items()}
        c_args[0] = quantized
        # The int8 path requires input_scales and weight_scales to share a
        # dtype, and the norm's scales are float32. The trace skips
        # decompositions and Inductor cannot lower aten._to_copy, so the cast
        # is spelled in its decomposed prims form.
        if c_args[2].dtype != torch.float32:
            c_args[2] = torch.ops.prims.convert_element_type.default(
                c_args[2], torch.float32
            )
        c_kwargs["input_scales"] = scales
        out = consumer.target(*c_args, **c_kwargs)
        return (out, new_residual) if is_add else out

    match.replace_by_example(
        repl,
        inputs,
        # Inductor's decomposition table lowers new_empty to a real tensor,
        # which auto_functionalized_v2 rejects for a fake input.
        trace_fn=lambda fn, args: fwd_only(fn, args, get_decomp_fn=lambda: {}),
    )
    counters["zentorch"][
        "add_rms_norm_int8_handoff" if is_add else "rms_norm_int8_handoff"
    ] += 1


# The matched chains. The norm output has exactly one user, the linear.
#
#   zentorch_rms_norm(x, w, eps)           auto_functionalized(add_rms_norm_, ...)
#             |                              |                     |
#             |                       getitem(..., 1)       getitem(..., 2)
#             |                              |              (updated residual,
#             +--------------+---------------+               a second output)
#                            |
#      zentorch_dynamic_qlinear(norm, weight, weight_scales [, bias])
#   or zentorch_linear_gated_act(norm, weight, weight_scales, activation=...)
#
# torch 2.15's matcher rejects a node with a non-default keyword argument the
# pattern does not declare. The matcher also compares keyword names in order,
# so the declared ones follow the node's order.
def _functionalized_kwargs(op, **bound):
    """Every argument of op, in schema order: auto_functionalized passes them
    all by keyword, in that order."""
    return {arg.name: bound.get(arg.name, Ignored()) for arg in op._schema.arguments}


def _producers():
    norm = CallFunctionVarArgs(rms_norm_op)
    yield norm, None
    # Not CallFunctionVarArgs: the residual output is found through this node,
    # and only CallFunction supports that search.
    add_norm = CallFunction(
        af_op,
        add_rms_norm_op,
        _users=MULTIPLE,
        **_functionalized_kwargs(add_rms_norm_op),
    )
    yield (
        CallFunction(operator.getitem, add_norm, 1),
        CallFunction(operator.getitem, add_norm, 2),
    )


def _consumers(activation):
    # bias is optional and, when present, positional. The weight prepack pass,
    # and vLLM's DA8W8 linear, pass is_weight_prepacked=True, which needs its
    # own pattern.
    for weight_args in (2, 3):
        for declared in ({}, {"is_weight_prepacked": True}):
            yield CallFunction(
                qlinear_op,
                activation,
                *[Arg() for _ in range(weight_args)],
                **declared,
            )
    # As zentorch_linear_gated_act_fusion emits it.
    yield CallFunction(
        gated_act_op,
        activation,
        Arg(),
        Arg(),
        activation=Arg(),
        is_weight_prepacked=Arg(),
    )


for _activation, _residual in _producers():
    for _consumer in _consumers(_activation):
        register_graph_pattern(
            MultiOutputPattern([_consumer, _residual]) if _residual else _consumer,
            pass_dict=pass_pattern,
            extra_check=can_handoff_rms_norm_int8,
        )(_handoff)


def handoff_rms_norm_int8(fx_graph: Graph) -> Graph:
    """Store int8 from RMSNorms read only by a DA8W8 linear.

    Set ZENTORCH_RMSNORM_QUANT_FUSION=0, or ZENTORCH_NORM_FUSION=0, to keep
    the bf16 norm path.
    """
    if not (config.pattern_matcher and norm_fusion_enabled()):
        return fx_graph
    if os.environ.get("ZENTORCH_RMSNORM_QUANT_FUSION", "1") == "0":
        return fx_graph
    rewritten = pass_pattern.apply(fx_graph)
    if rewritten:
        logger.info("[zentorch] handoff_rms_norm_int8 rewrote %d norm(s)", rewritten)
        stable_topological_sort(fx_graph)
        fx_graph.lint()
    return fx_graph
