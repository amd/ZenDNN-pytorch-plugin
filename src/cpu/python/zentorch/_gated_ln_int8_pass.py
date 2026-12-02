# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Store int8 from a layer norm that feeds only dynamic_qlinear.

The norm is either zentorch_gated_layer_norm.out or zentorch_layer_norm.out.
The norm's functionalized call is not edited in place. The matched qlinear is
retraced together with the norm, the same way the other zentorch replacements
are. The trace allocates the int8 activation and the per-token scales, and it
records the functionalized call with matching eager metadata. The qlinear
output dtype is the activation dtype from before the rewrite. Only a DA8W8
weight is rewritten: int8, with one scale per output channel. MXFP4 needs a
bf16 activation, and DA8W4 is left on the float path.
"""

import functools
import operator

import torch
from torch._inductor import config
from torch._inductor.pattern_matcher import (
    Arg,
    CallFunction,
    CallFunctionVarArgs,
    Match,
    MULTIPLE,
    PatternMatcherPass,
    fwd_only,
    register_graph_pattern,
    stable_topological_sort,
)
from torch.fx.graph import Graph

from ._utils import counters

zt_ops = torch.ops.zentorch
hop_op = torch.ops.higher_order.auto_functionalized_v2
gated_norm_op = zt_ops.zentorch_gated_layer_norm.out
plain_norm_op = zt_ops.zentorch_layer_norm.out
qlinear_op = zt_ops.zentorch_dynamic_qlinear.default

pass_pattern = PatternMatcherPass(pass_name="handoff_gated_ln_int8")


def _val(node):
    if not isinstance(node, torch.fx.Node):
        return None
    val = node.meta.get("val")
    return val if isinstance(val, torch.Tensor) else None


def _hop_node(match):
    for node in match.nodes:
        if node.target is hop_op:
            return node
    return None


def _qlinear_node(match):
    for node in reversed(match.nodes):
        if node.target is qlinear_op:
            return node
    return None


def _is_da8w8_weight(weight, weight_scales) -> bool:
    """int8 weight with one scale per output channel.

    That is DA8W8. The scales are ``{N}`` or ``{1, N}``, so their numel is
    ``N``. Those sizes live on the weight and stay concrete. MXFP4 is uint8.
    DA8W4 is int32 ``[N, K/8]`` or int8 ``[N, K/2]`` with per-group scales
    ``{G, N}`` and ``G > 1``. The activation K is not consulted: concat
    makes it symbolic (``3 * dim``), and comparing it to the weight width
    cannot be proved.
    """
    if (
        weight is None
        or weight_scales is None
        or weight.dtype != torch.int8
        or weight.ndim != 2
        or weight_scales.ndim not in (1, 2)
    ):
        return False
    return weight_scales.numel() == weight.shape[0]


def _int8_affine_ok(value) -> bool:
    """An absent norm weight or bias is valid. A present one must be f32 or
    bf16: the int8 kernel rejects fp16, which the float norm still accepts.
    """
    if value is None:
        return True
    tensor = _val(value)
    return tensor is not None and tensor.dtype in (torch.float32, torch.bfloat16)


def can_handoff_gated_ln_int8(match: Match) -> bool:
    """The getitem has one user, because the pattern says so. This checks the
    producer is a float gated or plain layer norm that has not already been
    rewritten.
    """
    hop = _hop_node(match)
    qlinear = _qlinear_node(match)
    if hop is None or qlinear is None or not hop.args:
        return False
    if hop.args[0] not in (gated_norm_op, plain_norm_op):
        return False
    activation = qlinear.args[0] if qlinear.args else None
    activation_val = _val(activation)
    dtype = None if activation_val is None else activation_val.dtype
    # Quantized LayerNorm reads bf16 storage. An fp32 activation stays
    # on the float path; dynamic_qlinear can still write fp32 when asked.
    if dtype != torch.bfloat16:
        return False
    weight = _val(qlinear.args[1]) if len(qlinear.args) > 1 else None
    weight_scales = _val(qlinear.args[2]) if len(qlinear.args) > 2 else None
    if not _is_da8w8_weight(weight, weight_scales):
        return False
    source = _val(hop.kwargs.get("input"))
    if source is None or source.dtype != dtype:
        return False
    if not _int8_affine_ok(hop.kwargs.get("weight")) or not _int8_affine_ok(
        hop.kwargs.get("bias")
    ):
        return False
    # The gated op is 2-D. A plain LayerNorm may have leading batch dims;
    # dynamic_qlinear still needs at least a row and a normalized dim.
    if hop.args[0] is plain_norm_op:
        return source.dim() >= 2
    return source.dim() == 2


# The matched chain. getitem 1 is the norm output and must have only this
# qlinear as a user. weight_args is 2 (weight, weight_scales) or 3 (plus bias).
#
#   auto_functionalized_v2(zentorch_gated_layer_norm.out
#                          or zentorch_layer_norm.out)
#                 |
#            getitem(..., 1)     weight, weight_scales [, bias]
#                     \                 /
#              zentorch_dynamic_qlinear
#
# becomes, for a bf16 activation and an int8 weight with one scale per channel:
#
#   int8 empty, f32 scales
#            |
#   auto_functionalized_v2(norm.out, output_dtype=int8,
#                          _out_base_index=0, _scales_base_index=1)
#            |                         |
#     getitem(..., 1)           getitem(..., 2)
#            |                         |
#            +---- weight, weight_scales.to(fp32) [, bias]
#                                 |
#                    zentorch_dynamic_qlinear(input_scales=scales)
#
def _register(weight_args, prepacked=False):
    # Under freezing the weight prepack pass runs first and sets
    # is_weight_prepacked=True on the qlinear. The matcher rejects a node with
    # a non-default kwarg the pattern does not declare, so the prepacked form
    # needs its own pattern. The kwarg reaches the rewritten qlinear through
    # q_kwargs below.
    declared = {"is_weight_prepacked": True} if prepacked else {}

    @register_graph_pattern(
        CallFunction(
            qlinear_op,
            CallFunction(
                operator.getitem,
                CallFunctionVarArgs(hop_op),
                1,
            ),
            *[Arg() for _ in range(weight_args)],
            _users=MULTIPLE,
            **declared,
        ),
        pass_dict=pass_pattern,
        extra_check=can_handoff_gated_ln_int8,
    )
    def handoff(match: Match, norm, *_q_args, **hop_kwargs):
        del _q_args
        is_gated = norm is gated_norm_op
        qlinear = _qlinear_node(match)
        concat = hop_kwargs.get("concat", False)
        eps = hop_kwargs.get("eps", 1e-5)
        silu_gate = hop_kwargs.get("silu_gate", False)
        norm_name = hop_kwargs.get(
            "zentorch_op_name",
            (
                "zentorch::zentorch_gated_layer_norm"
                if is_gated
                else "zentorch::zentorch_layer_norm"
            ),
        )
        q_bias = (
            qlinear.args[3] if len(qlinear.args) > 3 else qlinear.kwargs.get("bias")
        )
        q_kwargs = {
            key: value
            for key, value in qlinear.kwargs.items()
            if key not in ("bias", "input_scales")
            and not isinstance(value, torch.fx.Node)
        }
        # replace_by_example reads .meta on every example. A plain LayerNorm
        # has no gate, and weight or bias may be absent, so those stay None
        # constants instead of example inputs.
        examples = [("input", hop_kwargs["input"])]
        if is_gated:
            examples.append(("gate", hop_kwargs["gate"]))
        for name, value in (
            ("weight", hop_kwargs.get("weight")),
            ("bias", hop_kwargs.get("bias")),
            ("q_weight", qlinear.args[1]),
            ("q_weight_scales", qlinear.args[2]),
            ("q_bias", q_bias),
        ):
            if isinstance(value, torch.fx.Node):
                examples.append((name, value))

        def repl(*tensors):
            bound = dict(zip((name for name, _ in examples), tensors, strict=True))
            inp = bound["input"]
            if is_gated:
                counters["zentorch"]["gated_ln_int8_handoff"] += 1
                cols = inp.shape[-1] * (3 if concat else 1)
                stored = inp.new_empty(inp.shape[0], cols, dtype=torch.int8)
                scales = inp.new_empty(inp.shape[0], dtype=torch.float32)
                gated_kwargs = {
                    "gate": bound["gate"],
                    "silu_gate": silu_gate,
                    "concat": concat,
                }
            else:
                counters["zentorch"]["ln_int8_handoff"] += 1
                # One scale per row after the leading dims are flattened,
                # matching LayerNorm's batch = numel / last dim.
                stored = inp.new_empty(inp.shape, dtype=torch.int8)
                rows = 1
                for size in inp.shape[:-1]:
                    rows *= size
                scales = inp.new_empty(rows, dtype=torch.float32)
                gated_kwargs = {}
            # new_empty stays on the example tensor's fake mode. torch.empty
            # does not, and the functionalized norm then rejects the bases.
            norm_out = hop_op(
                norm,
                input=inp,
                weight=bound.get("weight"),
                bias=bound.get("bias"),
                eps=eps,
                **gated_kwargs,
                output_dtype=torch.int8,
                zentorch_op_name=norm_name,
                _out_base_index=0,
                _scales_base_index=1,
                _all_bases=[stored, scales],
            )
            # The per-token scales allocated above are fp32. dynamic_qlinear
            # rejects a bf16 weight scale paired with them. Freezing folds
            # this cast, so a constant weight scale is not converted per call.
            q_weight_scales = bound["q_weight_scales"].to(torch.float32)
            return qlinear_op(
                norm_out[1],
                bound["q_weight"],
                q_weight_scales,
                bound.get("q_bias"),
                input_scales=norm_out[2],
                **q_kwargs,
            )

        match.replace_by_example(
            repl,
            [node for _, node in examples],
            # Inductor's decomposition table lowers new_empty to a real
            # tensor, which auto_functionalized_v2 rejects for a fake input.
            trace_fn=lambda fn, args: fwd_only(fn, args, get_decomp_fn=lambda: {}),
        )

    return handoff


# bias is optional and, when present, is positional. The matcher requires the
# positional count to match, so each arity gets its own pattern. Each arity is
# registered for the plain qlinear and for the one the weight prepack pass has
# already rewritten (is_weight_prepacked=True, frozen graphs only).
for _weight_args in (2, 3):
    _register(_weight_args)
    _register(_weight_args, prepacked=True)


def handoff_gated_ln_int8(fx_graph: Graph) -> Graph:
    """Store int8 from a gated or plain layer norm consumed only by
    dynamic_qlinear."""
    GraphTransformObserver = functools.partial(
        torch.fx.passes.graph_transform_observer.GraphTransformObserver,
        subsystem="handoff_gated_ln_int8",
    )

    if config.pattern_matcher:
        # fx_graph.owning module should return the GraphModule object that owns the graph
        assert fx_graph.owning_module is not None, "Graph has no owning module"
        if GraphTransformObserver(
            fx_graph.owning_module, "pass_pattern"
        ).apply_graph_pass(pass_pattern.apply):
            fx_graph.eliminate_dead_code()
    stable_topological_sort(fx_graph)
    fx_graph.lint()
    return fx_graph
