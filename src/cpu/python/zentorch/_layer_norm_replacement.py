# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""LayerNorm patterns lowered onto ``zentorch_layer_norm.out``.

By the time zentorch sees the joint graph, Inductor has already decomposed
``F.layer_norm`` / ``nn.LayerNorm`` into the statistics + affine sequence

    var, mean = var_mean(x, [last_dim], correction=0, keepdim=True)
    y = (x - mean) * rsqrt(var + eps) [* weight] [+ bias]

and, for bfloat16 / float16 inputs, wraps the whole sequence in a convert to
float32 and a convert back. Each pattern below matches one spelling of that
sequence (4 affine variants x with/without the low precision casts). The
sequence is rewritten to ``zentorch_layer_norm.out`` only when its result is
the activation of ``zentorch_dynamic_qlinear``. Every other LayerNorm stays
on the decomposed aten path. The out variant then lets the int8 handoff pass
store int8 from that call when the qlinear is its only user.
"""

import operator
from typing import Any, Callable, List

import torch
from ._utils import counters, is_valid_fp16, node_val
from torch._inductor.pattern_matcher import (
    CallFunction,
    KeywordArg,
    Match,
    fwd_only,
    register_graph_pattern,
)
from torch.fx.experimental.symbolic_shapes import statically_known_true

aten = torch.ops.aten
prims = torch.ops.prims
zentorch = torch.ops.zentorch

_LOW_PRECISION = (torch.bfloat16, torch.float16)
_AFFINE_VARIANTS = (
    ("weight", "bias"),
    ("weight",),
    ("bias",),
    (),
)


def _layer_norm_pattern(has_cast: bool, affine: tuple) -> CallFunction:
    """Decomposed LayerNorm over the last dim, optionally in float32 casts."""
    # Pattern replaced (has_cast=True adds the convert pair around it):
    #
    #   x -> convert(f32) ----------------+
    #     |                               |
    #     var_mean(x, dim, correction=0)  |
    #       var  = getitem(.., 0)         |
    #       mean = getitem(.., 1)         |
    #     |                               |
    #   rstd = rsqrt(var + eps)           |
    #   out  = (x - mean) * rstd          |  sub(x, mean)
    #   out  = out * weight   [optional]  |
    #   out  = out + bias     [optional]  |
    #   out  = convert(out, dtype)  [cast only]
    #   out  = zentorch_dynamic_qlinear(out, ...)
    #
    # becomes, only when that qlinear reads out:
    #
    #   zentorch_layer_norm.out(x, weight, bias, eps, out=...)
    #                 |
    #            getitem(..., 1)
    #                 |
    #   zentorch_dynamic_qlinear
    x = KeywordArg("x")
    if has_cast:
        # Read by var_mean and by the subtraction.
        x = CallFunction(prims.convert_element_type.default, x, torch.float32, _users=2)
    var_mean = CallFunction(
        aten.var_mean.correction,
        x,
        KeywordArg("dim"),
        correction=0,
        keepdim=True,
        _users=2,
    )
    var = CallFunction(operator.getitem, var_mean, 0)
    mean = CallFunction(operator.getitem, var_mean, 1)
    rstd = CallFunction(
        aten.rsqrt.default,
        CallFunction(aten.add.Tensor, var, KeywordArg("eps")),
    )
    out = CallFunction(aten.mul.Tensor, CallFunction(aten.sub.Tensor, x, mean), rstd)
    if "weight" in affine:
        out = CallFunction(aten.mul.Tensor, out, KeywordArg("weight"))
    if "bias" in affine:
        out = CallFunction(aten.add.Tensor, out, KeywordArg("bias"))
    if has_cast:
        out = CallFunction(prims.convert_element_type.default, out, KeywordArg("dtype"))
    return out


def _followed_by_dynamic_qlinear(match: Match) -> bool:
    """The matched norm result is the activation of dynamic_qlinear.

    The root of the pattern is appended last, so it is the value the qlinear
    reads. Other users of that value do not block the rewrite; the int8
    handoff still requires it to be the only user.
    """
    if not match.nodes:
        return False
    output = match.nodes[-1]
    qlinear = zentorch.zentorch_dynamic_qlinear.default
    return any(
        user.target is qlinear and user.args and user.args[0] is output
        for user in output.users
    )


def _layer_norm_check(has_cast: bool, affine: tuple) -> Callable[[Match], bool]:
    def check(match: Match) -> bool:
        if not _followed_by_dynamic_qlinear(match):
            return False
        kw = match.kwargs
        x = node_val(kw["x"])
        if x is None or x.ndim < 1:
            return False
        # The cast pair only appears for bf16 / fp16 inputs, and its target
        # dtype must bring the result back to the input dtype.
        if has_cast:
            if x.dtype not in _LOW_PRECISION or kw["dtype"] != x.dtype:
                return False
        elif x.dtype != torch.float32:
            return False
        if not isinstance(kw["eps"], (int, float)) or kw["eps"] <= 0:
            return False
        # Only a normalization over the last dimension is supported.
        if list(kw["dim"]) not in ([x.ndim - 1], [-1]):
            return False
        for name in affine:
            param = node_val(kw[name])
            if (
                param is None
                or param.ndim != 1
                or param.dtype not in (x.dtype, torch.float32)
                or not statically_known_true(param.shape[0] == x.shape[-1])
                # The op reads weight / bias through a raw pointer.
                or not statically_known_true(param.stride(0) == 1)
            ):
                return False
        return is_valid_fp16("zentorch_layer_norm", match)

    return check


def _register(pass_dict: Any, has_cast: bool, affine: tuple) -> None:
    """Register one pattern."""
    pattern = _layer_norm_pattern(has_cast, affine)
    tensor_args: List[str] = ["x", *affine]

    @register_graph_pattern(
        pattern,
        pass_dict=pass_dict,
        extra_check=_layer_norm_check(has_cast, affine),
    )
    def layer_norm_replacement(match: Match, **kwargs: Any) -> None:
        eps = float(kwargs["eps"])

        def repl(*tensors: torch.Tensor) -> torch.Tensor:
            args = dict(zip(tensor_args, tensors, strict=True))
            counters["zentorch"]["zentorch_layer_norm"] += 1
            x = args["x"]
            res = torch.ops.higher_order.auto_functionalized_v2(
                zentorch.zentorch_layer_norm.out,
                input=x,
                weight=args.get("weight"),
                bias=args.get("bias"),
                eps=eps,
                zentorch_op_name="zentorch::zentorch_layer_norm",
                _out_base_index=0,
                _scales_base_index=None,
                _all_bases=[x.new_empty(x.shape)],
            )
            return res[1]

        match.replace_by_example(
            repl,
            [kwargs[name] for name in tensor_args],
            # Inductor's decomposition table lowers new_empty to a real
            # tensor, which auto_functionalized_v2 rejects for a fake input.
            trace_fn=lambda fn, args: fwd_only(fn, args, get_decomp_fn=lambda: {}),
        )


def register_layer_norm_patterns(pass_dict: Any) -> None:
    for has_cast in (False, True):
        for affine in _AFFINE_VARIANTS:
            _register(pass_dict, has_cast, affine)
