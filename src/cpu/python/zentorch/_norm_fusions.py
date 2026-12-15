# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Sandwich-norm fusion.

Sandwich-norm models (Gemma 2/3/4) normalize a sublayer output and fold it into
the residual stream straight away::

    h = rms_norm(x, weight)                  # post_attention_layernorm
    new_residual = h + residual
    out = rms_norm(new_residual, weight_residual)   # pre_feedforward_layernorm

``zentorch_norm_add_norm`` does all three in one pass, keeping ``h`` in a
per-row scratch.

These ops come from zentorch's vLLM IR providers: on CPU, vLLM sets
``ir_enable_torch_wrap=False``, so every ``vllm.ir.ops`` call is replaced by its
provider while Dynamo traces, and ``optimize`` already sees the zentorch ops.
This pass replaces either form:

* ``zentorch_rms_norm -> aten.add -> zentorch_rms_norm`` (Gemma 4);
* ``zentorch_rms_norm -> auto_functionalized(zentorch_add_rms_norm_)``
  (Gemma 3, whose second norm is vLLM's ``fused_add_rms_norm``; vLLM pins
  ``enable_auto_functionalized_v2=False``, so only v1 appears).

A norm usually reads a GEMM output nothing else reads. Inductor's own norm
writes over that buffer; a zentorch norm writing elsewhere costs a second
buffer's worth of memory traffic. So when the input has no other reader, the
fused op uses its in-place overload, and Inductor's reinplace pass does the
overwrite.

The provider puts ``zentorch_rms_norm`` in the graph so the sandwiches, and
then the int8 handoff to DA8W8 linears (``_rms_norm_int8_pass``), can match
it. ``zentorch_rms_norm_restore`` runs after both and sends every
``zentorch_rms_norm`` the provider emitted that neither took back to vLLM's
native impl, so Inductor generates that norm as it would without zentorch.
Eager calls never take the provider.

``ZENTORCH_NORM_FUSION=0`` turns all of this off: the zentorch ``rms_norm``
provider is not registered, and neither this pass nor the int8 handoff runs,
so the norms run as vLLM's native ones.
"""

import functools
import os

import torch
from torch._higher_order_ops.auto_functionalize import auto_functionalized
from torch._inductor import config
from torch._inductor.pattern_matcher import (
    PatternMatcherPass,
    fwd_only,
    register_replacement,
    stable_topological_sort,
)

from ._logging import get_logger
from ._utils import counters

logger = get_logger(__name__)

aten = torch.ops.aten
zt = torch.ops.zentorch

_METADATA_OPS = (aten.sym_size.int, aten.sym_stride.int, aten.sym_numel.default)

# Patterns are traced with this epsilon; `scalar_workaround` turns it into a
# matched argument, so they match any epsilon (the same one in both norms).
_TRACE_EPS = 1e-6


def norm_fusion_enabled():
    return os.getenv("ZENTORCH_NORM_FUSION", "1") == "1"


# Set by zentorch.vllm when it registers its ``rms_norm`` provider. Every
# ``zentorch_rms_norm`` in the graph is then the provider's, so the unfused ones
# can go back to native math; a direct call to the op is left alone.
restore_unfused_rms_norm = False


def _functionalized(op, **kwargs):
    """``auto_functionalized(op)`` as functionalization emits it: defaults filled in.

    It returns the op's result, then each mutated argument in schema order.
    """
    for arg in op._schema.arguments:
        if arg.name not in kwargs and arg.has_default_value():
            kwargs[arg.name] = arg.default_value
    return auto_functionalized(op, **kwargs)


# Patterns (norm = zentorch_rms_norm, w = weight, wr = weight_residual):
#
#   Sandwich forms:
#     _norm_add_norm          r' = norm(x, w) + r;  out = norm(r', wr)
#     _norm_add_norm_swapped  r' = r + norm(x, w);  out = norm(r', wr)
#     _norm_add_rms_norm      h  = norm(x, w);      zentorch_add_rms_norm_(h, wr, r)
#   any of these, if _fusable (r like x, contiguous; w, wr one dtype):
#       |-- only the match reads x  --> zentorch_norm_add_norm_     (out in x)
#       '-- otherwise               --> zentorch_norm_add_norm.out
#
#   _rms_norm               out = norm(x, w), left over after the sandwiches
#       '-- restore_unfused_rms_norm  --> vLLM's native rms_norm impl
#
# "Only the match reads x" also excludes graph inputs (_x_overwritable).
# Sandwich searches and replacements return (normalized output, new residual).


def _norm_add_norm(x, residual, weight, weight_residual, eps):
    new_residual = zt.zentorch_rms_norm(x, weight, eps) + residual
    return zt.zentorch_rms_norm(new_residual, weight_residual, eps), new_residual


def _norm_add_norm_swapped(x, residual, weight, weight_residual, eps):
    new_residual = residual + zt.zentorch_rms_norm(x, weight, eps)
    return zt.zentorch_rms_norm(new_residual, weight_residual, eps), new_residual


def _norm_add_rms_norm(x, residual, weight, weight_residual, eps):
    h = zt.zentorch_rms_norm(x, weight, eps)
    _, out, new_residual = _functionalized(
        zt.zentorch_add_rms_norm_.default,
        input=h, weight=weight_residual, residual=residual, epsilon=eps,
    )
    return out, new_residual


def _fused_inplace(x, residual, weight, weight_residual, eps):
    # Mutates [input, residual]: the output lands in `x`.
    _, out, new_residual = _functionalized(
        zt.zentorch_norm_add_norm_.default,
        input=x, weight=weight, weight_residual=weight_residual,
        residual=residual, epsilon=eps,
    )
    return out, new_residual


def _fused_out(x, residual, weight, weight_residual, eps):
    # Mutates [residual, out].
    _, new_residual, out = _functionalized(
        zt.zentorch_norm_add_norm.out,
        input=x, weight=weight, weight_residual=weight_residual,
        residual=residual, epsilon=eps, out=torch.empty_like(x),
    )
    return out, new_residual


def _rms_norm(x, weight, eps):
    return zt.zentorch_rms_norm(x, weight, eps)


def _rms_norm_native(x, weight, eps):
    # Only reached with restore_unfused_rms_norm set, so vLLM is loaded. Traced
    # per match, so the casts follow the matched dtypes.
    from vllm import ir

    return ir.ops.rms_norm.impls["native"].impl_fn(x, weight, eps)


def _fusable(match):
    # x and the weights already meet zentorch_rms_norm's contract (contiguous
    # 2-D rows, weights of the row size); the fused kernel also reads both
    # weights as one dtype and the residual row by row like x.
    x, r, w, wr = (
        match.kwargs[name].meta.get("val")
        for name in ("x", "residual", "weight", "weight_residual")
    )
    return (
        all(isinstance(t, torch.Tensor) for t in (x, r, w, wr))
        and r.shape == x.shape
        and r.dtype == x.dtype
        and r.is_contiguous()
        and w.dtype == wr.dtype
    )


def _x_overwritable(match):
    """Only the match reads ``x``, and ``x`` is no graph input."""
    x = match.kwargs["x"]
    readers = [u for u in x.users if u.target not in _METADATA_OPS]
    return x.op == "call_function" and all(u in match.nodes for u in readers)


# The pattern matcher takes each search pattern once per pass, so the in-place
# and `.out` fusions live in separate passes; the in-place one runs first.
_FUSE_INPLACE = PatternMatcherPass(pass_name="zentorch_norm_add_norm_inplace")
_FUSE_OUT = PatternMatcherPass(pass_name="zentorch_norm_add_norm_out")
_RMS_NORM_RESTORE = PatternMatcherPass(pass_name="zentorch_rms_norm_restore")


@functools.cache
def _register_patterns():
    rows = functools.partial(torch.randn, 4, 16, dtype=torch.bfloat16)
    weight = functools.partial(torch.ones, 16, dtype=torch.bfloat16)
    scalars = {"eps": _TRACE_EPS}

    for search in (_norm_add_norm, _norm_add_norm_swapped, _norm_add_rms_norm):
        inputs = [rows(), rows(), weight(), weight()]
        register_replacement(
            search, _fused_inplace, inputs, fwd_only, _FUSE_INPLACE,
            extra_check=lambda m: _fusable(m) and _x_overwritable(m),
            scalar_workaround=scalars,
        )
        register_replacement(
            search, _fused_out, inputs, fwd_only, _FUSE_OUT,
            extra_check=_fusable, scalar_workaround=scalars,
        )
    register_replacement(
        _rms_norm, _rms_norm_native, [rows(), weight()], fwd_only,
        _RMS_NORM_RESTORE, scalar_workaround=scalars,
    )


def zentorch_norm_fusions(fx_graph):
    """Fuse sandwich norms."""
    if not (config.pattern_matcher and norm_fusion_enabled()):
        return fx_graph
    _register_patterns()
    fused_inplace = _FUSE_INPLACE.apply(fx_graph)
    fused_out = _FUSE_OUT.apply(fx_graph)

    fused = fused_inplace + fused_out
    if fused:
        counters["zentorch"]["zentorch_norm_add_norm_inplace"] += fused_inplace
        counters["zentorch"]["zentorch_norm_add_norm_out"] += fused_out
        stable_topological_sort(fx_graph)
        fx_graph.lint()
        logger.info(
            "[zentorch] norm fusions: %d norm_add_norm (%d in place).",
            fused,
            fused_inplace,
        )
    return fx_graph


def zentorch_rms_norm_restore(fx_graph):
    """Return the provider's norms that no fusion took to native math."""
    if not (
        config.pattern_matcher and norm_fusion_enabled() and restore_unfused_rms_norm
    ):
        return fx_graph
    _register_patterns()
    restored = _RMS_NORM_RESTORE.apply(fx_graph)
    if restored:
        counters["zentorch"]["zentorch_rms_norm_restored"] += restored
        stable_topological_sort(fx_graph)
        fx_graph.lint()
        logger.info("[zentorch] %d unfused rms_norm back to native.", restored)
    return fx_graph
