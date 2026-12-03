# ******************************************************************************
# Copyright (c) 2024-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import operator
import torch
from torch._inductor.pattern_matcher import (
    PatternMatcherPass,
    register_graph_pattern,
    CallFunction,
    KeywordArg,
    Arg,
    Match,
    stable_topological_sort,
)
from torch._inductor import config
import functools
from ._utils import counters, is_valid_fp16, zentorch_sdpa_supports_dtype

# import the custom logging module
from ._logging import get_logger

at_ops = torch.ops.aten
zt_ops = torch.ops.zentorch

# make a logger for this file
logger = get_logger(__name__)

# pass patterns for the graph
pass_pattern = PatternMatcherPass()


# we will write checks and register_graph_patterns for the following ops
# embedding replacement
def is_embedding_op_replacable(match):
    # Constraints for valid tensors:
    # - Must be on CPU device (not CUDA/XLA/etc.)
    # - Must use strided (dense) layout (not sparse_coo, sparse_csr, mkldnn, etc.)

    # Any other constraints for the tensors will be explicitly mentioned
    # args[0]/args[1] are always weight/indices, regardless of how many trailing
    # optional args (padding_idx / scale_grad_by_freq / sparse) are present.

    # checks for the argument "weight"
    # Extract the weight tensor node (first argument to embedding)
    if not is_valid_fp16("zentorch_embedding", match):
        return False
    weight = match.args[0]

    weight_checks = (
        weight.meta["val"].device.type == "cpu"
        and weight.meta["val"].layout == torch.strided
    )

    # checks for the argument "indices"
    # Extract the indices tensor node (second argument to embedding)
    indices = match.args[1]

    # Validate indices tensor constraints:
    # - Must be 1D tensor (shape: [num_indices])
    #   Note: Some embedding ops support 2D+ indices; this enforces 1D only
    indices_checks = (
        indices.meta["val"].device.type == "cpu"
        and indices.meta["val"].layout == torch.strided
        and indices.meta["val"].ndim == 1
    )

    combined_checks = weight_checks and indices_checks

    if not combined_checks:
        logger.debug("Cannot replace aten embedding with zentorch embedding.")
        return False

    # All constraints (weight device/layout, indices device/layout/1-D) are
    # already captured in combined_checks above.
    return True


# aten.embedding -> zentorch_embedding.
#
# The pattern matcher requires the pattern's positional arg count to match the
# node exactly (see _TargetArgsExpr._match). dynamo omits trailing DEFAULT args
# and emits any non-default padding_idx / scale_grad_by_freq / sparse
# POSITIONALLY, so aten.embedding appears with 2..5 positional args:
#     embedding(weight, indices)                                    # all default
#     embedding(weight, indices, padding_idx)
#     embedding(weight, indices, padding_idx, scale_grad_by_freq)
#     embedding(weight, indices, padding_idx, scale_grad_by_freq, sparse)
# So we register one pattern per arity (mirroring the two-registration idiom
# used for sdpa below). The 2-arg KeywordArg pattern additionally covers the
# case where the optional args arrive as kwargs (normalize_function fills the
# rest from schema defaults). zentorch_embedding shares aten.embedding's
# positional arg order and defaults (padding_idx=-1, scale_grad_by_freq=False,
# sparse=False), so the omitted trailing args fall back to matching values.


@register_graph_pattern(
    CallFunction(
        at_ops.embedding,
        Arg(),
        Arg(),
        padding_idx=KeywordArg("padding_idx"),
        scale_grad_by_freq=KeywordArg("scale_grad_by_freq"),
        sparse=KeywordArg("sparse"),
    ),
    pass_dict=pass_pattern,
    extra_check=is_embedding_op_replacable,
)
def embedding_replacement(
    match, weight, indices, padding_idx, scale_grad_by_freq, sparse
):
    def repl(weight, indices, padding_idx, scale_grad_by_freq, sparse):
        counters["zentorch"]["zentorch_embedding"] += 1
        return zt_ops.zentorch_embedding(
            weight,
            indices,
            padding_idx=padding_idx,
            scale_grad_by_freq=scale_grad_by_freq,
            sparse=sparse,
        )

    match.replace_by_example(
        repl, [weight, indices, padding_idx, scale_grad_by_freq, sparse]
    )


@register_graph_pattern(
    CallFunction(at_ops.embedding, Arg(), Arg(), Arg()),
    pass_dict=pass_pattern,
    extra_check=is_embedding_op_replacable,
)
def embedding_replacement_padding_idx(match, weight, indices, padding_idx):
    def repl(weight, indices, padding_idx):
        counters["zentorch"]["zentorch_embedding"] += 1
        return zt_ops.zentorch_embedding(
            weight, indices, padding_idx=padding_idx
        )

    match.replace_by_example(repl, [weight, indices, padding_idx])


@register_graph_pattern(
    CallFunction(at_ops.embedding, Arg(), Arg(), Arg(), Arg()),
    pass_dict=pass_pattern,
    extra_check=is_embedding_op_replacable,
)
def embedding_replacement_scale_grad(
    match, weight, indices, padding_idx, scale_grad_by_freq
):
    def repl(weight, indices, padding_idx, scale_grad_by_freq):
        counters["zentorch"]["zentorch_embedding"] += 1
        return zt_ops.zentorch_embedding(
            weight,
            indices,
            padding_idx=padding_idx,
            scale_grad_by_freq=scale_grad_by_freq,
        )

    match.replace_by_example(
        repl, [weight, indices, padding_idx, scale_grad_by_freq]
    )


@register_graph_pattern(
    CallFunction(at_ops.embedding, Arg(), Arg(), Arg(), Arg(), Arg()),
    pass_dict=pass_pattern,
    extra_check=is_embedding_op_replacable,
)
def embedding_replacement_sparse(
    match, weight, indices, padding_idx, scale_grad_by_freq, sparse
):
    def repl(weight, indices, padding_idx, scale_grad_by_freq, sparse):
        counters["zentorch"]["zentorch_embedding"] += 1
        return zt_ops.zentorch_embedding(
            weight,
            indices,
            padding_idx=padding_idx,
            scale_grad_by_freq=scale_grad_by_freq,
            sparse=sparse,
        )

    match.replace_by_example(
        repl, [weight, indices, padding_idx, scale_grad_by_freq, sparse]
    )


# mm replacement
@register_graph_pattern(
    CallFunction(at_ops.mm, Arg(), Arg()),
    pass_dict=pass_pattern,
    extra_check=functools.partial(is_valid_fp16, "zentorch_mm"),
)
def mm_replacement(match, mat_1, mat_2):
    def repl(mat_1, mat_2):
        counters["zentorch"]["zentorch_mm"] += 1
        return zt_ops.zentorch_mm(mat_1, mat_2)

    match.replace_by_example(repl, [mat_1, mat_2])


# bmm replacement
@register_graph_pattern(
    CallFunction(at_ops.bmm, Arg(), Arg()),
    pass_dict=pass_pattern,
    extra_check=functools.partial(is_valid_fp16, "zentorch_bmm"),
)
def bmm_replacement(match, mat_1, mat_2):
    def repl(mat_1, mat_2):
        counters["zentorch"]["zentorch_bmm"] += 1
        return zt_ops.zentorch_bmm(mat_1, mat_2)

    match.replace_by_example(repl, [mat_1, mat_2])


# addmm->addmm_1dbias replacement
def is_bias_1d_tensor(match):
    # checks if self/bias tensor is 1-d or not
    # returns true if 1d bias tensor
    return match.args[0].meta["val"].ndim == 1


@register_graph_pattern(
    CallFunction(
        at_ops.addmm,
        Arg(),
        Arg(),
        Arg(),
        beta=KeywordArg("beta"),
        alpha=KeywordArg("alpha"),
    ),
    pass_dict=pass_pattern,
    extra_check=functools.partial(is_valid_fp16, "zentorch_addmm"),
)
def addmm_replacement(match, inp, mat_1, mat_2, *, beta, alpha):
    def repl(inp, mat_1, mat_2, beta, alpha):
        counters["zentorch"]["zentorch_addmm"] += 1
        return zt_ops.zentorch_addmm(inp, mat_1, mat_2, beta=beta, alpha=alpha)

    match.replace_by_example(repl, [inp, mat_1, mat_2, beta, alpha])


# baddbmm replacement
def is_baddbmm_replacable(match):
    # TODO: Below shape checks needs to be removed
    # ones the broadcast support for zentorch_baddbmm
    # op is added.
    if not is_valid_fp16("zentorch_baddbmm", match):
        return False
    add_shape = match.args[0].meta["val"].size()
    mat1_shape = match.args[1].meta["val"].size()
    mat2_shape = match.args[2].meta["val"].size()
    shape_check = (
        add_shape[0] == mat1_shape[0]
        and add_shape[1] == mat1_shape[1]
        and add_shape[2] == mat2_shape[2]
    )
    return all(match.args[i].meta["val"].ndim == 3 for i in range(0, 3)) and shape_check


@register_graph_pattern(
    CallFunction(
        at_ops.baddbmm,
        Arg(),
        Arg(),
        Arg(),
        beta=KeywordArg("beta"),
        alpha=KeywordArg("alpha"),
    ),
    pass_dict=pass_pattern,
    extra_check=is_baddbmm_replacable,
)
def baddbmm_replacement(match, add_1, mat_1, mat_2, *, beta, alpha):
    def repl(add_1, mat_1, mat_2, beta, alpha):
        counters["zentorch"]["zentorch_baddbmm"] += 1
        return zt_ops.zentorch_baddbmm(add_1, mat_1, mat_2, beta=beta, alpha=alpha)

    match.replace_by_example(repl, [add_1, mat_1, mat_2, beta, alpha])


# convolution replacement
def is_convolution_op_replaceable(match):
    from ._compile_backend import conv_config

    if not is_valid_fp16("zentorch_convolution", match):
        return False

    # Replace only if torch.grad is disabled as ZenDNN implements
    # Convolution for inference only.
    # Replace only if enable_zentorch_conv_flag is enabled
    if not torch.is_grad_enabled() and conv_config.enable_zentorch_conv_flag:
        if match.args[0].target == at_ops.clone.default:
            input = match.args[0].args[0].meta["val"]
        else:
            input = match.args[0].meta["val"]

        if match.args[1].target == at_ops.clone.default:
            weight = match.args[1].args[0].meta["val"]
        else:
            weight = match.args[1].meta["val"]

        if input.is_contiguous(
            memory_format=torch.channels_last
        ) and weight.is_contiguous(memory_format=torch.channels_last):
            return True
        return False
    return False


# when function args are more than 4, we will create a list to un-wrap.
conv_args = [Arg() for _ in range(9)]


@register_graph_pattern(
    CallFunction(at_ops.convolution, *conv_args),
    pass_dict=pass_pattern,
    extra_check=is_convolution_op_replaceable,
)
def convolution_replacement(match, *args):
    def repl(*args):
        counters["zentorch"]["zentorch_convolution"] += 1
        return zt_ops.zentorch_convolution(*args)

    match.replace_by_example(repl, [*args])


def _sdpa_logsumexp_is_live(node):
    """True when anything may read result 1 (logsumexp) of an SDPA call.

    zentorch_sdpa allocates that tensor and never writes it. Flash-attention
    backward reads it, so a joint forward/backward graph must keep the ATen op.

    Only a getitem of index 0, or a getitem of index 1 with no users, proves the
    result is unused. The tuple reaching the graph output, or any other
    consumer, is treated as live because it may expose result 1.
    """
    for user in node.users:
        if user.target is not operator.getitem or len(user.args) < 2:
            return True
        if user.args[1] != 0 and user.users:
            return True
    return False


def can_use_zentorch_sdpa(match):
    """Dtype/ISA gate plus a dead-logsumexp check. Anything else stays on ATen."""
    if _sdpa_logsumexp_is_live(match.output_node()):
        return False
    dtype = match.args[0].meta["val"].dtype
    return zentorch_sdpa_supports_dtype(dtype) and is_valid_fp16(
        "zentorch_sdpa", match
    )


def replace_with_zentorch_ops(fx_graph):
    GraphTransformObserver = functools.partial(
        torch.fx.passes.graph_transform_observer.GraphTransformObserver,
        subsystem="replace_with_zentorch_ops",
    )
    if config.pattern_matcher:
        if hasattr(at_ops, "_scaled_dot_product_flash_attention_for_cpu") and hasattr(
            zt_ops, "zentorch_sdpa"
        ):
            # sdpa replacement
            @register_graph_pattern(
                CallFunction(
                    at_ops._scaled_dot_product_flash_attention_for_cpu,
                    Arg(),
                    Arg(),
                    Arg(),
                    dropout_p=KeywordArg("dropout_p"),
                    is_causal=KeywordArg("is_causal"),
                    attn_mask=KeywordArg("attn_mask"),
                    scale=KeywordArg("scale"),
                ),
                pass_dict=pass_pattern,
                extra_check=can_use_zentorch_sdpa,
            )
            def sdpa_replacement(
                match: Match,
                query,
                key,
                value,
                dropout_p,
                is_causal,
                *,
                attn_mask,
                scale
            ):
                def repl(query, key, value, dropout_p, is_causal, attn_mask, scale):
                    counters["zentorch"]["zentorch_sdpa"] += 1
                    return zt_ops.zentorch_sdpa(
                        query,
                        key,
                        value,
                        dropout_p=dropout_p,
                        is_causal=is_causal,
                        attn_mask=attn_mask,
                        scale=scale,
                    )

                match.replace_by_example(
                    repl,
                    [query, key, value, dropout_p, is_causal, attn_mask, scale],
                )

            # dropout_p and is_causal are ambiguous arguments as they can be sent as
            # either positional or keyword args so we require two registrations
            @register_graph_pattern(
                CallFunction(
                    at_ops._scaled_dot_product_flash_attention_for_cpu,
                    Arg(),
                    Arg(),
                    Arg(),
                    KeywordArg("dropout_p"),
                    KeywordArg("is_causal"),
                    attn_mask=KeywordArg("attn_mask"),
                    scale=KeywordArg("scale"),
                ),
                pass_dict=pass_pattern,
                extra_check=can_use_zentorch_sdpa,
            )
            def sdpa_replacement_2(
                match: Match,
                query,
                key,
                value,
                dropout_p,
                is_causal,
                *,
                attn_mask,
                scale
            ):
                def repl(query, key, value, dropout_p, is_causal, attn_mask, scale):
                    counters["zentorch"]["zentorch_sdpa"] += 1
                    return zt_ops.zentorch_sdpa(
                        query,
                        key,
                        value,
                        dropout_p=dropout_p,
                        is_causal=is_causal,
                        attn_mask=attn_mask,
                        scale=scale,
                    )

                match.replace_by_example(
                    repl,
                    [query, key, value, dropout_p, is_causal, attn_mask, scale],
                )

        # fx_graph.owning module should return the GraphModule object that owns the graph
        assert fx_graph.owning_module is not None, "Graph has no owning module"
        GraphTransformObserver(fx_graph.owning_module, "pass_pattern").apply_graph_pass(
            pass_pattern.apply
        )
    fx_graph.lint()
    return fx_graph


def replace_with_composite_zentorch_ops(fx_graph: torch.fx.Graph) -> torch.fx.Graph:
    # TODO
    # As every custom/composite operator would have its own characteristics.
    # As there is no one frame that fits all, we need to have a seperate
    # function or replacement strategy for each composite operator.
    # This graph pass takes care of only straight chains of operators, so
    # pattern matcher based approach is the best for this.
    # As and when we have more composite operators, we can add them in the
    # pattern matcher and replace them with the respective zentorch ops.

    # As of now we'll proceed with a graph pass for embedding bag operator.
    # Remove this comment when the above TODO is resolved and the code is
    # pushed to pattern matcher based approach.

    for node in fx_graph.nodes:
        if node.target != at_ops._embedding_bag.default:
            continue
        if not is_valid_fp16("zentorch_embedding", node):
            continue
        users = list(node.users.keys())
        if len(users) != 1:
            logger.warning(
                "There are more than one users of aten embedding bag."
                "Removal of get-item node and replacement with zentorch op"
                "not possible."
            )
            continue

        user_node = users[0]
        if user_node.target != operator.getitem:
            logger.info(
                "The user of aten embedding bag is not a get-item node."
                "Cannot remove a non-get-item node from the graph and thus"
                "cannot replace aten embedding bag with zentorch op."
            )
            continue

        # Constraints for valid tensors:
        # - Must be on CPU device (not CUDA/XLA/etc.)
        # - Must use strided (dense) layout (not sparse_coo, sparse_csr, mkldnn, etc.)

        # Any other constraints for the tensors will be explicitly mentioned

        # checks for the argument "weight"
        # Extract the weight tensor node (first argument to embedding)
        weight = node.args[0]

        weight_checks = (
            weight.meta["val"].device.type == "cpu"
            and weight.meta["val"].layout == torch.strided
        )

        # checks for the argument "indices"
        # Extract the indices tensor node (second argument to embedding)
        indices = node.args[1]

        indices_checks = (
            indices.meta["val"].device.type == "cpu"
            and indices.meta["val"].layout == torch.strided
        )

        # checks for the argument "offsets"
        # Extract the offsets tensor node (third argument to embedding)
        offsets = node.args[2]

        offsets_checks = (
            offsets.meta["val"].device.type == "cpu"
            and offsets.meta["val"].layout == torch.strided
        )

        combined_checks = weight_checks and indices_checks and offsets_checks

        if not combined_checks:
            logger.debug(
                "Cannot replace aten embedding bag with zentorch embedding bag."
            )
            continue

        user_node.replace_all_uses_with(node)
        node.target = zt_ops.zentorch_embedding_bag.default
        fx_graph.erase_node(user_node)

    stable_topological_sort(fx_graph)
    fx_graph.lint()

    return fx_graph
