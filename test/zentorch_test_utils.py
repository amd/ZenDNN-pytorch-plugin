# ******************************************************************************
# Copyright (c) 2024-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

from transformers import BertTokenizer
import random
import copy
import enum
import numpy as np
import torch
from torch._inductor import config
from torch.testing import FileCheck
from packaging.version import parse
from torch.testing._internal.common_utils import TestCase, run_tests, SEED  # noqa: F401

try:
    import zentorch

    # for pattern matcher
    from zentorch._utils import counters
    from zentorch._fp16_capabilities import is_fp16_capable, get_fp16_registry

    has_zentorch = True
except ImportError:
    zentorch = None
    counters = None
    has_zentorch = False

# libzentorch.so is not loaded when the runtime torch minor version differs from
# the build; only the stable-ABI ops are, out of libzentorch_stable.so. The
# compile backend and the _C pybind module go with it, so suites that drive
# torch.compile or the pattern-matcher counters gate on this rather than on
# has_zentorch. Ops present in both libraries keep running either way.
has_zentorch_full = bool(has_zentorch and not zentorch.__stable_abi_only__)


def has_zentorch_ops(*op_names):
    """True when every named op is registered by the library currently loaded.

    Tests for ops that have not been migrated to the stable ABI yet gate on this
    rather than on has_zentorch_full, so each one starts running by itself once
    its op becomes portable.
    """
    return has_zentorch and all(
        hasattr(torch.ops.zentorch, name) for name in op_names
    )


if has_zentorch and not hasattr(zentorch, "_C"):
    # Capabilities.cpp and WeightReorder.cpp register these as ops in both
    # libraries. Bind them onto the module under the names the tests already
    # use, so call sites stay identical across the two modes.
    class _StableCapabilities:
        @staticmethod
        def is_avx512_supported():
            return torch.ops.zentorch.zentorch_is_avx512_supported()

        @staticmethod
        def is_bf16_supported():
            return torch.ops.zentorch.zentorch_is_bf16_supported()

        @staticmethod
        def is_fp16_supported():
            return torch.ops.zentorch.zentorch_is_fp16_supported()

        @staticmethod
        def clear_weight_cache():
            return torch.ops.zentorch.zentorch_clear_weight_cache()

    zentorch._C = _StableCapabilities()

supported_dtypes = ["float32"]
supported_dtypes_def = []
qlinear_dtypes = []
freeze_opt = [True, False]
cpp_wrapper_opt = [True, False]
cpp_wrapper_def_opt = [False]

woq_group_size_def = [16]  # Per-channel tests should explicitly pass [None]
freeze_def_opt = [False]
woq_dtypes = []


# Per-dtype atol/rtol used by op tests that compare cpp output against
# a higher-precision oracle. Looser than torch.testing._internal defaults
# for bf16/fp16 because oracle is typically computed in fp32 and cast back.
_DEFAULT_TOLERANCES = {
    torch.float32: (1e-5, 1e-5),
    torch.bfloat16: (1e-2, 5e-3),
    torch.float16: (5e-3, 2e-3),
}


def default_tolerance(*dtypes: torch.dtype) -> tuple[float, float]:
    """Return (atol, rtol) — the loosest tolerance across the supplied dtypes.

    Used by op tests that compare cpp output against an oracle when input,
    state, or accumulation precisions differ (e.g. bf16 cpp vs fp32 oracle).
    Raises KeyError on an unknown dtype rather than silently defaulting.
    """
    if not dtypes:
        return 0.0, 0.0
    tols = [_DEFAULT_TOLERANCES[dt] for dt in dtypes]
    return max(t[0] for t in tols), max(t[1] for t in tols)


class DataTypes:

    mapDtypes = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "int": torch.int,
        "int8": torch.int8,
        "uint8": torch.uint8,
    }

    @classmethod
    def get_torch_type(cls, dtype: str):
        key = dtype.lower().strip()
        if key in cls.mapDtypes:
            return cls.mapDtypes[key]
        else:
            raise Exception("Unsupported DataType {dtype}")


class Range:
    def __init__(self, min: int, max: int):
        self.min = min
        self.max = max

    def get_min(self):
        return self.min

    def get_max(self):
        return self.max


B_RANGE = Range(1, 10)
M_RANGE = Range(2, 10)
K_RANGE = Range(2, 10)
N_RANGE = Range(2, 10)

# K values for zentorch_dynamic_qlinear: must be multiples of 4 (kernel constraint).
DYNAMIC_QLINEAR_K_OPT = [4, 8, 12, 16]

P_RANGE = Range(1, 11)
Q_RANGE = Range(1, 11)
MATRIX_DIM_1_RANGE = Range(60, 60)
MATRIX_DIM_2_RANGE = Range(40, 40)
MATRIX_DIM_3_RANGE = Range(30, 30)
MATRIX_DIM_4_RANGE = Range(50, 50)

CONV_BS_RANGE = Range(1, 1)  # batch size
CONV_C_RANGE = Range(3, 3)  # number of channels
CONV_H_RANGE = Range(64, 64)  # height
CONV_WD_RANGE = Range(64, 64)  # width
CONV_OC_RANGE = Range(16, 16)  # output channels
CONV_KH_RANGE = Range(3, 3)  # kernel height
CONV_KW_RANGE = Range(3, 3)  # kernel width
CONV_DILATION2 = [[2, 2]]

EMB_R_RANGE = Range(11, 20)
EMB_W_RANGE = Range(1, 15)
# indices_size for quantized-embedding tests must be >= 2 so that
# torch.randint(1, indices_size, ...) used in offset generation is valid
# (requires high > low, i.e. indices_size > 1).
QUANT_EMB_W_RANGE = Range(2, 15)
QUANT_EMB_NUM_RANGE = Range(11, 20)
EMB_D_RANGE = Range(2, 512)
# embedding_dim values for quantized-embedding tests; must be multiples of 8
# because the int4 AWQ packer packs 8 values per 32-bit word (shape[1] // 8).
# Values < 8 produce an empty packed tensor; non-multiples silently drop tail
# columns, making the packed-weight path inconsistent with the reference.
QUANT_EMB_D_RANGE = [8, 16, 32]
EMB_MLP_OPT = [2]
EMB_NUM_OF_BAGS = Range(1, 3)

MM_INPUT_SCALER_RANGE = Range(100, 100)

WOQ_M_RANGE = Range(1, 10)
WOQ_X_RANGE = Range(1, 10)
WOQ_Y_RANGE = Range(1, 10)
WOQ_K_RANGE = Range(3, 10)
WOQ_QZEROS_NONZERO_DIM_RANGE = Range(15, 15)

# DA8W4 (packed-s4 zentorch_dynamic_qlinear) shape sweep:
#   (in_features / group_size) % 4 == 0 (kernel), in_features % 8 == 0 (repack)
#   in_features = group_size * multiplier
# E2M1 tests reuse only WOQ_INT4_BATCH_RANGE (shapes: WOQ_MXFP4_*).
WOQ_INT4_BATCH_RANGE = [1, 2, 3, 4, 5, 6, 7, 8]
WOQ_INT4_OUT_FEATURES_OPT = [64, 128]
WOQ_INT4_GROUP_SIZE_OPT = [128, 256]
WOQ_INT4_IN_FEATURES_MULT_OPT = [256, 512, 1024]

# Weight-dtype mode enum for group-matmul tests


class GroupMatmulWeights(enum.Enum):
    FP32 = "FP32"
    INT8 = "int8"
    INT8_SQUARE = "int8_square"


GROUP_MATMUL_WEIGHTS_DEF = GroupMatmulWeights.FP32

# group_matmul vars
GROUP_MATMUL_NUM_EXPERTS = Range(2, 8)
GROUP_MATMUL_M_VALUES = Range(2, 16)
GROUP_MATMUL_K_VALUES = [1, 2, 3, 4, 5, 6, 7, 8]
GROUP_MATMUL_N_VALUES = Range(1, 8)
GROUP_MATMUL_D_VALUES = [16, 32]
GROUP_MATMUL_K_OUT_VALUES = [32, 64]
GROUP_MATMUL_TOPK_VALUES = [2, 4]
GROUP_MATMUL_NUM_TOKENS_VALUES = [8, 16]
GROUP_MATMUL_INT8_K_VALUES = [4, 8]
GROUP_MATMUL_INT8_GATED_K_VALUES = [8, 16]
GROUP_MATMUL_BIAS_OPTIONS = [True, False]

# Packed-s4 contraction dims, drawn only when a test supplies them, so the
# strategy defaults are empty and cost nothing for the other precisions.
GROUP_MATMUL_HIDDEN_VALUES_DEF = []
GROUP_MATMUL_INTER_VALUES_DEF = []
GROUP_MATMUL_GROUP_SIZE_VALUES_DEF = []

# DA8W4 contraction dims only: int32-packed s4 needs every K dim to be a
# multiple of 8 and of the group size, with >= 2 groups. Expert count, M, topk
# and token count carry no such constraint and reuse the GROUP_MATMUL_* lists.
GROUP_MATMUL_DA8W4_HIDDEN_VALUES = [64, 128]
GROUP_MATMUL_DA8W4_INTER_VALUES = [64, 128]
GROUP_MATMUL_DA8W4_GROUP_SIZE_VALUES = [32]

# MXFP4 contraction dims only: two E2M1 codes share a byte and the block is
# fixed at 32, so every K dim is an even multiple of 32 with >= 2 groups. 288
# and 2880 are gpt-oss-shaped in not being powers of two.
GROUP_MATMUL_MXFP4_HIDDEN_VALUES = [128, 288]
GROUP_MATMUL_MXFP4_INTER_VALUES = [64, 96]
GROUP_MATMUL_MXFP4_GROUP_SIZE_VALUES = [32]
WOQ_MXFP4_IN_FEATURES_OPT = [256, 2880]
WOQ_MXFP4_OUT_FEATURES_OPT = [64, 96]
WOQ_MXFP4_GROUP_SIZE_OPT = [32]

MM_ADD_1D_M_RANGE = Range(148, 148)
MM_ADD_1D_K_RANGE = Range(384, 384)
MM_ADD_1D_N_RANGE = Range(54, 54)
MM_ADD_2D_M_RANGE = Range(256, 256)
MM_ADD_2D_K_RANGE = Range(32, 32)
MM_ADD_2D_N_RANGE = Range(512, 512)
MM_ADD_3D_M_RANGE = Range(256, 256)
MM_ADD_3D_K_RANGE = Range(32, 32)
MM_ADD_3D_N_RANGE = Range(512, 512)
MM_ADD_3D_P_RANGE = Range(4, 4)
MM_ADD_3D_Q_RANGE = Range(64, 64)

# rms_norm vars
RMS_BATCH_SIZE_RANGE = Range(1, 8)
RMS_HIDDEN_SIZE_RANGE = Range(16, 256)

if has_zentorch and zentorch._C.is_bf16_supported():
    woq_dtypes.append("bfloat16")


# Zentorch qlinear_* ops currently only support Float32 data type.
if has_zentorch and zentorch._C.is_avx512_supported():
    qlinear_dtypes.append(("float32"))
else:
    print("Warning: Skipping zentorch qlinear Testcases since they are not \
supported on this hardware")


if has_zentorch and zentorch._C.is_bf16_supported():
    supported_dtypes.append(("bfloat16"))
else:
    print("Warning: Skipping Bfloat16 Testcases since they \
are not supported on this hardware")

if has_zentorch and zentorch._C.is_fp16_supported():
    supported_dtypes.append(("float16"))
else:
    print("Warning: Skipping float16 Testcases since they \
are not supported on this hardware")

include_last_offset_opt = [True, False]
INCLUDE_LAST_OFFSET_OPT_DEF = [False]
scale_grad_opt = [True, False]
SCALE_GRAD_OPT_DEF = [False]
mode_opt = [0, 1, 2]
MODE_OPT_DEF = [0]
sparse_opt = [True, False]
SPARSE_OPT_DEF = [False]
input_dim_opt = [2, 3, 4]
INPUT_DIM_OPT_DEF = [2]
batch_opt = [1, 4, 16, 24, 32]
in_features_opt = [32, 64, 128]
out_features_opt = [32, 48, 64]
woq_bias_opt = [True, False]
q_weight_list_opt = [0, 1]
Q_WEIGHT_LIST_OPT_DEF = [0]
bias_opt = [0, 1]
BIAS_OPT_DEF = [0]
woq_qzeros_opt = [0, 1]
group_size_opt = [-1, 1, 2, 3, 4, 5, 7, 8, 10]
group_size_def_opt = [-1]
q_granularity_opt = [
    "per_tensor",
    "per_channel",
]
Q_GRANULARITY_OPT_DEF = ["per_tensor"]
q_zero_points_dtype_opt = [
    "int8",
    "uint8",
]
Q_ZERO_POINTS_DTYPE_OPT_DEF = ["int8"]
q_linear_dtype_opt = [
    "float32",
    "bfloat16",
    "int8",
    "uint8",
]
Q_LINEAR_DTYPE_OPT_DEF = ["float32"]
conv_stride = [[1, 1], [2, 2]]
conv_stride_def = [[1, 1]]
conv_padding = [[0, 0], [1, 1]]
conv_padding_def = [[0, 0]]
seq_length_opt = [384, 512]
SEQ_LENGTH_OPT_DEF = [384]
batch_size_opt = [1, 4, 8]
BATCH_SIZE_OPT_DEF = [1]
mask_type_opt = ["none", "float", "bfloat16", "bool"]
MASK_OPT_DEF = ["none"]
num_heads_opt = [12, 16]
NUM_HEADS_OPT_DEF = [12]
head_dim_opt = [32, 64]
HEAD_DIM_OPT_DEF = [32]
# (num_heads, kv_num_heads) pairs, kv_num_heads must divide num_heads
gqa_head_config_opt = [(8, 1), (8, 2), (8, 4), (12, 2), (12, 4), (16, 4), (16, 8)]
gqa_mask_type_opt = ["none", "float", "causal"]

at_ops = torch.ops.aten
zt_ops = torch.ops.zentorch

qlinear_eltwise_map = {
    "relu": (torch.nn.ReLU(), zt_ops.zentorch_qlinear_relu.default),
    "sigmoid": (torch.nn.Sigmoid(), zt_ops.zentorch_qlinear_sigmoid.default),
    # TODO: Enable once silu, gelu_erf, gelu_tanh fusions are supported
    # with qlinear
    # "silu": (torch.nn.SiLU(), zt_ops.zentorch_qlinear_silu.default),
    # "gelu_erf": (torch.nn.GELU(), zt_ops.zentorch_qlinear_gelu_erf.default),
    # "gelu_tanh": (
    #     torch.nn.GELU(approximate="tanh"),
    #     zt_ops.zentorch_qlinear_gelu_tanh.default,
    # ),
}
QLINEAR_ELTWISE_OPT_DEF = ["relu"]


def set_seed(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


# when calling the torch.compile flow, we need inference_mode decorator
# that is not needed when invoking zentorch ops directly
def reset_dynamo():
    # if TorchVersion(torch.__version__) < "2.3":
    #     torch._dynamo.reset()
    # Though dynamo reset is not needed for switching between backends
    # it will still help us in clearing the cache
    # if cache limit has reached new compile backends
    # wouldn't be pass through zentorch.optimize
    # WARNING: torch._dynamo hit config.cache_size_limit (8)
    torch._dynamo.reset()
    # Imported rather than reached through torch._functorch._aot_autograd: the
    # parent module only grows that attribute once the submodule is imported,
    # which normally happens as a side effect of loading zentorch's compile
    # backend. That does not load when only the portable library is present.
    from torch._functorch._aot_autograd import autograd_cache

    autograd_cache.AOTAutogradCache.clear()


def compiled_frozen_reference(ref_model, *inputs):
    """Run a reference nn.Module through torch.compile (Inductor) with freezing.

    Resets Dynamo before compiling and restores the global Inductor
    ``freezing`` config afterwards so it does not leak into later tests.
    """
    reset_dynamo()
    from torch._inductor import config

    prev_freezing = config.freezing
    config.freezing = True
    try:
        compiled_ref = torch.compile(ref_model.eval(), backend="inductor")
        return compiled_ref(*inputs)
    finally:
        config.freezing = prev_freezing


# This function is used to remove fp16 from supported_dtypes
# if the op is not fp16 capable/op is None
def update_supported_dtypes(supported_dtypes, op_name=None):
    if "float16" in supported_dtypes:
        if op_name is None:
            return [dtype for dtype in supported_dtypes if dtype != "float16"]
        ops = get_fp16_registry().keys()
        if op_name in ops:
            if not is_fp16_capable(op_name):
                return [dtype for dtype in supported_dtypes if dtype != "float16"]
            else:
                return supported_dtypes
        else:
            raise ValueError(f"Incorrect op for capability check: {op_name}")
    return supported_dtypes


# Method to handle test with freezing enable
# and parameterized based on freezing option. Restores the global freezing
# config so it does not leak into later tests.
def test_with_freeze_opt(compiled_graph, inputs, freeze_opt):
    if not isinstance(inputs, (tuple, list)):
        inputs = (inputs,)
    prev_freezing = config.freezing
    config.freezing = freeze_opt
    try:
        return compiled_graph(*inputs)
    finally:
        config.freezing = prev_freezing


# Runs a backend='zentorch' compiled graph under the given freeze / cpp_wrapper
# config and returns (output, cpp_code).
#
# This is the single entry point for the AOTI (cpp_wrapper) model tests. It
# supports the two pillars PyTorch uses to test its own AOTI / cpp_wrapper
# integration (see test/inductor/test_aot_inductor_utils.py):
#   Pillar 1 (numerical): the caller compares `output` against an eager
#                         reference (assertEqual / allclose).
#   Pillar 2 (codegen):   under cpp_wrapper, `cpp_code` is the generated C++
#                         wrapper source; the caller FileChecks it for the op's
#                         AOTI C-shim (aoti_torch_cpu_zentorch_*), analogous to
#                         PyTorch's code_check_count. `cpp_code` is None when
#                         cpp_wrapper is False (no C++ is generated).
#
# ---------------------------------------------------------------------------
# WHY THE AOTI cpp_wrapper TESTS RAISE THE HYPOTHESIS DEADLINE (time_out)
# ---------------------------------------------------------------------------
# This explanation lives here once; the individual tests just pass a large
# `time_out=...` and point back to it.
#
# With cpp_wrapper=True, Inductor does not run a Python wrapper -- it emits a C++
# wrapper and invokes the system C++ compiler (gcc) to build a shared object.
# The FIRST cpp_wrapper=True example a test draws is a *cold* compile (the
# on-disk Inductor/codecache is not yet populated for that graph), and building
# the wrapper .so takes ~15-20s. That single example therefore blows past
# Hypothesis's default 10s per-example deadline.
#
# It is not enough to just be slow, either: when an example exceeds the
# deadline, Hypothesis *re-runs* it to check reproducibility. The re-run now
# hits the warm codecache and finishes in ~ms, so Hypothesis observes wildly
# inconsistent timings for the "same" example and fails the test with an
# "unreliable test timings" / flaky-deadline error rather than a clean failure.
#
# Passing a raised per-example deadline (time_out=60000, i.e. 60s) makes the
# deadline reflect the real, one-time cold-compile cost and removes this
# flakiness. 60s is ~3-4x the measured ~16s cold compile, so it absorbs CI
# variance without masking a genuine hang. The pre-existing AOTI shim tests
# (dynamic_qlinear, fused_moe, ...) already do this; every cpp_wrapper test
# built on this helper should too. (A few TestCase
# hypothesis iterators -- e.g. hypothesis_params_quant_emb_itr -- do not accept
# a `time_out` argument and instead use a fixed class-level deadline, so those
# tests cannot raise it per-test.)
#
# To keep this one cold compile from being paid on *every* swept example (it
# roughly doubled the presub), the strategy wrappers pin cpp_wrapper=True to a
# single example per test method via pin_cpp_wrapper_once() -- the codegen
# (Pillar 2) shim check is config-independent, so one build suffices, while the
# numerical (Pillar 1) sweep keeps running across the full grid on the cheap
# Python-wrapper path. The raised deadline still applies to that one example.
#
# The existing Hypothesis infra is otherwise unchanged -- callers invoke this
# from inside the same hypothesis_params_*_itr sweeps.
def test_with_freeze_opt_and_cpp_wrapper(
    compiled_graph, inputs, freeze_opt, cpp_wrapper=False
):
    if not isinstance(inputs, (tuple, list)):
        inputs = (inputs,)
    prev_freezing = config.freezing
    prev_cpp_wrapper = config.cpp_wrapper
    try:
        config.freezing = freeze_opt
        config.cpp_wrapper = cpp_wrapper
        if not cpp_wrapper:
            return compiled_graph(*inputs), None
        # Capture the generated C++ wrapper via the "output_code" artifact
        # logger (torch._inductor.codecache emits it with output_code_log.debug
        # on every compile). We intentionally do NOT use
        # torch._inductor.utils.run_and_get_cpp_code here: it sets
        # config.debug=True, which writes debug artifacts and slows the
        # cpp_wrapper compile enough to blow Hypothesis's per-example deadline
        # on tests that use the default deadline. Attaching a handler and
        # raising the logger level is all we need to capture the code.
        import io
        import logging
        from torch._inductor.codecache import output_code_log

        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        output_code_log.addHandler(handler)
        prev_level = output_code_log.level
        output_code_log.setLevel(logging.DEBUG)
        try:
            result = compiled_graph(*inputs)
        finally:
            output_code_log.setLevel(prev_level)
            output_code_log.removeHandler(handler)
        return result, buf.getvalue()
    finally:
        config.cpp_wrapper = prev_cpp_wrapper
        config.freezing = prev_freezing


def compare_inductor_vs_zentorch(
    test_case, model, inputs, freeze_opt, cpp_wrapper, atol=1e-3, rtol=1e-3,
    shim_name=None,
):
    """Compile `model` with backend='inductor' (reference) and
    backend='zentorch' (candidate, under the drawn freeze/cpp_wrapper), and
    assert the outputs match tightly -- they run the same kernel, so the only
    difference is the compile/codegen path (incl. the AOTI shim).

    Shared by the dynamic-qlinear-family model tests (DA8W8, DA8W4).

    `shim_name` optionally adds the Pillar-2 codegen assertion: under
    cpp_wrapper the generated C++ must call that AOTI C-shim. Left None the
    check is skipped, so callers that only want the numerical comparison are
    unaffected."""
    if not isinstance(inputs, (tuple, list)):
        inputs = (inputs,)

    reset_dynamo()
    ref_model = copy.deepcopy(model)
    inductor_graph = torch.compile(ref_model, backend="inductor")
    inductor_out = inductor_graph(*inputs)

    reset_dynamo()
    zentorch_graph = torch.compile(model, backend="zentorch")
    counters["zentorch"].clear()
    zentorch_out, cpp_code = test_with_freeze_opt_and_cpp_wrapper(
        zentorch_graph, inputs, freeze_opt, cpp_wrapper
    )

    # Optional keepalive: retain the most recent models/graphs so a freed
    # frozen-weight buffer isn't reused (stale hit in ZenDNN's pointer-keyed
    # const-weight cache). Bounded to the last `_cmp_keepalive_max` (default 16).
    keepalive = getattr(test_case, "_cmp_keepalive", None)
    if keepalive is not None:
        keepalive.append((model, ref_model, inductor_graph, zentorch_graph))
        max_keep = getattr(test_case, "_cmp_keepalive_max", 16)
        if max_keep is not None and len(keepalive) > max_keep:
            del keepalive[:-max_keep]

    test_case.assertEqual(zentorch_out.dtype, inductor_out.dtype)
    test_case.assertEqual(zentorch_out, inductor_out, atol=atol, rtol=rtol)

    # Pillar 2 (codegen): op lowers to its AOTI C-shim (see the deadline note
    # above test_with_freeze_opt_and_cpp_wrapper).
    if cpp_wrapper and shim_name:
        FileCheck().check(shim_name).run(cpp_code)


# Singleton class definition
class Singleton(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]


# Base test case class with common methods
class BaseZentorchTestCase(TestCase):
    def setUp(self):
        set_seed()

    def tearDown(self):
        # Clear ZenDNN's matmul weight-reorder caches after every test.
        if has_zentorch:
            zentorch._C.clear_weight_cache()
        super().tearDown()

    def skip_if_bfloat16_path_issue(self, dtype):
        if dtype == "bfloat16":
            self.skipTest("Skipping it due to issue with BF16 path.")

    def skip_if_bfloat16_unsupported_hardware(self):
        if not zentorch._C.is_bf16_supported():
            self.skipTest(
                "Warning: Skipping Bfloat16 Testcases since they are not "
                + "supported on this hardware"
            )

    def skip_if_bfloat16_not_yet_supported(self, dtype):
        if dtype == "bfloat16":
            self.skipTest(
                "Warning: Skipping Bfloat16 Testcases since they are not "
                + "yet supported"
            )


print("Seed is", SEED)
set_seed(SEED)

skip_test_pt_2_0 = False
skip_test_pt_2_1 = False
skip_test_pt_2_3 = False
skip_test_pt_2_4 = False

# Get the current version of torch
torch_version = torch.__version__

# Parse the version
parsed_version = parse(torch_version)
if parsed_version.major == 2 and parsed_version.minor == 0:
    skip_test_pt_2_0 = True

if parsed_version.major == 2 and parsed_version.minor == 1:
    skip_test_pt_2_1 = True

if parsed_version.major == 2 and parsed_version.minor < 3:
    skip_test_pt_2_3 = True

if parsed_version.major == 2 and parsed_version.minor < 4:
    skip_test_pt_2_4 = True


# Unified Test_Data class
class Test_Data(metaclass=Singleton):
    def __init__(self):
        # Define the dtypes attribute
        self.dtypes = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "int": torch.int,
            "int8": torch.int8,
            "uint8": torch.uint8,
        }

    def create_llm_data(self, dtype="float32"):
        # Add data if required in llm_tests
        pass

    def create_pretrained_model_data(
        self, dtype="float32", model_name="bert-large-uncased"
    ):
        batch_size = random.randint(1, 100)
        # torch.rand() is not supported for integer
        # since we have some int tests that calls create_pretrained_model_data with
        # dtype torch.int - we need to handle the creation
        # of input_scalar for that case
        self.input3d = torch.randn(batch_size, 3, 224, 224).type(self.dtypes[dtype])
        input_text = "This is a sample input sentence for testing Bert Model."
        tokenizer = BertTokenizer.from_pretrained(model_name)
        input_ids = tokenizer.encode(input_text, add_special_tokens=True)
        self.input_tensor = torch.tensor(input_ids).unsqueeze(0)

    def create_unittest_data(self, dtype="float32", group_size=-1):
        torch_type = self.get_torch_type(dtype)
        self.b, self.m, self.k, self.n = (
            torch.randint(1, 11, (1,)).item() for _ in range(4)
        )

        # m*k, k*n, m*n
        self.x = torch.randn(self.m, self.k).type(torch_type)
        self.y = torch.randn(self.k, self.n).type(torch_type)
        self.result = torch.zeros(self.m, self.n).type(torch_type)

        self.input = torch.randn(self.m, self.n).type(torch_type)
        self.input1d = torch.randn(self.n).type(torch_type)
        # torch.rand() is not supported for integer
        # since we have some int tests that calls create_unittest_data with
        # dtype torch.int - we need to handle the creation
        # of input_scalar for that case
        if torch_type in [torch.bfloat16, torch.float32, torch.float16]:
            self.input_scalar = torch.rand(()).type(torch_type)
        else:
            self.input_scalar = torch.randint(0, 100, ()).type(torch_type)

        self.empty_bias = torch.zeros(0).type(torch_type)
        self.result_m = torch.zeros(int(self.m)).type(torch_type)
        self.result_1 = torch.zeros(1).type(torch_type)

        self.A = torch.randn(self.m, 1).type(torch_type)
        self.B = torch.randn(1, self.m).type(torch_type)

        # b*m*k, b*k*n, b*m*n
        self.x3d = torch.randn(self.b, self.m, self.k).type(torch_type)
        self.y3d = torch.randn(self.b, self.k, self.n).type(torch_type)
        self.input3d = torch.randn(self.b, self.m, self.n).type(torch_type)

        self.R = torch.randint(11, 20, (1,)).item()
        self.W = torch.randint(1, 15, (1,)).item()
        self.embedding_matrix = torch.randn(self.R, 3).type(torch_type)
        self.emb_input = torch.randint(0, self.R, (self.W,))
        self.offsets = torch.tensor([0, self.W])
        self.mlp_inputs = torch.randn(2, self.k)

        self.M = [
            torch.randn(60, 30).type(torch_type),
            torch.randn(30).type(torch_type),
        ]
        self.T1 = [torch.randn(2, 30, 30).type(torch_type)]
        self.x1 = [
            torch.randn(60, 40).type(torch_type),
            torch.randn(40, 60).transpose(0, 1).type(torch_type),
        ]

        self.y1 = [
            torch.randn(40, 30).type(torch_type),
            torch.randn(30, 40).transpose(1, 0).type(torch_type),
        ]

        self.M2 = torch.randn(60, 30, 50).type(torch_type)
        self.M3 = torch.randn(50).type(torch_type)

        self.x2 = [
            torch.randn(60, 30, 40).type(torch_type),
            torch.randn(60, 40, 30).transpose(1, 2).type(torch_type),
            torch.randn(30, 60, 40).transpose(0, 1).type(torch_type),
        ]

        self.y2 = [
            torch.randn(60, 40, 50).type(torch_type),
            torch.randn(60, 50, 40).transpose(1, 2).type(torch_type),
            torch.randn(50, 40, 60).transpose(0, 2).type(torch_type),
        ]

        # Test data for serialized zentorch_qlinear.
        self.y_int8_square = [
            torch.randint(-128, 127, (self.k, self.k)).type(torch.int8),
        ]
        self.bias_for_qlinear_square = [
            None,
            torch.randn(self.k).type(torch_type),
        ]
        self.y_scales_square = {
            "per_tensor": torch.randn((1,)).type(torch.float32),
            "per_channel": torch.randn(self.k).type(torch.float32),
        }
        self.y_zero_points_square = {
            "per_tensor": torch.tensor(0).type(torch.int8),
            "per_channel": torch.zeros(self.k).type(torch.int8),
        }
        self.p, self.q = (torch.randint(1, 11, (1,)).item() for _ in range(2))

        self.x_for_qlinear = {
            "float32": {
                2: torch.randn(self.m, self.k).type(torch.float32),
                3: torch.randn(self.m, self.p, self.k).type(torch.float32),
                4: torch.randn(self.m, self.p, self.q, self.k).type(torch.float32),
            },
            "bfloat16": {
                2: torch.randn(self.m, self.k).type(torch.bfloat16),
                3: torch.randn(self.m, self.p, self.k).type(torch.bfloat16),
                4: torch.randn(self.m, self.p, self.q, self.k).type(torch.bfloat16),
            },
            "float16": {
                2: torch.randn(self.m, self.k).type(torch.float16),
                3: torch.randn(self.m, self.p, self.k).type(torch.float16),
                4: torch.randn(self.m, self.p, self.q, self.k).type(torch.float16),
            },
            "int8": {
                2: torch.randint(-128, 127, (self.m, self.k)).type(torch.int8),
                3: torch.randint(-128, 127, (self.m, self.p, self.k)).type(torch.int8),
                4: torch.randint(-128, 127, (self.m, self.p, self.q, self.k)).type(
                    torch.int8
                ),
            },
            "uint8": {
                2: torch.randint(0, 255, (self.m, self.k)).type(torch.uint8),
                3: torch.randint(0, 255, (self.m, self.p, self.k)).type(torch.uint8),
                4: torch.randint(0, 255, (self.m, self.p, self.q, self.k)).type(
                    torch.uint8
                ),
            },
        }
        self.y_int8 = [
            torch.randint(-128, 127, (self.k, self.n)).type(torch.int8).t(),
            torch.randint(-128, 127, (self.n, self.k)).type(torch.int8),
        ]
        self.binary_input = {
            2: torch.randn(self.m, self.n),
            3: torch.randn(self.m, self.p, self.n),
            4: torch.randn(self.m, self.p, self.q, self.n),
        }
        self.bias_for_qlinear = [
            None,
            torch.randn(self.n).type(torch_type),
        ]
        self.x_scales = {
            "per_tensor": torch.randn((1,)).type(torch.float32),
        }
        self.x_zero_points = {
            "per_tensor": {
                "float32": {
                    # Scalar Tensor
                    "int8": torch.tensor(0).type(torch.int8),
                    # 1D Tensor
                    "uint8": torch.randint(0, 255, (1,)).type(torch.uint8),
                },
                "bfloat16": {
                    # Scalar Tensor
                    "int8": torch.tensor(0).type(torch.int8),
                    # 1D Tensor
                    "uint8": torch.randint(0, 255, (1,)).type(torch.uint8),
                },
                "float16": {
                    # Scalar Tensor
                    "int8": torch.tensor(0).type(torch.int8),
                    # 1D Tensor
                    "uint8": torch.randint(0, 255, (1,)).type(torch.uint8),
                },
                "int8": {
                    # 1D Tensor
                    "int8": torch.zeros(1).type(torch.int8),
                    # Scalar Tensor
                    "uint8": torch.tensor(0).type(
                        torch.int8
                    ),  # made it int8 as uint8 is not supported
                },
                "uint8": {
                    "int8": torch.randint(0, 255, (1,)).type(
                        torch.uint8
                    ),  # made it uint8 as int8 is not supported
                    "uint8": torch.randint(0, 255, (1,)).type(torch.uint8),
                },
            },
        }
        self.y_scales = {
            "per_tensor": torch.randn((1,)).type(torch.float32),
            "per_channel": torch.randn(self.n).type(torch.float32),
        }
        self.y_zero_points = {
            "per_tensor": torch.tensor(0).type(torch.int8),
            "per_channel": torch.zeros(self.n).type(torch.int8),
        }
        self.output_scales = {
            "per_tensor": {
                "float32": {
                    "positive_scales": None,
                    # "negative_scales" : None,
                },
                "bfloat16": {
                    "positive_scales": None,
                    # "negative_scales" : None,
                },
                "float16": {
                    "positive_scales": None,
                    # "negative_scales" : None,
                },
                "uint8": {
                    "positive_scales": torch.rand((1,)).type(torch.float32),
                    # "negative_scales" : torch.rand((1,)).type(torch.float32) * -1,
                },
                "int8": {
                    "positive_scales": torch.rand((1,)).type(torch.float32),
                    # "negative_scales" : torch.rand((1,)).type(torch.float32) * -1,
                },
            }
        }
        self.output_zero_points = {
            "per_tensor": {
                "float32": None,
                "bfloat16": None,
                "float16": None,
                "uint8": torch.randint(0, 255, (1,)).type(torch.uint8),
                "int8": torch.zeros(1).type(torch.int8),
            },
        }
        self.wrong_scales_per_channel = torch.randn(self.n + 1).type(torch.float32)
        self.wrong_zero_points_per_channel = torch.zeros(self.n + 1).type(torch.int8)

        self.woq_m, self.woq_x, self.woq_y = (
            torch.randint(1, 11, (1,)).item() for _ in range(3)
        )
        self.woq_group_size = group_size
        self.packing_ratio = 8
        if group_size == -1:
            self.woq_k = torch.randint(3, 11, (1,)).item() * self.packing_ratio
            group_size = self.woq_k
        else:
            self.woq_k = (
                torch.randint(3, 11, (1,)).item() * self.packing_ratio * group_size
            )
        # This is done for supporting the add/mul operation in unit test.
        self.woq_n = self.woq_k

        self.woq_input = {
            2: torch.randn(self.woq_m, self.woq_k).type(torch_type),
            3: torch.randn(self.woq_m, self.woq_y, self.woq_k).type(torch_type),
            4: torch.randn(self.woq_m, self.woq_x, self.woq_y, self.woq_k).type(
                torch_type
            ),
        }
        self.woq_add = {
            2: torch.randn(self.woq_m, self.woq_n).type(torch_type),
            3: torch.randn(self.woq_m, self.woq_y, self.woq_n).type(torch_type),
            4: torch.randn(self.woq_m, self.woq_x, self.woq_y, self.woq_n).type(
                torch_type
            ),
        }
        self.woq_mul = {
            2: torch.randn(self.woq_m, self.woq_n).type(torch_type),
            3: torch.randn(self.woq_m, self.woq_y, self.woq_n).type(torch_type),
            4: torch.randn(self.woq_m, self.woq_x, self.woq_y, self.woq_n).type(
                torch_type
            ),
        }
        woq_qweight = torch.randn(self.woq_k, self.woq_n // self.packing_ratio).type(
            torch.int32
        )
        # Here we are creating two different data copies to deal with weight caching
        # issue.
        self.woq_qweight = {
            "bfloat16": copy.deepcopy(woq_qweight),
            "float16": copy.deepcopy(woq_qweight),
            "float32": copy.deepcopy(woq_qweight),
        }
        woq_scales = torch.randn(self.woq_k // group_size, self.woq_n).type(
            torch.bfloat16
        )
        self.woq_scales = {
            "bfloat16": copy.deepcopy(woq_scales),
            "float16": copy.deepcopy(woq_scales.type(torch.float16)),
            "float32": copy.deepcopy(woq_scales.type(torch.float32)),
        }
        self.woq_qzeros = [
            None,
            torch.zeros(
                self.woq_k // group_size, self.woq_n // self.packing_ratio
            ).type(torch.int32),
        ]
        self.woq_qzeros_nonzero = torch.randint(
            1, 15, (self.woq_k // group_size, self.woq_n // self.packing_ratio)
        ).type(torch.int32)
        self.woq_bias = [
            None,
            torch.randn(self.woq_n).type(torch_type),
        ]
        self.conv_input = (
            torch.randn(1, 3, 64, 64)
            .type(torch_type)
            .to(memory_format=torch.channels_last)
        )
        self.conv_weight = (
            torch.randn(16, 3, 3, 3)
            .type(torch_type)
            .to(memory_format=torch.channels_last)
        )
        self.conv_bias = torch.randn(16).type(torch_type)
        self.stride = [1, 1]
        self.padding = [0, 0]
        self.dilation = [1, 1]
        self.output_padding = [0, 0]
        self.conv_input3d = torch.randn(1, 3, 3).type(torch_type)
        self.conv_weight3d = torch.randn(1, 3, 3).type(torch_type)
        self.dilation2 = [2, 2]

        self.mm_add_1D = [
            torch.rand(148, 384).type(torch_type),
            torch.rand(384, 54).type(torch_type),
            torch.rand(54).type(torch_type),
        ]

        self.mm_add_2D = [
            torch.rand(256, 32).type(torch_type),
            torch.rand(32, 512).type(torch_type),
            torch.rand(256, 512).type(torch_type),
        ]

        self.mm_add_3D = [
            torch.rand(256, 32).type(torch_type),
            torch.rand(32, 512).type(torch_type),
            torch.rand(4, 64, 512).type(torch_type),
        ]

    # Create data for addmm tests
    # Ensure data creation for this cateogry tests in this function
    def create_data_addmm(
        self,
        dtype,
        b,
        m,
        k,
        n,
        M,
        T1,
        x1,
        y1,
        M2,
        M3,
        x2,
        y2,
        x,
        y,
        x3d,
        y3d,
        input,
        input3d,
        input1d,
    ):
        self.b, self.m, self.k, self.n = (b, m, k, n)
        self.M = M
        self.T1 = T1
        self.x1 = x1
        self.y1 = y1
        self.M2 = M2
        self.M3 = M3
        self.x2 = x2
        self.y2 = y2
        self.x = x
        self.y = y
        self.x3d = x3d
        self.y3d = y3d
        self.input = input
        self.input1d = input1d
        self.input3d = input3d

    # Create data for convolution tests
    # Ensure data creation for this cateogry tests in this function
    def create_data_conv(
        self,
        dtype,
        conv_input,
        conv_weight,
        conv_bias,
        stride,
        padding,
        dilation,
        output_padding,
        conv_input3d,
        conv_weight3d,
        dilation2,
    ):
        # Create data for convolution
        self.conv_input = conv_input
        self.conv_weight = conv_weight
        self.conv_bias = conv_bias

        # Set default values for stride, padding, dilation, and output_padding
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.output_padding = output_padding

        # Create 3D convolution data
        self.conv_input3d = conv_input3d
        self.conv_weight3d = conv_weight3d
        self.dilation2 = dilation2

    # Create data for embedding tests
    # Ensure data creation for this cateogry tests in this function
    def create_data_emb(
        self,
        dtype,
        R,
        W,
        k,
        embedding_matrix,
        emb_input,
        offsets,
        mlp_inputs,
    ):
        self.R = R
        self.W = W
        self.k = k
        self.embedding_matrix = embedding_matrix
        self.emb_input = emb_input
        self.offsets = offsets
        self.mlp_inputs = mlp_inputs

    # Create data for group_matmul tests
    def create_data_group_matmul(
        self,
        dtype,
        num_experts,
        M,
        K,
        N,
        D,
        K_out,
        topk,
        num_tokens,
        inputs,
        w13_bias_none,
        w13_weights,
        w13_scales,
        w13_raw,
        w13_weights_gated,
        w13_bias_gated,
        w2_weights_gated,
        w2_bias_gated,
        w13_scales_gated,
        w2_scales_gated,
        w2_weights,
        w2_scales,
        hidden_states,
        topk_indices,
        topk_weights_routing,
        quant_moe_data=None,
    ):
        self.num_experts = num_experts
        self.M = M
        self.K = K
        self.N = N
        self.D = D
        self.K_out = K_out
        self.topk = topk
        self.num_tokens = num_tokens
        # Inputs + primary-shape w13 (float or int8 depending on weight_mode)
        self.inputs = inputs
        self.w13_bias_none = w13_bias_none
        self.w13_weights = w13_weights
        # Primary-shape w13 scales (empty list for float weights, fp32 list for int8)
        self.w13_scales = w13_scales
        # Raw DA8W8 w13 (negative test)
        self.w13_raw = w13_raw
        # Gated-shape weights / biases (float or int8 depending on weight_mode)
        self.w13_weights_gated = w13_weights_gated
        self.w13_bias_gated = w13_bias_gated
        self.w2_weights_gated = w2_weights_gated
        self.w2_bias_gated = w2_bias_gated
        # Gated-shape scales (empty list for float weights, fp32 list for int8)
        self.w13_scales_gated = w13_scales_gated
        self.w2_scales_gated = w2_scales_gated
        self.w2_weights = w2_weights
        self.w2_scales = w2_scales
        # MoE routing tensors
        self.hidden_states = hidden_states
        self.topk_indices = topk_indices
        self.topk_weights_routing = topk_weights_routing
        # Everything needed to run one quantized MoE FFN and reference-check it:
        # packed s4 weights, per-group scales, dequantized references, biases,
        # activations and routing (see build_quant_moe_data). None unless the
        # test asked for it by supplying the packed-s4 contraction dims.
        self.group_matmul_quant_moe_data = quant_moe_data

    # Create data for quantized embedding tests
    def create_data_quant_emb(
        self,
        dtype,
        num_embeddings,
        embedding_dim,
        num_bags,
        indices_size,
        weight,
        indices,
        offsets,
        scales,
        zero_points,
        packed_weight,
        cat_input,
    ):
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.num_bags = num_bags
        self.indices_size = indices_size
        self.weight = weight
        self.indices = indices
        self.offsets = offsets
        self.scales = scales
        self.zero_points = zero_points
        self.packed_weight = packed_weight
        self.cat_input = cat_input

    # Create data for mm tests
    # Ensure data creation for this category tests in this function
    def create_data_mm(
        self,
        dtype,
        b,
        m,
        k,
        n,
        x,
        y,
        result,
        input,
        input1d,
        input_scalar,
        empty_bias,
        result_m,
        result_1,
        A,
        B,
        x3d,
        y3d,
        input3d,
    ):
        self.b, self.m, self.k, self.n = (b, m, k, n)
        # m*k, k*n, m*n
        self.x = x
        self.y = y
        self.result = result

        self.input = input
        self.input1d = input1d

        self.input_scalar = input_scalar

        self.empty_bias = empty_bias
        self.result_m = result_m
        self.result_1 = result_1

        self.A = A
        self.B = B

        # b*m*k, b*k*n, b*m*n
        self.x3d = x3d
        self.y3d = y3d
        self.input3d = input3d

    # Create data for qlinear tests
    # Ensure data creation for this cateogry tests in this function
    def create_data_qlinear(
        self,
        dtype,
        b,
        m,
        p,
        q,
        k,
        n,
        y_int8_square,
        bias_for_qlinear_square,
        y_scales_square,
        y_zero_points_square,
        x_for_qlinear,
        y_int8,
        binary_input,
        bias_for_qlinear,
        x_scales,
        x_zero_points,
        y_scales,
        y_zero_points,
        output_scales,
        output_zero_points,
        wrong_scales_per_channel,
        wrong_zero_points_per_channel,
        y,
        input1d,
        x1,
        y1,
        x3d,
        y3d,
        input3d,
    ):
        self.b, self.m, self.p, self.q, self.k, self.n = (b, m, p, q, k, n)
        self.y_int8_square = y_int8_square
        self.bias_for_qlinear_square = bias_for_qlinear_square
        self.y_scales_square = y_scales_square
        self.y_zero_points_square = y_zero_points_square
        self.x_for_qlinear = x_for_qlinear
        self.y_int8 = y_int8
        self.binary_input = binary_input
        self.bias_for_qlinear = bias_for_qlinear
        self.x_scales = x_scales
        self.x_zero_points = x_zero_points
        self.y_scales = y_scales
        self.y_zero_points = y_zero_points
        self.output_scales = output_scales
        self.output_zero_points = output_zero_points
        self.wrong_scales_per_channel = wrong_scales_per_channel
        self.wrong_zero_points_per_channel = wrong_zero_points_per_channel
        self.y = y
        self.input1d = input1d
        self.x1 = x1
        self.y1 = y1
        self.x3d = x3d
        self.y3d = y3d
        self.input3d = input3d

    # Create data for tests using mm_add_1D, mm_add_2D and mm_add_3D
    # Used in test_addmm.py
    def create_data_mm_add_xD(
        self,
        dtype,
        mm_add_1D,
        mm_add_2D,
        mm_add_3D,
    ):
        self.mm_add_1D = mm_add_1D
        self.mm_add_2D = mm_add_2D
        self.mm_add_3D = mm_add_3D

    def create_data_SDPA(self, dtype, sdpa_query, sdpa_key, sdpa_value, mask_shape):
        self.sdpa_query = sdpa_query
        self.sdpa_key = sdpa_key
        self.sdpa_value = sdpa_value
        self.mask_shape = mask_shape

    def create_data_woq(
        self,
        batch,
        in_features,
        out_features,
        with_bias,
        dtype,
        group_size,
        woq_input,
        woq_weight,
        woq_bias,
        woq_mul_input,
        woq_add_input,
        woq_add_input_2,
        input_dim=2,
    ):
        """Store test data for WOQ tests (per-channel and per-group).

        Receives pre-created tensors from the hypothesis strategy and stores them.
        Tests simply access these pre-created tensors from self.data.

        Args:
            dtype: Data type string (e.g., "bfloat16", "float32").
            group_size: Group size for per-group quantization, or None for per-channel.
            input_dim: Rank of ``woq_input`` (and matching binary inputs). Defaults to
                2 for backward compatibility with strategies that only produce 2-D
                activations.
        """
        # Store dimensions and parameters
        self.batch = batch
        self.in_features = in_features
        self.out_features = out_features
        self.with_bias = with_bias
        self.dtype = dtype
        self.group_size = group_size
        self.input_dim = input_dim

        # Store all pre-created tensors
        self.woq_input = woq_input
        self.woq_weight = woq_weight
        self.woq_bias = woq_bias
        self.woq_mul_input = woq_mul_input
        self.woq_add_input = woq_add_input
        self.woq_add_input_2 = woq_add_input_2

    # Create data for RMSNorm tests
    # Keep RMSNorm test-data creation centralized in this helper
    def create_data_rms_norm(
        self,
        dtype,
        batch_size,
        hidden_size,
        rms_input,
        rms_weight,
        rms_residual,
    ):
        self.batch_size = batch_size
        self.hidden_size = hidden_size
        self.rms_input = rms_input
        self.rms_weight = rms_weight
        self.rms_residual = rms_residual

    def get_torch_type(self, str_type):
        return self.dtypes[str_type.lower()]
