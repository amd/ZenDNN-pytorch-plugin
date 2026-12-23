(Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.)

# zentorch DA8W4 (W4A8) — Dynamic INT8 Activation × Symmetric INT4 Weight Linear

## 1. Overview

DA8W4 (W4A8) is a linear op that multiplies **bf16 activations** by **symmetric
int4 weights** and returns a bf16 output. The activations are quantized to int8
at runtime and the int4 weights are widened to int8, so the matmul runs as
int8 × int8 on ZenDNN's AOCL-DLP backend.

**Single op for DA8W8 and DA8W4, mode inferred from the weight.** Both
dynamic-quantization modes share the existing `zentorch_dynamic_qlinear`
operator, with **no mode selector**. The kernel infers the mode from the weight
dtype and its K-dimension relative to the activation's K:

- `int8` weight, `dim1 == K`   → **DA8W8** (s8 weight)
- `int8` weight, `dim1 == K/2` → **DA8W4** (packed s4, 2 nibbles/byte)
- `int32` weight, `dim1 == K/8` → **DA8W4** (packed s4, 8 int4/int32)

So the op signature is **unchanged** from the original DA8W8 op: a call with an
`int8 [N, K]` weight behaves exactly as before, and a packed-s4 weight selects
DA8W4. No new op or parameter is introduced and none is deprecated.

The checkpoint format stays **W4A16** (compressed-tensors, symmetric, no
act-ordering), and the **same checkpoint runs as either W4A16 or W4A8** — the
choice is a runtime toggle, not a re-quantization. W4A8 is an *inference-time
execution mode*: the int4 weights are reused as-is and only the activation is
dynamically quantized to s8 at runtime. This mirrors Intel's "enable W4A8 for
all WNA16 methods" approach (vLLM PR #43841). W4A8 is **enabled by default**;
set `VLLM_CPU_INT4_W4A8=0` to run the same checkpoint as W4A16 instead.

> **Note:**
> - DA8W4 is **symmetric only** (no zero-points). Asymmetric (`uint4`) or
>   activation-reordered (`g_idx`/`desc_act`) checkpoints are not supported and
>   fall back to the W4A16 path.
> - Source scale granularity is fixed to per-token `[M, 1]`.

## 2. Motivation

In W4A16 the int4 weights are de-quantized to bf16 on the fly and the matmul
runs as bf16×bf16, which becomes compute-bound at larger batch. DA8W4 instead
quantizes the activations to s8 **dynamically at runtime** (per-token, no
calibration) and runs the matmul as s8×s8 against the same int4 weights (widened
to s8) — trading a small per-step quant overhead for higher GEMM throughput that
pays off as batch grows.

## 3. API

### 3.1 Linear op

```
torch.ops.zentorch.zentorch_dynamic_qlinear(
    input,          # torch.bfloat16, shape [M, K] or [*, K]
    weight,         # DA8W4: packed s4, int32 [N, K/8] (or int8 [N, K/2])
    weight_scales,  # torch.float32 / torch.bfloat16, shape {G, N} (per-group)
    bias,           # torch.float32 / torch.bfloat16 or None
    *, is_weight_prepacked=False,  # True for a zentorch_weight_prepack_for_s4_linear result
    zentorch_op_name='zentorch::zentorch_dynamic_qlinear'
) -> Tensor         # torch.bfloat16, shape [*, N]
```

There is **no mode selector**: DA8W4 is chosen when `weight` is a packed s4
tensor (int8 `[N, K/2]` or int32 `[N, K/8]`); an int8 `[N, K]` weight runs DA8W8.
This document covers the DA8W4 (packed-s4) path.

An **out variant** is also registered for buffer reuse / Inductor+AOTI memory
planning; it writes the same result into a caller-provided `out` tensor. `out`
is the last keyword argument (mutable, `Tensor(a!)`) and the op returns nothing
(`-> ()`):

```
torch.ops.zentorch.zentorch_dynamic_qlinear.out(
    input, weight, weight_scales, bias=None, *,
    is_weight_prepacked=False,
    zentorch_op_name='zentorch::zentorch_dynamic_qlinear.out',
    out,            # torch.bfloat16, contiguous, shape [*, N] (mutated in place)
) -> ()             # no return; result written into `out`
```

### 3.2 Weight packing

No DA8W4-specific packing op is added. The existing WOQ repack is reused and
its output is used as is (see §6.2):

```
torch.ops.zentorch.zentorch_woq_repack_weight(
    unpacked_weight   # torch.int8, shape [N, K], signed values in [-8, 7]
)                     # torch.int32, contiguous [N, K/8] (8 nibbles per int32)
```

## 4. Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `input` | Tensor (bf16) | Activation tensor of shape `[*, K]`; dynamically quantized to s8 at runtime. FP32 is rejected. |
| `weight` | Tensor (int32) | Symmetric s4 weight, 8 int4 packed per int32, shape `[N, K/8]` (`[out, in]` orientation). |
| `weight_scales` | Tensor (f32/bf16) | Per-group weight scales of shape `{G, N}`, where `G = K / group_size` |
| `bias` | Tensor? (f32/bf16) | Optional bias vector of shape `[N]` |
| `is_weight_prepacked` | bool | `True` when `weight` is the result of `zentorch_weight_prepack_for_s4_linear` (§6.5). Default `False` |
| `zentorch_op_name` | str | Operator name for profiling/tracing |

The mode (DA8W8 vs DA8W4) is not a parameter — it is inferred from `weight`'s
dtype and K-dimension (see §1).

## 5. Constraints and Validation

| Constraint | Condition |
|-----------|-----------|
| Input dtype | Must be `torch.bfloat16` (FP32 rejected by the DA8W4 kernel) |
| Weight dtype | `torch.int8` (packed s4 `[N, K/2]`) or `torch.int32` (packed s4 `[N, K/8]`) |
| Weight shape | 2D; dim 1 must equal `K/2` (int8) or `K/8` (int32) |
| Weight scales dtype | `torch.float32` or `torch.bfloat16` |
| Weight scales shape | Per-group 2D `{G, N}` |
| Group size | `K % G == 0` and `(K / G) % 4 == 0` (AOCL sym_quant constraint) |
| Zero points | Not supported (symmetric only) |
| Output dtype | `torch.bfloat16` |
| Bias dtype (if provided) | `torch.float32` or `torch.bfloat16` |
| Input last dim | Must equal `K` = `pack_factor × weight dim 1` (2 for int8, 8 for int32) |
| Backend | AOCL-DLP (auto-routed by ZenDNN for W4A8) |

Mode inference / weight dtype-shape check (`check_weight_and_infer_is_da8w4`)
always runs (needed to dispatch), and so does the input contiguity check. All
other checks — dtypes, dims, weight/scales/bias contiguity, and the out
variant's `out` tensor — are **gated behind `ZENTORCH_ENABLE_CHECKS`**
(off by default); contiguity/shape are otherwise guaranteed by the replacement /
lowering.

## 6. Implementation Details

### 6.1 Execution Flow

```
zentorch_dynamic_qlinear(packed s4 weight)   # Public API entry point (DA8W4 inferred)
  ├─ check_weight_and_infer_is_da8w4(): infer mode from pack_factor (K / dim1)
  │   and validate the weight dtype (int8 for K or K/2, int32 for K/8)
  ├─ validate input/weight_scales/bias dtypes (both modes; DA8W4 is bf16-only)
  │   and bias size
  ├─ Reshape input/output to 2D, allocate bf16 output
  └─ zentorch_dynamic_qlinear_impl()
            ├─ Configure matmul_data_types (src=bf16, wei=s4, dst=bf16, compute=s8)
            ├─ Set params.dynamic_quant = true
            ├─ Keep params.lowoha_algo at its default (ZenDNN selects at runtime)
            ├─ Set src_scale.buff = nullptr, dims = {M, 1}  (per-token, runtime)
            ├─ Set wei_scale from weight_scales, dims = {G, N}  (per-group)
            └─ Call matmul_direct() with transB=true, ldb=K, is_weights_const=true
```

### 6.2 Weight Packing (reuses `zentorch_woq_repack_weight`)

The DA8W4 kernel reads the weight as raw **s4, 2 nibbles per byte** (low nibble =
first element, signed two's-complement `[-8, 7]`, no `+8` offset). This is
byte-for-byte identical to the existing WOQ repack output: `zentorch_woq_repack_weight`
packs 8 int4 per int32 as `(val_i & 0xF) << (4*i)`. In each byte the low nibble
is the even K index and the high nibble is the odd one, and on little-endian
(x86/Zen) this is the same byte stream as the s4 layout. So the contiguous int32
`[N, K/8]` output needs no separate packing op.

DA8W4 (`zentorch_dynamic_qlinear`) and W4A16 (`zentorch_woq_linear`) both take
this one buffer, with no `.view(torch.int8)` and no `.t()`. The `[N, K-dim]`
orientation is consumed directly with `transB=true`. `zentorch_woq_linear` also
accepts the transposed `[K/8, N]` view, which vLLM's in-tree W4A16 kernel still
passes. `zentorch_dynamic_qlinear` still accepts the int8 `[N, K/2]` view
of the same bytes.

vLLM's in-tree DA8W4 kernel (0.33, 0.34 and `main`, `mixed_precision/zentorch.py`)
still views the result as int8; the plugin's `_da8w4_prepack_patch.py` turns it
back into int32. Drop that once the kernel stores the repack result as is.

### 6.3 ZenDNN LowOHA Integration

The operator uses the `matmul_direct` API with:
- `transB = true`, `ldb = K` (ldb counted in s4 elements/nibbles) since the
  weight is `[N, K]` packed s4
- `dynamic_quant = true` to enable runtime source quantization
- `lowoha_algo` ZenDNN auto-detects W4A8 (dynamic s8 × s4) and
  routes it to AOCL-DLP, honoring any runtime algo override
- `src_scale.buff = nullptr`, `dims = {M, 1}` — per-token scales computed at
  runtime
- `wei_scale.dims = {G, N}` — per-group weight scales
- `compute = data_type_t::s8` — s4 weights are widened to s8 and the matmul runs
  as s8×s8→bf16

### 6.4 Weight Caching

`is_weights_const = true` is passed to `matmul_direct`, so the LowOHA backend
caches the s4→s8 widened + reordered weight after the first call (dedicated
DA8W4 cache).

### 6.5 Load-time weight prepack

`zentorch_weight_prepack_for_s4_linear(weight, group_size)`
runs the one-time AOCL-DLP blocked reorder of the int32 `[N, K/8]` weight and
returns a tensor with the same shape and strides. `group_size` is required:
`K / G` for the per-group scale `{G, N}`; `0` or `K` means one group over K, as
in ZenDNN. Hand the result to
`zentorch_dynamic_qlinear(..., is_weight_prepacked=True)`.

The plugin does this at load time (`_da8w4_prepack_patch.py`) unless
`VLLM_ZENTORCH_WEIGHT_PREPACK=0`, the same switch as the DA8W8 prepack. Layers
that the fused MLP patch takes over are not prepacked: it concatenates the gate
and up weights, which needs the plain packed layout. With the default
`ZENTORCH_FUSED_FFN=2`, the gated-activation graph fusion takes a prepacked
DA8W8 or DA8W4 gate/up weight: ZenDNN unreorders it into its custom-kernel
layout and caches that copy. With ZenDNN's matmul weight cache off it cannot,
so the fusion leaves a prepacked gate/up unfused and warns. The pass asks ZenDNN
for the resolved setting (`zentorch_zendnn_weight_cache_enabled`), which covers
`ZENDNNL_MATMUL_WEIGHT_CACHE=0`, `ZENDNNL_LRU_CACHE_CAPACITY=0`,
`ZENDNNL_CACHE_OFF=1` and `ZENDNNL_CONFIG_FILE`. The decision is made when the
graph is compiled, so a compiled graph should not be reused with a different
ZenDNN cache setting, and `zentorch_linear_gated_act` is not meant to be called
directly with a prepacked weight. Layerwise weight
reload of a prepacked layer raises an error. With `VLLM_RELOAD_MODE=direct` the
prepack is skipped (DA8W8 and DA8W4): a direct reload writes the checkpoint back
into the weight's storage and reruns weight processing, which would not prepack
it again. vLLM does not reload a DA8W4 layer in either mode, with or without
prepack: its kernel skips a layer it already processed
(`_zentorch_processed_weights`), and neither reload clears that flag, so the
reloaded checkpoint bytes are never repacked.

With `ZENDNNL_MATMUL_WEIGHT_CACHE=0` the unprepacked path reorders the weight on
every call; the prepacked path does not. With the default weight cache, ZenDNN's
custom-kernel route for W4A8 unpacks a prepacked weight again and caches its own
copy, so prepack saves nothing there.

W4A16 (bf16 activation) uses the same int32 `[N, K/8]` weight.
`zentorch_weight_prepack_for_s4_linear(weight, group_size,
activation_dtype=torch.bfloat16)` runs the bf16 × s4 blocked reorder, and
`zentorch_woq_linear(..., is_weight_prepacked=True)` reads the result; the fused
WOQ variants and their lowerings carry the flag. Only symmetric layers are
prepacked: with `ZENTORCH_ENABLE_CHECKS=1`, a prepacked weight with zero points,
or with a non-bf16 input, is rejected; by default it is not checked, and the
vLLM patch enforces both at load time. A prepacked weight carries no metadata,
so the op cannot check it: it must come from the bf16 prepack with the group
size of `weight_scales`. Only ZenDNN's direct path (`USE_ZENDNN_MATMUL_DIRECT=1`,
the default) reads a prepacked weight, with the blocked AOCL-DLP s4 kernel; with
`USE_ZENDNN_MATMUL_DIRECT=0` a prepacked call raises. The plugin prepacks
symmetric W4A16 layers with a bf16 activation and a group size of K or a
multiple of 4 at load time, behind the same switch and gates as DA8W4, and
stores the result in vLLM's transposed `[K/8, N]` view.

Limitation: the prepack op takes a group size of K or a multiple of 4 for both
activation types. That is the W4A8 constraint (the s8 dot product consumes K
four values at a time); W4A16 needs less, since ZenDNN's bf16 prepack takes any
group size and its GEMM needs K or an even group. A W4A16 layer whose group size
is even but not a multiple of 4 therefore runs unprepacked. Common checkpoints
use 32, 64 or 128.

## 7. vLLM Integration

DA8W4 is wired into vLLM through `ZentorchWNA16LinearKernel`, selected by
`choose_mp_linear_kernel` ahead of the generic `CPUWNA16LinearKernel`. The W4A8
vs W4A16 path is chosen at runtime. DA8W4 is **enabled by default**; set
**`VLLM_CPU_INT4_W4A8=0`** to disable it and force the W4A16 path. Even when
enabled, only DA8W4-eligible layers take the path — everything else falls back
to W4A16 automatically (see below).

- **`process_weights_after_loading`**: when DA8W4-eligible (DA8W4 not disabled,
  symmetric `uint4b8`, no `g_idx`, bf16 activations, `group_size % 4 == 0`),
  unpack the checkpoint int4 → repack to s4 via
  `zentorch_woq_repack_weight(...)` (int32 `[N, K/8]`, kept as is by the
  `_da8w4_prepack_patch.py` plugin patch), and transpose scales
  `[N, G] → {G, N}` (bf16). Otherwise fall back to the W4A16 WOQ path (or
  `super()`).
- **`apply_weights`**: cast activation to bf16 and call
  `zentorch_dynamic_qlinear(...)` with the packed s4 weight (DA8W4 inferred).

## 8. Comparison with Existing Operators

| Feature | `zentorch_dynamic_qlinear` (DA8W8, int8 `[N, K]`) | `zentorch_dynamic_qlinear` (DA8W4, packed s4) |
|---------|---------------------------------|----------------------------------|
| Input dtype | bf16 or f32 | bf16 only (f32 rejected) |
| Weight dtype / layout | int8, `[N, K]` | packed s4: int32 `[N, K/8]` (or its int8 `[N, K/2]` view) |
| Weight scales | per-channel `{1, N}` | per-group `{G, N}` |
| Source quantization | dynamic per-token s8 | dynamic per-token s8 |
| Compute | s8×s8 | s8×s8 (s4 widened to s8) |
| Zero points | Not needed (symmetric) | Not needed (symmetric) |

## 9. Reference

This operator is based on **Example 8** (DA8W4: dynamic BF16→s8 activation ×
symmetric s4 weight) from the ZenDNN LowOHA MatMul Operator documentation, and
uses the `matmul_direct` API from ZenDNN's LowOHA backend.
