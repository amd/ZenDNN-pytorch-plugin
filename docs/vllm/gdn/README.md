# Gated Delta Net (GDN) on CPU

A vLLM `forward_cpu` override runs the GatedDeltaNet layers of Qwen3-Next,
Qwen3.5 and Qwen3.6 on ZenDNN's LowOHA `gdn` operator (`gdn_direct`) through
`zentorch_gdn_core.out`. `zentorch_gdn_rule.out` serves the
`chunk_gated_delta_rule` kernel slot of runtimes that convolve q / k / v
themselves, such as vllm-srun.
The hand-written fp16 `gdn_*` kernels described below are still registered,
but the override no longer calls them.

## Documentation layout

| Path | Contents |
|---|---|
| [`overview.md`](overview.md) | Top-down call graph from `vllm bench throughput` to the GDN cpp ops |
| [`kernels/<name>.md`](kernels/) | Per-kernel math, dtype contract, parallelisation plan |

## Source layout (runtime)

| Path | Contents |
|---|---|
| `src/cpu/cpp/Gdn_zendnn.cpp` | `zentorch_gdn_core.out`, `zentorch_gdn_rule.out` and `zentorch_gdn_native_supported` on ZenDNN's `gdn_direct`, with their meta functions in `_meta_registrations.py`. The index tensors (int32 `query_start_loc` and `state_indices`, bool `has_initial_state`) are checked on every call; shape, stride and dtype checks run with `ZENTORCH_ENABLE_CHECKS=1` |
| `src/cpu/cpp/GDN_ops.cpp` | Single bindings file: forward decls + one `TORCH_LIBRARY_FRAGMENT` with all 14 `m.def` schemas + one `TORCH_LIBRARY_IMPL` with all 14 `m.impl` entries |
| `src/cpu/cpp/kernels/layers/gdn/<OpName>.cpp` | 14 per-op kernel implementations (the C++ math); compiled into `libCPUkernels.a` with AVX-512 flags via `cmake/modules/FindCPUkernels.cmake` |
| `src/cpu/python/zentorch/_meta_registrations.py` | `@register_meta` and `make_fallback` entries for every GDN op (Dynamo / FakeTensorMode / Inductor lowering) |
| `src/cpu/python/zentorch/vllm/_gdn_patch.py` | `forward_cpu_zen` plus the deferred import-hook that installs it on `QwenGatedDeltaNetAttention.forward_cpu` |
| `src/cpu/python/zentorch/vllm/__init__.py` | Registers `GatedDeltaNet` with the vLLM plugin manager |

## Source layout (tests, out of the wheel)

| Path | Contents |
|---|---|
| `test/unittests/op_tests/layers/gdn/test_<name>.py` | Per-op unittest files; each exercises one `torch.ops.zentorch.gdn_<name>` op against an independent oracle defined at module scope in the same file |
| `test/unittests/op_tests/layers/gdn/helpers/shapes.py` | `Qwen35_4B_GDN` constants, `GDNShape` dataclass, `common_seq_lens()` |
| `test/unittests/op_tests/layers/gdn/helpers/varlen.py` | `prepare_chunk_indices` / `prepare_chunk_offsets` + `NULL_BLOCK_ID` / `PAD_SLOT_ID` sentinels |
| `test/zentorch_test_utils.py::default_tolerance(*dtypes)` | Project-wide per-dtype atol/rtol table (shared with every op test, not GDN-specific) |

## Invocation flow

```
vLLM startup (in every process: driver / EngineCore / Worker)
└── plugin loader fires `vllm.general_plugins` entry points
    └── zentorch.vllm:register
        └── manager.apply_all()
            └── GatedDeltaNetPatch.apply()
                └── zentorch.vllm._gdn_patch._apply_gdn_patch()
                    │  (defers until qwen_gdn_linear_attn is imported,
                    │   then installs the class-method override:)
                    └── zentorch.vllm._gdn_patch._do_patch_gdn()
                        └── QwenGatedDeltaNetAttention.forward_cpu  ←  forward_cpu_zen
                              (keeps vLLM's projections and out_proj and
                               hands the core to torch.ops.zentorch.zentorch_gdn_core.out)
```

`forward_cpu_zen` hands everything between the projections and `out_proj` to
the opaque op `gdn_attention_core_norm_cpu`, which picks each layer's kernels
at its first step, once vLLM has bound the layer's cache:

| Layer | Core | Gated RMSNorm |
|---|---|---|
| conv weight and state of the activation type, conv state `W - 1` taps wide, SSM state fp32 or bf16; bf16 with a shape ZenDNN's native kernels cover, or fp16 | `zentorch_gdn_core.out` (fp16 shapes the native kernels do not cover run ZenDNN's reference kernel) | in the same call when it is vLLM's norm-before-gate `RMSNormGated` over one head, else `layer.norm` |
| any other, speculative decoding included | vLLM's `cpu_gdn_attention_core` | `layer.norm` |

In the fused call a bf16 core output is rounded to bf16 before the norm, as
`layer.norm` reads it after vLLM's core. An fp16 one stays fp32 through the
norm: over a long prompt the readout can exceed fp16's range before the norm
scales it back.

fp32 activations, and bf16 ones on a CPU without ZenDNN's native GDN kernels,
keep vLLM's `forward_cpu`. `ZENTORCH_GDN=0` keeps it for every dtype.

## Running the tests

After building and installing zentorch (see top-level `README.md` for the
build instructions), from the repo root:

```bash
# Full GDN suite
python -m unittest discover -s test/unittests/op_tests/layers/gdn -t . -v

# A single op's tests
python -m unittest test.unittests.op_tests.layers.gdn.test_chunk_local_cumsum -v

# A single test method
python -m unittest \
    test.unittests.op_tests.layers.gdn.test_l2norm_fwd.Test_GDN_L2NormFwd.test_unit_norm_property \
    -v

# The ZenDNN-backed ops, and the vLLM patch (needs vLLM installed)
python -m unittest test/unittests/op_tests/layers/gdn/test_zentorch_gdn_core.py
python -m unittest test/unittests/op_tests/layers/gdn/test_zentorch_gdn_rule.py
python -m unittest test/unittests/vllm_tests/test_vllm_gdn_patch.py

# The ops' shape, stride and dtype rejection tests
ZENTORCH_ENABLE_CHECKS=1 python -m unittest \
    test/unittests/op_tests/layers/gdn/test_zentorch_gdn_core.py \
    test/unittests/op_tests/layers/gdn/test_zentorch_gdn_rule.py
```

The cases named for ZenDNN's native kernels or their chunked prefill skip on
a CPU those kernels do not cover (they need AVX512-F/BW/VL and AVX512-BF16).

The `-t .` (top-level dir) in the `discover` form is required so the
absolute imports (`from test.unittests.op_tests.layers.gdn...`) resolve.

Every per-op test compares the C++ op's output against an independent
oracle defined inline at the top of its test file, using
project-default tolerances from
`test/zentorch_test_utils.py::default_tolerance(*dtypes)`.
