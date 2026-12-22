Copyright &copy; 2026 Advanced Micro Devices, Inc. All rights reserved.

# AGENTS.md — zentorch (ZenDNN PyTorch Plugin)

This is the primary agent guide for the repository. It tracks the available
skills under `.claude/skills/` and the core project reference.

## Working preferences

**Autonomy**: Work independently and execute commands without asking for
permission each time. Only ask the user when:
- There's an actual problem or error that blocks progress
- A critical decision needs user input (e.g., choosing between multiple valid approaches)
- An action is destructive and irreversible (e.g., force push, deleting branches)

For routine operations (building, installing, running tests, reading files,
etc.), proceed directly without requesting permission.

**Skill-first workflows**: When a task matches a skill under `.claude/skills/`,
read that skill's `SKILL.md` first, then run its bundled `scripts/*.sh` before
any manual steps. Only fall back to manual commands if the script fails or the
user asks for a manual path.

**Environment convention (shared by all skills)**: Use a single activated,
non-`base` Python environment for the whole workflow (environment setup → build
→ test → lint). The user chooses the environment name; skills never assume or create a
fixed one (see [README.md section 2.2.2.1](README.md)). Every skill checks the
active environment the same way and reuses it.

## Skills

All skills live under `.claude/skills/<name>/SKILL.md`, each with an entry script
under its own `scripts/` that sources the shared `scripts/common.sh` helper (one
source of truth):

| Skill | Purpose | Run first |
|-------|---------|-----------|
| [`build-zentorch-setup-env`](.claude/skills/build-zentorch-setup-env/SKILL.md) | Prepare the env (install pinned PyTorch CPU) and/or fresh end-to-end setup: deps, build, install, verify | `.claude/skills/build-zentorch-setup-env/scripts/setup.sh` (or `install_pytorch.sh` for env only) |
| [`build-zentorch-from-source`](.claude/skills/build-zentorch-from-source/SKILL.md) | Build/rebuild zentorch from source and verify | `.claude/skills/build-zentorch-from-source/scripts/build.sh` |
| [`build-vllm-zentorch`](.claude/skills/build-vllm-zentorch/SKILL.md) | Install vLLM (pip CPU wheel or source, optionally with PR cherry-picks) plus zentorch against a local ZenDNN | Read `SKILL.md`: interactive, no single entry point. Delegates the wheel build to `.claude/skills/build-zentorch-from-source/scripts/build.sh --for-vllm` |
| [`test-zentorch-unit`](.claude/skills/test-zentorch-unit/SKILL.md) | Run tests (unit, op, model, misc, export, vLLM, LLM, pre-trained) | `.claude/skills/test-zentorch-unit/scripts/test.sh [scope]` |
| [`lint-zentorch-source`](.claude/skills/lint-zentorch-source/SKILL.md) | Lint Python (flake8), C++ (git clang-format), shell (shellcheck) | `.claude/skills/lint-zentorch-source/scripts/lint.sh <python\|cpp\|shell>` |
| [`benchmark-vllm`](.claude/skills/benchmark-vllm/SKILL.md) | Benchmark vLLM on CPU: N cpuset-pinned `vllm serve` containers behind an NGINX load balancer, driven by GuideLLM (throughput profile at rates 32,64+; latency profile at 1,2,4,8) | `.claude/skills/benchmark-vllm/scripts/setup-harness.sh` once, then `.claude/skills/benchmark-vllm/scripts/bench.sh` |
| [`benchmark-vllm-guidellm`](.claude/skills/benchmark-vllm-guidellm/SKILL.md) | Multi-instance vLLM sweep behind an NGINX load balancer via vllm-cpu-perf-eval: several models per run (zentorch or native), GuideLLM generative workloads, vision-language (Qwen3-VL) image workloads, embedding (`vllm bench serve`) and Whisper audio models, HF or local models, llm-compressor quant, torch profiler, LMCache KV-cache sharing over SHM on shared-prefix workloads, CSV extractors | Clone `vllm-cpu-perf-eval` at `2bacf71` and patch it once (see `SKILL.md`), then `.claude/skills/benchmark-vllm-guidellm/scripts/run_sweep.sh --dry-run ...` |
| [`test-vllm-lmcache-hybrid`](.claude/skills/test-vllm-lmcache-hybrid/SKILL.md) | Validate hybrid (Gated DeltaNet + attention) models such as Qwen3.5 / Qwen3.6 with LMCache SHM: cold vs LMCache-restored vs vLLM-restored output, and a cross-instance load check | Set up `benchmark-vllm-guidellm` first, then `.claude/skills/test-vllm-lmcache-hybrid/scripts/validate_hybrid.sh <correctness\|load>` |

## Project overview

zentorch is a PyTorch C++ extension that accelerates inference on AMD EPYC CPUs.
It registers a custom `torch.compile` backend called `zentorch` that applies
ZenDNN graph optimizations (pattern fusion, op replacement, embedding/matmul
kernels) on the ATen IR produced by AOTAutograd.

Public repo: `https://github.com/amd/ZenDNN-pytorch-plugin.git`

## Repository layout

```
setup.py                  # Wheel packaging + build entry point
CMakeLists.txt            # Top-level cmake; builds libzentorch.so
cmake/modules/            # ZenDNN fetch/build, CPU kernel flags, dependency wiring
src/cpu/cpp/              # C++ operator bindings and integration code
src/cpu/python/zentorch/  # Python package (backend, vllm plugin)
test/                     # All tests (unittests, llm_tests, pre_trained_model_tests)
.claude/skills/           # Agent skills (each: SKILL.md + an entry script under scripts/)
scripts/                  # Shared skill helper (common.sh) + benchmark env-setup scripts
benchmark/                # Benchmark configs (BERT, DLRM-v2, etc.)
third_party/              # Auto-populated at build time (ZenDNN)
```

## Branches

- **main**/**master** — latest development (supports PyTorch 2.16.0 (recommended), 2.15.0, 2.14.1, and 2.14.0 (minimum))

See [README.md](README.md) for the authoritative PyTorch/Python compatibility matrix.

## Build system

Two-phase build:

1. **CMake phase** (`setup.py` triggers cmake via `CustomBuildExtension`):
   - Fetches or copies ZenDNN into `third_party/ZenDNN`
   - Builds ZenDNN as a static archive (`libzendnnl_archive.a`) with all deps
     (oneDNN, libxsmm, fbgemm, aoclutils, aocl-dlp)
   - Compiles `libzentorch.so`, the portable stable-ABI library, linking
     against ZenDNN and `libtorch_cpu.so`
2. **setuptools phase** (`python setup.py bdist_wheel`):
   - Audits `libzentorch.so` with `scripts/check-torch-abi.py`
   - Packages it into a wheel under `dist/`

### Key environment variables

| Variable                      | Purpose                                              |
|-------------------------------|------------------------------------------------------|
| `ZENTORCH_USE_LOCAL_ZENDNN=1` | Use ZenDNN from `../ZenDNN` instead of git fetch     |
| `DEBUG=1`                     | Debug build (disables -O2, sets cmake Debug)         |
| `ZENTORCH_VLLM_PLUGIN_BUILD`  | Set to `0` to skip building vLLM plugin (default: 1) |

## The native library

| Library          | Ops registered | Tensor API              | Torch versions |
|------------------|----------------|-------------------------|----------------|
| `libzentorch.so` | all            | `torch::stable::Tensor` | portable       |

`libzentorch.so` is the only native library. `zentorch/__init__.py` loads it on
the torch version it was built with and on any newer one.
`CMakeLists.txt` globs every op source, so a newly added op is included by
default.

Any ATen symbol in `libzentorch.so` defeats its purpose and the linker will not
catch it, since a shared object may leave symbols undefined and ATen symbols
resolve out of the `libtorch_cpu.so` it already links. The build runs
`scripts/check-torch-abi.py` on it. To check by hand, use the `torch-abi-audit`
tool that `test/install_requirements.py` installs:

```bash
torch-abi-audit -v build/lib.*/zentorch/libzentorch.so
```

Two consequences for the code: `ZENTORCH_CHECK` is `STD_TORCH_CHECK`, and logging
uses `ZENTORCH_LOG()` from `Utils.hpp` instead of `LOG()`, which would reach
`c10::MessageLogger`. `ZENTORCH_RECORD_SCOPE` emits the profiler scopes through
the C shim's `aoti_record_function_start`, not `at::RecordFunction`. An op that
takes no tensors must be keyed on `CompositeExplicitAutograd`, not `CPU`, or the
dispatcher finds no kernel for its empty key set.

## Testing

Before running tests, disable ZenDNN caching:

```bash
export ZENDNNL_MATMUL_WEIGHT_CACHE=0
export ZENDNNL_ZP_COMP_CACHE=0
export ZENDNNL_ENABLE_POSTOP_CACHE=0
```

Install test deps: `python test/install_requirements.py`

Prefer the `test-zentorch-unit` skill
(`.claude/skills/test-zentorch-unit/scripts/test.sh [scope]`).
Direct commands:

| Scope             | Command                                                  |
|-------------------|----------------------------------------------------------|
| All tests         | `python -m unittest discover -s ./test`                  |
| Unit tests only   | `python -m unittest discover -s ./test/unittests`        |
| Pre-trained tests | `python -m unittest discover -s ./test/pre_trained_model_tests` |
| Single file       | `python -m unittest test/unittests/op_tests/test_bmm.py` |
| By name pattern   | `python -m unittest discover -s ./test/unittests -k "woq"` |
| By file pattern   | `python -m unittest discover -s ./test/unittests -p "test_mm*"` |

## Coding conventions

- C++20, compiled with `-Wall -Werror`
- Python package lives under `src/cpu/python/zentorch/`
- Ops are registered via `STABLE_TORCH_LIBRARY_FRAGMENT` / `STABLE_TORCH_LIBRARY_IMPL` in the source file that defines them
- Linting: `.flake8` config in repo root; `linter/py_cpp_linter.sh` for CI checks
