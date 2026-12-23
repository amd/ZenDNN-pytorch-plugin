# vLLM-zentorch Plugin

> **Seamless, high-performance LLM inference on CPUs with zentorch and vLLM**
> *Accelerate your large language models on modern x86 CPUs—no code changes required.*

---

## Overview

The **zentorch vLLM plugin** integrates [zentorch](https://github.com/amd/ZenDNN-pytorch-plugin) with [vLLM's V1 engine](https://docs.vllm.ai/en/stable/usage/v1_guide/) to deliver optimized large language model inference on AMD EPYC™ CPUs. By leveraging ZenDNN's highly optimized kernels, this plugin accelerates linear and embedding operations in vLLM, providing significant throughput improvements for popular LLMs.

> **Note:**
> This README documents the **out-of-tree** zentorch plugin shipped by the `zentorch` package. Starting with vLLM `0.18.0`, zentorch support is also upstreamed as the native in-tree `ZenCpuPlatform`. If `zentorch` is installed on supported AMD hardware with AVX512 support, vLLM will automatically activate that in-tree platform; otherwise it falls back to the standard CPU platform. An out-of-tree compatibility warning does not necessarily mean zentorch itself is unsupported.

The plugin uses vLLM's platform and general plugin entry points to:
- Inject zentorch optimization passes into `torch.compile`
- Route CPU RMSNorm through ZenDNN kernels
- Route CompressedTensors W8A8 (incl. gpt-oss / Mixtral per-expert checkpoints) through the zentorch int8 MoE kernel

> **Note:** TorchAO quantization is not supported for LLM inference through this
> plugin. TorchAO is used exclusively for RecSys model quantization (e.g.
> DLRMv2/DLRMv3); see [examples/quantization/torchao/DLRM-v2](../../../../../examples/quantization/torchao/DLRM-v2). LLM models should be
> quantized with [LLM Compressor](https://github.com/vllm-project/llm-compressor).

---

## Key Features

- **Plug-and-Play Acceleration:** No code modifications required—just install zentorch alongside vLLM for automatic acceleration.
- **Seamless vLLM Integration:** vLLM detects zentorch and transparently uses ZenDNN-optimized linear and embedding kernels for supported CPUs.
- **Optimized for Modern x86 CPUs:** Delivers best-in-class performance on AMD EPYC™ processors, while supporting a broad range of x86 CPUs with the necessary instruction set.
- **Powered by ZenDNN:** Leverages AMD's ZenDNN library for state-of-the-art, CPU-optimized neural network operations.

---

## Compatibility

| Component | Version | Notes |
|-----------|---------|-------|
| vLLM | 0.33.0 – 0.35.0 | Validated releases (`VLLM_MIN_VERSION`–`VLLM_MAX_VERSION`). Older releases, pre-releases and newer, unvalidated patches (e.g. 0.35.1) are rejected; the plugin falls back to the stock CPU platform. |
| Python | 3.12 | |
| PyTorch | 2.14.0 | Auto-installed by vLLM 0.33 to 0.35 (`torch==2.14.0+cpu`); the plugin accepts any PyTorch 2.14.x. |

> **Note:** This plugin supports only vLLM 0.33.0 to 0.35.0 on PyTorch 2.14. vLLM 0.x is
> not semver-stable, so newer patch releases are rejected until validated and
> `VLLM_MAX_VERSION` is bumped. Support for vLLM 0.27–0.32 (PyTorch 2.13) and the
> patches only those releases needed has been removed now that vLLM 0.33 does the
> same natively.

---

## Architecture

When both vLLM and the `zentorch` package are installed, vLLM automatically detects the zentorch platform and uses zentorch optimizations via `torch.compile`.

```
┌─────────────────────────────────────────────────────────────┐
│                        vLLM V1 Engine                       │
├─────────────────────────────────────────────────────────────┤
│  Plugin Loading (runs in ALL processes)                     │
│  ├── vllm.platform_plugins → ZenCPUPlatform                 │
│  └── vllm.general_plugins  → Early monkey-patches           │
├─────────────────────────────────────────────────────────────┤
│  ZenCPUPlatform                                             │
│  ├── Inherits stock CpuPlatform compile + profiler defaults │
│  └── Injects zentorch.optimize_pass for ZenDNN kernels      │
├─────────────────────────────────────────────────────────────┤
│  Monkey Patches (applied early)                             │
│  ├── FusedMLP, SDPA, GDN, sampling warmup                   │
│  ├── CompressedTensors W8A8 MoE → zentorch int8 MoE         │
│  └── DA8W8 / DA8W4 / W4A16 linear → load-time prepack       │
├─────────────────────────────────────────────────────────────┤
│  torch.compile (inductor + zentorch optimize_pass)          │
│  └── Replaces aten ops with zentorch ops (mm, embedding)    │
└─────────────────────────────────────────────────────────────┘
```

The plugin leverages AMD EPYC specific intrinsics and optimizations to accelerate computations on AMD EPYC CPUs. However, it may also function on other x86 CPUs that meet the required ISA. We use zentorch to compile the LLM with `torch.compile`, replacing the native ops with zentorch's optimized ops.

---

## Key Components

**ZenCPUPlatform** (`_platform.py`)
- Extends vLLM's `CpuPlatform` (which already sets `DYNAMO_TRACE_ONCE` + inductor and CPU profiler defaults)
- Sets `device_name = "cpu"` and `device_type = "cpu"`, and reports `is_zen_cpu()`
- Injects `zentorch._compile_backend.optimize_pass` introducing zentorch operators

**Plugin Entry Points** (`__init__.py`)
- Registered via `vllm.platform_plugins` and `vllm.general_plugins`
- Applies the Zen-specific patches before model initialization
- Validates vLLM (0.33.0–0.35.0) and PyTorch (2.14.x) compatibility, else falls back to the stock CPU platform

---

## Installation

1. **Create a new Python environment:**

   > Note: To get started with conda, refer to [Miniforge Installation Guide](https://github.com/conda-forge/miniforge?tab=readme-ov-file#unix-like-platforms-macos-linux--wsl)

   **Using conda:**
   ```bash
   conda create -n vllm-env python=3.12
   conda activate vllm-env
   ```

2. **Build vLLM from Source:**
   - Follow the official [vLLM Installation Guide](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/#build-wheel-from-source) for detailed, step-by-step instructions.

     > **Important:** Pre-built vLLM CPU binaries are available from [0.13.0](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/#pre-built-wheels), so all currently supported versions can use the published CPU wheels. The 0.33.0 to 0.35.0 CPU wheels are tagged `manylinux_2_39` and need glibc 2.39+ (e.g. Ubuntu 24.04).

   - Supported versions: 0.33.0 to 0.35.0. Check out the matching release tag (e.g. `v0.35.0`) before building.

3. **Install zentorch:**

   | vLLM version | PyTorch version (auto-installed by vLLM) | zentorch install method |
   |--------------|-----------------|------------------------|
   | 0.35.0 | 2.14.0+cpu | PyPI or source |
   | 0.34.0 | 2.14.0+cpu | PyPI or source |
   | 0.33.0 | 2.14.0+cpu | PyPI or source |

   > **Note:** The out-of-tree plugin, when present, takes precedence over the in-tree `ZenCpuPlatform` on supported AMD AVX512 systems. To use the in-tree platform instead, build and install zentorch with `ZENTORCH_VLLM_PLUGIN_BUILD=0`, which omits the out-of-tree vLLM plugin from the wheel.

   - **From PyPI:**
     ```bash
     pip install zentorch
     ```

   - **From source** (all supported versions):
     Follow the [zentorch Installation Guide](https://github.com/amd/ZenDNN-pytorch-plugin?tab=readme-ov-file#2-installation).

---

## Usage

No code changes are required. Once installed, simply run your vLLM inference workload as usual. The plugin will be automatically detected and used for inference on supported x86 CPUs that meet the required ISA features. While optimized for AMD EPYC™ CPUs, it may also function on other compatible x86 processors.

> **Recommended:** Enable FP8 KV-cache quantization with `--kv-cache-dtype fp8_e4m3`. This stores the KV cache in `fp8_e4m3`, which substantially improves throughput and has shown no accuracy drop in our validation.

> **Note:**
>
> - On the out-of-tree plugin path, importing vLLM should log:
>   ```
>   INFO [__init__.py] Platform plugin zentorch is activated
>   ```

### Environment Configuration

> **Note:** DA8W8, DA8W4 and W4A16 load-time weight prepack is on by default. By default (`VLLM_CPU_INT4_W4A8=1`) the symmetric W4 layers run as DA8W4, so the W4A16 prepack runs only with `VLLM_CPU_INT4_W4A8=0`. W4A16 layers are prepacked only when they are symmetric, take bf16 activations and have a group size of K or a multiple of 4 (the W4A8 constraint, stricter than W4A16 needs); other W4A16 layers run unprepacked. Set `VLLM_ZENTORCH_WEIGHT_PREPACK=0` to turn it off. Layerwise weight reload raises an error on a prepacked layer; for DA8W8, turn prepack off to reload. With `VLLM_RELOAD_MODE=direct` the prepack is skipped, since a direct reload reruns weight processing on the checkpoint bytes. DA8W4 and W4A16 layers are not reloaded in either mode, with or without prepack: vLLM skips a layer it already processed, so the reloaded checkpoint bytes are never repacked. With `ZENTORCH_FUSED_FFN=2` (the default), prepacked DA8W8 and DA8W4 gate/up projections are still fused with their gated activation, provided the ZenDNN weight cache is on (it is by default). The fusion is decided when the graph is compiled, so after changing a ZenDNN cache setting, clear the compilation caches (see [Stale Compilation Cache](#stale-compilation-cache)) or set `TORCHINDUCTOR_FORCE_DISABLE_CACHES=1`.

#### Environment Variables

```bash
export TORCHINDUCTOR_FREEZING=1          # Only supported from vLLM version 0.12.0 onwards
export VLLM_USE_AOT_COMPILE=0            # Disable AOT compile - interferes with freezing
export TORCHINDUCTOR_AUTOGRAD_CACHE=0    # Disable AOT compile - interferes with freezing
# export ZENTORCH_SDPA=0                  # Opt out of zentorch SDPA attention (see note)
```

> **Note:** `ZENTORCH_SDPA=0` turns off zentorch's SDPA attention in vLLM: encoder attention, and decoder prefill once [vllm#58298](https://github.com/vllm-project/vllm/pull/58298) lands. vLLM then runs its native attention, which gives a baseline for comparison. Set it before zentorch is imported, because the custom ops are registered at import time.

#### Performance Libraries

Install and preload `tcmalloc` and `llvm-openmp` for best performance:

```bash
# tcmalloc
sudo apt-get install libtcmalloc-minimal4
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4:$LD_PRELOAD

# llvm-openmp
conda install -c conda-forge llvm-openmp=18.1.8=hf5423f3_1 -y
export LD_PRELOAD="<install_path>/miniconda3/pkgs/llvm-openmp-18.1.8-hf5423f3_1/lib/libiomp5.so:$LD_PRELOAD"
```

### Example

```python
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-3.1-8B", dtype="bfloat16")
params = SamplingParams(temperature=0.8, top_p=0.95)
output = llm.generate(["Hello, world!"], sampling_params=params)
print(output)
```

### Benchmarking

```bash
vllm bench throughput \
    --model meta-llama/Llama-3.1-8B \
    --kv-cache-dtype fp8_e4m3 \
    --random-input-len 128 \
    --random-output-len 128 \
    --num-prompts 100
```

### Profiling

```bash
export VLLM_TORCH_PROFILER_DIR="."
vllm bench throughput \
    --model meta-llama/Llama-3.1-8B \
    --kv-cache-dtype fp8_e4m3 \
    --random-input-len 128 \
    --random-output-len 128 \
    --num-prompts 10 \
    --profile
```

> Note: Avoid benchmarking with the `--profile` flag as it impacts the results. Use profiler to only get the operator level metrics.

---

## Docker

Pre-built Docker images with vLLM and zentorch are available for quick deployment.

### Pulling the Image

```bash
docker pull amdih/zendnn_zentorch:vllm_v<VLLM_VER>_zentorch_v<ZT_VER>_<OS_TAG>_<REL_TAG>
```

Replace `<VLLM_VER>`, `<ZT_VER>`, `<OS_TAG>`, and `<REL_TAG>` with the desired values. Available OS tags: `ubuntu22.04`, `rhel9.5`.

**Ubuntu Example:**

```bash
docker pull amdih/zendnn_zentorch:vllm_v0.23.0_zentorch_v2.11.0.2_ubuntu22.04_v2.11.0.2
```

**RHEL Example:**

```bash
docker pull amdih/zendnn_zentorch:vllm_v0.23.0_zentorch_v2.11.0.2_rhel9.5_v2.11.0.2
```

### Running the Container

```bash
docker run -d --name vllm_zentorch \
    -v /path/to/models:/models \
    amdih/zendnn_zentorch:vllm_v0.23.0_zentorch_v2.11.0.2_ubuntu22.04_v2.11.0.2 \
    tail -f /dev/null

docker exec -it vllm_zentorch bash
cd workspace
```

Mount volumes (`-v`) for model files and any datasets you need inside the container. Environment variables are pre-configured; set `VLLM_CPU_OMP_THREADS_BIND` for your workload or machine configuration.

---

## Troubleshooting

### Plugin Not Detected

If you don't see "Platform plugin zentorch is activated":
1. Verify zentorch is installed: `python -c "import zentorch"`
2. Check vLLM version: `python -c "import vllm; print(vllm.__version__)"` (must be one of the supported versions listed above)
3. On supported AMD AVX512 hardware, vLLM `0.18.0+` may activate the in-tree `ZenCpuPlatform` instead of logging "Platform plugin zentorch is activated".

### Stale Compilation Cache

After updating zentorch or changing a ZenDNN cache setting, clear the vLLM and inductor caches:
```bash
rm -rf ~/.cache/vllm/torch_compile_cache ~/.cache/torch_inductor /tmp/torchinductor_*
```

---

## Support

For questions or issues, visit the [ZenDNN PyTorch Plugin GitHub](https://github.com/amd/ZenDNN-pytorch-plugin).
