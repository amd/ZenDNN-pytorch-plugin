<!-- Copyright &copy; 2026 Advanced Micro Devices, Inc. All rights reserved. -->

# Recommended settings

Settings for running vLLM on AMD EPYC with zentorch, taken from the ZenDNN 6.1
blog performance runs and the team's daily accuracy suite.

For a run, take the [common settings](#common-settings), then the section for
the model's category. Performance runs with this skill also take the
[GuideLLM harness](#performance-runs-with-the-guidellm-harness) settings.

## Sections

- [Common settings](#common-settings)
- [LLM (text)](#llm-text)
- [Vision-language](#vision-language)
- [Audio](#audio)
- [Embedding](#embedding)
- [Performance runs with the GuideLLM harness](#performance-runs-with-the-guidellm-harness)
- [Recommended concurrency and windows](#recommended-concurrency-and-windows)

## Common settings

Set these for every model and run type:

```bash
# Hugging Face downloads
export HF_HUB_DISABLE_XET=1           # the hf-xet backend can deadlock a download
export HF_TOKEN=<token with access to the gated repos>
```

The CPU binding depends on the run type:

```bash
# Performance: one vLLM instance per 32 cores
export VLLM_CPU_OMP_THREADS_BIND=auto    # 31 compute threads, 1 core for the API server and engine

# Performance on a 32-core Kubernetes pod: one 30-core instance
unset VLLM_CPU_OMP_THREADS_BIND          # 29 compute threads, 1 core for the API server and engine

# Accuracy: one model on one 128-core socket
export VLLM_CPU_OMP_THREADS_BIND=0-127
numactl --cpunodebind=0 --interleave=0 <evaluation command>
```

On a pod the harness pins by CPU affinity and rejects `auto`, see
[Kubernetes pods](#kubernetes-pods).

Precision:

| Precision | Checkpoints | Dtype |
|---|---|---|
| BF16 | the base Hugging Face repos | bfloat16 (`--dtype bfloat16`) |
| FP16 | the base Hugging Face repos | float16 (`--dtype half`); Venice only, since zentorch's fp16 path needs AVX512-FP16, which Turin lacks |
| DA8W8 | w8a8 llm-compressor checkpoints | bfloat16, taken from the checkpoint |
| DA8W4 | w4a16 llm-compressor checkpoints | bfloat16, taken from the checkpoint |
| W4A16 | the DA8W4 checkpoints, with `VLLM_CPU_INT4_W4A8=0` | bfloat16, taken from the checkpoint |

DA8W4 and W4A16 load the same checkpoint. `VLLM_CPU_INT4_W4A8` selects the
path: `1`, vLLM's default, quantizes the activations to int8 at run time
(DA8W4); `0` keeps them in bfloat16 (W4A16). Even at `1`, only eligible layers
run DA8W4 (symmetric `uint4b8`, no `g_idx`, `group_size % 4 == 0`, see
`docs/DA8W4_design.md`); the others run W4A16 without a warning. The real-time
levels below do not cover W4A16 yet. BatchMode runs it with the DA8W4 windows,
as CI does, except where the Turin SI pods windows list W4A16; the real-time
windows cover it.

### Performance and accuracy

Within a category, performance and accuracy runs use the same environment and
engine settings. They differ only in the CPU binding above and in the KV cache
size, context length and requests that each category lists side by side:

- Performance reports the published 32-core instance shapes. Accuracy needs
  only the scores, so it runs one model at a time on a full socket.
- The KV cache size sets capacity, not results: it changes the run time, not
  the scores. The accuracy values are those of the CI accuracy jobs.

A GSM8K run with the performance settings in use at the time (the weight cache,
which is now ZenDNN's default mode 2; 32 threads on 32 cores; a 40 GiB KV cache)
scored the same as the accuracy settings of that time (90 GiB KV cache) within
the standard error:

| Model | Accuracy settings at the time | Performance settings |
|---|---|---|
| Qwen3.5-9B | 0.9386 (±0.0066) | 0.9393 |
| gpt-oss-20b-BF16 | 0.8764 (±0.0091) | 0.8779 |

## LLM (text)

Text-generation models.

Settings for both run types:

| Engine setting | Value |
|---|---|
| KV cache dtype | `fp8_e4m3` |
| Mamba state dtype | `bfloat16` (changes only hybrid models such as Qwen3.5/3.6) |
| Context length | 4096 |

Pass them as `vllm serve` flags (`--kv-cache-dtype fp8_e4m3
--mamba-ssm-cache-dtype bfloat16 --max-model-len 4096`) or as lm-eval
`model_args` (`kv_cache_dtype=fp8_e4m3,mamba_ssm_cache_dtype=bfloat16,max_model_len=4096`).

| | Performance | Accuracy |
|---|---|---|
| KV cache (`VLLM_CPU_KVCACHE_SPACE`) | 12 GiB per instance | 12 GiB |
| Requests | 1024 input and 1024 output tokens, 32 in flight per instance | GSM8K, 5-shot, with the chat template, up to 2048 generated tokens |
| Client | GuideLLM, see [LLM runs](#llm-runs) | lm-eval 0.4.12 |

The accuracy commands follow `README_ACCURACY.md` in the repository root.

Per-model settings:

- **Qwen3.5, Qwen3.6, Qwen3.8:** `--language-model-only` (lm-eval
  `language_model_only=True`). The checkpoints wrap a multimodal model; this
  serves the text model only. Accuracy also sets `enable_thinking=False`.
- **Mistral-Small-3.1-24B-Instruct-2503, every precision:**
  `--tokenizer-mode mistral --config-format mistral` (lm-eval
  `tokenizer_mode=mistral,config_format=mistral`). Without
  `config_format=mistral` the checkpoint loads but GSM8K scores 0. Accuracy
  also sets `language_model_only=True`, as `README_ACCURACY.md` does; GSM8K is
  text-only, so skipping the vision encoder does not change the score.
- **DeepSeek-Coder-V2-Lite-Instruct, every precision:** no fp8 KV cache. Leave
  out `--kv-cache-dtype fp8_e4m3` (lm-eval `kv_cache_dtype`), also from
  `EXTRA_VLLM_ARGS`. The model uses MLA attention, and vLLM rejects an fp8 KV
  cache for MLA on CPU (ZENAI-5579).
- **Laguna-XS-2.1 and Laguna-XS-2.1-INT4, performance:** GuideLLM needs a
  tokenizer-only processor for them, see [LLM runs](#llm-runs).

Models, from the ZenDNN v6.2 Model Support Matrix (`—`: that precision is not
run for the model; `n/c`: the matrix lists the precision but links no
checkpoint yet):

| BF16 | DA8W8 | DA8W4 |
|---|---|---|
| `RedHatAI/Mixtral-8x7B-Instruct-v0.1` | `amd/Mixtral-8x7B-Instruct-v0.1-w8a8-llmcompressor` | `amd/Mixtral-8x7B-Instruct-v0.1-w4a16-llmcompressor` |
| `RedHatAI/Qwen3.6-35B-A3B` | `amd/Qwen3.6-35B-A3B-w8a8-llmcompressor` | `amd/Qwen3.6-35B-A3B-w4a16-llmcompressor` |
| `RedHatAI/gemma-4-26B-A4B-it` | `amd/gemma-4-26B-A4B-it-w8a8-llmcompressor` | `amd/gemma-4-26B-A4B-it-w4a16-llmcompressor` |
| `unsloth/gpt-oss-20b-BF16` | `amd/gpt-oss-20b-BF16-w8a8-llmcompressor` | `amd/gpt-oss-20b-BF16-w4a16-llmcompressor` |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | `RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w8a8` | `RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16` |
| `poolside/Laguna-XS-2.1` | `poolside/Laguna-XS-2.1-INT4` | `poolside/Laguna-XS-2.1-INT4` |
| `ibm-granite/granite-4.0-h-small` | `amd/granite-4.0-h-small-w8a8-llmcompressor` | `amd/granite-4.0-h-small-w4a16-llmcompressor` |
| `ibm-granite/granite-4.0-h-tiny` | `amd/granite-4.0-h-tiny-w8a8-llmcompressor` | `amd/granite-4.0-h-tiny-w4a16-llmcompressor` |
| `LiquidAI/LFM2.5-24B-A2B` | n/c | n/c |
| `deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct` | `amd/DeepSeek-Coder-V2-Lite-Instruct-w8a8-llmcompressor` | `amd/DeepSeek-Coder-V2-Lite-Instruct-w4a16-llmcompressor` |
| `Qwen/Qwen3.5-9B` | `RedHatAI/Qwen3.5-9B-quantized.w8a8` | `RedHatAI/Qwen3.5-9B-quantized.w4a16` |
| `microsoft/Phi-4-reasoning-plus` | `amd/Phi-4-reasoning-plus-w8a8-llmcompressor` | `amd/Phi-4-reasoning-plus-w4a16-llmcompressor` |
| `RedHatAI/Mistral-Small-3.1-24B-Instruct-2503` | `RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w8a8` | `RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w4a16` |
| `RedHatAI/gemma-4-12B-it` | `amd/gemma-4-12B-it-w8a8-llmcompressor` | `amd/gemma-4-12B-it-w4a16-llmcompressor` |
| `RedHatAI/gemma-4-E2B-it` | — | — |
| `RedHatAI/gemma-4-E4B-it` | — | — |
| `RedHatAI/Muse-Glimmer-30B` | `amd/Muse-Glimmer-30B-w8a8-llmcompressor` | `RedHatAI/Muse-Glimmer-30B-INT4` |
| `RedHatAI/Qwen3.8-27B` | `amd/Qwen3.8-27B-w8a8-llmcompressor` | `RedHatAI/Qwen3.8-27B-INT4` |
| `ibm-granite/granite-4.2-8b` | `amd/granite-4.2-8b-w8a8-llmcompressor` | `amd/granite-4.2-8b-w4a16-llmcompressor` |
| `vllm-sr/d3-flash` | — | — |
| `vllm-sr/Vela-2.0-9B` | — | — |

`n/c`: the matrix lists the precision but links no checkpoint for it yet.

Laguna-XS-2.1 runs its INT4 checkpoint for both DA8W8 and DA8W4, as the matrix
lists it. That checkpoint is weight-only (int4 group-128 weights on the MLP
layers 1-30, int8 on layers 31-39, no activation quantization), so Laguna's
DA8W8 numbers are not a W8A8 measurement. Do not compare them with the other
models' DA8W8 numbers.

## Vision-language

Qwen3-VL. It uses the [LLM](#llm-text) settings for both run types, except the
context length below.

| | Performance | Accuracy |
|---|---|---|
| KV cache (`VLLM_CPU_KVCACHE_SPACE`) | 12 GiB per instance | 12 GiB |
| Context length | 2432 | 16384 |
| Requests | one 448x448 image plus 1024 text tokens in, 1024 out, 32 in flight per instance | MMMU (`mmmu_val_tech_and_engineering`) and ChartQA, plus GSM8K as for LLM |
| Client | GuideLLM, see [Vision-language runs](#vision-language-runs) | lm-eval 0.4.12, `--model vllm-vlm` (GSM8K: `--model vllm`) |

Per-model settings:

- **Image workloads:** never `--language-model-only`; the vision encoder has to
  stay loaded.
- **GSM8K, accuracy:** `language_model_only=True,enable_thinking=False`.

Models:

| BF16 | DA8W8 | DA8W4 |
|---|---|---|
| `Qwen/Qwen3-VL-2B-Instruct` | — | — |
| `Qwen/Qwen3-VL-8B-Instruct` | `amd/Qwen3-VL-8B-Instruct-w8a8-llmcompressor` | `amd/Qwen3-VL-8B-Instruct-w4a16-llmcompressor` |

## Audio

Speech-to-text: Whisper, Qwen3-ASR and Voxtral. The settings below are
Whisper's; the other two differ as listed under per-model settings.

Settings for both run types:

| Engine setting | Value |
|---|---|
| Dtype | `bfloat16` for BF16, DA8W8 and DA8W4; `float16` for FP16 (Venice only) |
| KV cache dtype | `fp8_e4m3` |
| Mamba state dtype | `bfloat16` |
| Context length | 448 (Whisper's limit) |

The quantized Whisper checkpoints run in bfloat16 too: they are fp16, and
zentorch's quantized matmul needs AVX512-FP16, which Turin lacks.

Audio uses an fp8 KV cache like the LLM runs; embedding does not use one. If
Whisper accuracy differs between two machines, check the KV cache dtype first.

| | Performance | Accuracy |
|---|---|---|
| KV cache (`VLLM_CPU_KVCACHE_SPACE`) | 10 GiB per instance | 10 GiB |
| Requests | LibriSpeech transcription: 1, 2, 4, 8 and 50 in flight (SI); 8 and 50 in flight (Venice MI) | LibriSpeech word error rate |
| Client | GuideLLM, see [Audio runs](#audio-runs) | lmms-eval 0.7.1 |

Accuracy command:

```bash
numactl --cpunodebind=0 --interleave=0 \
    python3 -m lmms_eval --model whisper_vllm \
    --model_args pretrained=<model>,dtype=<bfloat16, or float16 for FP16>,kv_cache_dtype=fp8_e4m3 \
    --tasks librispeech --batch_size 64
```

Per-model settings:

- **Qwen3-ASR and Voxtral** are not Whisper: they serve with a 4096 context
  (`VLLM_MAX_MODEL_LEN=4096`, see [Audio runs](#audio-runs)), and the
  `whisper_vllm` accuracy command above does not apply. Whisper accuracy still runs through lmms-eval;
  these two are scored through `vllm serve` and `/v1/audio/transcriptions` instead: LibriSpeech
  (test-clean, test-other) for Qwen3-ASR and FLEURS English for Voxtral. See `README_ACCURACY.md`
  for the commands.
- **Voxtral-Mini-4B-Realtime-2602:**
  `--tokenizer-mode mistral --config-format mistral --load-format mistral`.

Models, from the ZenDNN v6.2 Model Support Matrix:

| BF16 | DA8W8 | DA8W4 |
|---|---|---|
| `openai/whisper-large-v3` | `RedHatAI/whisper-large-v3-quantized.w8a8` | `RedHatAI/whisper-large-v3-quantized.w4a16` |
| `openai/whisper-large-v3-turbo` | `RedHatAI/whisper-large-v3-turbo-quantized.w8a8` | `RedHatAI/whisper-large-v3-turbo-quantized.w4a16` |
| `Qwen/Qwen3-ASR-1.7B-hf` | `amd/Qwen3-ASR-1.7B-hf-w8a8-llmcompressor` | `amd/Qwen3-ASR-1.7B-hf-w4a16-llmcompressor` |
| `RedHatAI/Voxtral-Mini-4B-Realtime-2602` | n/c | n/c |

`n/c`: the matrix lists the precision but links no checkpoint for it yet.

## Embedding

Pooling models, BF16 only.

Settings for both run types:

```bash
# ZenDNN / zentorch
export ZENTORCH_SDPA_QK_QUANT=1
export ZENTORCH_SDPA_PV_QUANT=1
```

| | Performance | Accuracy |
|---|---|---|
| KV cache (`VLLM_CPU_KVCACHE_SPACE`) | 4 GiB per instance | 8 GiB |
| Requests | 1024-token random input, context length 2048, 8 in flight per instance | MTEB retrieval tasks |
| Client | `vllm bench serve`, see [Embedding runs](#embedding-runs) | an MTEB runner (batch size 16) |

Serve every model with `--runner pooling --trust-remote-code`.

Models, from the ZenDNN v6.2 Model Support Matrix:

| BF16 |
|---|
| `google/embeddinggemma-2` |
| `RedHatAI/Qwen3-Embedding-8B` |
| `microsoft/harrier-oss-v1-0.6b` |
| `RedHatAI/granite-embedding-english-r2` |

## Performance runs with the GuideLLM harness

Settings that belong to this skill's harness (`run_sweep.sh`, NGINX and
GuideLLM). Embedding runs go through the same harness, with `vllm bench serve`
in place of GuideLLM.

### Host preparation

```bash
echo off | sudo tee /sys/devices/system/cpu/smt/control
sync && echo 3 | sudo tee /proc/sys/vm/drop_caches
```

The core numbers below assume SMT is off. SMT is a host-wide setting: agree on
it with the other users of a shared host first.

They also assume each 32-core instance sits in one NUMA node. With
`VLLM_CPU_OMP_THREADS_BIND=auto`, `generate-config.sh` refuses an instance that
spans two nodes. The SI layout's cores 16-47 are in one node on NPS1 and NPS2.
On NPS4 with 32 cores per node (a 128-core Turin), start at a node boundary
instead, for example `VLLM_START_CORE=32`.

On a Kubernetes pod, skip this section, see [Kubernetes pods](#kubernetes-pods).

### Harness variables

```bash
export VLLM_IMAGE=<zentorch vLLM image>
export HEALTH_TIMEOUT=2000
export VLLM_CPU_OMP_THREADS_BIND=auto    # bare metal; leave it unset on a Kubernetes pod
export HF_HUB_DISABLE_XET=1
export HF_TOKEN=<token with access to the gated repos>
```

How the settings above reach vLLM through the harness:

| Setting | Harness variable or flag |
|---|---|
| Environment variables read by vLLM (`VLLM_CPU_INT4_W4A8`, `ZENTORCH_SDPA_QK_QUANT`, `ZENTORCH_SDPA_PV_QUANT`) | `SET_ENV_VAR_BEFORE_VLLM_SERVE`, a shell prefix ending in `&&` (podman does not forward host exports) |
| `VLLM_CPU_KVCACHE_SPACE` | `VLLM_KV_CACHE_SPACE` |
| Engine flags and per-model flags | `EXTRA_VLLM_ARGS`; it applies to every `-m` of one call, so run one model per call |
| BF16 dtype | `-d bfloat16` |
| FP16 dtype (Venice) | `-d half` |
| DA8W8 and DA8W4 | `--quant` with `DTYPE=""` |
| W4A16 | as DA8W4, plus `SET_ENV_VAR_BEFORE_VLLM_SERVE="export VLLM_CPU_INT4_W4A8=0 &&"` |
| Context length | derived from the workload; `VLLM_MAX_MODEL_LEN` sets it explicitly |

Pass `--no-mem-limit` to every `run_sweep.sh` call: it keeps the cpuset pinning
and drops only the per-instance memory cap (on a Kubernetes pod it changes
nothing, see [Kubernetes pods](#kubernetes-pods)). The harness serves with prefix
caching off and runs GuideLLM with the concurrent profile, warmup 0.1 and
cooldown 30 s; those are its defaults.

### Machine layouts

| Machine | Instances | vLLM cores | NGINX cores | Load-generator cores |
|---|---|---|---|---|
| SI: Turin and Venice | 1 x 32 | 16-47 | 0-7 | 8-15 |
| Turin MI: 2 x EPYC 9755, 256 cores | 4 x 32 | 128-255 | 1-15 | 16-31 |
| Venice MI: 2 x EPYC 9996, 512 cores | 8 x 32 | 256-511 | 1-15 | 16-31 |
| Kubernetes pod, 32 cores (pod-4: 128-159) | 1 x 30 | 130-159 | 129 | 128 |

```bash
# SI (Turin, Venice)
export NUM_INSTANCES=1 CORES_PER_INSTANCE=32 VLLM_START_CORE=16
export NGINX_CORES=0-7 GUIDELLM_CPUS=8-15 EMBEDDING_BENCH_CPUS=8-15 GUIDELLM_NUMA_NODE=0

# Turin MI
export NUM_INSTANCES=4 CORES_PER_INSTANCE=32 VLLM_START_CORE=128
export NGINX_CORES=1-15 GUIDELLM_CPUS=16-31 EMBEDDING_BENCH_CPUS=16-31 GUIDELLM_NUMA_NODE=0

# Venice MI
export NUM_INSTANCES=8 CORES_PER_INSTANCE=32 VLLM_START_CORE=256
export NGINX_CORES=1-15 GUIDELLM_CPUS=16-31 EMBEDDING_BENCH_CPUS=16-31 GUIDELLM_NUMA_NODE=0
```

A Kubernetes pod takes none of these exports, see
[Kubernetes pods](#kubernetes-pods).

### Kubernetes pods

On a zendnn Kubernetes dev pod the harness runs vLLM, NGINX and GuideLLM on
that one pod. Run it inside the pod through `pod/run-on-pod.sh`; setup and
commands are in [pod/README.md](pod/README.md). The rest of this file applies,
with these differences:

- **Cores:** set none of the [Machine layouts](#machine-layouts) exports. They
  name other pods' cores, and the pre-flight stops on them. The harness lays
  the cores out from the pod instead: on a 32-core pod, GuideLLM gets the first
  core, NGINX the second and vLLM the other 30. One of vLLM's cores is kept for
  the API server and engine, so OpenMP gets 29.
- **`VLLM_CPU_OMP_THREADS_BIND`:** leave it unset. podman drops cgroup limits on
  the pods, so the harness switches to `--no-limits` and pins vLLM, NGINX and
  GuideLLM by CPU affinity, and `generate-config.sh` refuses `auto` with
  `--no-limits`.
- **`--no-mem-limit`:** changes nothing, since `--no-limits` drops the memory
  cap too; it can stay on the call.
- **Host preparation:** skip it. The pods have no sudo, SMT is the host's
  setting, and the harness's page-cache drop between models only warns.
- **Audio:** the pods have no `/scratch`. Point `GUIDELLM_CACHE_DIR` at a
  directory that exists, such as `/tmp/<user>-guidellm-cache` (deleted with the
  pod) or one on NFS.
- **Pods with more than 32 cores:** vLLM gets every core after GuideLLM's and
  NGINX's, 62 on a 64-core Venice pod. For the 32-core instance, set
  `GUIDELLM_CPUS` and `NGINX_CORES` so that vLLM gets the pod's last 32 cores,
  as in the pod README's [core layout](pod/README.md#core-layout-and-checks).

### LLM runs

```bash
export GUIDELLM_CONTAINER_IMAGE=ghcr.io/vllm-project/guidellm:v0.7.2
export GUIDELLM_RATES="[32]"          # 32 per instance: [32] on SI, [128] on Turin MI, [256] on Venice MI
export GUIDELLM_MAX_SECONDS=<window>  # per model and precision: see BatchMode windows
export GUIDELLM_MAX_CONCURRENCY=1024
export VLLM_KV_CACHE_SPACE=12
export SET_ENV_VAR_BEFORE_VLLM_SERVE=""
export EXTRA_VLLM_ARGS="--kv-cache-dtype fp8_e4m3 --mamba-ssm-cache-dtype bfloat16"
```

The workload is `-w code`, from which the harness derives the 4096 context length.

```bash
# One model, BF16. For DA8W8 / DA8W4 replace "-d bfloat16" with "--quant" and export DTYPE="".
./run_sweep.sh -d bfloat16 -w code --no-mem-limit -m "RedHatAI/gemma-4-12B-it | gemma-12b"

# Several models, each with its own flags and BF16 window (see BatchMode windows;
# DA8W8 and DA8W4 have their own windows).
for spec in "RedHatAI/Qwen3.6-35B-A3B | qwen36-35b" \
            "RedHatAI/Mistral-Small-3.1-24B-Instruct-2503 | mistral-small-31-24b" \
            "RedHatAI/gemma-4-26B-A4B-it | gemma-26b"; do
    repo="${spec%%|*}"
    extra="--kv-cache-dtype fp8_e4m3 --mamba-ssm-cache-dtype bfloat16"
    case "${repo,,}" in *qwen3.[0-9]*) extra+=" --language-model-only" ;; esac
    case "${repo,,}" in
        *qwen3.6-35b-a3b*)       secs=960 ;;
        *mistral-small-3.1-24b*) extra+=" --tokenizer-mode mistral --config-format mistral"; secs=1740 ;;
        *gemma-4-26b-a4b*)       secs=900 ;;
        *) echo "no BatchMode window for $repo" >&2; continue ;;
    esac
    GUIDELLM_MAX_SECONDS="$secs" EXTRA_VLLM_ARGS="$extra" \
        ./run_sweep.sh -d bfloat16 -w code --no-mem-limit -m "$spec"
done
```

Laguna-XS-2.1 and Laguna-XS-2.1-INT4 need their own processor for GuideLLM.
GuideLLM 0.7.2 cannot read their `config.json` (custom code, and a RoPE layout
its transformers 5.5.0 rejects), so the run fails before its first request.
Give it a local directory with only the tokenizer files, one per checkpoint,
as the GuideLLM role's `guidellm_processor`; the role mounts a local directory
into the GuideLLM container. `run_sweep.sh` has no option for that variable
yet, so add it through an `ansible-playbook` wrapper:

```bash
d=/tmp/$(id -un)-laguna
hf download poolside/Laguna-XS-2.1 tokenizer.json tokenizer_config.json \
    special_tokens_map.json chat_template.jinja --local-dir "$d/Laguna-XS-2.1"
mkdir -p "$d/bin"
printf '#!/bin/sh\nexec %s "$@" -e "guidellm_processor=$GUIDELLM_PROCESSOR_DIR"\n' \
    "$(command -v ansible-playbook)" > "$d/bin/ansible-playbook"
chmod +x "$d/bin/ansible-playbook"

PATH="$d/bin:$PATH" GUIDELLM_PROCESSOR_DIR="$d/Laguna-XS-2.1" GUIDELLM_MAX_SECONDS=1440 \
    ./run_sweep.sh -d bfloat16 -w code --no-mem-limit -m "poolside/Laguna-XS-2.1 | laguna-xs21"
```

The INT4 checkpoint gets its own directory, downloaded the same way from
`poolside/Laguna-XS-2.1-INT4`.

### Vision-language runs

The [LLM runs](#llm-runs) variables, with `-w vision` in place of `-w code`.
`VISION_WORKLOADS` stays at its default `vqa`, from which the harness derives
the 2432 context length.

```bash
./run_sweep.sh -d bfloat16 -w vision --no-mem-limit -m "Qwen/Qwen3-VL-8B-Instruct | qwen3-vl-8b"

DTYPE="" ./run_sweep.sh --quant -w vision --no-mem-limit \
    -m "amd/Qwen3-VL-8B-Instruct-w8a8-llmcompressor | qwen3-vl-8b-w8a8"
```

Before quoting vision numbers, read the two zentorch caveats under
[Vision models](README.md#vision-models--w-vision) in README.md.

### Audio runs

```bash
export GUIDELLM_CONTAINER_IMAGE=ghcr.io/vllm-project/guidellm:v0.8.1
export GUIDELLM_CACHE_DIR=/scratch/guidellm-cache    # holds the multi-GB LibriSpeech dataset; pods have no /scratch
export VLLM_KV_CACHE_SPACE=10
export SET_ENV_VAR_BEFORE_VLLM_SERVE=""
export EXTRA_VLLM_ARGS="--kv-cache-dtype fp8_e4m3 --mamba-ssm-cache-dtype bfloat16"
```

- `AUDIO_SCENARIO` stays at its default, `transcription-throughput`: 1 request
  in flight, then 2, 4 and 8, then 50, with 100 files per stage.
- Venice MI reports 8 and 50. The harness has no stage filter, so run the whole
  scenario and read the `concurrent-8` and `max-throughput` stages.
- The harness adds `--trust-remote-code` and a 448 context length (Whisper's
  limit) to every `-w audio` model. Qwen3-ASR and Voxtral need 4096: set it on
  the call, not with `export`, so later Whisper runs keep 448. At 448,
  Qwen3-ASR drops part of a 30 s clip's transcript and still returns HTTP 200.

```bash
./run_sweep.sh -d bfloat16 -w audio --zentorch --no-mem-limit -m "openai/whisper-large-v3-turbo | whisper-v3t"

./run_sweep.sh --quant -d bfloat16 -w audio --zentorch --no-mem-limit \
    -m "RedHatAI/whisper-large-v3-turbo-quantized.w8a8 | whisper-v3t-w8a8"

# Qwen3-ASR and Voxtral: 4096 context on the call
VLLM_MAX_MODEL_LEN=4096 ./run_sweep.sh -d bfloat16 -w audio --zentorch --no-mem-limit \
    -m "Qwen/Qwen3-ASR-1.7B-hf | qwen3-asr-17b"

VLLM_MAX_MODEL_LEN=4096 \
EXTRA_VLLM_ARGS="$EXTRA_VLLM_ARGS --tokenizer-mode mistral --config-format mistral --load-format mistral" \
    ./run_sweep.sh -d bfloat16 -w audio --zentorch --no-mem-limit \
    -m "RedHatAI/Voxtral-Mini-4B-Realtime-2602 | voxtral-4b"
```

### Embedding runs

```bash
export EMBEDDING_SCENARIO=latency
export EMBEDDING_INPUT_LEN=1024       # the 1024-token input
export EMBEDDING_CONCURRENCIES=8      # 8 per instance, as a total: 8 on SI, 32 on Turin MI, 64 on Venice MI
export EMBEDDING_NUM_PROMPTS=2000     # 2000 on SI, 3000 on Turin MI, 6000 on Venice MI
export VLLM_KV_CACHE_SPACE=4
export SET_ENV_VAR_BEFORE_VLLM_SERVE="export ZENTORCH_SDPA_QK_QUANT=1 && export ZENTORCH_SDPA_PV_QUANT=1 &&"
export EXTRA_VLLM_ARGS="--runner pooling --trust-remote-code"
```

Keep tags to 15 characters or fewer: the playbook limits `EPYC<N>-zentorch-<tag>` to 30.
Set the 2048 context on the call, not with `export`: an exported
`VLLM_MAX_MODEL_LEN` stays set for later code, vision and audio runs in the same
shell and overrides the context they need.

```bash
VLLM_MAX_MODEL_LEN=2048 ./run_sweep.sh -d bfloat16 -w embedding --zentorch --no-mem-limit \
    -m "google/embeddinggemma-2 | embgemma-2" \
    -m "RedHatAI/Qwen3-Embedding-8B | qwen3-emb-8b" \
    -m "microsoft/harrier-oss-v1-0.6b | harrier-06b" \
    -m "RedHatAI/granite-embedding-english-r2 | granite-emb-r2"
```

## Recommended concurrency and windows

Load levels and measurement windows for the ZenDNN 6.2 models, as the CI
perf jobs run them. Two run types use them:

- **BatchMode** measures throughput: `-w code` (1024 input and 1024 output
  tokens) at 32 requests in flight per instance, for a fixed window per model.
- **Real-time** measures latency against an SLA: `-w chat` at a few low
  concurrency levels per model, each for a fixed window.

The real-time levels are the draft of 23 Nov 2026. They change as new runs
come in.

### BatchMode windows

Concurrency: 32 per instance (`GUIDELLM_RATES`: `[32]` SI, `[128]` Turin MI,
`[256]` Venice MI). Set `GUIDELLM_MAX_SECONDS` to the model's window, one model
per call. FP16 uses the BF16 window.

The Gemma 4 12B, Mixtral, Qwen3-30B, gpt-oss and Qwen3-VL-8B windows are the
ZenDNN 6.1 blog Turin MI windows (4 x 32, concurrency 128). CI has used the
same windows on every machine; the Turin SI pods need their own, after the
table.

| Model | BF16 / FP16 (s) | DA8W8 (s) | DA8W4 (s) |
|---|---|---|---|
| Mixtral-8x7B-Instruct-v0.1 | 2520 | 1260 | 1080 |
| Qwen3.6-35B-A3B | 960 | 600 | 480 |
| gemma-4-26B-A4B-it | 900 | 840 | 480 |
| gpt-oss-20b-BF16 | 960 | 540 | 480 |
| Qwen3-30B-A3B-Instruct-2507 | 960 | 600 | 480 |
| Laguna-XS-2.1 | 1440 | 420 | 420 |
| granite-4.0-h-small | 2040 | 1200 | 900 |
| granite-4.0-h-tiny | 480 | 300 | 300 |
| LFM2.5-24B-A2B | 840 | n/c | n/c |
| DeepSeek-Coder-V2-Lite-Instruct | 1200 | 1200 | 1200 |
| Qwen3.5-9B | 720 | 540 | 480 |
| Phi-4-reasoning-plus | 1260 | 840 | 840 |
| Mistral-Small-3.1-24B-Instruct-2503 | 1740 | 1080 | 1080 |
| gemma-4-12B-it | 1200 | 840 | 840 |
| gemma-4-E2B-it | 300 | — | — |
| gemma-4-E4B-it | 480 | — | — |
| Muse-Glimmer-30B | 2100 | 1380 | 1200 |
| Qwen3.8-27B | 2100 | 1500 | 1200 |
| granite-4.2-8b | 780 | 420 | 420 |
| Qwen3-VL-2B-Instruct | 300 | — | — |
| Qwen3-VL-8B-Instruct | 780 | 540 | 600 |

`—`: that precision is not run for the model. `n/c`: the matrix lists the
precision but links no checkpoint for it yet.

Turin SI pods: use the full table below at concurrency 32. W4A16 has its
own values, independent of DA8W4. The [all-request output tok/s replay](README.md#choosing-turin-si-pod-windows)
covered 60 configurations. DeepSeek-Coder-V2-Lite retains its three prior
windows pending single-pod data.

| Model | BF16 (s) | DA8W8 (s) | DA8W4 (s) | W4A16 (s) |
|---|---|---|---|---|
| Mixtral-8x7B-Instruct-v0.1 | 2520 | 1260 | 1230 | — |
| Qwen3.6-35B-A3B | 960 | 600 | 480 | — |
| gemma-4-26B-A4B-it | 900 | 840 | 480 | — |
| gpt-oss-20b-BF16 | 810 | 450 | 510 | — |
| Qwen3-30B-A3B-Instruct-2507 | 960 | 600 | 450 | — |
| Laguna-XS-2.1 | 1440 | 420 | 420 | — |
| granite-4.0-h-small | 2040 | 1200 | 900 | — |
| granite-4.0-h-tiny | 480 | 330 | 510 | — |
| LFM2.5-24B-A2B | 840 | n/c | n/c | — |
| DeepSeek-Coder-V2-Lite-Instruct | 1200 | 1200 | 1200 | — |
| Qwen3.5-9B | 840 | 630 | 420 | 420 |
| Phi-4-reasoning-plus | 1260 | 720 | 900 | 870 |
| Mistral-Small-3.1-24B-Instruct-2503 | 1560 | 900 | 1020 | 1020 |
| gemma-4-12B-it | 1080 | 750 | 960 | 840 |
| gemma-4-E2B-it | 450 | — | — | — |
| gemma-4-E4B-it | 570 | — | — | — |
| Muse-Glimmer-30B | 2100 | 1200 | 990 | 1200 |
| Qwen3.8-27B | 1860 | 1320 | 1350 | 1320 |
| granite-4.2-8b | 690 | 480 | 420 | 450 |
| Qwen3-VL-2B-Instruct | 390 | — | — | — |
| Qwen3-VL-8B-Instruct | 690 | 480 | 600 | 480 |

### Real-time concurrency

SLA: TTFT p95 under 2 s and TPOT p95 at most 100 ms. The levels are the highest
level that meets the SLA (on zentorch or native vLLM), one level below it and one
above it:

- Single instance: steps of 2. A model that fails at every level runs 2, 4; a
  model with no data runs 2, 4, 6, 8, 10.
- Multi-instance: steps of the instance count, never below it. Turin MI (4 x 32):
  4, 8, 12, ...; a model that fails at every level runs 4, 8.
- Venice MI (8 x 32) has no real-time runs yet: start every model at 8, 16, 24.

The runs use `-w chat` (512 input and 512 output tokens). Qwen3-VL uses `-w vision`
(one 448x448 image plus 1024 text tokens in, 1024 out).

Each cell gives the levels per precision, in the order of its column header.
`a–b` is every level from a to b in the setup's step: 2 on SI (`2–6` = 2, 4, 6),
4 on Turin MI (`12–20` = 12, 16, 20).

| Model | Turin SI pods<br>BF16 / DA8W8 / DA8W4 | Venice SI pods<br>BF16 / FP16 / DA8W8 / DA8W4 | Turin MI (4 x 32)<br>BF16 / DA8W8 / DA8W4 |
|---|---|---|---|
| Mixtral-8x7B-Instruct-v0.1 | 2–4 / 2–4 / 2–4 | 2–4 / 2–4 / 2–4 / 2–4 | 4–8 / 4–8 / 4–8 |
| Qwen3.6-35B-A3B | 2–4 / 2–6 / 4–8 | 2–6 / 2–4 / 4–8 / 4–8 | 4–8 / 8–16 / 20–28 |
| gemma-4-26B-A4B-it | 2–4 / 4–8 / 2–4 | 2–6 / 2–6 / 6–10 / 2–4 | 4–8 / 12–20 / 12–20 |
| gpt-oss-20b-BF16 | 2–4 / 4–8 / 2–4 | 2–6 / 2–4 / 6–10 / 2–4 | 4–8 / 12–20 / 12–20 |
| Qwen3-30B-A3B-Instruct-2507 | 2–4 / 4–8 / 2–4 | 2–6 / 2–6 / 6–10 / 2–4 | 4–8 / 12–20 / 20–28 |
| Laguna-XS-2.1 | 2–4 / 2–6 / 2–6 | 2–6 / 2–4 / 2–6 / 2–6 | 4–12 / 4–12 / 4–12 |
| granite-4.0-h-small | 2–4 / 2–4 / 2–4 | 2–4 / 2–4 / 2–4 / 2–4 | 4–8 / 4–8 / 4–8 |
| granite-4.0-h-tiny | 4–8 / 8–12 / 8–12 | 8–12 / 4–8 / 8–12 / 6–10 | 20–28 / 28–36 / 28–36 |
| LFM2.5-24B-A2B | 2–4 / n/c / n/c | 4–8 / 4–8 / n/c / n/c | 4–12 / n/c / n/c |
| DeepSeek-Coder-V2-Lite-Instruct | 2–4 / 2–10 / 2–10 | 4–8 / 2–6 / 2–10 / 2–10 | 4–12 / 4–12 / 4–12 |
| Qwen3.5-9B | 2–4 / 2–4 / 2–4 | 2–4 / 2–4 / 2–6 / 2–4 | 4–8 / 4–8 / 4–12 |
| Phi-4-reasoning-plus | 2–4 / 2–4 / 2–4 | 2–4 / 2–4 / 2–4 / 2–4 | 4–8 / 4–8 / 4–8 |
| Mistral-Small-3.1-24B-Instruct-2503 | 2–4 / 2–4 / 2–4 | 2–4 / 2–4 / 2–4 / 2–4 | 4–8 / 4–8 / 4–8 |
| gemma-4-12B-it | 2–4 / 2–4 / 2–4 | 2–4 / 2–4 / 2–6 / 2–4 | 4–8 / 4–8 / 4–8 |
| gemma-4-E2B-it | 6–10 / — / — | 8–12 / 8–12 / — / — | 32–40 / — / — |
| gemma-4-E4B-it | 2–6 / — / — | 2–6 / 2–4 / — / — | 4–12 / — / — |
| Muse-Glimmer-30B | 2–4 / 2–4 / 2–4 | 2–4 / 2–4 / 2–4 / 2–4 | 4–8 / 4–8 / 4–8 |
| Qwen3.8-27B | 2–4 / 2–4 / 2–4 | 2–4 / 2–4 / 2–4 / 2–4 | 4–8 / 4–8 / 4–8 |
| granite-4.2-8b | 2–4 / 2–10 / 2–10 | 2–4 / 2–4 / 2–10 / 2–10 | 4–8 / 4–12 / 4–12 |
| Qwen3-VL-2B-Instruct | 2–10 / — / — | 2–4 / 2–6 / — / — | 12–20 / — / — |
| Qwen3-VL-8B-Instruct | 2–10 / 2–10 / 2–10 | 2–4 / 2–4 / 2–4 / 2–4 | 4–8 / 4–8 / 4–8 |

`—`: the precision is not run for the model on that machine (no FP16 on Turin).
`n/c`: the matrix lists the precision but links no checkpoint for it yet.
Not covered: `vllm-sr/d3-flash` and `vllm-sr/Vela-2.0-9B` (no GuideLLM setup for
decision models yet, ZENAI-5540), and the audio and embedding models (no
real-time SLA).

### Real-time windows

Each level runs for its own window (`GUIDELLM_MAX_SECONDS`, one value or a
`<rate>:<seconds>` map). Rates the map leaves out get
`GUIDELLM_MAX_SECONDS_DEFAULT`, which is 300 s unless set, so set it to the
setup's window when the map lists only the exceptions.

| Setup | Window per level |
|---|---|
| Turin SI pods | Per-rate maps below; 360 s fallback |
| Venice SI pods | 360 s |
| Turin MI | 360 s; BF16 exceptions below |
| Venice MI | no runs yet; start with the Turin MI windows |

Turin SI pods: set `GUIDELLM_RATES` to the levels in the cell and copy the
whole cell into `GUIDELLM_MAX_SECONDS`. Use `GUIDELLM_MAX_SECONDS_DEFAULT=360`
if supplying only part of a map. The [all-request output tok/s replay](README.md#choosing-turin-si-pod-windows)
covered 155 levels. The 12 DeepSeek-Coder-V2-Lite levels and Qwen3-VL-8B
DA8W8 at 10 retain 360 s pending single-pod data.

| Model | BF16 | DA8W8 | DA8W4 | W4A16 |
|---|---|---|---|---|
| Mixtral-8x7B-Instruct-v0.1 | `2:450,4:360` | `2:360,4:360` | `2:360,4:420` | — |
| Qwen3.6-35B-A3B | `2:540,4:510` | `2:420,4:600,6:600` | `4:570,6:480,8:600` | — |
| gemma-4-26B-A4B-it | `2:600,4:570` | `4:570,6:600,8:480` | `2:360,4:600` | — |
| gpt-oss-20b-BF16 | `2:600,4:360` | `4:600,6:570,8:480` | `2:360,4:570` | — |
| Qwen3-30B-A3B-Instruct-2507 | `2:570,4:570` | `4:570,6:570,8:570` | `2:360,4:570` | — |
| Laguna-XS-2.1 | `2:510,4:360` | `2:450,4:600,6:450` | `2:450,4:600,6:450` | — |
| granite-4.0-h-small | `2:450,4:420` | `2:570,4:360` | `2:570,4:540` | — |
| granite-4.0-h-tiny | `4:540,6:600,8:570` | `8:540,10:570,12:570` | `8:360,10:480,12:510` | — |
| LFM2.5-24B-A2B | `2:510,4:480` | n/c | n/c | — |
| DeepSeek-Coder-V2-Lite-Instruct | `2:360,4:360` | `2:360,4:360,6:360,8:360,10:360` | `2:360,4:360,6:360,8:360,10:360` | — |
| Qwen3.5-9B | `2:360,4:450` | `2:600,4:570` | `2:510,4:570` | `2:540,4:570` |
| Phi-4-reasoning-plus | `2:450,4:360` | `2:570,4:360` | `2:510,4:570` | `2:600,4:360` |
| Mistral-Small-3.1-24B-Instruct-2503 | `2:360,4:360` | `2:510,4:390` | `2:510,4:540` | `2:420,4:540` |
| gemma-4-12B-it | `2:390,4:420` | `2:540,4:570` | `2:510,4:570` | `2:600,4:570` |
| gemma-4-E2B-it | `6:480,8:540,10:510` | — | — | — |
| gemma-4-E4B-it | `2:570,4:570,6:600` | — | — | — |
| Muse-Glimmer-30B | `2:360,4:360` | `2:450,4:360` | `2:570,4:600` | `2:540,4:360` |
| Qwen3.8-27B | `2:360,4:360` | `2:390,4:390` | `2:390,4:420` | `2:360,4:390` |
| granite-4.2-8b | `2:540,4:390` | `2:510,4:600,6:570,8:600,10:450` | `2:360,4:540,6:570,8:570,10:600` | `2:420,4:570,6:600,8:420,10:480` |
| Qwen3-VL-2B-Instruct | `2:510,4:600,6:450,8:450,10:480` | — | — | — |
| Qwen3-VL-8B-Instruct | `2:360,4:360,6:420,8:450,10:450` | `2:600,4:360,6:360,8:390,10:360` | `2:600,4:540,6:420,8:390,10:420` | `2:540,4:360,6:420,8:510,10:450` |

Turin MI BF16 exceptions: Muse-Glimmer-30B and Qwen3.8-27B 600 s at 4 and 8,
Mistral-Small-3.1-24B-Instruct-2503 540 s at 4 and 8, Mixtral-8x7B-Instruct-v0.1
480 s at 8.

The other variables are those of [LLM runs](#llm-runs) and
[Machine layouts](#machine-layouts). The levels are the total across instances.

```bash
# Turin SI pods, gemma-4-26B-A4B-it DA8W8: levels 4, 6, 8
DTYPE="" GUIDELLM_RATES="[4,6,8]" GUIDELLM_MAX_SECONDS="4:570,6:600,8:480" \
    ./run_sweep.sh --quant -w chat --no-mem-limit -m "amd/gemma-4-26B-A4B-it-w8a8-llmcompressor | gemma-26b-w8a8"

# Turin SI pods, granite-4.2-8b DA8W8: levels 2-10
DTYPE="" GUIDELLM_RATES="[2,4,6,8,10]" GUIDELLM_MAX_SECONDS="2:510,4:600,6:570,8:600,10:450" \
    ./run_sweep.sh --quant -w chat --no-mem-limit -m "amd/granite-4.2-8b-w8a8-llmcompressor | granite42-8b-w8a8"

# Turin MI, Muse-Glimmer-30B BF16: levels 4, 8
NUM_INSTANCES=4 GUIDELLM_RATES="[4,8]" GUIDELLM_MAX_SECONDS="4:600,8:600" \
    ./run_sweep.sh -d bfloat16 -w chat --no-mem-limit -m "RedHatAI/Muse-Glimmer-30B | muse-glim-30b"
```
