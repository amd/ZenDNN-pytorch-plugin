# LM Evaluation Harness - Accuracy Benchmarking

## Overview

We have migrated from the custom LM Eval implementation (`ZenDNN_tools/LM_Evaluation`) to the open-source [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.12).

**Version:** [v0.4.12](https://github.com/EleutherAI/lm-evaluation-harness/releases/tag/v0.4.12) ([PyPI](https://pypi.org/project/lm-eval/0.4.12/))

## Installation

```bash
pip install lm-eval==0.4.12
```

Audio models run under [LMMS-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) instead:

```bash
pip install -e "git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git#egg=lmms_eval"
pip install "torchcodec==0.11.*" --index-url=https://download.pytorch.org/whl/cpu
pip install editdistance jiwer librosa soundfile
```

Voxtral Realtime (FLEURS) and Qwen3-ASR (LibriSpeech) are scored with the [Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard) evaluator instead. Install it in a separate environment, since its requirements do not pin torch:

```bash
git clone https://github.com/huggingface/open_asr_leaderboard
cd open_asr_leaderboard && git checkout 4ac5ee1cc95ebfd61a942596578dab3b3b7e0a4f
pip install -r requirements/requirements.txt -r requirements/requirements-api.txt \
    torchcodec google-genai gladiaio-sdk
```

## Tasks

> **Note:** For instruct/chat models, add `--apply_chat_template` to the commands below. These flags format the prompt using the model's chat template and structure few-shot examples as multi-turn conversations, which significantly improves accuracy for instruction-tuned models. Do **not** use them with base models, as they were not trained with chat-formatted inputs.

> **Recommended:** Enable FP8 KV-cache quantization with `--kv-cache-dtype fp8_e4m3`. This stores the KV cache in `fp8_e4m3`.

### 1. GSM8K

[Grade School Math 8K](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.12/lm_eval/tasks/gsm8k) — a dataset of 8.5K grade school math word problems for evaluating multi-step mathematical reasoning.

- **Few-shot:** 5
- **Metric:** `exact_match` (flexible extract)

For instruct/chat models:
```bash
lm_eval --model vllm \
    --model_args pretrained=<model_name>,dtype=bfloat16,max_model_len=4096 \
    --tasks gsm8k \
    --batch_size auto \
    --trust_remote_code \
    --num_fewshot 5 \
    --gen_kwargs "max_gen_toks=2048" \
    --log_samples \
    --output_path <output_path> \
    --apply_chat_template
```

For non-instruct (base) models:
```bash
lm_eval --model vllm \
    --model_args pretrained=<model_name>,dtype=bfloat16,max_model_len=4096 \
    --tasks gsm8k \
    --batch_size auto \
    --trust_remote_code \
    --num_fewshot 5 \
    --gen_kwargs "max_gen_toks=2048" \
    --log_samples \
    --output_path <output_path>
```

#### GSM8K 400-sample subset

[`benchmark/accuracy/gsm8k/gsm8k_mince_n400_seed42.json`](benchmark/accuracy/gsm8k/gsm8k_mince_n400_seed42.json) lists 400 of the 1319 GSM8K test items, selected with [Quark MINCE](https://github.com/amd/Quark/blob/313cb0b78ef364cb937598bc3431c46e28a226f4/quark/contrib/mince/docs/example_quark_torch_mince.rst) (random strategy, seed 42). MINCE sized it on the per-item BF16 GSM8K logs of 17 models and settled on 400 under its default threshold (tau = 1 point). The frozen subset itself scored within 2.8 points of the full set on all 17 models, on both native and zentorch runs. Use it for quick regression checks at about 30% of the full-set runtime. Pass the file to `--samples` and keep every other flag the same as the full run:

```bash
lm_eval --model vllm \
    --model_args pretrained=<model_name>,dtype=bfloat16,max_model_len=4096 \
    --tasks gsm8k \
    --batch_size auto \
    --trust_remote_code \
    --num_fewshot 5 \
    --gen_kwargs "max_gen_toks=2048" \
    --log_samples \
    --output_path <output_path> \
    --apply_chat_template \
    --samples benchmark/accuracy/gsm8k/gsm8k_mince_n400_seed42.json
```

The log should report `gsm8k: Evaluating on 400 examples`. `--samples` cannot be combined with `--limit`.

> **Note:** Compare subset scores only with other subset scores. lm-eval draws the 5 few-shot examples for each question from one seeded stream (`--seed`, default 1234) in evaluation order, so a question gets different few-shot examples in a subset run than in a full run. Subset runs are reproducible with each other as long as `--seed` and `--num_fewshot` are unchanged.

### 2. MMMU (Vision-Language)

[MMMU](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.12/lm_eval/tasks/mmmu) — Massive Multi-discipline Multimodal Understanding benchmark. Uses the `vllm-vlm` model type for multimodal (text+image) tasks.

- **Task:** `mmmu_val_tech_and_engineering`
- **Metric:** `exact_match`

For instruct/chat models:
```bash
lm_eval --model vllm-vlm \
    --model_args pretrained=<model_name>,dtype=bfloat16 \
    --tasks mmmu_val_tech_and_engineering \
    --batch_size auto \
    --trust_remote_code \
    --apply_chat_template \
    --log_samples \
    --output_path <output_path>
```

For non-instruct (base) models:
```bash
lm_eval --model vllm-vlm \
    --model_args pretrained=<model_name>,dtype=bfloat16 \
    --tasks mmmu_val_tech_and_engineering \
    --batch_size auto \
    --trust_remote_code \
    --log_samples \
    --output_path <output_path>
```

### 3. ChartQA (Vision-Language)

[ChartQA](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.12/lm_eval/tasks/chartqa) — Chart Question Answering benchmark for evaluating multimodal models on chart understanding. Uses the `vllm-vlm` model type.

- **Metric:** `relaxed_overall`

For instruct/chat models:
```bash
lm_eval --model vllm-vlm \
    --model_args pretrained=<model_name>,dtype=bfloat16 \
    --tasks chartqa \
    --batch_size auto \
    --trust_remote_code \
    --apply_chat_template \
    --log_samples \
    --output_path <output_path>
```

For non-instruct (base) models:
```bash
lm_eval --model vllm-vlm \
    --model_args pretrained=<model_name>,dtype=bfloat16 \
    --tasks chartqa \
    --batch_size auto \
    --trust_remote_code \
    --log_samples \
    --output_path <output_path>
```

### 4. LibriSpeech (Audio)

[LibriSpeech](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/tasks/librispeech) — read-speech transcription benchmark, run through LMMS-Eval with the `whisper_vllm` model type. The `librispeech` group covers the dev-clean, dev-other, test-clean and test-other splits.

- **Metric:** `wer` (lower is better)

```bash
lmms-eval --model=whisper_vllm \
    --model_args="pretrained=RedHatAI/whisper-large-v3-turbo-quantized.w8a8,dtype=bfloat16" \
    --tasks librispeech \
    --batch_size 64 \
    --output_path <output_path>
```

### 5. FLEURS English (Audio)

[FLEURS](https://huggingface.co/datasets/google/fleurs) English test (647 clips). Voxtral Realtime is served with `vllm serve` and scored through `/v1/audio/transcriptions` with the Open ASR Leaderboard evaluator, which computes WER with the Whisper English normalizer.

- **Dataset:** `hf-audio/open-asr-leaderboard-multilingual-datasets`, config `fleurs_en`, split `test`
- **Metric:** `wer` (lower is better)

Start the server:
```bash
vllm serve RedHatAI/Voxtral-Mini-4B-Realtime-2602 \
    --served-model-name asr \
    --port 8100 \
    --dtype bfloat16 \
    --max-model-len 1024 \
    --trust-remote-code \
    --tokenizer-mode mistral \
    --config-format mistral \
    --load-format mistral > <output_path>/server.log 2>&1 &
SERVER_PID=$!
```

Wait for the server to become healthy (can take up to 30 minutes), run the evaluator from `open_asr_leaderboard/api`, then stop the server so the port is free for the next run:
```bash
until curl -sf http://127.0.0.1:8100/health > /dev/null; do sleep 10; done

OPENAI_BASE_URL=http://127.0.0.1:8100/v1 OPENAI_API_KEY=EMPTY PYTHONPATH=.. \
python run_eval_ml.py --model_name openai/asr \
    --dataset_path hf-audio/open-asr-leaderboard-multilingual-datasets \
    --config_name fleurs_en --language en --split test

kill $SERVER_PID
```

The run prints `WER: x.xx %` and writes per-clip predictions under `api/results/`.

> **Note:** vLLM needs [PR #70509](https://github.com/vllm-project/vllm/pull/70509) for both the FLEURS and the Qwen3-ASR runs. Without it the server answers `response_format=text` with a JSON body, which the evaluator scores as transcript text and inflates WER.

> **Note:** `RedHatAI/Voxtral-Mini-4B-Realtime-2602` needs [vLLM PR #72689](https://github.com/vllm-project/vllm/pull/72689), which is not merged yet, so use a vLLM build that carries it. Without it, batched requests return empty or corrupted transcripts and WER rises to about 105%. Until it lands, add `--max-num-seqs 1` to `vllm serve` to avoid batching.

### 6. Qwen3-ASR (Audio)

Qwen3-ASR is served with `vllm serve` and scored on LibriSpeech test-clean and test-other through `/v1/audio/transcriptions` with the Open ASR Leaderboard evaluator.

- **Dataset:** `hf-audio/open-asr-leaderboard`, `librispeech` splits `test.clean` and `test.other`
- **Metric:** `wer` (lower is better)
- **Models:** `Qwen/Qwen3-ASR-1.7B-hf`, `amd/Qwen3-ASR-1.7B-hf-w8a8-llmcompressor`, `amd/Qwen3-ASR-1.7B-hf-w4a16-llmcompressor`

Start the server (replace `Qwen/Qwen3-ASR-1.7B-hf` with the checkpoint to test):
```bash
vllm serve Qwen/Qwen3-ASR-1.7B-hf \
    --served-model-name asr \
    --port 8100 \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --trust-remote-code > <output_path>/server.log 2>&1 &
SERVER_PID=$!
```

Wait for the server to become healthy (can take up to 30 minutes), run the evaluator from `open_asr_leaderboard/api`, then stop the server so the port is free for the next run:
```bash
until curl -sf http://127.0.0.1:8100/health > /dev/null; do sleep 10; done

for split in test.clean test.other; do
  OPENAI_BASE_URL=http://127.0.0.1:8100/v1 OPENAI_API_KEY=EMPTY PYTHONPATH=.. \
  python run_eval.py --model_name openai/asr \
      --dataset_path hf-audio/open-asr-leaderboard --dataset librispeech --split $split
done

kill $SERVER_PID
```

The run prints `WER: x.xx %` and writes per-clip predictions under `api/results/`. The vLLM PR #70509 note in the FLEURS section above applies to this run too.

## Model-Specific Notes

Some models require additional model arguments. The table below summarizes these requirements.

| Model | Requirement | Details |
|---|---|---|
| `Qwen/Qwen3.5-4B`<br>`Qwen/Qwen3.5-9B`<br>`RedHatAI/Qwen3.6-35B-A3B`<br>`RedHatAI/Qwen3.5-4B-quantized.w8a8`<br>`RedHatAI/Qwen3.5-9B-quantized.w8a8` | `--model_args` + `--apply_chat_template` | `pretrained=<model_name>,dtype=bfloat16,max_model_len=4096,language_model_only=True,enable_thinking=False,mamba_ssm_cache_dtype=bfloat16` |
| `RedHatAI/Mistral-Small-3.1-24B-Instruct-2503`<br>`RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w8a8` | `--model_args` | `pretrained=<model_name>,dtype=bfloat16,language_model_only=True,tokenizer_mode=mistral,config_format=mistral`<br><br>Without `config_format=mistral` the checkpoint loads but GSM8K scores 0. |
| `LiquidAI/LFM2.5-24B-A2B` | `--model_args` + `--apply_chat_template` | `pretrained=<model_name>,dtype=bfloat16,max_model_len=4096,think_end_token=</think>`<br><br>`think_end_token` strips the reasoning block before answer extraction. Quote the whole `--model_args` value, otherwise the shell reads `</think>` as a redirection. The w8a8 and w4a16 variants of this model need the same arguments as the bf16 model. |

Example (GSM8K with LFM2.5-24B-A2B):
```bash
lm_eval --model vllm \
    --model_args "pretrained=LiquidAI/LFM2.5-24B-A2B,dtype=bfloat16,max_model_len=4096,think_end_token=</think>" \
    --tasks gsm8k \
    --batch_size auto \
    --trust_remote_code \
    --num_fewshot 5 \
    --gen_kwargs "max_gen_toks=2048" \
    --log_samples \
    --output_path <output_path> \
    --apply_chat_template
```

Example (GSM8K with Qwen3-30B-A3B-Instruct-2507):
```bash
lm_eval --model vllm \
    --model_args pretrained=Qwen/Qwen3-30B-A3B-Instruct-2507,dtype=bfloat16,max_model_len=4096 \
    --tasks gsm8k \
    --batch_size auto \
    --trust_remote_code \
    --num_fewshot 5 \
    --gen_kwargs "max_gen_toks=2048" \
    --log_samples \
    --output_path <output_path> \
    --apply_chat_template
```

## vLLM CI Alignment

The GSM8K and ChartQA tasks are inline with the accuracy benchmarks that vLLM uses in their CI:

- [GSM8K baseline script](https://github.com/vllm-project/vllm/blob/main/.buildkite/lm-eval-harness/run-lm-eval-gsm-vllm-baseline.sh)
- [ChartQA baseline script](https://github.com/vllm-project/vllm/blob/main/.buildkite/lm-eval-harness/run-lm-eval-chartqa-vllm-vlm-baseline.sh)


## References

- [LM Evaluation Harness (GitHub)](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.12)
- [v0.4.12 Release](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.12)
- [GSM8K Task Config](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.12/lm_eval/tasks/gsm8k)
- [Quark MINCE: Compact Evaluation via Monte-Carlo Subset Sizing](https://github.com/amd/Quark/blob/313cb0b78ef364cb937598bc3431c46e28a226f4/quark/contrib/mince/docs/example_quark_torch_mince.rst) ([arXiv:2606.22826](https://arxiv.org/abs/2606.22826))
- [MMMU Task Config](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.12/lm_eval/tasks/mmmu)
- [ChartQA Task Config](https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.12/lm_eval/tasks/chartqa)
- [LMMS-Eval (GitHub)](https://github.com/EvolvingLMMs-Lab/lmms-eval)
- [LibriSpeech Task Config](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/tasks/librispeech)
- [FLEURS Dataset](https://huggingface.co/datasets/google/fleurs)
- [Open ASR Leaderboard evaluator](https://github.com/huggingface/open_asr_leaderboard/tree/4ac5ee1cc95ebfd61a942596578dab3b3b7e0a4f)
- [vLLM GSM8K CI Script](https://github.com/vllm-project/vllm/blob/main/.buildkite/lm-eval-harness/run-lm-eval-gsm-vllm-baseline.sh)
- [vLLM ChartQA CI Script](https://github.com/vllm-project/vllm/blob/main/.buildkite/lm-eval-harness/run-lm-eval-chartqa-vllm-vlm-baseline.sh)
- [GSM8K Paper: Training Verifiers to Solve Math Word Problems (arXiv:2110.14168)](https://arxiv.org/abs/2110.14168)
- [MMMU Paper: A Massive Multi-discipline Multimodal Understanding Benchmark (arXiv:2311.16502)](https://arxiv.org/abs/2311.16502)
