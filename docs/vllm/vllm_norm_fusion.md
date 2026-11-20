# Sandwich-Norm Fusion for vLLM

Sandwich-norm models (Gemma 2/3/4) normalize a sublayer output, add it into the
residual stream and normalize the result again:

```
h = rms_norm(x, weight)                          # post_attention_layernorm
new_residual = h + residual
out = rms_norm(new_residual, weight_residual)    # pre_feedforward_layernorm
```

zentorch replaces the three ops with one `zentorch_norm_add_norm` call, which
keeps `h` in a per-row scratch instead of writing it out and reading it back.

### How it works

- `zentorch/vllm/_ir_rms_norm.py` registers `zentorch` providers for vLLM's IR
  norm ops `rms_norm` and `fused_add_rms_norm`, so the traced graph carries
  `zentorch_rms_norm` / `zentorch_add_rms_norm_`.
- `zentorch/_norm_fusions.py` is an Inductor pattern-matcher pass, run by
  zentorch's `optimize` with the other fusions. It rewrites each sandwich into
  `zentorch_norm_add_norm`, in place when nothing else reads `x`. Every other
  `rms_norm` site goes back to vLLM's native math, so Inductor generates it as
  it would without zentorch.
- The fused op needs ZenDNN's `RMS_NORM_ADD_RMS_NORM` normalization kernel.

### Configuration

**Environment Variables**:
- `ZENTORCH_NORM_FUSION` - The sandwich-norm fusion, together with the zentorch
  `rms_norm` provider it matches on (default: enabled; set `0` to disable,
  which leaves `rms_norm` on vLLM's native provider)

### Verify Fusion Active

At info log level (`ZENTORCH_PY_LOG_LEVEL=INFO`), each compiled graph that
had a match logs:
```
[zentorch] norm fusions: <N> norm_add_norm (<M> in place), <K> unfused rms_norm back to native.
```
