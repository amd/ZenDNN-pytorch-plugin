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
  `zentorch_norm_add_norm`, in place when nothing else reads `x`. The int8
  handoff below runs next. Every `zentorch_rms_norm` that neither took goes
  back to vLLM's native math at the end of `optimize`, so Inductor generates
  it as it would without zentorch.
- The fused op needs ZenDNN's `RMS_NORM_ADD_RMS_NORM` normalization kernel.

### int8 handoff to DA8W8 linears

`zentorch/_rms_norm_int8_pass.py` runs right after the sandwich fusion. A
`zentorch_rms_norm` or `zentorch_add_rms_norm_` whose only reader is a DA8W8
linear (`zentorch_dynamic_qlinear`, or a gate/up linear fused with its gated
activation, `zentorch_linear_gated_act`) stores int8 with one float32 scale per
row. The linear reads those through `input_scales` instead of quantizing the
bf16 activation again. These norms stay zentorch norms. The pass leaves alone:

- norms already fused into `zentorch_norm_add_norm`, which writes bf16;
- DA8W4 and MXFP4 linears.

### Configuration

**Environment Variables**:
- `ZENTORCH_NORM_FUSION` - The sandwich-norm fusion, together with the zentorch
  `rms_norm` provider it matches on (default: enabled; set `0` to disable,
  which leaves `rms_norm` on vLLM's native provider and also turns off the
  int8 handoff, including for `fused_add_rms_norm`)
- `ZENTORCH_RMSNORM_QUANT_FUSION` - The int8 handoff from an RMSNorm to its
  DA8W8 linear (default: enabled; set `0` to keep the bf16 norm output)

### Verify Fusion Active

At info log level (`ZENTORCH_PY_LOG_LEVEL=INFO`), each compiled graph that
had a match logs:
```
[zentorch] norm fusions: <N> norm_add_norm (<M> in place).
[zentorch] handoff_rms_norm_int8 rewrote <N> norm(s)
[zentorch] <K> unfused rms_norm back to native.
```
