# ******************************************************************************
# Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import itertools
import math
import unittest
import torch
import sys
from pathlib import Path
from torch.nn.functional import scaled_dot_product_attention
from packaging.version import parse

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: 402
    DataTypes,
    SDPATestCase,
    Zentorch_TestCase,
    default_tolerance,
    has_zentorch,
    reset_dynamo,
    run_tests,
    supported_dtypes,
    update_supported_dtypes,
    seq_length_opt,
    batch_size_opt,
    mask_type_opt,
    num_heads_opt,
    head_dim_opt,
    gqa_head_config_opt,
    gqa_mask_type_opt,
    zentorch,
    counters,
)

supported_dtypes = update_supported_dtypes(supported_dtypes, "zentorch_sdpa")


class Custom_Model_Sdpa(torch.nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sdpa = scaled_dot_product_attention

    def forward(self, query, key, value, attention_mask, scale):
        return self.sdpa(query, key, value, attn_mask=attention_mask, scale=scale)


class Test_Sdpa_Model(SDPATestCase):
    @SDPATestCase.hypothesis_params_sdpa_itr(
        dtype_list=supported_dtypes,
        seq_length_opt_list=seq_length_opt,
        batch_size_opt_list=batch_size_opt,
        mask_opt_list=mask_type_opt,
        num_heads_opt_list=num_heads_opt,
        head_dim_opt_list=head_dim_opt,
    )
    @torch.inference_mode()
    def test_sdpa_model(self, dtype, mask_type, head_dim):
        reset_dynamo()
        counters["zentorch"].clear()
        native_model = Custom_Model_Sdpa().eval()
        zentorch_model = Custom_Model_Sdpa().eval()
        zentorch_model = torch.compile(zentorch_model, backend="zentorch")
        with torch.inference_mode():
            sdpa_query = self.data.sdpa_query
            sdpa_key = self.data.sdpa_key
            sdpa_value = self.data.sdpa_value
            if mask_type == "none":
                sdpa_attention_mask = None
            else:
                mask_shape = self.data.mask_shape
                mask = torch.randint(0, 2, mask_shape, device="cpu").bool()
                if mask_type == "bfloat16" and dtype == "bfloat16":
                    sdpa_attention_mask = mask.to(torch.bfloat16)
                elif mask_type == "bool":
                    sdpa_attention_mask = mask
                else:
                    sdpa_attention_mask = mask.float()
            # Compute scale for attention: 1/sqrt(head_dim)
            scale = 1 / math.sqrt(head_dim)
            native_output = native_model(
                sdpa_query,
                sdpa_key,
                sdpa_value,
                sdpa_attention_mask,
                scale,
            )
            zentorch_output = zentorch_model(
                sdpa_query,
                sdpa_key,
                sdpa_value,
                sdpa_attention_mask,
                scale,
            )
            torch_version = torch.__version__
            # Parse the version
            parsed_version = parse(torch_version)
            if parsed_version.major == 2 and parsed_version.minor < 9:
                self.assertEqual(native_output, zentorch_output, atol=1e-2, rtol=1e-1)
            else:
                self.assertEqual(native_output, zentorch_output, atol=1e-3, rtol=1e-2)
            # One SDPA node in Custom_Model_Sdpa. It is replaced only where the
            # hardware gate passes (e.g. fp32 needs AVX-512). A zero on
            # supported hardware means the pattern stopped matching, which
            # would also make the fp64 == 0 check pass.
            from zentorch._utils import zentorch_sdpa_supports_dtype

            self.assertEqual(
                counters["zentorch"]["zentorch_sdpa"],
                int(zentorch_sdpa_supports_dtype(getattr(torch, dtype))),
            )

    @torch.inference_mode()
    def test_fp64_sdpa_stays_on_aten(self):
        reset_dynamo()
        counters["zentorch"].clear()
        model = Custom_Model_Sdpa().eval()
        compiled_model = torch.compile(model, backend="zentorch")
        query = torch.randn(1, 2, 8, 16, dtype=torch.float64)
        key = torch.randn(1, 2, 8, 16, dtype=torch.float64)
        value = torch.randn(1, 2, 8, 16, dtype=torch.float64)
        scale = 1 / math.sqrt(query.size(-1))

        expected = model(query, key, value, None, scale)
        actual = compiled_model(query, key, value, None, scale)

        self.assertEqual(expected, actual)
        self.assertEqual(counters["zentorch"]["zentorch_sdpa"], 0)

    def test_live_logsumexp_stays_on_aten(self):
        """zentorch_sdpa never writes logsumexp, so a read of it blocks replacement."""
        import operator
        from torch.fx import Graph
        from zentorch._op_replacement import _sdpa_logsumexp_is_live

        sdpa = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default

        def build(kind):
            g = Graph()
            q = g.placeholder("q")
            node = g.call_function(sdpa, (q, q, q))
            out = g.call_function(operator.getitem, (node, 0))
            if kind == "dead":
                g.call_function(operator.getitem, (node, 1))
                g.output(out)
            elif kind == "read":
                g.output((out, g.call_function(operator.getitem, (node, 1))))
            elif kind == "tuple_output":
                g.output(node)
            else:
                g.output(out)
            return node

        self.assertFalse(_sdpa_logsumexp_is_live(build("only_output")))
        self.assertFalse(_sdpa_logsumexp_is_live(build("dead")))
        self.assertTrue(_sdpa_logsumexp_is_live(build("read")))
        self.assertTrue(_sdpa_logsumexp_is_live(build("tuple_output")))

    def test_sdpa_backward_matches_eager(self):
        """Joint fwd/bwd reads logsumexp, so the call stays on ATen and grads match."""
        reset_dynamo()
        counters["zentorch"].clear()
        model = Custom_Model_Sdpa()
        compiled_model = torch.compile(model, backend="zentorch")
        shape = (1, 2, 8, 16)
        base = [torch.randn(*shape, dtype=torch.float32) for _ in range(3)]
        scale = 1 / math.sqrt(shape[-1])

        def run(fn):
            q, k, v = (t.clone().requires_grad_() for t in base)
            fn(q, k, v, None, scale).sum().backward()
            return [t.grad for t in (q, k, v)]

        expected = run(model)
        actual = run(compiled_model)

        for exp, act in zip(expected, actual, strict=True):
            self.assertFalse(torch.isnan(act).any())
            self.assertEqual(exp, act, atol=1e-4, rtol=1e-4)
        self.assertEqual(counters["zentorch"]["zentorch_sdpa"], 0)


def _make_gqa_tensors(
    batch,
    num_heads,
    kv_num_heads,
    seq_len_q,
    seq_len_kv,
    head_dim,
    dtype=torch.float32,
    tensor_seed=0,
):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(tensor_seed)
    query = torch.randn(
        batch, num_heads, seq_len_q, head_dim, generator=generator, dtype=dtype
    )
    key = torch.randn(
        batch, kv_num_heads, seq_len_kv, head_dim, generator=generator, dtype=dtype
    )
    value = torch.randn(
        batch, kv_num_heads, seq_len_kv, head_dim, generator=generator, dtype=dtype
    )
    return query, key, value


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
@unittest.skipIf(
    not zentorch._C.is_avx512_supported(),
    "zentorch_sdpa fp32 requires AVX512 on this hardware",
)
class Test_Sdpa_Gqa(SDPATestCase):
    @SDPATestCase.hypothesis_params_sdpa_itr(
        dtype_list=supported_dtypes,
        seq_length_opt_list=seq_length_opt,
        batch_size_opt_list=batch_size_opt,
        mask_opt_list=gqa_mask_type_opt,
        gqa_head_config_opt_list=gqa_head_config_opt,
        head_dim_opt_list=head_dim_opt,
    )
    @torch.inference_mode()
    def test_sdpa_gqa(self, dtype, mask_type, head_dim):
        query = self.data.sdpa_query
        key = self.data.sdpa_key
        value = self.data.sdpa_value
        num_heads = query.size(1)
        kv_num_heads = key.size(1)
        is_causal = mask_type == "causal"
        if mask_type == "float":
            attn_mask = torch.randn(self.data.mask_shape).to(query.dtype)
        else:
            attn_mask = None
        # Compute scale for attention: 1/sqrt(head_dim)
        scale = 1 / math.sqrt(head_dim)
        repeat = num_heads // kv_num_heads
        native_output = scaled_dot_product_attention(
            query,
            key.repeat_interleave(repeat, dim=1),
            value.repeat_interleave(repeat, dim=1),
            attn_mask=attn_mask,
            scale=scale,
            is_causal=is_causal,
            dropout_p=0.0,
        )
        zentorch_output, _ = torch.ops.zentorch.zentorch_sdpa(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=is_causal,
            attn_mask=attn_mask,
            scale=scale,
        )
        atol, rtol = default_tolerance(DataTypes.get_torch_type(dtype))
        self.assertEqual(
            native_output,
            zentorch_output,
            atol=atol,
            rtol=rtol,
            msg=(
                f"GQA output mismatch for dtype={dtype}, mask={mask_type}, "
                f"num_heads={num_heads}, kv_num_heads={kv_num_heads}"
            ),
        )

    def test_sdpa_sliding_window_long_seq(self):
        """Gemma3-style sliding window; zentorch must not emit NaN on long seqs."""
        batch, num_heads, kv_num_heads, head_dim = 1, 3, 1, 256
        seq_len, sliding_window = 890, 257
        scale = 1.0 / math.sqrt(head_dim)
        query, key, value = _make_gqa_tensors(
            batch,
            num_heads,
            kv_num_heads,
            seq_len,
            seq_len,
            head_dim,
            dtype=torch.bfloat16,
            tensor_seed=3,
        )
        left = right = sliding_window - 1
        mask = torch.full((1, seq_len, seq_len), fill_value=1, dtype=torch.bfloat16)
        mask = torch.tril(mask, diagonal=right)
        mask = torch.triu(mask, diagonal=-left)
        mask = torch.log(mask).unsqueeze(1)

        repeat = num_heads // kv_num_heads
        ref_output = scaled_dot_product_attention(
            query,
            key.repeat_interleave(repeat, dim=1),
            value.repeat_interleave(repeat, dim=1),
            attn_mask=mask,
            scale=scale,
            dropout_p=0.0,
        )
        zen_output, _ = torch.ops.zentorch.zentorch_sdpa(
            query, key, value, dropout_p=0.0, attn_mask=mask, scale=scale
        )
        self.assertFalse(
            torch.isnan(zen_output).any().item(),
            "zentorch_sdpa produced NaN with sliding-window mask",
        )
        atol, rtol = default_tolerance(torch.bfloat16)
        self.assertEqual(
            ref_output,
            zen_output,
            atol=atol,
            rtol=rtol,
            msg="Sliding-window output mismatch at long sequence length",
        )


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
@unittest.skipIf(
    not zentorch._C.is_avx512_supported(),
    "zentorch_sdpa fp32 requires AVX512 on this hardware",
)
class Test_Sdpa_Out_Variant(Zentorch_TestCase):
    num_heads, kv_num_heads, seq_len, head_dim = 3, 1, 8, 16  # embeddinggemma-300m
    sliding_window = 4
    sentinel = 1024.0  # exactly representable in every dtype under test

    # Order in which the caller's buffer holds (batch, head, seq, head_dim) in
    # memory; the op is always handed it viewed back as [B, H, S, D].
    layouts = {
        "contiguous": (2, (0, 1, 2, 3)),
        "packed_batch": (2, (0, 2, 1, 3)),  # vLLM dense: packed [tokens, H, D]
        "per_sequence": (1, (0, 2, 1, 3)),  # vLLM ragged: one sequence slice
        "strided_head": (2, (0, 1, 3, 2)),  # head dim stored through o_stride_d
    }

    def _sliding_window_mask(self, dtype):
        """Symmetric bidirectional window, as vLLM builds it for Gemma3."""
        mask = torch.ones(1, 1, self.seq_len, self.seq_len, dtype=dtype)
        mask = torch.tril(mask, diagonal=self.sliding_window)
        return torch.log(torch.triu(mask, diagonal=-self.sliding_window))

    def test_out_writes_callers_buffer(self):
        dtypes = [DataTypes.get_torch_type(name) for name in supported_dtypes]
        cases = itertools.product(self.layouts.items(), dtypes, (False, True))

        for (layout, (batch, order)), dtype, masked in cases:
            with self.subTest(layout=layout, dtype=dtype, masked=masked):
                dims = (batch, self.num_heads, self.seq_len, self.head_dim)
                generator = torch.Generator(device="cpu").manual_seed(7)
                query, key, value = (
                    torch.randn(batch, heads, self.seq_len, self.head_dim,
                                generator=generator, dtype=dtype)
                    for heads in (self.num_heads,
                                  self.kv_num_heads, self.kv_num_heads)
                )
                mask = self._sliding_window_mask(dtype) if masked else None

                repeat = self.num_heads // self.kv_num_heads
                reference = scaled_dot_product_attention(
                    query,
                    key.repeat_interleave(repeat, dim=1),
                    value.repeat_interleave(repeat, dim=1),
                    attn_mask=mask,
                    dropout_p=0.0,
                )

                buffer = torch.full([dims[i] for i in order], self.sentinel,
                                    dtype=dtype)
                out = buffer.permute(*sorted(range(4), key=order.__getitem__))
                torch.ops.zentorch.zentorch_sdpa.out(
                    query, key, value, dropout_p=0.0, is_causal=False,
                    attn_mask=mask, scale=None, out=out,
                )

                self.assertFalse(
                    bool((buffer == self.sentinel).any().item()),
                    "zentorch_sdpa.out did not fill the caller's buffer",
                )
                self.assertEqual(out, reference, atol=1e-3, rtol=1e-2)


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
@unittest.skipIf(
    not zentorch._C.is_avx512_supported(),
    "zentorch_sdpa fp32 requires AVX512 on this hardware",
)
@unittest.skipIf(
    not hasattr(torch.ops.zentorch, "zentorch_sdpa_attn"),
    "zentorch_sdpa_attn is not registered",
)
class Test_Sdpa_Attn(SDPATestCase):
    """Causal / ALiBi / sliding-window coverage for zentorch_sdpa_attn."""

    attn_mask_types = (
        "none",
        "causal",
        "alibi",
        "window",
        "alibi_window",
        "causal_alibi",
    )

    @SDPATestCase.hypothesis_params_sdpa_itr(
        dtype_list=supported_dtypes,
        seq_length_opt_list=[32, 64],
        batch_size_opt_list=batch_size_opt,
        mask_opt_list=attn_mask_types,
        gqa_head_config_opt_list=gqa_head_config_opt,
        head_dim_opt_list=head_dim_opt,
    )
    @torch.inference_mode()
    def test_sdpa_attn_causal_alibi_window(self, dtype, mask_type, head_dim):
        from zentorch._utils import _zen_encoder_attn_mask

        query = self.data.sdpa_query
        key = self.data.sdpa_key
        value = self.data.sdpa_value
        num_heads = query.size(1)
        kv_num_heads = key.size(1)
        seq_len = query.size(2)
        torch_dtype = query.dtype
        scale = 1.0 / math.sqrt(head_dim)

        is_causal = mask_type in ("causal", "causal_alibi")
        alibi_slopes = None
        if "alibi" in mask_type:
            alibi_slopes = torch.pow(
                2.0, -torch.arange(1, num_heads + 1, dtype=torch.float32)
            )
        window = 0
        if "window" in mask_type:
            window = min(8, max(1, seq_len // 4)) + 1

        out = torch.empty_like(query)
        torch.ops.zentorch.zentorch_sdpa_attn(
            query,
            key,
            value,
            out,
            scale=scale,
            is_causal=is_causal,
            alibi_slopes=alibi_slopes,
            left_window_size=window - 1 if window > 0 else -1,
            right_window_size=window - 1 if window > 0 else -1,
        )
        radius = window - 1 if window > 0 else -1
        mask = _zen_encoder_attn_mask(
            seq_len, torch_dtype, alibi_slopes, radius, radius
        )
        # zentorch_sdpa applies the causal triangle on top of attn_mask, but
        # ATen rejects the two together, so fold causality into the mask.
        if is_causal and mask is not None:
            causal = torch.zeros(
                (seq_len, seq_len), dtype=torch_dtype
            ).masked_fill_(
                torch.ones(seq_len, seq_len, dtype=torch.bool).triu_(1),
                float("-inf"),
            )
            mask = mask + causal
            is_causal = False
        repeat = num_heads // kv_num_heads
        reference = scaled_dot_product_attention(
            query,
            key.repeat_interleave(repeat, dim=1),
            value.repeat_interleave(repeat, dim=1),
            attn_mask=mask,
            scale=scale,
            is_causal=is_causal,
            dropout_p=0.0,
        )
        # ZenDNN's native window skips and shrinks KV tiles, so bf16
        # accumulation order differs from the dense-mask reference.
        atol, rtol = default_tolerance(torch_dtype)
        self.assertEqual(
            out,
            reference,
            atol=max(atol, 1e-3),
            rtol=max(rtol, 1e-2),
        )

    def test_encoder_attn_mask_none_without_bias(self):
        from zentorch._utils import _zen_encoder_attn_mask

        self.assertIsNone(_zen_encoder_attn_mask(8, torch.float32))
        alibi = _zen_encoder_attn_mask(
            8, torch.float32, alibi_slopes=torch.tensor([0.5, 0.25])
        )
        self.assertEqual(tuple(alibi.shape), (1, 2, 8, 8))
        window = _zen_encoder_attn_mask(
            8, torch.float32, left_window_size=2, right_window_size=2
        )
        self.assertEqual(tuple(window.shape), (1, 1, 8, 8))

    def test_native_window_matches_dense_mask(self):
        """Native W=257 matches a dense band with L = R = 256.

        EmbeddingGemma-300M shape: Q [1, 3, 1024, 256], KV [1, 1, 1024, 256].
        The dense-mask call runs first.
        """
        from zentorch._utils import _zen_encoder_attn_mask

        dtype = (
            torch.bfloat16
            if zentorch._C.is_bf16_supported()
            else torch.float32
        )
        batch, num_heads, kv_num_heads, seq_len, head_dim = 1, 3, 1, 1024, 256
        window = 257
        query, key, value = _make_gqa_tensors(
            batch,
            num_heads,
            kv_num_heads,
            seq_len,
            seq_len,
            head_dim,
            dtype=dtype,
            tensor_seed=5,
        )
        scale = 1.0 / math.sqrt(head_dim)
        mask = _zen_encoder_attn_mask(
            seq_len,
            dtype,
            left_window_size=window - 1,
            right_window_size=window - 1,
        )
        dense_out, _ = torch.ops.zentorch.zentorch_sdpa(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=False,
            attn_mask=mask,
            scale=scale,
        )
        native_out = torch.empty_like(query)
        torch.ops.zentorch.zentorch_sdpa_attn(
            query,
            key,
            value,
            native_out,
            scale=scale,
            is_causal=False,
            left_window_size=window - 1,
            right_window_size=window - 1,
        )
        atol, rtol = default_tolerance(dtype)
        self.assertEqual(native_out, dense_out, atol=atol, rtol=rtol)


def _pack_sequences(sequences):
    """Stack ``[heads, seq, dim]`` sequences into ``[total, heads, dim]``."""
    packed = torch.cat(
        [sequence.transpose(0, 1).contiguous() for sequence in sequences], dim=0
    )
    offsets = [0]
    for sequence in sequences:
        offsets.append(offsets[-1] + sequence.size(1))
    return packed, offsets


def _varlen_reference(
    query, key, value, cu_q, cu_k, scale, is_causal, sliding_window_size
):
    """Per-sequence SDPA. Query row ``r`` sits at key ``r + (kv_len - q_len)``."""
    repeat = query.size(1) // key.size(1)
    reference = torch.empty_like(query)
    win_left = sliding_window_size - 1 if sliding_window_size > 0 else 0
    win_right = (
        sliding_window_size - 1 if sliding_window_size > 0 and not is_causal else 0
    )
    banded = is_causal or sliding_window_size > 0
    for index in range(len(cu_q) - 1):
        q0, q1 = cu_q[index], cu_q[index + 1]
        k0, k1 = cu_k[index], cu_k[index + 1]
        q_len, kv_len = q1 - q0, k1 - k0
        query_i = query[q0:q1].transpose(0, 1).unsqueeze(0)
        key_i = (
            key[k0:k1]
            .transpose(0, 1)
            .unsqueeze(0)
            .repeat_interleave(repeat, dim=1)
        )
        value_i = (
            value[k0:k1]
            .transpose(0, 1)
            .unsqueeze(0)
            .repeat_interleave(repeat, dim=1)
        )
        attn_mask = None
        if banded:
            positions = torch.arange(q_len) + (kv_len - q_len)
            columns = torch.arange(kv_len)
            allowed = columns.unsqueeze(0) <= (positions + win_right).unsqueeze(1)
            if sliding_window_size > 0:
                allowed &= columns.unsqueeze(0) >= (positions - win_left).unsqueeze(1)
            attn_mask = torch.zeros(1, 1, q_len, kv_len, dtype=query.dtype)
            attn_mask.masked_fill_(~allowed, float("-inf"))
        attended = scaled_dot_product_attention(
            query_i,
            key_i,
            value_i,
            attn_mask=attn_mask,
            scale=scale,
            dropout_p=0.0,
        )
        reference[q0:q1] = attended.squeeze(0).transpose(0, 1)
    return reference


@unittest.skipIf(not has_zentorch, "ZENTORCH is not installed")
@unittest.skipIf(
    not zentorch._C.is_avx512_supported(),
    "zentorch_sdpa fp32 requires AVX512 on this hardware",
)
class Test_Sdpa_Varlen(Zentorch_TestCase):
    """Packed ``zentorch_sdpa.out`` against per-sequence SDPA.

    ``kv_lens is None`` omits ``cu_seqlens_k``, which the kernel treats as the
    query offsets. A longer key sequence is a cached prefix: each query is
    aligned to the end of its keys.
    """

    cases = (
        # q_lens, kv_lens, heads, kv_heads, head_dim, causal, window
        ((4, 7, 3), None, 4, 4, 16, False, 0),
        ((4, 7, 3), None, 4, 4, 16, True, 0),
        ((3, 5), (8, 11), 4, 4, 16, True, 0),
        ((6, 4), (6, 4), 4, 2, 16, False, 4),
        ((4, 3), (9, 6), 2, 1, 32, True, 4),
    )

    @torch.inference_mode()
    def test_packed_varlen_matches_sdpa(self):
        for dtype_name in supported_dtypes:
            dtype = DataTypes.get_torch_type(dtype_name)
            for case_index, case in enumerate(self.cases):
                q_lens, kv_lens, num_heads, kv_heads, head_dim, is_causal, window = case
                with self.subTest(
                    dtype=dtype_name,
                    q_lens=q_lens,
                    kv_lens=kv_lens,
                    causal=is_causal,
                    window=window,
                ):
                    generator = torch.Generator(device="cpu").manual_seed(case_index)
                    key_lens = q_lens if kv_lens is None else kv_lens

                    def _draw(lengths, heads, head_dim, generator, dtype):
                        return [
                            torch.randn(
                                heads,
                                length,
                                head_dim,
                                generator=generator,
                                dtype=dtype,
                            )
                            for length in lengths
                        ]

                    query, cu_q = _pack_sequences(
                        _draw(q_lens, num_heads, head_dim, generator, dtype)
                    )
                    key, cu_k = _pack_sequences(
                        _draw(key_lens, kv_heads, head_dim, generator, dtype)
                    )
                    value, _ = _pack_sequences(
                        _draw(key_lens, kv_heads, head_dim, generator, dtype)
                    )
                    scale = 1.0 / math.sqrt(head_dim)
                    out = torch.empty_like(query)
                    torch.ops.zentorch.zentorch_sdpa.out(
                        query,
                        key,
                        value,
                        dropout_p=0.0,
                        is_causal=is_causal,
                        scale=scale,
                        sliding_window_size=window,
                        cu_seqlens_q=cu_q,
                        cu_seqlens_k=None if kv_lens is None else cu_k,
                        out=out,
                    )
                    reference = _varlen_reference(
                        query,
                        key,
                        value,
                        cu_q,
                        cu_k,
                        scale,
                        is_causal,
                        window,
                    )
                    atol, rtol = default_tolerance(dtype)
                    self.assertEqual(
                        out,
                        reference,
                        atol=max(atol, 1e-3),
                        rtol=max(rtol, 1e-2),
                    )


if __name__ == "__main__":
    run_tests()
