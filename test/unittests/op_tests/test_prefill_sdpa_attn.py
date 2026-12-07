# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""zentorch_prefill_sdpa_attn, the prefill attention op vLLM's CPU backend calls.

Neither the op nor ``zentorch/_prefill_sdpa.py`` imports vLLM, so these tests
run without it.
"""

import math
import os
import subprocess
import sys
import unittest
import unittest.mock
from pathlib import Path

import torch

from zentorch import _prefill_sdpa as prefill

sys.path.append(str(Path(__file__).parent.parent))
from unittest_utils import (  # noqa: 402
    Zentorch_TestCase,
    default_tolerance,
    run_tests,
)

# The op writes bf16 output; the references are float32.
ATOL, RTOL = default_tolerance(torch.bfloat16)

# (cached prefix, new tokens) per request: one decode, then an extend (20
# cached + 6 new tokens) and a fresh 5-token prefill.
MIXED_BATCH = ((8, 1), (20, 6), (0, 5))


def prefill_op_case(
    kv_cache_dtype,
    k_scale,
    v_scale,
    requests=MIXED_BATCH,
    num_decodes=1,
    sliding_window=-1,
    num_heads=2,
    num_kv_heads=2,
):
    """Inputs shaped like vLLM's CPU backend calls the op.

    ``requests`` is (cached prefix, new tokens) per request; the first
    ``num_decodes`` are decodes, which the op leaves alone. A cached prefix
    shows in the lengths. ``sliding_window`` is the ZenDNN width (-1 = off):
    a query attends to the ``sliding_window`` keys ending at its own position.
    With ``num_heads > num_kv_heads`` query head ``h`` attends KV head
    ``h // (num_heads // num_kv_heads)``, as in GQA. Returns the op arguments
    up to ``num_native_tokens``, a float32 reference for the prefill rows, and
    the softmax scale.
    """
    dim, block_size = 64, 16
    group = num_heads // num_kv_heads
    fp8_dtype = prefill.fp8_kv_cache_dtype(kv_cache_dtype)
    store_dtype = fp8_dtype or torch.bfloat16
    num_decode_tokens = sum(new for _, new in requests[:num_decodes])
    # Each request owns a row of whole blocks, enough for its longest sequence.
    row_blocks = max(1, max(math.ceil((p + n) / block_size) for p, n in requests))
    requests = [
        (prefix, new, list(range(i * row_blocks, (i + 1) * row_blocks)))
        for i, (prefix, new) in enumerate(requests)
    ]
    gen = torch.Generator().manual_seed(0)

    def randn(*shape):
        return torch.randn(*shape, generator=gen).to(torch.bfloat16)

    def store(x, scale):
        return (x / scale).to(store_dtype) if fp8_dtype else x

    def read_back(x, scale):
        return x.div(scale).to(fp8_dtype).to(torch.bfloat16) * scale

    num_tokens = sum(new for _, new, _ in requests)
    query = randn(num_tokens, num_heads, dim)
    key = randn(num_tokens, num_kv_heads, dim)
    value = randn(num_tokens, num_kv_heads, dim)
    num_blocks = len(requests) * row_blocks
    cache_shape = (num_blocks, num_kv_heads, block_size, dim)
    key_cache = torch.zeros(cache_shape, dtype=store_dtype)
    value_cache = torch.zeros(cache_shape, dtype=store_dtype)

    reference = {}
    token = 0
    for prefix, new, blocks in requests:
        prefix_k = randn(prefix, num_kv_heads, dim)
        prefix_v = randn(prefix, num_kv_heads, dim)
        for i in range(prefix):
            block, slot = blocks[i // block_size], i % block_size
            # Keys are column-major [dim, block_size] in the slab, values
            # token-major [block_size, dim].
            key_cache[block].view(num_kv_heads, dim, block_size)[:, :, slot] = store(
                prefix_k[i], k_scale
            )
            value_cache[block, :, slot, :] = store(prefix_v[i], v_scale)
        new_k, new_v = key[token : token + new], value[token : token + new]
        if fp8_dtype:
            # Attention sees what the cache stores, for the prefix and for
            # this step's tokens alike.
            prefix_k, prefix_v = (
                read_back(prefix_k, k_scale),
                read_back(prefix_v, v_scale),
            )
            new_k, new_v = read_back(new_k, k_scale), read_back(new_v, v_scale)
        if token >= num_decode_tokens:
            # [num_kv_heads, seq, dim] widened to one KV head per query head.
            full_k = torch.cat([prefix_k, new_k]).float().movedim(0, 1)
            full_v = torch.cat([prefix_v, new_v]).float().movedim(0, 1)
            full_k = full_k.repeat_interleave(group, dim=0)
            full_v = full_v.repeat_interleave(group, dim=0)
            q = query[token : token + new].float().movedim(0, 1)
            key_pos = torch.arange(prefix + new)[None, :]
            query_pos = (prefix + torch.arange(new))[:, None]
            mask = key_pos <= query_pos
            if sliding_window > 0:
                mask &= key_pos > query_pos - sliding_window
            reference[token] = torch.nn.functional.scaled_dot_product_attention(
                q, full_k, full_v, attn_mask=mask, scale=dim**-0.5
            ).movedim(1, 0)
        token += new

    query_start_loc = torch.tensor(
        [0, *torch.tensor([n for _, n, _ in requests]).cumsum(0).tolist()]
    )
    args = (
        query,
        key,
        value,
        torch.zeros_like(query),
        key_cache.view(torch.uint8) if fp8_dtype else key_cache,
        value_cache.view(torch.uint8) if fp8_dtype else value_cache,
        (query_start_loc[num_decodes:] - num_decode_tokens).to(torch.int32),
        torch.tensor([p + n for p, n, _ in requests], dtype=torch.int32),
        torch.tensor([b for _, _, b in requests], dtype=torch.int32),
        num_decodes,
        num_decode_tokens,
    )
    return args, reference, dim**-0.5


@unittest.skipUnless(
    hasattr(torch.ops.zentorch, "zentorch_prefill_sdpa_attn"),
    "zentorch_prefill_sdpa_attn op unavailable",
)
class Test_Prefill_SDPA_Attn(Zentorch_TestCase):
    def _run_op(self, kv_cache_dtype, k_scale, v_scale, sliding_window=-1, **case):
        """Run the op on one case and check every prefill row against the
        reference and the decode rows untouched. ``case`` is passed to
        ``prefill_op_case``. Returns mocks wrapping the dense
        (``_uniform_sdpa``) and varlen (``_varlen_out``) calls."""
        args, reference, scale = prefill_op_case(
            kv_cache_dtype, k_scale, v_scale, sliding_window=sliding_window, **case
        )
        output, num_native_tokens = args[3], args[10]
        with (
            unittest.mock.patch.object(
                prefill, "_uniform_sdpa", wraps=prefill._uniform_sdpa
            ) as dense,
            unittest.mock.patch.object(
                prefill, "_varlen_out", wraps=prefill._varlen_out
            ) as varlen,
        ):
            self.assertTrue(
                torch.ops.zentorch.zentorch_prefill_sdpa_attn(
                    *args,
                    scale,
                    sliding_window,
                    True,
                    True,
                    kv_cache_dtype,
                    k_scale,
                    v_scale,
                )
            )
        self.assertEqual(output[:num_native_tokens].abs().sum().item(), 0.0)
        for token, expected in reference.items():
            actual = output[token : token + expected.size(0)].float()
            torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
        return dense, varlen

    def test_prefill_sdpa_op_matches_reference(self):
        """zentorch_prefill_sdpa_attn, called as vLLM calls it, attends the
        cached prefix and new tokens for unquantized and fp8 KV caches, and
        for GQA (8 query heads over 2 KV heads), and leaves the decode rows
        alone. An extend takes the packed varlen call with its own
        cu_seqlens_k."""
        for kv_cache_dtype, k_scale, v_scale, num_heads in [
            ("auto", 1.0, 1.0, 2),
            ("fp8", 0.5, 2.0, 2),
            ("auto", 1.0, 1.0, 8),
        ]:
            with self.subTest(kv_cache_dtype=kv_cache_dtype, num_heads=num_heads):
                dense, varlen = self._run_op(
                    kv_cache_dtype, k_scale, v_scale, num_heads=num_heads
                )
                self.assertEqual((dense.call_count, varlen.call_count), (0, 1))
                self.assertEqual(varlen.call_args.kwargs["cu_seqlens_k"], [0, 26, 31])

    def test_prefill_sdpa_op_opcheck(self):
        """The declared mutation of ``output`` and the fake match the op.
        test_aot_dispatch_dynamic cannot run: torch auto-functionalizes a
        mutating op only if every return is a Tensor, and this one returns
        the bool "ran, not deferred"."""
        args, _, scale = prefill_op_case("auto", 1.0, 1.0)
        torch.library.opcheck(
            torch.ops.zentorch.zentorch_prefill_sdpa_attn,
            (*args, scale, -1, True, True, "auto", 1.0, 1.0),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
        )

    def test_prefill_sdpa_op_dense_and_varlen_branches(self):
        """Fresh prefills take one dense call when their lengths are equal and
        the varlen call, reusing the query offsets for the keys, when not. A
        positive window applies on both: the extend in the mixed batch keeps
        only the last window - 1 cached tokens (3 of its 20), then its 6 new
        ones."""
        for requests, num_decodes, window, takes_dense, cu_seqlens_k in [
            (((0, 4), (0, 4)), 0, -1, True, None),
            (((0, 3), (0, 5)), 0, -1, False, None),
            (((0, 6), (0, 6)), 0, 4, True, None),
            (MIXED_BATCH, 1, 4, False, [0, 3 + 6, 3 + 6 + 5]),
        ]:
            with self.subTest(requests=requests, sliding_window=window):
                dense, varlen = self._run_op(
                    "auto",
                    1.0,
                    1.0,
                    sliding_window=window,
                    requests=requests,
                    num_decodes=num_decodes,
                )
                self.assertEqual(
                    (dense.call_count, varlen.call_count),
                    (int(takes_dense), int(not takes_dense)),
                )
                if not takes_dense:
                    self.assertEqual(
                        varlen.call_args.kwargs.get("cu_seqlens_k"), cu_seqlens_k
                    )

    def test_prefill_sdpa_op_defers_to_native(self):
        """The op returns False and writes nothing, instead of attending wrong
        data, when a block row is too short for the extend's cached prefix,
        the key cache is AMX-tiled, the cache format is quantized but not
        per-tensor fp8, or the cache's storage dtype contradicts
        kv_cache_dtype."""
        gen = torch.Generator().manual_seed(0)
        for case, kv_cache_dtype, key_column_major in [
            ("short block row", "auto", True),
            ("AMX tiled key cache", "auto", False),
            ("nvfp4 cache", "nvfp4", True),
            ("bf16 cache read as fp8", "fp8", True),
        ]:
            with self.subTest(case):
                args, _, scale = prefill_op_case("auto", 1.0, 1.0)
                args = list(args)
                if case == "short block row":
                    # One 16-token block for the extend's 20 cached tokens.
                    args[8] = args[8][:, :1].contiguous()
                elif case == "nvfp4 cache":
                    for i in (4, 5):
                        args[i] = torch.randint(
                            0, 256, args[i].shape, generator=gen, dtype=torch.uint8
                        )
                self.assertFalse(
                    torch.ops.zentorch.zentorch_prefill_sdpa_attn(
                        *args,
                        scale,
                        -1,
                        True,
                        key_column_major,
                        kv_cache_dtype,
                        1.0,
                        1.0,
                    )
                )
                self.assertEqual(args[3].abs().sum().item(), 0.0)


class Test_Sdpa_Opt_Out(Zentorch_TestCase):
    """ZENTORCH_SDPA is read at import, so each case imports zentorch in a
    fresh process. The vLLM gates key on these ops being registered."""

    # The two custom ops, then a Meta kernel for each zentorch_sdpa overload.
    PROBE = (
        "import torch, zentorch\n"
        "ops = torch.ops.zentorch\n"
        "has_meta = torch._C._dispatch_has_kernel_for_dispatch_key\n"
        "print(hasattr(ops, 'zentorch_sdpa'), hasattr(ops, 'zentorch_sdpa_attn'),"
        " hasattr(ops, 'zentorch_prefill_sdpa_attn'),"
        " has_meta(ops.zentorch_sdpa.default.name(), 'Meta'),"
        " has_meta(ops.zentorch_sdpa.out.name(), 'Meta'))\n"
    )

    def _probe(self, sdpa_env):
        env = {k: v for k, v in os.environ.items() if k != "ZENTORCH_SDPA"}
        if sdpa_env is not None:
            env["ZENTORCH_SDPA"] = sdpa_env
        out = subprocess.run(
            [sys.executable, "-c", self.PROBE],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return tuple(out.stdout.split())

    def test_zentorch_sdpa_env_gates_the_vllm_ops(self):
        """ZENTORCH_SDPA=0 drops both custom ops but keeps zentorch_sdpa and its
        Meta kernels, which the compile path still needs to trace the SDPA
        nodes it rewrites into that op. Unset registers both custom ops."""
        if not hasattr(torch.ops.zentorch, "zentorch_sdpa"):
            self.skipTest("zentorch_sdpa unavailable")
        self.assertEqual(self._probe("0"), ("True", "False", "False", "True", "True"))
        self.assertEqual(self._probe(None), ("True",) * 5)


if __name__ == "__main__":
    run_tests()
