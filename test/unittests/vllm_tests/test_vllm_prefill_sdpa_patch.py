# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import sys
import types
import unittest
import unittest.mock
from pathlib import Path

import torch

from ._test_constants import VLLM_AVAILABLE

sys.path.append(str(Path(__file__).parent.parent))
from op_tests.test_prefill_sdpa_attn import ATOL, RTOL, prefill_op_case  # noqa: E402


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestPrefillSdpaPatch(unittest.TestCase):
    """The patch reads only CPUAttentionBackendImpl state vLLM 0.33-0.34 set."""

    @staticmethod
    def _make_fake_cpu_attn_module():
        module = types.ModuleType("vllm.v1.attention.backends.cpu_attn")

        class CPUAttentionBackendImpl:
            def __init__(self, kv_cache_dtype):
                # vLLM 0.34 no longer sets is_fp8_kv_cache.
                self.kv_cache_dtype = kv_cache_dtype
                self.attn_type = "decoder"
                self.alibi_slopes = None
                # vLLM stores -1, not None, when there is no window.
                self.sliding_window = -1
                self.logits_soft_cap = None
                self.sinks = None
                self.kv_sharing_target_layer_name = None

            def forward(self, *args, **kwargs):
                return None

        class CPUAttentionMetadataBuilder:
            def __init__(self, *args, **kwargs):
                pass

            def build(self, *args, **kwargs):
                return None

        module.CPUAttentionBackendImpl = CPUAttentionBackendImpl
        module.CPUAttentionMetadataBuilder = CPUAttentionMetadataBuilder
        return module

    def test_impl_init_gates_on_kv_quant_mode(self):
        """Only unquantized and per-tensor fp8 KV caches take zentorch_sdpa."""
        # Import outside patch.dict(sys.modules): a re-import of vllm.config
        # registers torch opaque types twice and fails.
        import vllm.config  # noqa: F401

        import zentorch.vllm._decoder_prefill_sdpa_patch as patch

        fake = self._make_fake_cpu_attn_module()
        with (
            unittest.mock.patch.dict(sys.modules, {patch._TARGET_MODULE: fake}),
            unittest.mock.patch.object(
                patch, "zentorch_sdpa_supports_dtype", return_value=True
            ),
            unittest.mock.patch.object(
                patch, "_model_dtype", return_value=torch.bfloat16
            ),
        ):
            self.assertTrue(patch._do_patch_prefill_sdpa())
            for kv_cache_dtype, expected in [
                ("auto", True),
                ("bfloat16", True),
                ("fp8", True),
                ("fp8_e4m3", True),
                ("fp8_e5m2", True),
                ("fp8_per_token_head", False),
                ("int8_per_token_head", False),
                ("int4_per_token_head", False),
                ("nvfp4", False),
            ]:
                with self.subTest(kv_cache_dtype=kv_cache_dtype):
                    impl = fake.CPUAttentionBackendImpl(kv_cache_dtype)
                    self.assertEqual(impl.use_zentorch_prefill_sdpa, expected)

    def test_patched_forward_runs_prefill_on_the_op(self):
        """The patched forward gives the prefill rows to
        zentorch_prefill_sdpa_attn, the op vLLM calls, and hands only the
        leading decodes to the original forward."""
        if not hasattr(torch.ops.zentorch, "zentorch_prefill_sdpa_attn"):
            self.skipTest("zentorch_prefill_sdpa_attn op unavailable")
        import vllm.config  # noqa: F401

        import zentorch._prefill_sdpa as prefill
        import zentorch.vllm._decoder_prefill_sdpa_patch as patch

        # GQA, as the models routed here are: 8 query heads over 2 KV heads.
        args, reference, scale = prefill_op_case(
            "auto", 1.0, 1.0, num_heads=8, num_kv_heads=2
        )
        query, key, value, output, key_cache, value_cache = args[:6]
        prefill_loc, seq_lens, block_table, num_native_reqs, num_native_tokens = args[
            6:
        ]
        num_blocks, heads, block_size, dim = key_cache.shape
        # Paged layout [num_blocks, heads, block_size, 2 * dim]: keys, then values.
        kv_cache = torch.cat(
            [
                key_cache.reshape(num_blocks, heads, -1),
                value_cache.reshape(num_blocks, heads, -1),
            ],
            dim=2,
        ).view(num_blocks, heads, block_size, 2 * dim)
        attn_metadata = types.SimpleNamespace(
            causal=True,
            num_actual_tokens=query.size(0),
            query_start_loc=torch.tensor([0, 1, 7, 12], dtype=torch.int32),
            seq_lens=seq_lens,
            block_table=block_table,
            prefill_query_start_loc=prefill_loc,
            num_native_reqs=num_native_reqs,
            num_native_tokens=num_native_tokens,
            scheduler_metadata=None,
            native_scheduler_metadata="native",
        )
        layer = types.SimpleNamespace(isa="vec", _k_scale_float=1.0, _v_scale_float=1.0)

        fake = self._make_fake_cpu_attn_module()
        native_forward = unittest.mock.Mock(return_value="native")
        fake.CPUAttentionBackendImpl.forward = native_forward
        with (
            unittest.mock.patch.dict(sys.modules, {patch._TARGET_MODULE: fake}),
            unittest.mock.patch.object(
                patch, "zentorch_sdpa_supports_dtype", return_value=True
            ),
            unittest.mock.patch.object(
                patch, "_model_dtype", return_value=torch.bfloat16
            ),
            # The op imports the helper when it runs, so a spy here is reached
            # only through the op; a direct helper call from the patch is not.
            unittest.mock.patch.object(
                prefill, "zentorch_prefill_sdpa", wraps=prefill.zentorch_prefill_sdpa
            ) as through_op,
        ):
            self.assertTrue(patch._do_patch_prefill_sdpa())
            impl = fake.CPUAttentionBackendImpl("auto")
            impl.scale = scale
            impl.forward(layer, query, key, value, kv_cache, attn_metadata, output)

        through_op.assert_called_once()
        self.assertEqual(output[:num_native_tokens].abs().sum().item(), 0.0)
        for token, expected in reference.items():
            actual = output[token : token + expected.size(0)].float()
            torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
        native_forward.assert_called_once()
        native_metadata = native_forward.call_args.args[6]
        self.assertEqual(native_metadata.num_actual_tokens, num_native_tokens)
        self.assertEqual(native_metadata.query_start_loc.tolist(), [0, 1])
        self.assertEqual(native_metadata.seq_lens.tolist(), [9])
        self.assertEqual(native_metadata.scheduler_metadata, "native")
        self.assertIsNone(native_metadata.prefill_query_start_loc)

    def test_record_prefill_split_uses_cpu_attn_scheduler_metadata(self):
        """One decode then one fresh 4-token prefill: only the decode keeps
        native scheduler metadata, from the ops module cpu_attn binds."""
        import vllm.v1.attention.backends.cpu_attn as cpu_attn
        import vllm.v1.attention.backends.utils as attn_utils

        import zentorch.vllm._decoder_prefill_sdpa_patch as patch

        builder = types.SimpleNamespace(
            reorder_batch_threshold=1,
            num_heads=2,
            num_kv_heads=1,
            head_dim=8,
            dtype=torch.bfloat16,
            window_size=-1,
            isa="vec",
            kv_cache_dtype="auto",
        )
        attn_metadata = types.SimpleNamespace(
            dynamic_causal=None,
            query_start_loc=torch.tensor([0, 1, 5], dtype=torch.int32),
            seq_lens=torch.tensor([10, 4], dtype=torch.int32),
            causal=True,
        )
        common_attn_metadata = types.SimpleNamespace(
            num_reqs=2,
            num_actual_tokens=5,
            seq_lens_cpu_upper_bound=torch.tensor([10, 4], dtype=torch.int32),
        )
        native_metadata = object()
        with (
            unittest.mock.patch.object(
                attn_utils,
                "split_decodes_prefills_and_extends",
                return_value=(1, 0, 1, 1, 0, 4),
            ),
            unittest.mock.patch.object(
                cpu_attn.ops,
                "cpu_attn_get_scheduler_metadata",
                return_value=native_metadata,
            ) as get_metadata,
        ):
            patch._record_prefill_split(builder, attn_metadata, common_attn_metadata)

        get_metadata.assert_called_once()
        kwargs = get_metadata.call_args.kwargs
        self.assertEqual(kwargs["num_reqs"], 1)
        self.assertEqual(kwargs["query_start_loc"].tolist(), [0, 1])
        self.assertEqual(kwargs["seq_lens"].tolist(), [10])
        self.assertIs(attn_metadata.native_scheduler_metadata, native_metadata)
        self.assertEqual(attn_metadata.num_native_reqs, 1)
        self.assertEqual(attn_metadata.num_native_tokens, 1)
        self.assertEqual(attn_metadata.prefill_query_start_loc.tolist(), [0, 4])


if __name__ == "__main__":
    unittest.main()
