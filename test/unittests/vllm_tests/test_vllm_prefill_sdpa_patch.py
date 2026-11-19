# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

import sys
import types
import unittest
import unittest.mock

import torch

from ._test_constants import VLLM_AVAILABLE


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
                self.sliding_window = None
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
        self.assertEqual(attn_metadata.num_extend_reqs, 0)
        self.assertEqual(attn_metadata.prefill_query_start_loc.tolist(), [0, 4])


if __name__ == "__main__":
    unittest.main()
