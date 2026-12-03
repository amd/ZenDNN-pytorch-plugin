# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Tests for the Qwen Gated Delta Net vLLM patch."""

import contextlib
import itertools
import os
import subprocess
import sys
import types
import unittest
import unittest.mock
from pathlib import Path

import torch
import torch.nn.functional as F

from ._test_constants import VLLM_AVAILABLE

sys.path.append(str(Path(__file__).parent.parent.parent))
from zentorch_test_utils import default_tolerance  # noqa: E402


class _Layer(types.SimpleNamespace):
    """A QwenGatedDeltaNetAttention stand-in whose class can hold the
    original forward_cpu, as the patched class does."""

    _zentorch_orig_forward_cpu = None


def _gated_rms_norm(x, z, weight, eps, gate):
    """vLLM's RMSNormGated (norm before gate, one group) on x rounded to z's
    dtype, in fp32."""
    x = x.to(z.dtype).float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
    act = torch.sigmoid if gate == "sigmoid" else F.silu
    return x * act(z.float())


@unittest.skipUnless(VLLM_AVAILABLE, "vLLM not installed")
class TestGDNPatch(unittest.TestCase):
    @staticmethod
    def _gdn_patch():
        from zentorch.vllm import _gdn_patch

        return _gdn_patch

    def _gdn_patch_with_op(self, native=False):
        """_gdn_patch once zentorch's GDN op is loaded; with native, skips on
        a CPU ZenDNN's native GDN kernels do not cover."""
        gdn_patch = self._gdn_patch()
        ops = torch.ops.zentorch
        if native and not ops.zentorch_gdn_native_supported():
            self.skipTest("ZenDNN's native GDN kernels do not cover this CPU")
        return gdn_patch

    def _sd_conv_state(self):
        """vLLM's conv-state pool as (slots, width - 1, dim)."""
        return self._conv_state_layout(dim_first=False)

    @staticmethod
    @contextlib.contextmanager
    def _conv_state_layout(dim_first):
        """vLLM's conv-state pool as (slots, dim, width - 1) with dim_first,
        else as (slots, width - 1, dim); for vLLM's CPU core too, which
        imports the layout query by name."""
        import vllm.model_executor.layers.mamba.mamba_utils as mamba_utils
        import vllm.model_executor.layers.mamba.ops.cpu.gdn_attention as cpu_gdn

        with unittest.mock.patch.object(
            mamba_utils, "is_conv_state_dim_first", return_value=dim_first
        ), unittest.mock.patch.object(
            cpu_gdn, "is_conv_state_dim_first", return_value=dim_first
        ):
            yield

    def _torch_utils(self, gdn_patch, **names):
        """Stand in for vllm.utils.torch_utils, which _do_patch_gdn binds: the
        module itself, or a namespace with the given names."""
        import vllm.utils.torch_utils as torch_utils

        return unittest.mock.patch.object(
            gdn_patch,
            "_vllm_torch_utils",
            types.SimpleNamespace(**names) if names else torch_utils,
        )

    def test_wired_in_patches(self):
        import zentorch.vllm as zv

        gdn_patch = self._gdn_patch()
        self.assertIs(
            dict(zv._PATCHES)["GatedDeltaNet"],
            gdn_patch._apply_gdn_patch,
        )

    def test_enabled_by_default_and_disabled_via_env(self):
        gdn_patch = self._gdn_patch()

        with unittest.mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ZENTORCH_GDN", None)
            self.assertTrue(gdn_patch._gdn_enabled())

        with unittest.mock.patch.dict(os.environ, {"ZENTORCH_GDN": "0"}):
            self.assertFalse(gdn_patch._gdn_enabled())
            with unittest.mock.patch.object(
                gdn_patch, "patch_now_or_on_import"
            ) as hook:
                self.assertFalse(gdn_patch._apply_gdn_patch())
                hook.assert_not_called()

    def test_apply_records_the_cpu_and_defers_the_class_patch(self):
        gdn_patch = self._gdn_patch()
        for native in (False, True):
            with unittest.mock.patch.dict(
                os.environ, {"ZENTORCH_GDN": "1"}
            ), unittest.mock.patch.object(
                gdn_patch, "_zendnn_native_cpu", return_value=native
            ) as check, unittest.mock.patch.object(
                gdn_patch, "patch_now_or_on_import", return_value=True
            ) as hook, unittest.mock.patch.object(gdn_patch, "_zendnn_native", None):
                self.assertTrue(gdn_patch._apply_gdn_patch())
                self.assertIs(gdn_patch._zendnn_native, native)
            check.assert_called_once_with()
            hook.assert_called_once_with(
                gdn_patch._TARGET_MODULE, gdn_patch._do_patch_gdn
            )

    def test_native_cpu_follows_zendnn(self):
        gdn_patch = self._gdn_patch()
        for cpu in (False, True):
            with unittest.mock.patch.object(
                torch.ops.zentorch, "zentorch_gdn_native_supported", return_value=cpu
            ):
                self.assertIs(gdn_patch._zendnn_native_cpu(), cpu)
        expected = bool(torch.ops.zentorch.zentorch_gdn_native_supported())
        self.assertEqual(gdn_patch._zendnn_native_cpu(), expected)

    @staticmethod
    def _gdn_layer(
        H=2, HV=4, K=32, V=32, width=4, slots=5, conv_dt=None, act_dt=torch.bfloat16,
        state_len=None, ssm_dt=torch.float32,
    ):
        D = 2 * H * K + HV * V
        return _Layer(
            prefix="model.layers.0.linear_attn",
            num_k_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            tp_size=1,
            activation="silu",
            A_log=torch.rand(HV) - 0.5,
            dt_bias=(torch.rand(HV) - 0.5).to(act_dt),
            conv1d=types.SimpleNamespace(
                weight=(torch.rand(D, 1, width) - 0.5).to(act_dt),
                bias=(torch.rand(D) * 0.2 - 0.1).to(act_dt),
            ),
            kv_cache=[
                torch.randn(slots, state_len or width - 1, D).to(conv_dt or act_dt),
                (torch.randn(slots, HV, V, K) * 0.5).to(ssm_dt),
            ],
            norm=types.SimpleNamespace(
                weight=torch.rand(V) + 0.5,
                eps=1e-6,
                activation="silu",
                group_size=None,
                norm_before_gate=True,
            ),
        )

    @staticmethod
    def _gdn_module(H=2, HV=4, K=32, V=32, width=4, slots=6, hidden=64,
                    dtype=torch.float16):
        """A QwenGatedDeltaNetAttention stand-in for forward_cpu_zen."""
        layer = TestGDNPatch._gdn_layer(H, HV, K, V, width, slots, act_dt=dtype)
        D = 2 * H * K + HV * V
        w_qkvz = torch.randn(hidden, D + HV * V, dtype=dtype) * 0.2
        w_ba = torch.randn(hidden, 2 * HV, dtype=dtype) * 0.3
        w_out = torch.randn(HV * V, hidden, dtype=dtype) * 0.1
        layer.in_proj_qkvz = lambda h: (h @ w_qkvz, None)
        layer.in_proj_ba = lambda h: (h @ w_ba, None)
        layer.out_proj = lambda x: (x @ w_out, None)
        layer.gqa_interleaved_layout = False
        layer.key_dim, layer.value_dim = H * K, HV * V
        layer.norm.weight = layer.norm.weight.to(dtype)
        layer.norm.activation = "swish"
        return layer

    @staticmethod
    def _metadata(slot_ids, lens, num_decodes, init, spec=False):
        """Non-speculative GDN metadata: decodes first (one token each), then
        prefills, then one trailing empty request, as vLLM pads it."""
        qsl = torch.tensor([0] + lens + [0], dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        return types.SimpleNamespace(
            non_spec_state_indices_tensor=torch.tensor(slot_ids, dtype=torch.int32),
            non_spec_query_start_loc=qsl,
            has_initial_state=torch.tensor(init),
            num_decodes=num_decodes,
            num_prefills=len(lens) - num_decodes,
            num_decode_tokens=num_decodes,
            num_prefill_tokens=int(qsl[-1]) - num_decodes,
            spec_sequence_masks=torch.ones(1, dtype=torch.bool) if spec else None,
            num_accepted_tokens=None,
        )

    def test_bf16_route_follows_zendnn_rule_and_is_cached_per_dtype(self):
        gdn_patch = self._gdn_patch_with_op()
        cpu = bool(torch.ops.zentorch.zentorch_gdn_native_supported())
        bf16, f16 = torch.bfloat16, torch.float16
        off = (False, False)

        with self._sd_conv_state():
            layer = self._gdn_layer()
            self.assertEqual(gdn_patch._layer_route(layer, bf16), (cpu, cpu))
            # Cached per dtype: a later change to the layer does not re-run
            # the bf16 check, and an fp16 query gets its own answer (the
            # bf16 conv weight does not fit fp16 activations).
            layer.head_k_dim = 40
            self.assertEqual(gdn_patch._layer_route(layer, bf16), (cpu, cpu))
            self.assertEqual(gdn_patch._layer_route(layer, f16), off)
            self.assertEqual(gdn_patch._layer_route(layer, bf16), (cpu, cpu))

            # Head dims off ZenDNN's native 16 grid keep vLLM's core for bf16.
            self.assertEqual(gdn_patch._layer_route(self._gdn_layer(K=40), bf16), off)
            # The conv state has to be bf16, like the activations, and
            # W - 1 taps wide (vLLM widens it for speculative decoding).
            self.assertEqual(
                gdn_patch._layer_route(self._gdn_layer(conv_dt=torch.float32), bf16),
                off,
            )
            self.assertEqual(
                gdn_patch._layer_route(self._gdn_layer(state_len=5), bf16), off
            )
            # The SSM state has to be fp32 or bf16.
            for ssm_dt in (torch.float32, bf16):
                self.assertEqual(
                    gdn_patch._layer_route(self._gdn_layer(ssm_dt=ssm_dt), bf16),
                    (cpu, cpu),
                )
            self.assertEqual(
                gdn_patch._layer_route(self._gdn_layer(ssm_dt=f16), bf16), off
            )
            # ZenDNN fuses vLLM's norm-before-gate RMSNormGated over one head;
            # layer.norm follows ZenDNN's core for any other norm.
            for attr, value in (
                ("norm_before_gate", False), ("group_size", 16), ("activation", "gelu")
            ):
                other = self._gdn_layer()
                setattr(other.norm, attr, value)
                self.assertEqual(
                    gdn_patch._layer_route(other, bf16), (cpu, False), attr
                )

    def test_fp16_route_runs_zendnn_wherever_it_takes_the_layer(self):
        """fp16 layers ZenDNN takes run on it, on its reference kernel where
        the native kernels do not cover them; the others keep vLLM's core."""
        gdn_patch = self._gdn_patch_with_op()
        f16 = torch.float16
        with self._sd_conv_state():
            for layer in (
                self._gdn_layer(act_dt=f16),
                self._gdn_layer(act_dt=f16, K=40, V=24),
            ):
                self.assertEqual(gdn_patch._layer_route(layer, f16), (True, True))
            unfused = self._gdn_layer(act_dt=f16)
            unfused.norm.group_size = 16
            self.assertEqual(gdn_patch._layer_route(unfused, f16), (True, False))
            self.assertEqual(
                gdn_patch._layer_route(
                    self._gdn_layer(act_dt=f16, ssm_dt=torch.bfloat16), f16
                ),
                (True, True),
            )
            # A bf16 or fp32 conv state, a bf16 conv weight, a widened conv
            # state or an fp16 SSM state is not ZenDNN's.
            for layer in (
                self._gdn_layer(act_dt=f16, conv_dt=torch.bfloat16),
                self._gdn_layer(act_dt=f16, conv_dt=torch.float32),
                self._gdn_layer(conv_dt=f16),
                self._gdn_layer(act_dt=f16, state_len=5),
                self._gdn_layer(act_dt=f16, ssm_dt=f16),
            ):
                self.assertEqual(gdn_patch._layer_route(layer, f16), (False, False))

    def test_forward_routes_by_dtype_and_cpu(self):
        """fp16 always takes the zentorch op, bf16 only with ZenDNN's native
        GDN kernels on this CPU, fp32 never."""
        gdn_patch = self._gdn_patch()
        cases = [
            (torch.float16, False, True),
            (torch.float16, True, True),
            (torch.bfloat16, True, True),
            (torch.bfloat16, False, False),
            (torch.float32, True, False),
        ]
        for dtype, native_cpu, takes_op in cases:
            layer = self._gdn_module(dtype=dtype)
            hidden = torch.randn(3, 64, dtype=dtype)
            native = unittest.mock.Mock(return_value="native")
            op = unittest.mock.Mock()
            with unittest.mock.patch.object(
                _Layer, "_zentorch_orig_forward_cpu", native
            ), unittest.mock.patch.object(
                torch.ops.zentorch, "gdn_attention_core_norm_cpu", op, create=True
            ), unittest.mock.patch.object(
                gdn_patch, "_zendnn_native", native_cpu
            ), self._torch_utils(gdn_patch, _encode_layer_name=lambda name: name):
                out = gdn_patch.forward_cpu_zen(layer, hidden)
            msg = f"{dtype} native_cpu={native_cpu}"
            self.assertEqual(op.call_count, int(takes_op), msg)
            if takes_op:
                native.assert_not_called()
                self.assertEqual(out.dtype, dtype, msg)
                z = op.call_args.args[3]
                self.assertEqual(z.shape, (3, layer.num_v_heads, layer.head_v_dim))
            else:
                native.assert_called_once_with(layer, hidden)
                self.assertEqual(out, "native", msg)

    def test_op_follows_the_layer_route(self):
        """One fused ZenDNN call; or ZenDNN's core, then layer.norm; or vLLM's
        core, then layer.norm."""
        gdn_patch = self._gdn_patch()
        T = 3
        for dtype in (torch.bfloat16, torch.float16):
            layer = self._gdn_module(dtype=dtype)
            HV, V = layer.num_v_heads, layer.head_v_dim
            layer.norm = unittest.mock.Mock(
                return_value=torch.full((T, HV, V), 2.0, dtype=dtype),
                **vars(layer.norm),
            )
            metadata = object()
            args = [torch.empty(T, 8, dtype=dtype)] * 3
            z = torch.randn(T, HV, V, dtype=dtype)
            for route in ((True, True), (True, False), (False, False)):
                layer.norm.reset_mock()
                out = torch.zeros(T, HV, V, dtype=dtype)
                with unittest.mock.patch.object(
                    gdn_patch, "_gdn_layer_metadata", return_value=(layer, metadata)
                ), unittest.mock.patch.object(
                    gdn_patch, "_layer_route", return_value=route
                ), unittest.mock.patch.object(
                    gdn_patch, "_zendnn_core"
                ) as zen, unittest.mock.patch.object(
                    torch.ops.vllm, "cpu_gdn_attention_core", create=True
                ) as vllm_core:
                    gdn_patch._gdn_attention_core_norm_cpu(*args, z, out, "layer")
                msg = f"{dtype} route={route}"
                on_zendnn, fused = route
                if on_zendnn:
                    zen.assert_called_once_with(
                        layer, metadata, *args, out, z=z if fused else None
                    )
                    vllm_core.assert_not_called()
                else:
                    vllm_core.assert_called_once_with(*args, out, "layer")
                    zen.assert_not_called()
                if fused:
                    layer.norm.assert_not_called()
                    self.assertTrue(torch.equal(out, torch.zeros_like(out)), msg)
                else:
                    layer.norm.assert_called_once_with(out, z)
                    self.assertTrue(torch.equal(out, torch.full_like(out, 2.0)), msg)

    def test_speculative_steps(self):
        """Layers with the widened conv state of speculative decoding run
        vLLM's core in either dtype; ZenDNN's core refuses speculative steps."""
        gdn_patch = self._gdn_patch_with_op()
        spec = self._metadata([1], [1], 1, [True], spec=True)
        for dtype in (torch.bfloat16, torch.float16):
            # vLLM widens the conv state by the speculative tokens (W - 1 + 2).
            layer = self._gdn_layer(act_dt=dtype, state_len=5)
            norm = layer.norm
            layer.norm = unittest.mock.Mock(side_effect=lambda x, z: x, **vars(norm))
            out = torch.zeros(1, layer.num_v_heads, layer.head_v_dim, dtype=dtype)
            x = torch.empty(1, 8, dtype=dtype)
            with (
                unittest.mock.patch.object(
                    gdn_patch, "_gdn_layer_metadata", return_value=(layer, spec)
                ),
                unittest.mock.patch.object(
                    torch.ops.vllm, "cpu_gdn_attention_core", create=True
                ) as vllm_core,
                self._sd_conv_state(),
            ):
                gdn_patch._gdn_attention_core_norm_cpu(x, x, x, out, out, "layer")
            vllm_core.assert_called_once_with(x, x, x, out, "layer")
            self.assertEqual(layer._zentorch_gdn_route[dtype], (False, False))
            with self.assertRaises(NotImplementedError):
                gdn_patch._zendnn_core(layer, spec, x, x, x, out, z=out)

    def test_op_skips_steps_without_metadata(self):
        gdn_patch = self._gdn_patch()
        out = torch.ones(2, 4, 8, dtype=torch.float16)
        with unittest.mock.patch.object(
            gdn_patch, "_gdn_layer_metadata", return_value=None
        ), unittest.mock.patch.object(gdn_patch, "_zendnn_core") as zendnn:
            gdn_patch._gdn_attention_core_norm_cpu(out, out, out, out, out, "layer")
        zendnn.assert_not_called()
        self.assertTrue(torch.equal(out, torch.ones_like(out)))

    def test_bf16_zendnn_core_runs_core_and_norm_in_one_call(self):
        """_zendnn_core passes vLLM's metadata to zentorch_gdn_core as is and
        fuses layer.norm: it gives the unfused core followed by the gated
        RMSNorm, and the same state pools."""
        gdn_patch = self._gdn_patch_with_op(native=True)
        torch.manual_seed(0)
        layer = self._gdn_layer()
        H, HV, K, V = 2, 4, 32, 32
        D = 2 * H * K + HV * V
        # Two decodes, one 5-token prefill, one trailing empty request.
        metadata = self._metadata([3, 0, 4, 1], [1, 1, 5], 2, [True, True, False, True])
        T = 7
        mixed_qkv = torch.randn(T, D, dtype=torch.bfloat16)
        ba = torch.randn(T, 2 * HV, dtype=torch.bfloat16)
        b, a = ba[:, :HV], ba[:, HV:]
        z = torch.randn(T, HV, V, dtype=torch.bfloat16)
        conv_ref = layer.kv_cache[0].clone()
        ssm_ref = layer.kv_cache[1].clone()
        core = torch.zeros(T, HV, V, dtype=torch.bfloat16)
        torch.ops.zentorch.zentorch_gdn_core.out(
            mixed_qkv, b, a, layer.A_log, layer.dt_bias,
            layer.conv1d.weight.view(D, -1), layer.conv1d.bias, conv_ref, ssm_ref,
            metadata.non_spec_state_indices_tensor, metadata.non_spec_query_start_loc,
            metadata.has_initial_state, 2, 1, H, K, out=core,
        )
        ref = _gated_rms_norm(core, z, layer.norm.weight, layer.norm.eps, "silu")

        out = torch.zeros(T, HV, V, dtype=torch.bfloat16)
        with self._sd_conv_state():
            gdn_patch._zendnn_core(layer, metadata, mixed_qkv, b, a, out, z=z)

        atol, rtol = default_tolerance(torch.bfloat16)
        torch.testing.assert_close(out.float(), ref, atol=atol, rtol=rtol)
        self.assertTrue(torch.equal(layer.kv_cache[0], conv_ref))
        self.assertTrue(torch.equal(layer.kv_cache[1], ssm_ref))

    def test_bf16_matches_the_vllm_cpu_core_and_norm_it_replaces(self):
        """_zendnn_core with the fused norm against vLLM's CPU core
        (_cpu_gdn_attention_nonspec) followed by RMSNormGated, on copies of the
        same pools, with an fp32 or bf16 SSM state and the conv state in either
        layout. Decodes also run with K != V, so a swapped state layout shows;
        vLLM's prefill kernel needs K == V, of 64 or 128.

        The norm scales each head to unit RMS, which magnifies the two cores'
        bf16 rounding differences in heads with a small output: the cores are
        compared before it, and the fused norm against RMSNormGated on
        ZenDNN's core."""
        gdn_patch = self._gdn_patch_with_op(native=True)
        from vllm.model_executor.layers.layernorm import RMSNormGated
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
        from vllm.model_executor.layers.mamba.ops.cpu import gdn_attention

        if not all(
            hasattr(torch.ops._C, name)
            for name in ("causal_conv1d_weight_pack", "chunk_gated_delta_rule_cpu")
        ):
            self.skipTest("vLLM's CPU GDN kernels are not built")
        H, HV, width, slots = 2, 4, 4, 6
        bf16 = torch.bfloat16
        steps = [
            # Two decodes, then prefills of 6 tokens (from its slot) and 5
            # (from zero), and a trailing empty request.
            (128, 128, self._metadata(
                [4, 1, 2, 5, 3], [1, 1, 6, 5], 2, [True, True, True, False, True]
            )),
            # Three decodes and a trailing empty request.
            (32, 64, self._metadata([4, 1, 2, 3], [1, 1, 1], 3, [True] * 4)),
        ]
        for (K, V, metadata), ssm_dt, dim_first in itertools.product(
            steps, (torch.float32, bf16), (False, True)
        ):
            with self.subTest(K=K, V=V, ssm_dt=ssm_dt, dim_first=dim_first):
                D = 2 * H * K + HV * V
                T = int(metadata.non_spec_query_start_loc[-1])
                torch.manual_seed(0)
                mine = self._gdn_layer(H, HV, K, V, width, slots, ssm_dt=ssm_dt)
                mine.key_dim, mine.value_dim = H * K, HV * V
                if dim_first:
                    mine.kv_cache[0] = torch.randn(slots, D, width - 1, dtype=bf16)
                # vLLM packs the conv weight for its kernel at load time and
                # keeps the plain one for other readers. Its Python wrapper
                # moved from vllm._custom_ops to vllm._cpu_ops in 0.34.
                plain = mine.conv1d.weight.view(D, width).contiguous()
                mine.conv1d._cpu_unpacked_conv_weight = plain
                mine.conv1d.weight = torch.ops._C.causal_conv1d_weight_pack(plain)
                unfused, theirs = _Layer(**vars(mine)), _Layer(**vars(mine))
                unfused.kv_cache = [t.clone() for t in mine.kv_cache]
                theirs.kv_cache = [t.clone() for t in mine.kv_cache]
                theirs.rearrange_mixed_qkv = types.MethodType(
                    QwenGatedDeltaNetAttention.rearrange_mixed_qkv, theirs
                )
                mixed_qkv = torch.randn(T, D, dtype=bf16)
                ba = torch.randn(T, 2 * HV, dtype=bf16)
                b, a = ba[:, :HV], ba[:, HV:]
                z = torch.randn(T, HV, V, dtype=bf16)

                out, core, ref = (torch.zeros(T, HV, V, dtype=bf16) for _ in range(3))
                with self._conv_state_layout(dim_first):
                    gdn_patch._zendnn_core(mine, metadata, mixed_qkv, b, a, out, z=z)
                    gdn_patch._zendnn_core(unfused, metadata, mixed_qkv, b, a, core, z=None)
                    gdn_attention._cpu_gdn_attention_nonspec(
                        theirs, metadata, mixed_qkv, b, a, ref
                    )

                atol, rtol = default_tolerance(bf16)
                torch.testing.assert_close(core, ref, atol=atol, rtol=rtol)
                normed = RMSNormGated.forward_static(
                    core, z, mine.norm.weight, mine.norm.eps, bf16,
                    norm_before_gate=True, activation="silu",
                )
                torch.testing.assert_close(out, normed, atol=atol, rtol=rtol)
                self.assertTrue(torch.equal(mine.kv_cache[0], theirs.kv_cache[0]))
                atol, rtol = default_tolerance(bf16, ssm_dt)
                torch.testing.assert_close(
                    mine.kv_cache[1], theirs.kv_cache[1], atol=atol, rtol=rtol
                )

    def test_fp16_forward_fused_norm_matches_core_then_norm(self):
        """forward_cpu_zen in fp16, on ZenDNN's native kernels and on its
        reference kernel (head dims off the 16 grid): the fused norm gives
        ZenDNN's core followed by vLLM's gated RMSNorm, and the same pools."""
        gdn_patch = self._gdn_patch_with_op()
        # Two decodes, then prefills of 7 tokens (from its slot) and 5 (from
        # zero), and a trailing empty request. Slot 0 is vLLM's null block.
        metadata = self._metadata(
            [4, 1, 2, 5, 3], [1, 1, 7, 5], 2, [True, True, True, False, True]
        )
        with self._torch_utils(gdn_patch):
            gdn_patch._register_core_op()
            for K, V in ((32, 32), (40, 24)):
                torch.manual_seed(0)
                fused = self._gdn_module(K=K, V=V)
                unfused = self._gdn_module(K=K, V=V)
                for name in ("A_log", "dt_bias", "conv1d", "in_proj_qkvz",
                             "in_proj_ba", "out_proj"):
                    setattr(unfused, name, getattr(fused, name))
                unfused.kv_cache = [t.clone() for t in fused.kv_cache]

                def norm(x, z, w=fused.norm.weight, eps=fused.norm.eps):
                    return _gated_rms_norm(x, z, w, eps, "swish").to(x.dtype)

                unfused.norm = unittest.mock.Mock(side_effect=norm, **vars(fused.norm))
                hidden = torch.randn(14, 64, dtype=torch.float16)
                outs = []
                for layer, route in ((fused, (True, True)), (unfused, (True, False))):
                    with unittest.mock.patch.object(
                        gdn_patch, "_gdn_layer_metadata", return_value=(layer, metadata)
                    ), unittest.mock.patch.object(
                        gdn_patch, "_layer_route", return_value=route
                    ), self._sd_conv_state():
                        outs.append(gdn_patch.forward_cpu_zen(layer, hidden))
                msg = f"K={K} V={V}"
                unfused.norm.assert_called_once()
                self.assertEqual(outs[0].dtype, torch.float16, msg)
                atol, rtol = default_tolerance(torch.float16)
                torch.testing.assert_close(outs[0], outs[1], atol=atol, rtol=rtol,
                                           msg=msg)
                for mine, theirs in zip(fused.kv_cache, unfused.kv_cache, strict=True):
                    self.assertTrue(torch.equal(mine, theirs), msg)

    def test_custom_op_schema_can_be_inferred(self):
        """Regression test for a missing/unresolvable LayerNameType annotation."""
        from torch._library.infer_schema import infer_schema

        gdn_patch = self._gdn_patch()
        # The annotation resolves against _vllm_torch_utils, which _do_patch_gdn
        # binds right before it registers the op; bind it the same way here.
        with self._torch_utils(gdn_patch):
            schema = infer_schema(
                gdn_patch._gdn_attention_core_norm_cpu,
                mutates_args=["core_attn_out"],
            )
        self.assertIn("Tensor z", schema)
        self.assertIn("Tensor(a4!) core_attn_out", schema)
        self.assertIn("LayerName layer_name", schema)

    def test_patch_swaps_forward_and_is_idempotent(self):
        gdn_patch = self._gdn_patch()
        target = types.ModuleType(gdn_patch._TARGET_MODULE)

        class QwenGatedDeltaNetAttention:
            def forward_cpu(self, hidden_states):
                return hidden_states

        original = QwenGatedDeltaNetAttention.forward_cpu
        target.QwenGatedDeltaNetAttention = QwenGatedDeltaNetAttention

        with unittest.mock.patch.dict(
            sys.modules, {gdn_patch._TARGET_MODULE: target}
        ), unittest.mock.patch.object(gdn_patch, "_register_core_op") as register:
            self.assertTrue(gdn_patch._do_patch_gdn())
            self.assertTrue(gdn_patch._do_patch_gdn())

        register.assert_called_once_with()
        # The original stays on the class across repeated patches.
        self.assertIs(
            QwenGatedDeltaNetAttention._zentorch_orig_forward_cpu,
            original,
        )
        self.assertIs(
            QwenGatedDeltaNetAttention.forward_cpu,
            gdn_patch.forward_cpu_zen,
        )
        self.assertTrue(QwenGatedDeltaNetAttention._zentorch_gdn_patched)

    def test_missing_layer_metadata_is_a_warmup_noop(self):
        import vllm.forward_context as forward_context

        gdn_patch = self._gdn_patch()
        context = types.SimpleNamespace(
            no_compile_layers={
                "layer": types.SimpleNamespace(prefix="layer")
            },
            attn_metadata={},
        )
        tensor = torch.empty(0)
        with (
            # Bound lazily by _do_patch_gdn; stand in for it here.
            self._torch_utils(gdn_patch, _resolve_layer_name=lambda name: "layer"),
            unittest.mock.patch.object(
                forward_context,
                "get_forward_context",
                return_value=context,
            ),
        ):
            gdn_patch._gdn_attention_core_norm_cpu(
                tensor,
                tensor,
                tensor,
                tensor,
                tensor,
                "layer",
            )

    def test_clean_vllm_startup_has_no_plugin_import_failure(self):
        """Catch imports from a partially initialized vllm.utils.torch_utils.

        Resolving the platform first is the path that re-enters plugin loading
        on vLLM 0.33 (vllm.utils.torch_utils resolves the platform at import).
        """
        for code in (
            "import vllm",
            "from vllm.platforms import current_platform; "
            "print(type(current_platform).__name__)",
        ):
            with self.subTest(code=code):
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    capture_output=True,
                    check=False,
                    text=True,
                    timeout=120,
                )
                output = result.stdout + result.stderr

                self.assertEqual(result.returncode, 0, output)
                self.assertNotIn("Failed to load plugin zentorch", output)
                self.assertNotIn("partially initialized module", output)


if __name__ == "__main__":
    unittest.main()
