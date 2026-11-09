"""Opt-in Q8 decode layout and decode/verify physical-index routing."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from parameterized import parameterized
from sglang.srt.configs.model_config import is_q8_raw_fp8_nope_layout
from sglang.srt.layers.attention import dsa_backend as module
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_config():
    return dict(
        prefill_impl="tilelang",
        decode_impl="flashmla_sparse_q8",
        kv_cache_dtype=torch.float8_e4m3fn,
        kv_cache_store_fp8=False,
        qk_rope_head_dim=0,
        kv_lora_rank=512,
        device_sm_major=9,
        num_q_heads=16,
    )


class TestQ8KV8DecodeRouting(CustomTestCase):
    @parameterized.expand([("tilelang",), ("flashmla_sparse_q8",)])
    def test_raw_layout_and_supported_decode(self, prefill):
        args = _make_config()
        args["prefill_impl"] = prefill
        module._validate_flashmla_sparse_q8_backend(**args)
        assert is_q8_raw_fp8_nope_layout(
            prefill_backend=prefill,
            decode_backend=args["decode_impl"],
            kv_lora_rank=512,
            qk_rope_head_dim=0,
        )
        from sglang.srt.mem_cache import kv_cache_configurator as configurator

        execution = SimpleNamespace(
            kernel=SimpleNamespace(
                dsa_prefill_backend=prefill, dsa_decode_backend="flashmla_sparse_q8"
            )
        )
        model = SimpleNamespace(
            hf_config=SimpleNamespace(), kv_lora_rank=512, qk_rope_head_dim=0
        )
        with (
            patch.object(configurator, "is_deepseek_dsa", return_value=True),
            patch.object(configurator, "_is_hip", False),
            patch.object(configurator, "get_exec", return_value=execution),
            patch.object(
                configurator,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
        ):
            assert (
                configurator.calculate_mla_kv_cache_dim(
                    model_config=model, kv_cache_dtype=torch.float8_e4m3fn
                )
                == 512
            )

    @parameterized.expand(
        [
            ({"kv_cache_dtype": torch.bfloat16},),
            ({"kv_cache_store_fp8": True},),
            ({"qk_rope_head_dim": 64},),
            ({"kv_lora_rank": 256},),
            ({"device_sm_major": 10},),
            ({"prefill_impl": "flashmla_sparse"},),
            ({"attn_dcp_size": 2},),
            ({"hisparse_enabled": True},),
            ({"mixed_chunk_enabled": True},),
            ({"num_q_heads": 24},),
        ]
    )
    def test_unsupported_decode_rejected_at_launch(self, override):
        args = _make_config()
        args.update(override)
        with self.assertRaises(ValueError):
            module._validate_flashmla_sparse_q8_backend(**args)

    @parameterized.expand([(ForwardMode.DECODE,), (ForwardMode.TARGET_VERIFY,)])
    def test_decode_and_verify_use_physical_indices(self, mode):
        backend = module.DeepseekSparseAttnBackend.__new__(
            module.DeepseekSparseAttnBackend
        )
        backend.dsa_decode_impl = "flashmla_sparse_q8"
        backend.dsa_prefill_impl = "tilelang"
        backend.dsa_shards_index_k = False
        backend.attn_dcp_size = 1
        backend.dsa_index_kpool = 4
        backend.dsa_kv_cache_store_fp8 = False
        backend.use_mha = backend.use_fused_topk = False
        backend.hisparse_coordinator = None
        ids = torch.full((2, 2051), -1, dtype=torch.int32)
        ids[:, 0] = torch.tensor([3, 7], dtype=torch.int32)
        kv = torch.arange(32 * 512, dtype=torch.float32).view(32, 1, 512)
        q = torch.ones(2, 16, 512)
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(read=lambda _: SimpleNamespace(key=lambda: kv))
        )
        backend.forward_metadata = SimpleNamespace(
            page_table_1=ids, dsa_extend_seq_lens_list=[2], cu_seqlens_q=None
        )
        backend._pad_topk_indices = lambda indices, _: indices
        backend.get_topk_transform_method = lambda _: TopkTransformMethod.PAGED

        def reference_attention(q_nope, q_rope, cache, physical_ids, scale):
            self.assertIs(cache, kv)
            self.assertIs(physical_ids, ids)
            self.assertTrue(q_rope is None or q_rope.numel() == 0)
            return q_nope + cache[physical_ids[:, 0].long(), 0, :].unsqueeze(1) * scale

        backend._forward_q8kv8_decode = reference_attention
        layer = SimpleNamespace(
            is_cross_attention=False,
            tp_q_head_num=16,
            v_head_dim=512,
            head_dim=512,
            layer_id=0,
            scaling=0.0625,
        )
        batch = SimpleNamespace(forward_mode=mode)
        with (
            patch.object(module, "transform_index_page_table_decode", return_value=ids),
            patch.object(
                module, "transform_index_page_table_prefill", return_value=ids
            ),
        ):
            fn = (
                backend.forward_decode
                if mode == ForwardMode.DECODE
                else backend.forward_extend
            )
            actual = fn(q, None, None, layer, batch, topk_indices=ids)
        expected = q + kv[torch.tensor([3, 7]), 0, :].unsqueeze(1) * layer.scaling
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
