"""Unit tests for the DeepGEMM MegaMoE interface."""

import sys
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend, mega_moe
from sglang.srt.layers.moe import mega_gate as mega_gate_runtime
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.fused_moe_triton import layer as fused_moe_layer_module
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.moe.utils import draft_model_build_scope
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_model,
    get_parallel,
)

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

_UNCACHED_MEGA_MOE_MAX_NUM_SMS = mega_moe._mega_moe_max_num_sms.__wrapped__


class TestDeepGemmMegaMoeApi(CustomTestCase):
    def setUp(self):
        super().setUp()
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        self.deep_gemm = ModuleType("deep_gemm")
        self.deep_gemm.num_sms = 132
        self.deep_gemm.get_num_sms = MagicMock(
            side_effect=lambda: self.deep_gemm.num_sms
        )
        self.deep_gemm.set_num_sms = MagicMock(
            side_effect=lambda num_sms: setattr(self.deep_gemm, "num_sms", num_sms)
        )
        max_num_sms = patch.object(mega_moe, "_mega_moe_max_num_sms", return_value=130)
        self.max_num_sms = max_num_sms.start()
        self.addCleanup(max_num_sms.stop)

    def tearDown(self):
        mega_moe._MEGA_MOE_SYMM_BUFFER.clear()
        super().tearDown()

    def test_mxf4_buffer_uses_typed_api(self):
        deep_gemm = self.deep_gemm
        expected_buffer = object()
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(return_value=expected_buffer)
        group = object()

        with patch.dict(sys.modules, {"deep_gemm": deep_gemm}):
            actual_buffer = mega_moe._get_mega_moe_symm_buffer(
                group,
                num_experts=8,
                num_max_tokens_per_rank=64,
                num_topk=2,
                hidden=128,
                intermediate_hidden=256,
                mma_type="mxf4xmxf4",
            )

        self.assertIs(actual_buffer, expected_buffer)
        call = deep_gemm.get_symm_buffer_for_mega_moe.call_args
        self.assertEqual(call.kwargs.get("mma_type"), "mxf4xmxf4")
        self.assertNotIn("use_fp8_dispatch", call.kwargs)

    def test_sm90_weight_reuse_is_one_runner_allocation_before_kv_sizing(self):
        import sglang.srt.runtime_context as runtime
        from sglang.srt.layers.moe import mega_moe_sm90 as sm90

        def experts():
            def weights():
                return (
                    torch.empty(1, 1, 1, 16384, dtype=torch.int8),
                    torch.empty(1, 256, 4, dtype=torch.uint8),
                    torch.ones(1),
                )

            return SimpleNamespace(
                _mega_moe_sm90_mxfp4_weights=True,
                mega_l1_weights=weights(),
                mega_l2_weights=weights(),
            )

        layers = [experts(), experts()]
        model = torch.nn.Module()
        self.deep_gemm.expand_mxfp4_mega_moe_weights = MagicMock()
        with (
            patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}),
            envs.SGLANG_OPT_DEEPGEMM_MXFP4_PREFILL_WEIGHT_REUSE.override(True),
            patch.object(sm90, "_device_sm", 90),
            patch.object(
                runtime,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="prefill"),
            ),
            patch.object(
                runtime,
                "get_parallel",
                return_value=SimpleNamespace(attn_cp_size=4, moe_ep_size=4),
            ),
            patch.object(
                runtime,
                "get_exec",
                return_value=SimpleNamespace(
                    overlap=SimpleNamespace(enable_two_batch_overlap=False)
                ),
            ),
        ):
            sm90.allocate_sm90_mxfp4_workspace(model, layers, is_draft_worker=False)
            owner = model._mega_moe_mxfp4_workspace
            self.deep_gemm.expand_mxfp4_mega_moe_weights.assert_called_once()
            self.assertEqual(owner.storage.nbytes, 2 * 32768)
            sm90.allocate_sm90_mxfp4_workspace(model, layers, is_draft_worker=False)
            self.assertIs(owner, model._mega_moe_mxfp4_workspace)
            for layer in layers:
                self.assertIs(layer._mega_moe_mxfp4_workspace, owner)
                for view in owner.outputs(layer):
                    self.assertEqual(
                        view.untyped_storage().data_ptr(), owner.storage.data_ptr()
                    )
            # A P process also constructs a draft runner. It must allocate nothing.
            draft = torch.nn.Module()
            sm90.allocate_sm90_mxfp4_workspace(draft, layers, is_draft_worker=True)
            self.assertFalse(hasattr(draft, "_mega_moe_mxfp4_workspace"))
            runtime.get_disagg.return_value.disaggregation_mode = "decode"
            decode = torch.nn.Module()
            sm90.allocate_sm90_mxfp4_workspace(decode, layers, is_draft_worker=False)
            self.assertFalse(hasattr(decode, "_mega_moe_mxfp4_workspace"))
            runtime.get_disagg.return_value.disaggregation_mode = "prefill"
            runtime.get_exec.return_value.overlap.enable_two_batch_overlap = True
            with self.assertRaisesRegex(ValueError, "serialized"):
                sm90.allocate_sm90_mxfp4_workspace(
                    torch.nn.Module(), layers, is_draft_worker=False
                )

    def test_sm90_active_weight_reuse_unions_physical_ids_before_expansion(self):
        from sglang.srt.layers.moe.mega_moe_sm90 import (
            SM90MXFP4Workspace,
            run_sm90_mega_routed,
        )

        packed = torch.empty((2, 1, 1, 16384), dtype=torch.int8)
        triple = (packed, torch.empty(0), torch.empty(0))
        workspace = SM90MXFP4Workspace(
            [(triple, triple)], num_ranks=4, active_experts=True
        )
        layer = SimpleNamespace(
            mega_l1_weights=triple,
            mega_l2_weights=triple,
            _mega_moe_sm90_mxfp4_weights=True,
            _mega_moe_mxfp4_workspace=workspace,
        )
        group = object()
        buf = SimpleNamespace(
            group=group, x=None, x_sf=None, topk_idx=None, topk_weights=None
        )
        ids = torch.tensor([[7, 2]], dtype=torch.int32)
        calls = MagicMock()
        dg = self.deep_gemm
        for name in (
            "mega_moe_pre_dispatch_sm90",
            "build_mxfp4_mega_moe_expert_mask",
            "expand_mxfp4_mega_moe_weights",
            "fp8_mxfp4_mega_moe",
        ):
            setattr(dg, name, getattr(calls, name))
        with (
            patch.dict(sys.modules, {"deep_gemm": dg}),
            patch.object(torch.distributed, "get_rank", return_value=2),
            patch.object(torch.distributed, "all_reduce", calls.union),
        ):
            run_sm90_mega_routed(
                layer,
                torch.zeros((1, 8), dtype=torch.bfloat16),
                ids,
                torch.ones((1, 2)),
                buf,
                1,
                hidden_size=8,
                reuse_weights=True,
            )
        mask = workspace.active_expert_mask
        self.assertEqual(mask.shape, (8,))
        dg.build_mxfp4_mega_moe_expert_mask.assert_called_once_with(ids, mask)
        calls.union.assert_called_once_with(
            mask, op=torch.distributed.ReduceOp.MAX, group=group
        )
        self.assertEqual(
            [call[0] for call in calls.mock_calls],
            [
                "mega_moe_pre_dispatch_sm90",
                "build_mxfp4_mega_moe_expert_mask",
                "union",
                "expand_mxfp4_mega_moe_weights",
                "fp8_mxfp4_mega_moe",
            ],
        )
        self.assertEqual(
            dg.expand_mxfp4_mega_moe_weights.call_args.kwargs["expert_offset"], 4
        )
        self.assertIs(
            dg.expand_mxfp4_mega_moe_weights.call_args.kwargs["active_mask"], mask
        )
        full_workspace = SM90MXFP4Workspace([(triple, triple)])
        self.assertIsNone(full_workspace.active_expert_mask)
        self.assertEqual(workspace.storage.nbytes, full_workspace.storage.nbytes)

    def test_sm90_weight_reuse_requires_uniform_large_prefill(self):
        from sglang.srt.layers.moe.mega_moe_sm90 import should_reuse_sm90_mxfp4_weights

        layer = SimpleNamespace(_mega_moe_mxfp4_workspace=object())
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=SimpleNamespace(per_rank_actual_token=[8192] * 4),
        )
        self.assertTrue(should_reuse_sm90_mxfp4_weights(layer, 8192, batch))
        self.assertFalse(should_reuse_sm90_mxfp4_weights(layer, 8191, batch))
        batch.attn_cp_metadata.per_rank_actual_token[-1] = 8191
        self.assertFalse(should_reuse_sm90_mxfp4_weights(layer, 8192, batch))
        batch.attn_cp_metadata.per_rank_actual_token = [8192] * 4
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        self.assertFalse(should_reuse_sm90_mxfp4_weights(layer, 8192, batch))
        self.assertFalse(
            should_reuse_sm90_mxfp4_weights(SimpleNamespace(), 8192, batch)
        )

    def test_sm90_mxfp4_buffer_does_not_reuse_legacy_fp8_buffer(self):
        deep_gemm = self.deep_gemm
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(return_value=object())
        deep_gemm.get_symm_buffer_for_sm90_mega_moe = MagicMock(return_value=object())
        group = object()
        kwargs = dict(
            num_experts=8,
            num_max_tokens_per_rank=64,
            num_topk=2,
            hidden=512,
            intermediate_hidden=256,
            mma_type="fp8xfp4",
        )
        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            patch.object(mega_moe, "_device_sm", 90),
        ):
            legacy = mega_moe._get_mega_moe_symm_buffer(group, **kwargs)
            fp8_fp4 = mega_moe._get_mega_moe_symm_buffer(
                group, **kwargs, use_sm90_fp8_fp4=True
            )
            self.assertIs(
                fp8_fp4,
                mega_moe._get_mega_moe_symm_buffer(
                    group,
                    **kwargs,
                    use_sm90_fp8_fp4=True,
                ),
            )
        self.assertIsNot(legacy, fp8_fp4)
        deep_gemm.get_symm_buffer_for_sm90_mega_moe.assert_called_once_with(
            group,
            8,
            64,
            2,
            512,
            256,
            use_fp8_fp4=True,
            activation="swiglu",
        )

    def test_sm90_mxfp4_scheme_selects_megamoe_and_rejects_unsupported_configs(self):
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            compressed_tensors_w4a16_mxfp4_moe as scheme_module,
        )

        runtime = SimpleNamespace(
            enable_w4a4_mxfp4_megamoe=False,
        )
        layer = SimpleNamespace(
            moe_tp_size=1,
            params_dtype=torch.bfloat16,
            num_fused_shared_experts=0,
            hidden_size=4096,
            intermediate_size_per_partition=2048,
        )
        config = SimpleNamespace(
            activation="silu",
            is_gated=True,
            apply_router_weight_on_input=False,
            no_combine=False,
        )
        self.deep_gemm.fp8_mxfp4_mega_moe = MagicMock()
        self.deep_gemm.transform_weights_for_fp8_mxfp4_mega_moe_sm90 = MagicMock()
        with (
            patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}),
            patch.object(
                scheme_module,
                "get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch.object(
                scheme_module, "get_exec", return_value=SimpleNamespace(moe=runtime)
            ),
            patch.object(
                scheme_module,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.DEEP_GEMM,
            ),
            patch.object(
                scheme_module, "get_moe_a2a_backend", return_value=MoeA2ABackend.MEGAMOE
            ),
        ):
            scheme = scheme_module.CompressedTensorsW4A16Mxfp4MoE()
            scheme.create_moe_runner(layer, config)
            self.assertIs(
                scheme.get_moe_runner_backend(layer), MoeRunnerBackend.DEEP_GEMM
            )
            self.assertIsNone(scheme.runner)
            with self.assertRaisesRegex(RuntimeError, "model-level"):
                scheme.apply_weights(layer, None)
            layer.intermediate_size_per_partition = 2176
            with self.assertRaisesRegex(ValueError, "intermediate"):
                scheme.create_moe_runner(layer, config)
            layer.intermediate_size_per_partition = 2048
            del self.deep_gemm.transform_weights_for_fp8_mxfp4_mega_moe_sm90
            with self.assertRaisesRegex(ValueError, "DeepGEMM SM90 MXFP4 APIs"):
                scheme.create_moe_runner(layer, config)
            self.deep_gemm.transform_weights_for_fp8_mxfp4_mega_moe_sm90 = MagicMock()
            del self.deep_gemm.fp8_mxfp4_mega_moe
            with self.assertRaisesRegex(ValueError, "DeepGEMM SM90 MXFP4 APIs"):
                scheme.create_moe_runner(layer, config)

    def test_sm90_weight_conversion_retains_packed_expert_order(self):
        from sglang.srt.layers.moe.mega_moe_sm90 import (
            build_sm90_mxfp4_mega_moe_experts_weights,
        )

        layer = torch.nn.Module()
        for projection, prefix in enumerate(("w13", "w2")):
            offset = projection * 32
            layer.register_parameter(
                f"{prefix}_weight_packed",
                torch.nn.Parameter(
                    (torch.arange(17, dtype=torch.uint8) + offset)[:, None, None],
                    False,
                ),
            )
            layer.register_parameter(
                f"{prefix}_weight_scale",
                torch.nn.Parameter(
                    (torch.arange(17, dtype=torch.uint8) + 64 + offset)[:, None, None],
                    False,
                ),
            )

        def transform(w13, w2, *, layout):
            self.assertEqual(layout, "tiled")
            return tuple(
                (
                    w.unsqueeze(-1).view(torch.int8),
                    sf.clone(),
                    sf[:, 0, 0].float() + 0.5,
                )
                for w, sf in (w13, w2)
            )

        deep_gemm = self.deep_gemm
        deep_gemm.transform_weights_for_fp8_mxfp4_mega_moe_sm90 = MagicMock(
            side_effect=transform,
        )
        with patch.dict(sys.modules, {"deep_gemm": deep_gemm}):
            build_sm90_mxfp4_mega_moe_experts_weights(layer)
            build_sm90_mxfp4_mega_moe_experts_weights(layer)
        self.assertEqual(
            deep_gemm.transform_weights_for_fp8_mxfp4_mega_moe_sm90.call_count,
            2,
        )
        for index, prefix in enumerate(("w13", "w2"), 1):
            w, sf, secondary = getattr(layer, f"mega_l{index}_weights")
            self.assertEqual(w.dtype, torch.int8)
            self.assertEqual(w.ndim, 4)
            offset = (index - 1) * 32
            self.assertEqual(w.flatten().tolist(), list(range(offset, offset + 17)))
            self.assertEqual(
                sf.flatten().tolist(), list(range(offset + 64, offset + 81))
            )
            self.assertEqual(
                secondary.tolist(), [i + 0.5 for i in range(offset + 64, offset + 81)]
            )
            self.assertIs(w, getattr(layer, f"{prefix}_weight"))
            self.assertIs(sf, getattr(layer, f"{prefix}_weight_scale"))
            self.assertIs(secondary, getattr(layer, f"{prefix}_weight_scale_2"))
            self.assertFalse(hasattr(layer, f"{prefix}_weight_packed"))
        self.assertTrue(layer._mega_moe_weights_built)
        self.assertTrue(layer._mega_moe_weights_localized)

    def test_sm90_forward_preserves_scaling_recipe_and_empty_rank_participation(self):
        from sglang.srt.layers.moe.mega_moe_sm90 import run_sm90_mega_routed

        deep_gemm = self.deep_gemm
        deep_gemm.mega_moe_pre_dispatch_sm90 = MagicMock()
        deep_gemm.fp8_mega_moe = MagicMock()
        deep_gemm.fp8_mxfp4_mega_moe = MagicMock()
        experts = SimpleNamespace(mega_l1_weights=object(), mega_l2_weights=object())
        buf = SimpleNamespace(
            x=object(), x_sf=object(), topk_idx=object(), topk_weights=object()
        )
        with patch.dict(sys.modules, {"deep_gemm": deep_gemm}):
            for mxfp4 in (False, True):
                experts._mega_moe_sm90_mxfp4_weights = mxfp4
                for rows in (0, 3):
                    with self.subTest(mxfp4=mxfp4, rows=rows):
                        x = torch.zeros(rows, 8, dtype=torch.bfloat16)
                        ids = torch.zeros(rows, 2, dtype=torch.int32)
                        weights = torch.ones(rows, 2)
                        y = run_sm90_mega_routed(
                            experts,
                            x,
                            ids,
                            weights,
                            buf,
                            rows,
                            hidden_size=8,
                            activation_clamp=10.0,
                            routed_scaling_factor=2.5,
                        )
                        self.assertEqual(y.shape, x.shape)
                        self.assertEqual(y.dtype, torch.bfloat16)
                        prep = deep_gemm.mega_moe_pre_dispatch_sm90.call_args
                        self.assertEqual(prep.kwargs["num_tokens"], rows)
                        self.assertEqual(prep.kwargs["routed_scaling_factor"], 2.5)
                        run = (
                            deep_gemm.fp8_mxfp4_mega_moe
                            if mxfp4
                            else deep_gemm.fp8_mega_moe
                        )
                        self.assertEqual(
                            run.call_args.kwargs["recipe"],
                            (1, 1, 32) if mxfp4 else (128, 128, 128),
                        )
                        # No rank-local bound: every peer uses the buffer capacity,
                        # including when this DP rank has no rows.
                        self.assertNotIn("num_tokens_bound", run.call_args.kwargs)
                        self.assertEqual(run.call_args.kwargs["activation_clamp"], 10.0)
                        self.assertEqual(run.call_args.args[0].shape[0], max(rows, 1))
        self.assertEqual(deep_gemm.mega_moe_pre_dispatch_sm90.call_count, 4)
        self.assertEqual(deep_gemm.fp8_mega_moe.call_count, 2)
        self.assertEqual(deep_gemm.fp8_mxfp4_mega_moe.call_count, 2)

    def test_buffer_cache_separates_mma_types(self):
        deep_gemm = self.deep_gemm
        expected_buffers = (object(), object())
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(side_effect=expected_buffers)
        group = object()

        with patch.dict(sys.modules, {"deep_gemm": deep_gemm}):
            actual_buffers = tuple(
                mega_moe._get_mega_moe_symm_buffer(
                    group,
                    num_experts=8,
                    num_max_tokens_per_rank=64,
                    num_topk=2,
                    hidden=128,
                    intermediate_hidden=256,
                    mma_type=mma_type,
                )
                for mma_type in ("fp8xfp4", "mxf4xmxf4")
            )

        self.assertEqual(actual_buffers, expected_buffers)
        self.assertEqual(deep_gemm.get_symm_buffer_for_mega_moe.call_count, 2)
        self.assertEqual(
            [
                call.kwargs["mma_type"]
                for call in deep_gemm.get_symm_buffer_for_mega_moe.call_args_list
            ],
            ["fp8xfp4", "mxf4xmxf4"],
        )

    def test_buffer_cache_uses_effective_sm_budget(self):
        deep_gemm = self.deep_gemm
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *_args, **_kwargs: SimpleNamespace(
                num_sms=deep_gemm.get_num_sms()
            )
        )
        group = object()
        buffers = []

        for current_num_sms, expected_num_sms in (
            (132, 130),
            (131, 130),
            (96, 96),
            (97, 96),
            (132, 130),
        ):
            with self.subTest(current_num_sms=current_num_sms):
                deep_gemm.set_num_sms(current_num_sms)
                buf = self._get_test_buffer(group)
                buffers.append(buf)
                self.assertEqual(buf.num_sms, expected_num_sms)
                self.assertEqual(deep_gemm.get_num_sms(), current_num_sms)
                with mega_moe._configure_mega_moe_deep_gemm_num_sms(deep_gemm):
                    self.assertEqual(buf.num_sms, deep_gemm.get_num_sms())
                self.assertEqual(deep_gemm.get_num_sms(), current_num_sms)

        self.assertIs(buffers[0], buffers[1])
        self.assertIs(buffers[0], buffers[4])
        self.assertIs(buffers[2], buffers[3])
        self.assertIsNot(buffers[0], buffers[2])
        self.assertEqual(deep_gemm.get_symm_buffer_for_mega_moe.call_count, 2)

    def test_decode_reserved_sms_applies_to_sm107_decode_only(self):
        max_num_sms = _UNCACHED_MEGA_MOE_MAX_NUM_SMS
        props = SimpleNamespace(multi_processor_count=212)
        with patch.object(torch.cuda, "get_device_properties", return_value=props):
            for device_sm, decode in ((107, 194), (100, 210)):
                with self.subTest(device_sm=device_sm):
                    with patch.object(mega_moe, "_device_sm", device_sm):
                        self.assertEqual(max_num_sms(False), 210)
                        self.assertEqual(max_num_sms(True), decode)

    def test_buffer_cache_separates_activation_contracts(self):
        self.deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *args, **kw: object()
        )
        group = object()
        with patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}):
            buffers = [
                mega_moe._get_mega_moe_symm_buffer(
                    group,
                    num_experts=8,
                    num_max_tokens_per_rank=64,
                    num_topk=2,
                    hidden=128,
                    intermediate_hidden=256,
                    mma_type="nvfp4xnvfp4",
                    activation=activation,
                )
                for activation in ("swiglu", "swigluoai", "swiglu")
            ]
        self.assertIs(buffers[0], buffers[2])
        self.assertIsNot(buffers[0], buffers[1])

    def test_buffer_allocation_without_sm_override(self):
        deep_gemm = self.deep_gemm
        self.max_num_sms.return_value = None
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=lambda *_args, **_kwargs: deep_gemm.get_num_sms()
        )

        buf = self._get_test_buffer(object())
        self.assertEqual(buf, 132)
        deep_gemm.set_num_sms.assert_not_called()

    def test_buffer_allocation_failure_restores_sm_budget(self):
        deep_gemm = self.deep_gemm
        deep_gemm.get_symm_buffer_for_mega_moe = MagicMock(
            side_effect=RuntimeError("allocation failed")
        )

        with self.assertRaisesRegex(RuntimeError, "allocation failed"):
            self._get_test_buffer(object())

        self.assertEqual(deep_gemm.get_num_sms(), 132)
        self.assertEqual(deep_gemm.set_num_sms.call_args_list, [call(130), call(132)])
        self.assertEqual(mega_moe._MEGA_MOE_SYMM_BUFFER, {})

    def test_mxf4_weight_transform_uses_matching_mma_type(self):
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.transform_sf_into_required_layout = MagicMock(
            side_effect=lambda _sf, mn, k, recipe, num_groups, disable_ue8m0_cast: (
                torch.zeros((num_groups, mn, max(1, k // 32)), dtype=torch.int32)
            )
        )
        deep_gemm.transform_weights_for_mega_moe = MagicMock(
            side_effect=lambda l1, l2, **_kwargs: (l1, l2)
        )
        method = object.__new__(Mxfp4MoEMethod)
        method.use_marlin = False
        method.use_deep_gemm = False
        method.use_mega_moe = True
        layer = SimpleNamespace(
            w13_weight=torch.nn.Parameter(
                torch.zeros((1, 32, 16), dtype=torch.uint8), requires_grad=False
            ),
            w13_weight_scale=torch.nn.Parameter(
                torch.zeros((1, 32, 1), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight=torch.nn.Parameter(
                torch.zeros((1, 32, 16), dtype=torch.uint8), requires_grad=False
            ),
            w2_weight_scale=torch.nn.Parameter(
                torch.zeros((1, 32, 1), dtype=torch.uint8), requires_grad=False
            ),
        )

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="mxf4xmxf4"),
            # Toy shapes.
            patch.object(mega_moe, "check_mega_moe_shapes"),
        ):
            method.process_weights_after_loading(layer)

        call = deep_gemm.transform_weights_for_mega_moe.call_args
        self.assertEqual(call.kwargs.get("mma_type"), "mxf4xmxf4")

    def test_mxf4_pre_dispatch_uses_typed_api(self):
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.mega_moe_pre_dispatch = MagicMock()
        deep_gemm.fp8_fp4_mega_moe = MagicMock()
        buffer = SimpleNamespace(
            x=object(),
            x_sf=object(),
            topk_idx=object(),
            topk_weights=object(),
        )
        experts = SimpleNamespace(
            num_experts=8,
            mega_l1_weights=object(),
            mega_l2_weights=object(),
            should_fuse_routed_scaling_factor_in_topk=True,
            moe_runner_config=SimpleNamespace(swiglu_limit=None),
            uses_expert_location=False,
            _mega_moe_weights_built=True,
            _mega_moe_nvfp4=False,
        )
        topk_output = SimpleNamespace(
            topk_ids=torch.tensor([[0, 1]]),
            topk_weights=torch.tensor([[0.6, 0.4]]),
        )
        moe = SimpleNamespace(
            config=SimpleNamespace(
                hidden_size=4,
                num_experts_per_tok=2,
                moe_intermediate_size=8,
                swiglu_limit=None,
            ),
            experts=experts,
            gate=MagicMock(
                return_value=torch.empty((1, 8)), e_score_correction_bias_vl=None
            ),
            topk=MagicMock(return_value=topk_output),
            is_hash=False,
            num_fused_shared_experts=0,
            layer_id=0,
            routed_scaling_factor=1.0,
            routed_scaling_factor_fused_in_topk=True,
            mega_shared_l1_weights=None,
            mega_shared_l2_weights=None,
        )

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="mxf4xmxf4"),
            patch.object(
                mega_moe,
                "_get_mega_moe_symm_buffer",
                return_value=buffer,
            ),
            patch.object(
                mega_moe,
                "_configure_mega_moe_deep_gemm_num_sms",
                return_value=nullcontext(),
            ),
            # Toy shapes.
            patch.object(mega_moe, "check_mega_moe_shapes"),
            get_parallel().override(
                moe_ep_group=SimpleNamespace(device_group=object())
            ),
        ):
            mega_moe._run_mega_routed(
                moe,
                torch.zeros((1, 4)),
                forward_batch=None,
                input_ids_global=None,
                num_tokens=1,
            )

        self.assertTrue(deep_gemm.mega_moe_pre_dispatch.called)
        call = deep_gemm.mega_moe_pre_dispatch.call_args
        self.assertEqual(call.kwargs.get("mma_type"), "mxf4xmxf4")
        self.assertNotIn("use_fp4_acts", call.kwargs)

    def test_run_mega_routed_experts_generic_entry(self):
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.fp8_fp4_mega_moe = MagicMock()
        buffer = SimpleNamespace(
            x=object(),
            x_sf=object(),
            topk_idx=object(),
            topk_weights=object(),
        )
        experts = SimpleNamespace(
            num_experts=8,
            mega_l1_weights=object(),
            mega_l2_weights=object(),
            _mega_moe_weights_built=True,
            _mega_moe_nvfp4=False,
        )
        hidden_states = torch.zeros((3, 4), dtype=torch.bfloat16)
        topk_ids = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int64)
        topk_weights = torch.full((3, 2), 0.5, dtype=torch.bfloat16)

        with (
            patch.dict(sys.modules, {"deep_gemm": deep_gemm}),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="fp8xfp4"),
            patch.object(mega_moe, "mega_moe_pre_dispatch") as pre_dispatch,
            patch.object(
                mega_moe, "_get_mega_moe_symm_buffer", return_value=buffer
            ) as get_buffer,
            patch.object(
                mega_moe,
                "_configure_mega_moe_deep_gemm_num_sms",
                return_value=nullcontext(),
            ),
            # Toy shapes.
            patch.object(mega_moe, "check_mega_moe_shapes"),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(
                    moe_ep_group=SimpleNamespace(device_group=object())
                ),
            ),
        ):
            out = mega_moe.run_mega_routed_experts(
                experts,
                hidden_states,
                topk_ids,
                topk_weights,
                hidden_size=4,
                intermediate_size=8,
                top_k=2,
                num_tokens=3,
                activation_clamp=7.0,
                routed_scaling_factor=1.0,
            )
            mega_call = deep_gemm.fp8_fp4_mega_moe.call_args
            eplb_load_row = torch.zeros(4, dtype=torch.int32)
            mega_moe.run_mega_routed_experts(
                experts,
                hidden_states,
                topk_ids,
                topk_weights,
                hidden_size=4,
                intermediate_size=8,
                top_k=2,
                num_tokens=3,
                eplb_load_row=eplb_load_row,
            )
            self.assertIs(
                deep_gemm.fp8_fp4_mega_moe.call_args.kwargs[
                    "cumulative_local_expert_recv_stats"
                ],
                eplb_load_row,
            )

        self.assertEqual(out.shape, (3, 4))
        self.assertEqual(out.dtype, torch.bfloat16)
        buf_call = get_buffer.call_args
        self.assertEqual(buf_call.kwargs.get("num_topk"), 2)
        self.assertEqual(buf_call.kwargs.get("hidden"), 4)
        self.assertEqual(buf_call.kwargs.get("intermediate_hidden"), 8)
        # The kernel wants int32 ids and fp32 weights regardless of the router dtype.
        ids_arg, weights_arg = pre_dispatch.call_args.args[1:3]
        self.assertEqual(ids_arg.dtype, torch.int32)
        self.assertEqual(weights_arg.dtype, torch.float32)
        self.assertIs(mega_call.args[1], experts.mega_l1_weights)
        self.assertIs(mega_call.args[2], experts.mega_l2_weights)
        self.assertEqual(mega_call.kwargs.get("activation_clamp"), 7.0)
        self.assertNotIn("cumulative_local_expert_recv_stats", mega_call.kwargs)

    def test_eplb_load_row_asks_the_recorder_for_this_ranks_slice(self):
        row = torch.zeros(2, dtype=torch.int32)
        recorder = MagicMock()
        recorder.get_current_pass_local_count_buffer.return_value = row
        group = SimpleNamespace(size=lambda: 4, rank=lambda: 2)
        parallel = SimpleNamespace(moe_ep_group=SimpleNamespace(device_group=group))
        moe = SimpleNamespace(
            experts=SimpleNamespace(num_experts=8), num_fused_shared_experts=0
        )
        with (
            patch.object(
                mega_moe,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch.object(mega_moe, "_device_sm", 100),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="fp8xfp4"),
        ):
            self.assertIs(mega_moe._local_eplb_load_row(moe), row)
            recorder.get_current_pass_local_count_buffer.assert_called_once_with(
                num_experts=8, ep_rank=2, ep_size=4
            )
            for name, value in (
                ("_device_sm", 90),
                ("_mega_moe_mma_type", lambda experts: "mxf4xmxf4"),
            ):
                with patch.object(mega_moe, name, value):
                    self.assertIsNone(mega_moe._local_eplb_load_row(moe))
            shared = SimpleNamespace(experts=moe.experts, num_fused_shared_experts=1)
            self.assertIsNone(mega_moe._local_eplb_load_row(shared))

    def test_v41_megamoe_selects_image_bias_on_local_rows(self):
        """Image rows must retain their router bias after attention-TP sharding.

        Equal logits make the two biases select disjoint experts. A numerical
        expert boundary exposes accidentally routing image rows as text, and
        padded rows must contribute nothing.
        """
        config = get_context().override_server_args(
            model_path="dummy",
            enable_waterfill=False,
            ep_dispatch_algorithm=None,
            enable_eplb=False,
        )
        config.install()
        self.addCleanup(config.restore)
        for fused_shared in (0, 1):
            for scale_in_topk in (False, True):
                with self.subTest(
                    fused_shared=fused_shared, scale_in_topk=scale_in_topk
                ):
                    moe = self._v41_moe(fused_shared, scale_in_topk)
                    ids = torch.tensor([7, 99, 99])
                    hidden = torch.ones((3, 4))
                    batch = SimpleNamespace(
                        forward_mode=ForwardMode.EXTEND,
                        moe_num_token_non_padded=lambda: torch.tensor(
                            2, dtype=torch.int32
                        ),
                    )

                    def run_experts(_experts, x, topk_ids, weights, **kwargs):
                        # Routed experts multiply x by their physical ID + 1;
                        # the rank-1 shared slot (ID 5) is an identity expert.
                        factors = (topk_ids + 1).float()
                        factors[topk_ids == 5] = 1.0
                        self.assertTrue((topk_ids[2] == -1).all())
                        return x * (
                            (factors * weights).sum(-1, keepdim=True)
                            * kwargs["routed_scaling_factor"]
                        )

                    with (
                        get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
                        get_parallel().override(
                            tp_size=2,
                            tp_rank=1,
                            attn_tp_size=2,
                            attn_tp_rank=1,
                            moe_ep_size=2,
                            moe_ep_rank=1,
                            moe_tp_size=1,
                            moe_tp_rank=0,
                        ),
                        forward_context(ForwardContext(None), forward_batch=batch),
                        patch.object(mega_moe, "run_mega_routed_experts", run_experts),
                        patch.object(mega_moe, "_mega_moe_buffer"),
                        # The fused padded-row fill requires Triton/GPU.
                        patch(
                            "sglang.srt.multimodal.dsv41.vl_routing.is_cuda",
                            return_value=False,
                        ),
                        patch.object(topk_module, "_is_cuda", False),
                        patch.object(
                            topk_module, "_can_fuse_padded_region", return_value=False
                        ),
                    ):
                        out = mega_moe._run_mega_routed(
                            moe, hidden, batch, ids, num_tokens=3
                        )
                        text_out = mega_moe._run_mega_routed(
                            moe, hidden, batch, None, num_tokens=3
                        )
                    # Text selects logical 0/1; image selects logical 2/3. With
                    # a shared slot, rank-1 routed IDs shift by one (2/3 -> 3/4).
                    expected = torch.tensor(
                        [3.0 + fused_shared, 7.0 + 3.0 * fused_shared, 0.0]
                    )[:, None].expand_as(hidden)
                    torch.testing.assert_close(out, expected)
                    text_expected = torch.tensor(
                        [3.0 + fused_shared, 3.0 + fused_shared, 0.0]
                    )[:, None].expand_as(hidden)
                    torch.testing.assert_close(text_out, text_expected)

    def test_v41_megamoe_empty_rank_still_participates(self):
        """An idle DP rank must reach A2A combine without running its router."""
        moe = self._v41_moe(0, False)
        hidden = torch.empty((0, 4))

        def run_experts(_experts, x, ids, weights, **kwargs):
            self.assertIsNone(ids)
            self.assertIsNone(weights)
            # The collective boundary owns the result even on an idle rank.
            return x.new_empty((0, kwargs["hidden_size"]))

        with (
            patch.object(mega_moe, "run_mega_routed_experts", run_experts),
            patch.object(mega_moe, "_mega_moe_buffer"),
        ):
            out = mega_moe._run_mega_routed(
                moe, hidden, None, torch.empty(0, dtype=torch.long), num_tokens=0
            )
        self.assertEqual(out.shape, (0, 4))
        moe.gate.assert_not_called()

    @staticmethod
    def _mega_gate_reference(x, weight, top_k, **kwargs):
        unmasked = x if kwargs["mask"] is None else x[kwargs["mask"]]
        if not torch.isfinite(unmasked).all():
            raise ValueError("MegaGate rejects nonfinite scores on unmasked rows")
        scores = torch.log1p(torch.exp(x.float() @ weight.float().T)).sqrt()
        if kwargs["unmapped_topk_idx"] is not None:
            ids = kwargs["unmapped_topk_idx"]
        else:
            bias = kwargs["bias"]
            if kwargs["image_bias"] is not None:
                bias = torch.where(
                    kwargs["image_token_mask"][:, None], kwargs["image_bias"], bias
                )
            ids = (scores + bias).topk(top_k, dim=-1).indices
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        weights = weights * kwargs["routed_scaling_factor"]
        if kwargs["to_physical_map"] is not None:
            physical_map, count = kwargs["to_physical_map"], kwargs["logical_count"]
            assert physical_map.dtype == count.dtype == torch.int32
            token = torch.arange(ids.shape[0])[:, None]
            replica = (kwargs["ep_rank"] + token * 23333) % count[ids]
            ids = physical_map[ids, replica]
        if kwargs["mask"] is not None:
            weights = weights.masked_fill(~kwargs["mask"][:, None], 0)
            ids = ids.masked_fill(~kwargs["mask"][:, None], -1)
        kwargs["out"][0].copy_(ids)
        kwargs["out"][1].copy_(weights)

    def _mega_gate_moe(self, scale_in_topk=False, hash_routing=False):
        moe = self._v41_moe(0, scale_in_topk)
        moe.config.model_type = "deepseek_v41"
        moe.config.hidden_size = 256
        moe.gate.weight = torch.zeros((8, 256), dtype=torch.bfloat16)
        moe.gate.e_score_correction_bias = torch.tensor(
            [4.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        )
        moe.gate.e_score_correction_bias_vl = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 4.0]
        )
        moe.topk.topk_config.sqrtsoftplus_log1p = True
        moe.topk.enable_waterfill = False
        moe.mega_gate_supported = True
        if hash_routing:
            moe.is_hash = True
            moe.gate.e_score_correction_bias = None
            moe.topk = SimpleNamespace(
                enable_waterfill=False,
                topk=2,
                num_shared_topk_slots=0,
                routed_scaling_factor=2.0,
                apply_routed_scaling_factor_on_output=scale_in_topk,
                score_func="sqrtsoftplus",
                tid2eid=torch.tensor([[6, 7]] * 100, dtype=torch.int32),
            )
        return moe

    @contextmanager
    def _mega_gate_env(self):
        deep_gemm = ModuleType("deep_gemm")
        deep_gemm.bf16_mega_gate = self._mega_gate_reference
        with ExitStack() as stack:
            stack.enter_context(
                get_context().override_server_args(
                    model_path="dummy", enable_deterministic_inference=False
                )
            )
            stack.enter_context(get_parallel().override(moe_ep_rank=0))
            stack.enter_context(patch.dict(sys.modules, {"deep_gemm": deep_gemm}))
            stack.enter_context(patch.object(topk_module, "_is_cuda", True))
            stack.enter_context(
                patch.object(topk_module, "_can_fuse_padded_region", return_value=False)
            )
            yield

    def test_mega_gate_admission_falls_back_for_unsupported_routers(self):
        moe = self._mega_gate_moe()
        supported = mega_gate_runtime.mega_gate_supported
        with (
            self._mega_gate_env(),
            patch.object(mega_gate_runtime, "_device_sm", 100),
        ):
            self.assertTrue(supported(moe))
            self.assertTrue(supported(self._mega_gate_moe(hash_routing=True)))
            with patch.object(moe.topk.topk_config, "scoring_func", "sigmoid"):
                self.assertFalse(supported(moe))
            with patch.object(moe, "num_fused_shared_experts", 1):
                self.assertFalse(supported(moe))
            with get_exec().deterministic.override(enable_deterministic_inference=True):
                self.assertFalse(supported(moe))

            hidden = torch.zeros((32, 256), dtype=torch.bfloat16)
            use = mega_gate_runtime.should_use_mega_gate
            decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(False):
                self.assertFalse(use(moe, hidden, decode))
            with envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.override(True):
                self.assertTrue(use(moe, hidden, decode))
                for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.EXTEND):
                    self.assertTrue(
                        use(moe, hidden, SimpleNamespace(forward_mode=mode))
                    )
                self.assertFalse(
                    use(
                        moe,
                        hidden,
                        SimpleNamespace(forward_mode=ForwardMode.DRAFT_EXTEND_V2),
                    )
                )
                self.assertFalse(use(moe, hidden.float(), decode))
                with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                    16
                ):
                    self.assertFalse(use(moe, hidden, decode))
                self.assertFalse(use(moe, hidden, None))

    def test_mega_gate_routes_vision_hash_and_padding(self):
        for is_hash in (False, True):
            for scale_in_topk in (False, True):
                for in_buffer in (False, True):
                    with self.subTest(
                        is_hash=is_hash,
                        scale_in_topk=scale_in_topk,
                        in_buffer=in_buffer,
                    ):
                        moe = self._mega_gate_moe(scale_in_topk, is_hash)
                        hidden = torch.ones((4, 256), dtype=torch.bfloat16)
                        hidden[3:] = float("nan")
                        input_ids = torch.tensor([7, 99, 7, 1000])
                        buf = SimpleNamespace(
                            topk_idx=torch.full((8, 2), 5, dtype=torch.int64),
                            topk_weights=torch.full((8, 2), 9.0),
                        )
                        with (
                            self._mega_gate_env(),
                            patch.object(
                                moe.topk,
                                "routing_inputs",
                                return_value=(torch.tensor([3]), None),
                                create=True,
                            ),
                        ):
                            routing = mega_gate_runtime.run_mega_gate(
                                moe, hidden, input_ids, buf if in_buffer else None
                            )
                        self.assertEqual(routing.in_buffer, in_buffer)
                        if in_buffer:
                            ids, weights = buf.topk_idx[:4], buf.topk_weights[:4]
                            self.assertEqual(routing.routed_scaling_factor, 1.0)
                            self.assertTrue((buf.topk_idx[4:] == 5).all())
                            scale = 2.0
                        else:
                            ids, weights = routing.topk_ids, routing.topk_weights
                            self.assertEqual(
                                routing.routed_scaling_factor,
                                1.0 if scale_in_topk else 2.0,
                            )
                            scale = 2.0 if scale_in_topk else 1.0
                        image = [6, 7] if is_hash else [7, 6]
                        text = [6, 7] if is_hash else [0, 1]
                        torch.testing.assert_close(
                            ids,
                            torch.tensor([text, image, text, [-1, -1]]),
                        )
                        torch.testing.assert_close(
                            weights,
                            torch.tensor([[0.5 * scale] * 2] * 3 + [[0.0, 0.0]]),
                        )

    def test_mega_gate_maps_eplb_in_kernel_and_records_from_buffer(self):
        moe = self._mega_gate_moe()
        hidden = torch.ones((4, 256), dtype=torch.bfloat16)
        hidden[2:] = float("nan")
        dispatch_info = ExpertLocationDispatchInfo(
            ep_dispatch_algorithm="static",
            partial_logical_to_rank_dispatch_physical_map=torch.tensor(
                [9, 8, 7, 6, 5, 4, 3, 2]
            ),
            partial_logical_to_all_physical_map=None,
            partial_logical_to_all_physical_map_num_valid=None,
            num_physical_experts=10,
        )
        recorded = []
        recorder = SimpleNamespace(
            on_select_experts=lambda **kw: recorded.append(kw["topk_ids"].clone())
        )
        buf = SimpleNamespace(
            topk_idx=torch.zeros((8, 2), dtype=torch.int64),
            topk_weights=torch.zeros((8, 2)),
        )
        with (
            self._mega_gate_env(),
            patch.object(
                mega_gate_runtime,
                "get_global_expert_distribution_recorder",
                return_value=recorder,
            ),
            patch.object(
                moe.topk,
                "routing_inputs",
                return_value=(torch.tensor([2]), dispatch_info),
            ),
        ):
            routing = mega_gate_runtime.run_mega_gate(
                moe, hidden, torch.tensor([7, 99, 1000, 1000]), buf
            )
        self.assertTrue(routing.in_buffer)
        torch.testing.assert_close(
            buf.topk_idx[:4],
            torch.tensor([[9, 8], [2, 3], [-1, -1], [-1, -1]]),
        )
        self.assertTrue((buf.topk_weights[2:4] == 0).all())
        self.assertEqual(len(recorded), 1)
        torch.testing.assert_close(recorded[0], buf.topk_idx[:4])
        for algorithm in ("lp", "fake"):
            with patch.object(
                moe.topk,
                "routing_inputs",
                return_value=(None, SimpleNamespace(ep_dispatch_algorithm=algorithm)),
            ):
                self.assertIsNone(
                    mega_gate_runtime.run_mega_gate(moe, hidden, None, buf)
                )

    @staticmethod
    def _v41_moe(fused_shared, scale_in_topk):
        with (
            get_context().override_server_args(),
            get_model().override(
                shared_experts=SharedExpertsConfig(
                    num_fused_shared_experts=fused_shared
                )
            ),
        ):
            return SimpleNamespace(
                config=SimpleNamespace(
                    hidden_size=4,
                    num_experts_per_tok=2,
                    moe_intermediate_size=8,
                    image_token_id=99,
                ),
                experts=SimpleNamespace(
                    should_fuse_routed_scaling_factor_in_topk=scale_in_topk,
                    moe_runner_config=SimpleNamespace(swiglu_limit=None),
                ),
                gate=MagicMock(
                    return_value=torch.zeros((3, 4)),
                    e_score_correction_bias=torch.tensor([4.0, 3.0, 0.0, 0.0]),
                    e_score_correction_bias_vl=torch.tensor([0.0, 0.0, 3.0, 4.0]),
                ),
                topk=TopK(
                    top_k=2,
                    layer_id=0,
                    scoring_func="sqrtsoftplus",
                    renormalize=True,
                    routed_scaling_factor=2.0,
                    apply_routed_scaling_factor_on_output=scale_in_topk,
                ),
                is_hash=False,
                num_fused_shared_experts=fused_shared,
                layer_id=0,
                routed_scaling_factor=2.0,
                routed_scaling_factor_fused_in_topk=scale_in_topk,
                mega_shared_l1_weights=None,
                mega_shared_l2_weights=None,
            )

    def test_shape_check_uses_pinned_fp8_fp4_alignment(self):
        # Packed SF groups need 128 elements, not a 16-byte token SF row.
        mega_moe.check_mega_moe_shapes(2048, 768, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(5120, 2304, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(512, 128, "fp8xfp4")
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 128"):
            mega_moe.check_mega_moe_shapes(2048, 736, "fp8xfp4")
        with self.assertRaisesRegex(ValueError, "hidden_size.*multiple of 512"):
            mega_moe.check_mega_moe_shapes(2016, 768, "fp8xfp4")
        with self.assertRaisesRegex(ValueError, "hidden_size.*multiple of 512"):
            mega_moe.check_mega_moe_shapes(256, 128, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(4096, 1536, "fp8xfp4")
        mega_moe.check_mega_moe_shapes(4096, 1024, "mxf4xmxf4")
        # 768 is a multiple of 256, so the NVFP4 (g16) rule accepts it.
        mega_moe.check_mega_moe_shapes(2048, 768, "nvfp4xnvfp4")
        with self.assertRaisesRegex(ValueError, "intermediate_size.*multiple of 256"):
            mega_moe.check_mega_moe_shapes(2048, 384, "nvfp4xnvfp4")

    def test_mxf4_l1_uses_packed_gate_up_interleave(self):
        source = torch.arange(32).reshape(1, 32)
        expected = torch.tensor(
            [
                0,
                2,
                4,
                6,
                8,
                10,
                12,
                14,
                16,
                18,
                20,
                22,
                24,
                26,
                28,
                30,
                1,
                3,
                5,
                7,
                9,
                11,
                13,
                15,
                17,
                19,
                21,
                23,
                25,
                27,
                29,
                31,
            ]
        ).reshape(1, 32)

        actual = mega_moe._interleave_mega_moe_gate_up(source, gran=16)

        torch.testing.assert_close(actual, expected)

    def test_draft_layers_keep_their_own_w4a4_choice(self):
        """Draft MegaMoE layers must not follow the target's MMA type once built.

        The draft forward runs outside draft_model_build_scope, so a layer that
        re-read the global flag would pair draft weights with the wrong kernel.
        """
        for target_flag, draft_flag, expected_target, expected_draft in (
            (True, False, "mxf4xmxf4", "fp8xfp4"),
            (True, None, "mxf4xmxf4", "mxf4xmxf4"),
            (False, True, "fp8xfp4", "mxf4xmxf4"),
            (False, None, "fp8xfp4", "fp8xfp4"),
        ):
            with self.subTest(
                enable_w4a4_mxfp4_megamoe=target_flag,
                speculative_enable_w4a4_mxfp4_megamoe=draft_flag,
            ):
                with get_context().override_server_args(
                    model_path="dummy",
                    enable_w4a4_mxfp4_megamoe=target_flag,
                    speculative_enable_w4a4_mxfp4_megamoe=draft_flag,
                ):
                    target = self._build_fused_moe()
                    with draft_model_build_scope():
                        draft = self._build_fused_moe()

                    self.assertEqual(
                        get_exec().moe.enable_w4a4_mxfp4_megamoe, target_flag
                    )
                    self.assertEqual(
                        mega_moe._mega_moe_mma_type(target), expected_target
                    )
                    self.assertEqual(mega_moe._mega_moe_mma_type(draft), expected_draft)

    def test_draft_build_scope_restores_w4a4_on_exception(self):
        """A failed draft build must not leave the target on the draft's MMA type."""
        with get_context().override_server_args(
            model_path="dummy",
            enable_w4a4_mxfp4_megamoe=False,
            speculative_enable_w4a4_mxfp4_megamoe=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "draft build failed"):
                with draft_model_build_scope():
                    self.assertTrue(get_exec().moe.enable_w4a4_mxfp4_megamoe)
                    raise RuntimeError("draft build failed")

            self.assertFalse(get_exec().moe.enable_w4a4_mxfp4_megamoe)
            target = self._build_fused_moe()
            self.assertEqual(mega_moe._mega_moe_mma_type(target), "fp8xfp4")

    def _build_fused_moe(self):
        method = UnquantizedFusedMoEMethod()
        with (
            patch.object(method, "create_weights"),
            patch.object(method, "create_moe_runner"),
            patch.object(
                fused_moe_layer_module,
                "create_moe_dispatcher",
                return_value=SimpleNamespace(),
            ),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            ),
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                tp_size=1,
                tp_rank=0,
            ),
        ):
            experts = fused_moe_layer_module.FusedMoE(
                num_experts=2,
                hidden_size=4,
                intermediate_size=8,
                layer_id=0,
                quant_method=method,
            )

        experts.w13_weight = torch.nn.Parameter(
            torch.zeros(0, dtype=torch.uint8), requires_grad=False
        )
        return experts

    def _get_test_buffer(self, group):
        with patch.dict(sys.modules, {"deep_gemm": self.deep_gemm}):
            return mega_moe._get_mega_moe_symm_buffer(
                group,
                num_experts=8,
                num_max_tokens_per_rank=64,
                num_topk=2,
                hidden=128,
                intermediate_hidden=256,
                mma_type="fp8xfp4",
            )


if __name__ == "__main__":
    unittest.main()
