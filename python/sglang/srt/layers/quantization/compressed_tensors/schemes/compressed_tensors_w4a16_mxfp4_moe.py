# Adapted from https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.moe import (
    MoeRunner,
    MoeRunnerBackend,
    MoeRunnerConfig,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_scheme import (
    CompressedTensorsMoEScheme,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import get_exec, get_platform

logger = logging.getLogger(__name__)

__all__ = ["CompressedTensorsW4A16Mxfp4MoE"]

MXFP4_GROUP_SIZE = 32

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )


class CompressedTensorsW4A16Mxfp4MoE(CompressedTensorsMoEScheme):
    """Split-expert MXFP4 MoE with BF16 activations by default.

    FlashInfer SM90 and DeepGEMM SM90 MegaMoE optionally quantize activations
    to FP8 at runtime; the checkpoint loading contract remains unchanged.

    Serves a compressed-tensors ``mxfp4-pack-quantized`` checkpoint whose experts
    are stored **split per expert** (``experts.{e}.{gate,up,down}_proj.*``), which
    is a different layout from the fused GPT-OSS mxfp4 that ``Mxfp4MoEMethod``
    and ``Mxfp4MarlinMoEMethod`` handle -- those register ``w13/w2_weight``, so a
    split-expert checkpoint dies on ``KeyError: ...experts.w2_weight_packed``.

    Serves mxfp4a16 (no ``input_activations``) and mxfp4 w4a4, whose activation
    quantization is dropped; runtime activation precision comes from the runner.
    A w4a4 checkpoint still ships input global scales. Register them for the
    split-expert loader, then drop them after loading.

    Unlike NVFP4 there is no ``weight_global_scale``: MXFP4's E8M0 scales are
    absolute powers of two, so no outer scale is stored and none is passed to the
    runner. That also means the compressed-tensors reciprocal convention (CT
    stores 1/scale where Marlin wants the scale) does not arise here.

    The loader stages w13 in the checkpoint's native [w1; w3] order.
    Marlin consumes this order; FlashInfer swaps halves after loading.
    _load_w13 reads load_up_proj_weight_first off layer.quant_method rather
    than off the scheme, so that order comes from the flag's default and
    must not be overridden here.
    """

    # Both runners combine already-weighted routes without an output scale.
    fuse_routed_scaling_factor_in_topk = True

    def __init__(self, has_input_global_scale: bool = False):
        # Whether FP4 activation scales must be loaded for checkpoint compatibility.
        self.has_input_global_scale = has_input_global_scale
        self._use_sm90_humming = False
        self._use_sm90_megamoe = False
        self.group_size = MXFP4_GROUP_SIZE

    @classmethod
    def get_min_capability(cls) -> int:
        # FP4 Marlin is weight-only and needs no FP4 tensor cores.
        return 80

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        layer.params_dtype = params_dtype
        layer.intermediate_size_per_partition = intermediate_size_per_partition
        layer.hidden_size = hidden_size

        # Gated experts fuse gate and up into w13; non-gated experts have only up.
        # prepare_moe_mxfp4_layer_for_marlin repacks the same number of shards.
        w13_num_shards = 2 if layer.moe_runner_config.is_gated else 1

        # Two fp4 items are packed per byte along the input dimension.
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                hidden_size // 2,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_packed", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_packed", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        group_attrs = dict(extra_weight_attrs)
        group_attrs["quant_method"] = FusedMoeWeightScaleSupported.GROUP.value

        # E8M0 exponents arrive as raw uint8 bytes with no float8 dtype attached;
        # _normalize_scale_tensor reinterprets them rather than converting.
        w13_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_num_shards * intermediate_size_per_partition,
                hidden_size // self.group_size,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, group_attrs)

        w2_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.group_size,
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, group_attrs)

        if self.has_input_global_scale:
            tensor_attrs = dict(extra_weight_attrs)
            tensor_attrs["quant_method"] = FusedMoeWeightScaleSupported.TENSOR.value

            w13_input_global_scale = torch.nn.Parameter(
                torch.empty(num_experts, w13_num_shards, dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter("w13_input_global_scale", w13_input_global_scale)
            set_weight_attrs(w13_input_global_scale, tensor_attrs)

            w2_input_global_scale = torch.nn.Parameter(
                torch.empty(num_experts, dtype=torch.float32), requires_grad=False
            )
            layer.register_parameter("w2_input_global_scale", w2_input_global_scale)
            set_weight_attrs(w2_input_global_scale, tensor_attrs)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self._use_sm90_megamoe = get_moe_runner_backend().is_deep_gemm()
        if self._use_sm90_megamoe:
            runtime = get_exec().moe
            if not (
                get_platform().is_sm90
                and get_moe_a2a_backend().is_megamoe()
                and layer.moe_tp_size == 1
                and layer.params_dtype == torch.bfloat16
                and moe_runner_config.activation == "silu"
                and moe_runner_config.is_gated
                and not moe_runner_config.apply_router_weight_on_input
                and not moe_runner_config.no_combine
                and not layer.num_fused_shared_experts
                and not runtime.enable_w4a4_mxfp4_megamoe
            ):
                raise ValueError(
                    "DeepGEMM MXFP4 requires SM90, --moe-a2a-backend megamoe, "
                    "MoE TP1, BF16 input, gated SiLU with output routing weights, "
                    "and separate shared experts; W4A4 is not supported."
                )
            hidden = layer.hidden_size
            if (
                hidden % 512
                or (hidden > 8192 and hidden % 1024)
                or layer.intermediate_size_per_partition % 256
            ):
                raise ValueError(
                    "SM90 MXFP4 MegaMoE requires hidden % 512 == 0 "
                    "(hidden % 1024 == 0 above 8192) and intermediate % 256 == 0."
                )
            import deep_gemm

            if not all(
                callable(getattr(deep_gemm, name, None))
                for name in (
                    "fp8_mxfp4_mega_moe",
                    "transform_weights_for_fp8_mxfp4_mega_moe_sm90",
                )
            ):
                raise ValueError(
                    "SM90 MXFP4 MegaMoE requires the updated DeepGEMM SM90 MXFP4 APIs."
                )
            # Routing, dispatch and combine belong to the model-level MegaMoE path.
            self.runner = None
            logger.info_once("Using DeepGEMM SM90 MXFP4 W4A8 MegaMoE (packed experts).")
            return
        backend = MoeRunnerBackend.MARLIN
        if get_moe_runner_backend().is_flashinfer_mxfp4():
            if not get_platform().is_sm90:
                raise ValueError("Split-expert FlashInfer MXFP4 MoE requires SM90.")
            self._use_sm90_humming = (
                get_exec().moe.flashinfer_mxfp4_moe_precision == "fp8"
            )
            if (
                layer.params_dtype != torch.bfloat16
                or moe_runner_config.activation != "silu"
                or not moe_runner_config.is_gated
                or moe_runner_config.apply_router_weight_on_input
                or moe_runner_config.no_combine
            ):
                raise ValueError(
                    "FlashInfer MXFP4 requires BF16 input, gated SiLU experts "
                    "with output routing weights and combine enabled."
                )
            if (
                layer.hidden_size % 128 != 0
                or layer.intermediate_size_per_partition % 128 != 0
            ):
                raise ValueError("FlashInfer MXFP4 requires dimensions aligned to 128.")
            # Register the fused function before MoeRunner resolves it.
            import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass  # noqa: F401

            logger.info_once(
                "Using FlashInfer SM90 MXFP4 MoE (%s).",
                "W4A8" if self._use_sm90_humming else "W4A16",
            )
            backend = MoeRunnerBackend.FLASHINFER_MXFP4
        self.runner = MoeRunner(backend, moe_runner_config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            prepare_moe_mxfp4_layer_for_marlin,
        )

        # Checkpoint FP4 activation scales are unused by these runtime paths.
        if self.has_input_global_scale:
            delattr(layer, "w13_input_global_scale")
            delattr(layer, "w2_input_global_scale")

        if self._use_sm90_megamoe:
            from sglang.srt.layers.moe.mega_moe_sm90 import (
                build_sm90_mxfp4_mega_moe_experts_weights,
            )

            build_sm90_mxfp4_mega_moe_experts_weights(layer)
            return
        if self.runner.runner_backend.is_flashinfer_mxfp4():
            self._process_weights_for_flashinfer(layer)
            return

        # prepare_moe_mxfp4_layer_for_marlin reads `w13/w2_weight`;
        # compressed-tensors uses the `_packed` names.
        layer.w13_weight = torch.nn.Parameter(
            layer.w13_weight_packed.data, requires_grad=False
        )
        delattr(layer, "w13_weight_packed")
        layer.w2_weight = torch.nn.Parameter(
            layer.w2_weight_packed.data, requires_grad=False
        )
        delattr(layer, "w2_weight_packed")

        # The helper derives its working dtype from `orig_dtype`, falling back to
        # the bias dtype and then bfloat16. A compressed-tensors checkpoint has
        # no bias, so state the activation dtype explicitly rather than relying
        # on that fallback.
        layer.orig_dtype = layer.params_dtype

        # check_moe_marlin_supports_layer is deliberately not called: it tests
        # group_size against the GPTQ/AWQ set and reports on the int4 zero-point
        # parameters this layout does not have. The helper below asserts the
        # group size itself; validate shapes explicitly.
        if layer.hidden_size % 128 != 0:
            raise ValueError(
                f"MXFP4 Marlin MoE requires hidden_size % 128 == 0, got "
                f"{layer.hidden_size}."
            )
        if layer.intermediate_size_per_partition % 64 != 0:
            raise ValueError(
                "MXFP4 Marlin MoE requires intermediate_size_per_partition % 64 "
                f"== 0, got {layer.intermediate_size_per_partition}."
            )

        prepare_moe_mxfp4_layer_for_marlin(layer)

    def _process_weights_for_flashinfer(self, layer: torch.nn.Module) -> None:
        from flashinfer.fused_moe import (
            interleave_moe_scales_for_sm90_mixed_gemm,
            interleave_moe_weights_for_sm90_mixed_gemm,
        )

        from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
            materialize_swiglu_params_for_cutlass,
        )

        # Keep the checkpoint loader's [gate; up] order; CUTLASS expects [up; gate].
        for name in ("w13_weight_packed", "w13_weight_scale"):
            gate, up = getattr(layer, name).data.chunk(2, dim=1)
            setattr(
                layer, name, torch.nn.Parameter(torch.cat((up, gate), dim=1), False)
            )
        for prefix in ("w13", "w2"):
            packed_name = f"{prefix}_weight_packed"
            packed = getattr(layer, packed_name).data
            raw_scale = getattr(layer, f"{prefix}_weight_scale").data
            if self._use_sm90_humming:
                from flashinfer.fused_moe import (
                    preprocess_moe_weights_for_sm90_mixed_gemm_humming,
                )

                # The transform is independent per expert. Bound FlashInfer's
                # integer scratch instead of materializing it for all experts.
                chunks = [
                    preprocess_moe_weights_for_sm90_mixed_gemm_humming(w, sf)
                    for w, sf in zip(packed.split(16), raw_scale.split(16))
                ]
                weight, scale, residual = (
                    torch.cat(parts, dim=0) for parts in zip(*chunks)
                )
                del chunks
                # Match Mxfp4MoEMethod: the epilogue applies the FP4-to-FP8
                # exponent-bias compensation, in local expert order.
                setattr(
                    layer,
                    f"{prefix}_humming_residual_scale",
                    torch.nn.Parameter((residual * 64.0).contiguous(), False),
                )
            else:
                weight = interleave_moe_weights_for_sm90_mixed_gemm(packed, "fp4")
                scale = interleave_moe_scales_for_sm90_mixed_gemm(
                    raw_scale, group_size=self.group_size
                )
            setattr(layer, f"{prefix}_weight", torch.nn.Parameter(weight, False))
            setattr(layer, f"{prefix}_weight_scale", torch.nn.Parameter(scale, False))
            delattr(layer, packed_name)
        if self._use_sm90_humming:
            layer.humming_fc2_act_scale = torch.nn.Parameter(
                torch.ones((), dtype=torch.float32, device=layer.w2_weight.device),
                False,
            )
        self._swiglu_params = materialize_swiglu_params_for_cutlass(
            self.moe_runner_config,
            layer.w13_weight.shape[0],
            layer.w13_weight.device,
        )

    def get_moe_runner_backend(self, layer):
        if self._use_sm90_megamoe:
            return MoeRunnerBackend.DEEP_GEMM
        return super().get_moe_runner_backend(layer)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if self._use_sm90_megamoe:
            raise RuntimeError(
                "SM90 MXFP4 MegaMoE requires the model-level forward path."
            )
        if self.runner.runner_backend.is_flashinfer_mxfp4():
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                FlashInferCutlassMxfp4MoeQuantInfo,
            )

            alpha, beta, limit = self._swiglu_params
            return self.runner.run(
                dispatch_output,
                FlashInferCutlassMxfp4MoeQuantInfo(
                    w13_weight=layer.w13_weight,
                    w2_weight=layer.w2_weight,
                    w13_weight_scale=layer.w13_weight_scale,
                    w2_weight_scale=layer.w2_weight_scale,
                    w13_humming_residual_scale=getattr(
                        layer, "w13_humming_residual_scale", None
                    ),
                    w2_humming_residual_scale=getattr(
                        layer, "w2_humming_residual_scale", None
                    ),
                    humming_fc2_act_scale=getattr(layer, "humming_fc2_act_scale", None),
                    swiglu_alpha=alpha,
                    swiglu_beta=beta,
                    swiglu_limit=limit,
                    use_swiglu_step=(
                        self.moe_runner_config.gemm1_clamp_limit is not None
                        and self.moe_runner_config.gemm1_alpha is None
                    ),
                ),
            )
        from sglang.srt.layers.quantization.mxfp4_marlin_moe import (
            build_marlin_moe_quant_info,
        )

        # MXFP4 passes no global scales; build_marlin_moe_quant_info leaves them
        # None, which is what the fused mxfp4 Marlin path does too.
        return self.runner.run(dispatch_output, build_marlin_moe_quant_info(layer))
