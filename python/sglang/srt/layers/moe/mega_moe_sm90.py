# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""SM90 MegaMoE forward paths and expert-weight preparation."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional

import torch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.utils import _device_sm

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer


logger = logging.getLogger(__name__)

# Only the validated CP4 / global-32K prefill bucket uses the reuse path.
_MXFP4_REUSE_ROWS = 8192


class SM90MXFP4Workspace:
    """One runner-owned layer workspace, serialized by the routed forward stream."""

    def __init__(self, weight_pairs, *, num_ranks=1, active_experts=False):
        shapes = {
            tuple((*w.shape[:3], 32768) for w, _, _ in pair) for pair in weight_pairs
        }
        size = max(sum(math.prod(shape) for shape in pair) for pair in shapes)
        self.storage = torch.empty(
            size, dtype=torch.float8_e4m3fn, device=weight_pairs[0][0][0].device
        )
        self.views = {}
        self.active_expert_mask = None
        if active_experts:
            local_experts = weight_pairs[0][0][0].shape[0]
            if any(
                w.shape[0] != local_experts for pair in weight_pairs for w, _, _ in pair
            ):
                raise ValueError("Active-expert reuse requires equal expert counts")
            self.active_expert_mask = torch.empty(
                local_experts * num_ranks,
                dtype=torch.int32,
                device=self.storage.device,
            )
        for pair in shapes:
            first = math.prod(pair[0])
            self.views[pair] = (
                self.storage[:first].view(pair[0]),
                self.storage[first : first + math.prod(pair[1])].view(pair[1]),
            )

    def outputs(self, experts):
        shapes = tuple(
            (*weights[0].shape[:3], 32768)
            for weights in (experts.mega_l1_weights, experts.mega_l2_weights)
        )
        return self.views[shapes]


def allocate_sm90_mxfp4_workspace(model, experts, *, is_draft_worker):
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel

    if (
        not envs.SGLANG_OPT_DEEPGEMM_MXFP4_PREFILL_WEIGHT_REUSE.get()
        or is_draft_worker
        or get_disagg().disaggregation_mode != "prefill"
    ):
        return
    if getattr(model, "_mega_moe_mxfp4_workspace", None) is not None:
        return
    if (
        _device_sm != 90
        or get_parallel().attn_cp_size != 4
        or get_parallel().moe_ep_size != 4
        or envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
        != _MXFP4_REUSE_ROWS
    ):
        raise ValueError(
            "MXFP4 weight reuse requires SM90 CP4/EP4 prefill with an 8192-row buffer"
        )
    if get_exec().overlap.enable_two_batch_overlap:
        raise ValueError("MXFP4 weight reuse requires serialized forwards")
    if not experts or not all(
        getattr(layer, "_mega_moe_sm90_mxfp4_weights", False)
        and all(
            weights[0].ndim == 4
            for weights in (layer.mega_l1_weights, layer.mega_l2_weights)
        )
        for layer in experts
    ):
        raise ValueError("MXFP4 weight reuse requires tiled SM90 MegaMoE experts")
    import deep_gemm

    if not callable(getattr(deep_gemm, "expand_mxfp4_mega_moe_weights", None)):
        raise RuntimeError("DeepGEMM lacks the MXFP4 weight expansion API")
    active_experts = envs.SGLANG_OPT_DEEPGEMM_MXFP4_PREFILL_ACTIVE_EXPERTS.get()
    if active_experts and not callable(
        getattr(deep_gemm, "build_mxfp4_mega_moe_expert_mask", None)
    ):
        raise RuntimeError("DeepGEMM lacks the MXFP4 active-expert mask API")
    workspace = SM90MXFP4Workspace(
        [(layer.mega_l1_weights, layer.mega_l2_weights) for layer in experts],
        num_ranks=get_parallel().moe_ep_size,
        active_experts=active_experts,
    )
    if active_experts:
        # Compile outside capture. Full expansion below still touches the entire
        # shared workspace before KV sizing; it is not a persistent layer cache.
        deep_gemm.build_mxfp4_mega_moe_expert_mask(
            torch.zeros((1, 1), dtype=torch.int32, device=workspace.storage.device),
            workspace.active_expert_mask,
        )
    # Compile and touch the expansion output outside capture and before KV sizing.
    # Every forward still refreshes it; this is not a per-layer weight cache.
    warmed_shapes = set()
    for layer in experts:
        output = workspace.outputs(layer)
        shapes = tuple(t.shape for t in output)
        if shapes not in warmed_shapes:
            deep_gemm.expand_mxfp4_mega_moe_weights(
                layer.mega_l1_weights, layer.mega_l2_weights, output
            )
            warmed_shapes.add(shapes)
    model._mega_moe_mxfp4_workspace = workspace
    for layer in experts:
        layer._mega_moe_mxfp4_workspace = workspace
    logger.info(
        "MXFP4 prefill weight workspace resident before KV sizing: %.4f GiB, "
        "shared by %d layers; %d rows/rank; expansion=%s",
        workspace.storage.nbytes / (1 << 30),
        len(experts),
        _MXFP4_REUSE_ROWS,
        "active experts" if active_experts else "all experts",
    )


def should_reuse_sm90_mxfp4_weights(experts, num_tokens, forward_batch):
    if (
        getattr(experts, "_mega_moe_mxfp4_workspace", None) is None
        or num_tokens != _MXFP4_REUSE_ROWS
        or forward_batch is None
        or forward_batch.forward_mode != ForwardMode.EXTEND
    ):
        return False
    metadata = forward_batch.attn_cp_metadata
    # All ranks use this same CPU list; routing skew cannot split the dispatch.
    return (
        metadata is not None
        and metadata.per_rank_actual_token == [_MXFP4_REUSE_ROWS] * 4
    )


def is_sm90_mega_moe_available(experts) -> bool:
    if _device_sm != 90:
        return False
    try:
        import deep_gemm
    except ImportError:
        return False
    if getattr(experts, "_mega_moe_sm90_mxfp4_weights", False):
        return callable(getattr(deep_gemm, "fp8_mxfp4_mega_moe", None))
    return (
        hasattr(deep_gemm, "fp8_mega_moe")
        and hasattr(deep_gemm, "mega_moe_pre_dispatch_sm90")
        and getattr(experts, "_mega_moe_sm90_fp8_weights", False)
    )


def run_sm90_mega_routed(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    buf: SymmBuffer,
    num_tokens: int,
    *,
    hidden_size: int,
    activation_clamp: Optional[float] = None,
    routed_scaling_factor: float = 1.0,
    reuse_weights: bool = False,
) -> torch.Tensor:
    import deep_gemm

    deep_gemm.mega_moe_pre_dispatch_sm90(
        hidden_states,
        topk_ids,
        topk_weights,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        num_tokens=num_tokens,
        group_size=128,
        routed_scaling_factor=routed_scaling_factor,
    )

    y = torch.empty(
        (max(num_tokens, 1), hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    mxfp4 = getattr(experts, "_mega_moe_sm90_mxfp4_weights", False)
    run = deep_gemm.fp8_mxfp4_mega_moe if mxfp4 else deep_gemm.fp8_mega_moe
    kwargs = {}
    if reuse_weights:
        workspace = experts._mega_moe_mxfp4_workspace
        output = workspace.outputs(experts)
        expansion_kwargs = {}
        mask = workspace.active_expert_mask
        if mask is not None:
            # IDs already name physical experts, after any EPLB remapping.
            # All ranks enter under the same CP metadata guard and union on the
            # consumer's EP group, on the current routed stream.
            deep_gemm.build_mxfp4_mega_moe_expert_mask(topk_ids, mask)
            torch.distributed.all_reduce(
                mask, op=torch.distributed.ReduceOp.MAX, group=buf.group
            )
            expansion_kwargs = dict(
                active_mask=mask,
                expert_offset=(
                    torch.distributed.get_rank(buf.group)
                    * experts.mega_l1_weights[0].shape[0]
                ),
            )
        # Both expansion kernels and the consumer run on the current routed
        # stream. The caller joins it before the next layer may overwrite output.
        deep_gemm.expand_mxfp4_mega_moe_weights(
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            output,
            **expansion_kwargs,
        )
        kwargs["preexpanded_weights"] = output
    run(
        y,
        experts.mega_l1_weights,
        experts.mega_l2_weights,
        buf,
        recipe=(1, 1, 32) if mxfp4 else (128, 128, 128),
        activation="swiglu",
        activation_clamp=activation_clamp,
        fast_math=True,
        **kwargs,
    )
    y = y[:num_tokens]

    return y


def build_sm90_mxfp4_mega_moe_experts_weights(experts) -> None:
    """Prepare tiled MXFP4 experts without retaining dense weights."""
    if getattr(experts, "_mega_moe_weights_built", False):
        return
    from deep_gemm import transform_weights_for_fp8_mxfp4_fused_mega_moe_sm90

    # The transform is independent per expert. Bound its temporary integer
    # tensors rather than preprocessing every local expert at once.
    chunks = [
        transform_weights_for_fp8_mxfp4_fused_mega_moe_sm90(
            (w13, sf13), (w2, sf2), layout="tiled"
        )
        for w13, sf13, w2, sf2 in zip(
            experts.w13_weight_packed.data.split(16),
            experts.w13_weight_scale.data.split(16),
            experts.w2_weight_packed.data.split(16),
            experts.w2_weight_scale.data.split(16),
        )
    ]
    for projection, prefix in enumerate(("w13", "w2")):
        weights = []
        for component, suffix in enumerate(
            ("weight", "weight_scale", "weight_scale_2")
        ):
            tensor = torch.cat([chunk[projection][component] for chunk in chunks])
            parameter = torch.nn.Parameter(tensor, requires_grad=False)
            setattr(experts, f"{prefix}_{suffix}", parameter)
            weights.append(parameter)
        setattr(experts, f"mega_l{projection + 1}_weights", tuple(weights))
        delattr(experts, f"{prefix}_weight_packed")
    experts._mega_moe_sm90_mxfp4_weights = True
    # Preprocessed weights have no standard-dispatch fallback.
    experts._mega_moe_weights_localized = True
    experts._mega_moe_weights_built = True


def _interleave_l1_weight_only(weight: torch.Tensor, gran: int = 8) -> torch.Tensor:
    num_groups, n, *rest = weight.shape
    half = n // 2
    gate = weight[:, :half].reshape(num_groups, half // gran, gran, *rest)
    up = weight[:, half:].reshape(num_groups, half // gran, gran, *rest)
    return torch.stack([gate, up], dim=2).reshape(num_groups, n, *rest)


def build_sm90_mega_moe_experts_weights(experts) -> None:
    if getattr(experts, "_mega_moe_weights_built", False):
        return

    w13 = experts.w13_weight.data
    w13_sf_fp32 = experts.w13_weight_scale_inv.data
    w2 = experts.w2_weight.data
    w2_sf_fp32 = experts.w2_weight_scale_inv.data

    assert w13.dtype == torch.float8_e4m3fn
    assert w2.dtype == torch.float8_e4m3fn

    num_groups, n1, k1 = w13.shape
    _, n2, k2 = w2.shape
    scale_group_mn, scale_group_k = 128, 128

    assert k1 % scale_group_k == 0 and k2 % scale_group_k == 0, (
        f"invalid SM90 mega-moe K/group_size: k1={k1}, k2={k2}, group_k={scale_group_k}"
    )
    expected_n_groups_1 = (n1 + scale_group_mn - 1) // scale_group_mn
    expected_n_groups_2 = (n2 + scale_group_mn - 1) // scale_group_mn
    expected_k_groups_1 = k1 // scale_group_k
    expected_k_groups_2 = k2 // scale_group_k
    assert w13_sf_fp32.shape[1] == expected_n_groups_1, (
        f"w13 scale N groups mismatch: got {w13_sf_fp32.shape[1]}, "
        f"expected {expected_n_groups_1} (n1={n1}, group_mn={scale_group_mn})"
    )
    assert w2_sf_fp32.shape[1] == expected_n_groups_2, (
        f"w2 scale N groups mismatch: got {w2_sf_fp32.shape[1]}, "
        f"expected {expected_n_groups_2} (n2={n2}, group_mn={scale_group_mn})"
    )
    assert w13_sf_fp32.shape[2] == expected_k_groups_1, (
        f"w13 scale K groups mismatch: got {w13_sf_fp32.shape[2]}, "
        f"expected {expected_k_groups_1} (k1={k1}, group_k={scale_group_k})"
    )
    assert w2_sf_fp32.shape[2] == expected_k_groups_2, (
        f"w2 scale K groups mismatch: got {w2_sf_fp32.shape[2]}, "
        f"expected {expected_k_groups_2} (k2={k2}, group_k={scale_group_k})"
    )

    w13_interleaved = _interleave_l1_weight_only(w13)
    experts.w13_weight.data = w13_interleaved
    experts.mega_l1_weights = (
        experts.w13_weight.data,
        experts.w13_weight_scale_inv.data,
    )
    experts.mega_l2_weights = (
        experts.w2_weight.data,
        experts.w2_weight_scale_inv.data,
    )

    experts._mega_moe_sm90_fp8_weights = True
    experts._mega_moe_weights_built = True
