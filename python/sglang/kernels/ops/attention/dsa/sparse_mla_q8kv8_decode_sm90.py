"""SM90 sparse MLA Q8KV8 decode/verify over raw NoPE FP8 KV."""

import torch

from sglang.kernels.ops.attention.metadata import q8kv8_topk_length_from_indices
from sglang.kernels.ops.attention.mla_qk_prep import concat_and_cast_q_fp8_pad
from sglang.kernels.ops.attention.sparse_mla_q8kv8_prefill_sm90 import (
    sparse_mla_q8kv8_prefill_fwd,
)


class SparseMLAQ8KV8Decode:
    """Reuse stream-local workspaces while retaining buffers used by CUDA graphs.

    The returned output is a workspace view; consume it before another call
    reuses that workspace. Indices address physical rows of the raw KV pool.
    """

    def __init__(self) -> None:
        # Keep older allocations alive when growing: captured graphs may still
        # reference them. A stream's graphs reuse the first adequate workspace.
        self._workspaces = {}

    def __call__(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        sm_scale: float,
    ) -> torch.Tensor:
        if q.ndim != 3 or q.shape[-1] != 512:
            raise ValueError("Q8KV8 decode requires [tokens, heads, 512] queries")
        if not q.is_cuda or q.stride(-1) != 1:
            raise ValueError(
                "Q8KV8 decode requires CUDA queries with unit last-dimension stride"
            )
        num_tokens, num_heads, _ = q.shape
        if num_heads < 1 or num_heads > 128 or num_heads & (num_heads - 1):
            raise ValueError("Q8KV8 decode requires power-of-two heads up to 128")
        if (
            kv_cache.ndim != 3
            or kv_cache.shape[1:] != (1, 512)
            or kv_cache.dtype != torch.float8_e4m3fn
            or not kv_cache.is_contiguous()
        ):
            raise ValueError("Q8KV8 decode requires contiguous raw FP8 NoPE KV")
        if (
            indices.ndim != 2
            or indices.shape[0] != num_tokens
            or indices.shape[1] == 0
            or indices.dtype != torch.int32
            or not (q.device == kv_cache.device == indices.device)
        ):
            raise ValueError("Q8KV8 decode requires matching int32 physical indices")
        if num_tokens == 0:
            return q.new_empty((0, num_heads, 512), dtype=torch.bfloat16)

        topk = indices.shape[1]
        padded_topk = (topk + 127) // 128 * 128
        padded_num_heads = max(64, num_heads)
        stream_id = torch.cuda.current_stream(q.device).cuda_stream
        workspace_key = (q.device, stream_id, num_heads, padded_topk)
        workspaces = self._workspaces.setdefault(workspace_key, [])
        workspace = next(
            (
                entry
                for entry in reversed(workspaces)
                if entry[0].shape[0] >= num_tokens
            ),
            None,
        )
        if workspace is None:
            # Geometric growth bounds retained capacity while keeping pointers
            # used by previously captured graphs alive.
            capacity = 1 << (num_tokens - 1).bit_length()
            workspace = (
                torch.zeros(
                    (capacity, padded_num_heads, 512),
                    device=q.device,
                    dtype=torch.float8_e4m3fn,
                ),
                torch.empty(
                    (capacity, padded_topk), device=q.device, dtype=torch.int32
                ),
                torch.empty(
                    (capacity, padded_num_heads, 512),
                    device=q.device,
                    dtype=torch.bfloat16,
                ),
                torch.empty(
                    (capacity, padded_num_heads), device=q.device, dtype=torch.float32
                ),
                torch.empty(
                    (capacity, padded_num_heads), device=q.device, dtype=torch.float32
                ),
                torch.ones(1, device=q.device, dtype=torch.float32),
            )
            workspaces.append(workspace)
        q_fp8_buffer, indices_buffer, output_buffer, max_logits, lse, unit_scale = (
            workspace
        )
        q_fp8 = q_fp8_buffer[:num_tokens]
        concat_and_cast_q_fp8_pad(q_fp8, q, q[..., :0], num_heads)
        padded_indices = indices_buffer[:num_tokens]
        # Reset all padding on every call, including a shrink within the same
        # aligned width. Never copy or gather the KV pool.
        padded_indices.fill_(-1)
        padded_indices[:, :topk].copy_(indices)
        topk_length = q8kv8_topk_length_from_indices(padded_indices)
        output, _, _ = sparse_mla_q8kv8_prefill_fwd(
            q=q_fp8,
            kv=kv_cache,
            indices=padded_indices.unsqueeze(1),
            sm_scale=sm_scale,
            q_scale=unit_scale,
            kv_scale=unit_scale,
            topk_length=topk_length,
            out=output_buffer[:num_tokens],
            max_logits=max_logits[:num_tokens],
            lse=lse[:num_tokens],
        )
        return output[:, :num_heads, :]
