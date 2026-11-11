"""Four-rank CP transport: global quantization semantics, projection and Graphs."""

import gc
import os
import subprocess
import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="nightly", runner_config="4-gpu-h100")


def test_kda_fp8_transport():
    if torch.cuda.device_count() < 4:
        pytest.skip("requires four CUDA GPUs")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc-per-node=4",
            __file__,
        ],
        env=os.environ | {"OMP_NUM_THREADS": "1"},
        check=True,
        timeout=300,
    )


def _exact(actual, expected):
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _worker():
    from sglang.kernels.ops.attention.cp_reorder import cp_reorder
    from sglang.kernels.ops.quantization.per_token_quant_fp8 import per_token_quant_fp8
    from sglang.srt.distributed import parallel_state as ps
    from sglang.srt.environ import envs
    from sglang.srt.layers.cp import kda_fp8_transport as transport
    from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
    from sglang.srt.models import glm5_next as model
    from sglang.srt.runtime_context import get_parallel

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    ps._WORLD = world = ps.init_world_group(list(range(4)), rank, "nccl")
    group = ps.init_model_parallel_group(
        [list(range(4))],
        rank,
        "nccl",
        use_pynccl=True,
        use_custom_allreduce=False,
        use_torch_symm_mem_allreduce=False,
        group_name="kda-fp8-test",
    )
    get_parallel().override_permanently(
        world_group=world,
        attn_cp_group=group,
        attn_cp_size=4,
        tp_size=4,
        enable_prefill_cp=True,
        enable_cp_tp_group_sharing=True,
        cp_strategy="interleave",
        attn_dp_size=1,
    )
    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(42 + rank)
    threshold = torch.cuda.get_device_properties(rank).multi_processor_count * 16
    cases = [
        (7, 512),
        (9, 516),
        (threshold - 1, 512),
        (threshold, 512),
        (32594, 4096),
        (32768, 4096),
    ]
    for live, width in cases:
        local_rows = (live + 3) // 4
        shard = torch.randn((local_rows, width), dtype=torch.bfloat16, device="cuda")
        # Keep physical padding nonzero so clearing it would fail the oracle.
        ids = rank + torch.arange(local_rows, device="cuda") * 4
        shard[ids >= live] = 96
        if rank == 0:
            shard[0].zero_()
        gathered = shard.new_empty((local_rows * 4, width))
        method = object.__new__(model._KdaFp8LinearMethod)
        method._dynamic_per_token = method._in_tree_platform = True
        n = 6416 if width == 4096 else 256
        layer = SimpleNamespace(
            quant_method=method,
            weight=torch.randn((n, width), device="cuda").to(torch.float8_e4m3fn).t(),
            weight_scale=torch.ones((1, n), device="cuda"),
            output_size_per_partition=n - 1,
            bias=None,
        )
        metadata = InterleaveContextParallelMetadata(total_seq_lens=live)
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_context_parallel_extend=lambda: True),
            attn_cp_metadata=metadata,
        )
        for rows in sorted({live, local_rows * 4}):
            metadata.graph_num_tokens = rows if rows != live else None

            def reference(gathered=gathered, shard=shard, rows=rows):
                group.all_gather_into_tensor(gathered, shard)
                ordered = cp_reorder(gathered, 4, rows)
                q = torch.empty_like(ordered, dtype=torch.float8_e4m3fn)
                scale = torch.empty((rows, 1), device="cuda")
                per_token_quant_fp8(ordered, q, scale)
                return q, scale, ordered

            q, scale, ordered = reference()
            actual = transport.cp_kda_fp8_all_gather(shard, 4, rows)
            _exact(actual[0], q)
            _exact(actual[1], scale)
            # K must be 16-aligned for the original projection's dynamic path.
            if width % 16 == 0:
                expected = method.apply(layer, ordered)
                projected = model._try_kda_cp_fp8_projection(shard, layer, batch)
                _exact(projected, expected)
                assert projected.shape == (rows, n - 1)
            for _ in range(3):
                transport.cp_kda_fp8_all_gather(shard, 4, rows)
            torch.cuda.synchronize()
            dist.barrier(group=world.cpu_group)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = transport.cp_kda_fp8_all_gather(shard, 4, rows)
            for _ in range(2):
                shard.add_(0.5)
                q, scale, _ = reference()
                graph.replay()
                _exact(actual[0], q)
                _exact(actual[1], scale)
            graph.reset()
            if live == 7:
                compiled = torch.compile(
                    transport.cp_kda_fp8_all_gather, backend="eager", fullgraph=True
                )
                actual = compiled(shard, 4, rows)
                q, scale, _ = reference()
                _exact(actual[0], q)
                _exact(actual[1], scale)
                del compiled
            if rank == 0:
                print(f"PASS CP4 live={live} output={rows} width={width}", flush=True)
        # Fallback must not issue an FP8 collective before returning None.
        with patch.object(
            transport,
            "cp_kda_fp8_all_gather",
            side_effect=AssertionError("unexpected collective"),
        ):
            metadata.gather_index = torch.arange(1, device="cuda")
            assert model._try_kda_cp_fp8_projection(shard, layer, batch) is None
            metadata.gather_index = None
            method._dynamic_per_token = False
            assert model._try_kda_cp_fp8_projection(shard, layer, batch) is None
            method._dynamic_per_token = True
            layer.quant_method = object()
            assert model._try_kda_cp_fp8_projection(shard, layer, batch) is None
        del layer, shard, gathered, actual, q, scale, ordered, reference
        gc.collect()
        torch.cuda.empty_cache()
    with envs.SGLANG_CP_KDA_ASYNC_TP.override(False):
        with envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override(
            "qkv_proj,f_a_proj,g_a_proj"
        ):
            assert model._kda_cp_gathers_input()
        with envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override("o_proj"):
            assert not model._kda_cp_gathers_input()
    dist.barrier(group=world.cpu_group)
    dist.destroy_process_group()


@pytest.mark.parametrize("path", ["fp8", "async_bf16", "gather_bf16"])
def test_kda_cp_projection_routes_each_gather_and_reorder_once(path):
    from sglang.srt.layers.cp import interleave
    from sglang.srt.models import glm5_next as model

    shard = torch.zeros((2, 4), dtype=torch.bfloat16)
    gathered = torch.ones((8, 4), dtype=torch.bfloat16)
    ordered = torch.ones((7, 4), dtype=torch.bfloat16)
    rank_projection = torch.ones((8, 10), dtype=torch.bfloat16)
    sequence_projection = torch.ones((7, 10), dtype=torch.bfloat16)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_idle=lambda: False, is_context_parallel_extend=lambda: True
        ),
        logical_forward_mode=SimpleNamespace(is_decode=lambda: False),
        attn_cp_metadata=interleave.InterleaveContextParallelMetadata(total_seq_lens=7),
    )
    fused = Mock(
        return_value=(
            torch.zeros(7, 6),
            torch.zeros(7, 1),
            torch.zeros(7, 1),
            torch.zeros(7, 2),
        )
    )
    layer = SimpleNamespace(
        do_fuse_qkvbfg=True,
        fused_qkvbfg_a_proj=object(),
        head_dim=2,
        forward_qkvbfg_fused=fused,
        attn=lambda *args, **kwargs: torch.zeros(1, 7, 1, 2),
        o_norm=lambda states, gate: states,
        o_proj=lambda states: (states, None),
    )
    with (
        patch.object(model, "_kda_cp_gathers_input", return_value=True),
        patch.object(
            model, "get_parallel", return_value=SimpleNamespace(attn_cp_size=4)
        ),
        patch.object(
            model,
            "_try_kda_cp_fp8_projection",
            return_value=sequence_projection if path == "fp8" else None,
        ) as fp8,
        patch.object(
            model,
            "try_kda_cp_async_projection",
            return_value=rank_projection if path == "async_bf16" else None,
        ) as async_projection,
        patch.object(
            interleave, "attn_cp_interleave_gather", return_value=gathered
        ) as gather,
        patch.object(
            interleave,
            "cp_interleave_to_sequence_order",
            return_value=sequence_projection if path == "async_bf16" else ordered,
        ) as reorder,
        patch.object(
            interleave,
            "cp_sequence_to_interleave_order",
            side_effect=lambda states, *args: states,
        ),
    ):
        model.Glm5NextLinearAttention.forward(layer, shard, batch)
        fp8.assert_called_once()
        if path == "fp8":
            async_projection.assert_not_called()
            gather.assert_not_called()
            reorder.assert_not_called()
        elif path == "async_bf16":
            async_projection.assert_called_once()
            gather.assert_not_called()
            reorder.assert_called_once_with(rank_projection, batch)
        else:
            async_projection.assert_called_once()
            gather.assert_called_once_with(shard)
            reorder.assert_called_once_with(gathered, batch)
        projected = None if path == "gather_bf16" else sequence_projection
        hidden = gathered if path == "gather_bf16" else shard
        if path == "gather_bf16":
            hidden = ordered
        fused.assert_called_once_with(hidden, batch, projected_states=projected)


if __name__ == "__main__":
    if "LOCAL_RANK" in os.environ:
        _worker()
    else:
        sys.exit(pytest.main([__file__, "-v", "-s"]))
