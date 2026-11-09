"""Raw KV Q8 decode: tails, padding and stream/graph buffer ownership."""

import pytest
import torch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=100, stage="base-b-kernel-unit", runner_config="1-gpu-large")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="Q8 decode requires SM90",
)


def _make_case(rows=5, width=2051):
    q = torch.zeros(rows, 16, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.zeros(4096, 1, 512, device="cuda", dtype=torch.float8_e4m3fn)
    kv[3000:3003].fill_(16)
    ids = torch.full((rows, width), -1, device="cuda", dtype=torch.int32)
    for row in range(min(4, rows)):
        ids[row, :4] = torch.arange(4, device="cuda")
        ids[row, 2048 : 2048 + row] = 3000 + torch.arange(row, device="cuda")
    return q, kv, ids


def test_analytic_kpool_tails_and_all_pad():
    from sglang.kernels.ops.attention.dsa.sparse_mla_q8kv8_decode_sm90 import (
        SparseMLAQ8KV8Decode,
    )

    q, kv, ids = _make_case()
    before = kv.view(torch.uint8).clone()
    out = SparseMLAQ8KV8Decode()(q, kv, ids, 0.0625)
    expected = torch.stack(
        [torch.full((16, 512), 16 * t / (4 + t), device="cuda") for t in range(4)]
        + [torch.zeros(16, 512, device="cuda")]
    )
    torch.testing.assert_close(out.float(), expected, rtol=0.01, atol=0.01)
    assert torch.equal(before, kv.view(torch.uint8))


def test_short_queries_against_fp32_reference():
    from sglang.kernels.ops.attention.dsa.sparse_mla_q8kv8_decode_sm90 import (
        SparseMLAQ8KV8Decode,
    )

    torch.manual_seed(42)
    counts = (1, 4, 16, 32, 64, 256, 2048)
    q = torch.randn(7, 16, 512, device="cuda", dtype=torch.bfloat16) * 0.05
    kv = (torch.randn(4096, 1, 512, device="cuda") * 0.05).to(torch.float8_e4m3fn)
    ids = torch.full((7, 2051), -1, device="cuda", dtype=torch.int32)
    for row, count in enumerate(counts):
        ids[row, :count] = torch.arange(count, device="cuda")
    actual = SparseMLAQ8KV8Decode()(q, kv, ids, 0.0625)
    for row, count in enumerate(counts):
        keys = kv[:count, 0].float()
        scores = q[row].to(torch.float8_e4m3fn).float() @ keys.T * 0.0625
        expected = torch.softmax(scores, dim=-1) @ keys
        torch.testing.assert_close(actual[row].float(), expected, atol=0.002, rtol=0.08)


def test_graph_survives_growth_and_width_shrink():
    from sglang.kernels.ops.attention.dsa.sparse_mla_q8kv8_decode_sm90 import (
        SparseMLAQ8KV8Decode,
    )

    decode = SparseMLAQ8KV8Decode()
    q, kv, ids = _make_case()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        eager_output = decode(q, kv, ids, 0.0625)
        expected = eager_output.clone()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = decode(q, kv, ids, 0.0625)
        graph.replay()
        torch.testing.assert_close(captured, expected)

        # Reuse the captured stream's capacity for small batch-size increases.
        for rows in (6, 7, 8):
            other_q, _, other_ids = _make_case(rows)
            reused = decode(other_q, kv, other_ids, 0.0625)
            assert reused.data_ptr() == captured.data_ptr()

        # Force a new allocation in that same stream and top-k buffer bucket.
        other_q, _, other_ids = _make_case(1056, 2100)
        grown = decode(other_q, kv, other_ids, 0.0625)
        assert grown.data_ptr() != captured.data_ptr()

        # Shrinking must clear stale tail entries in the reused larger buffer.
        other_q, _, other_ids = _make_case(2, 2050)
        actual = decode(other_q, kv, other_ids, 0.0625)
        assert actual.data_ptr() == grown.data_ptr()
        expected = torch.zeros_like(actual)
        expected[1].fill_(16 / 5)
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.01)

        # Replay the old graph after growth with different runtime indices.
        ids.fill_(-1)
        graph.replay()
        stream.synchronize()
        assert torch.count_nonzero(captured).item() == 0
        assert torch.isfinite(captured).all()


def test_concurrent_streams_keep_distinct_workspaces():
    from sglang.kernels.ops.attention.dsa.sparse_mla_q8kv8_decode_sm90 import (
        SparseMLAQ8KV8Decode,
    )

    decode = SparseMLAQ8KV8Decode()
    q, kv, ids = _make_case(4)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    graphs, outputs = [], []
    # Same geometry, different indices/results; one shared helper instance.
    other_ids = ids.clone()
    other_ids.fill_(-1)
    for stream, indices in zip(streams, (ids, other_ids)):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            expected = decode(q, kv, indices, 0.0625).clone()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = decode(q, kv, indices, 0.0625)
        graphs.append(graph)
        outputs.append((out, expected))
    for stream, graph in zip(streams, graphs):
        with torch.cuda.stream(stream):
            graph.replay()
    torch.cuda.synchronize()
    for out, expected in outputs:
        assert torch.equal(out, expected)


def test_rejects_strided_query_head_dim():
    from sglang.kernels.ops.attention.dsa.sparse_mla_q8kv8_decode_sm90 import (
        SparseMLAQ8KV8Decode,
    )

    q, kv, indices = _make_case(1)
    strided_q = torch.zeros(1, 16, 1024, device=q.device, dtype=q.dtype)[..., ::2]
    with pytest.raises(ValueError, match="unit last-dimension stride"):
        SparseMLAQ8KV8Decode()(strided_q, kv, indices, 0.0625)
