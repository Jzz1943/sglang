"""Packed head merging preserves live ring rows, padding, and slot ownership."""

import unittest

import torch

from sglang.kernels.ops.kvcache.draft_window_transfer import DraftWindowHeadMerger
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestDraftWindowTransfer(CustomTestCase):
    CAPACITY = 16
    PAGE = 4

    def make_regions(self, shards):
        widths = [8 * shards, 16 * shards, 8 * shards, 16 * shards]
        pools = [
            torch.full((52, width), 0xA5, dtype=torch.uint8, device="cuda")
            for width in widths
        ]
        merger = DraftWindowHeadMerger(
            [pool.data_ptr() for pool in pools], widths, self.CAPACITY, device="cuda"
        )
        return pools, merger

    def receive(self, pools, shards, base, start, count, seed):
        """Independent wire pack and per-row oracle, with distinct head/token bytes."""
        expected = []
        rows = base + (start + torch.arange(count, device="cuda")) % self.CAPACITY
        for entry, pool in enumerate(pools):
            width = pool.shape[1]
            plane = (
                (
                    torch.arange(shards * count * (width // shards), device="cuda")
                    + seed
                    + entry * 19
                )
                .to(torch.uint8)
                .reshape(shards, count, width // shards)
            )
            pool[base : base + count].reshape(-1).copy_(plane.reshape(-1))
            wanted = pool.clone()
            wanted[rows] = plane.transpose(0, 1).reshape(count, width)
            expected.append(wanted)
        return expected

    def test_short_wrapped_windows_and_shared_scratch_reuse(self):
        for shards in (2, 4):
            with self.subTest(shards=shards):
                pools, merger = self.make_regions(shards)
                expected = self.receive(pools, shards, 4, 15, 1, 3)
                merger.stream.wait_stream(torch.cuda.current_stream())
                first = merger.enqueue((4, 15, 1), shards)
                # Queue another request without waiting for the first event.
                second_expected = self.receive(pools, shards, 20, 13, 13, 67)
                merger.stream.wait_stream(torch.cuda.current_stream())
                second = merger.enqueue((20, 13, 13), shards)
                second.synchronize()
                self.assertTrue(first.query())
                for actual, a, b in zip(pools, expected, second_expected):
                    b[4:20] = a[4:20]
                    self.assertTrue(torch.equal(actual, b))

    def test_graph_replay_with_new_packed_contents(self):
        pools, merger = self.make_regions(2)
        self.receive(pools, 2, 4, 13, 9, 1)
        merger.restore(4, 13, 9, 2)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            merger.restore(4, 13, 9, 2)
        for seed in (21, 119):
            expected = self.receive(pools, 2, 4, 13, 9, seed)
            graph.replay()
            for actual, wanted in zip(pools, expected):
                self.assertTrue(torch.equal(actual, wanted))


if __name__ == "__main__":
    unittest.main()
