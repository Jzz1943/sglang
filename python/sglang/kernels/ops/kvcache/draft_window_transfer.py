"""Restore packed TP head shards into a request-private NHD draft window."""

from itertools import accumulate

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_packed_window(
    metadata,
    scratch,
    slot_base,
    num_rows,
    ENTRIES: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    num_rows = tl.cast(num_rows, tl.int64)
    entry = tl.program_id(1)
    pointer = tl.load(metadata + entry).to(tl.pointer_type(tl.uint8))
    scratch_offset = tl.load(metadata + ENTRIES + entry)
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offset < num_rows * ROW_BYTES
    value = tl.load(
        pointer + tl.cast(slot_base, tl.int64) * ROW_BYTES + offset, mask, 0
    )
    tl.store(scratch + scratch_offset + offset, value, mask)


@triton.jit
def _restore_window_heads(
    metadata,
    scratch,
    slot_base,
    ring_start,
    num_rows,
    ENTRIES: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    SHARDS: tl.constexpr,
    CAPACITY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    num_rows = tl.cast(num_rows, tl.int64)
    entry = tl.program_id(1)
    pointer = tl.load(metadata + entry).to(tl.pointer_type(tl.uint8))
    scratch_offset = tl.load(metadata + ENTRIES + entry)
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offset < num_rows * ROW_BYTES
    row = offset // ROW_BYTES
    byte = offset % ROW_BYTES
    shard_bytes = ROW_BYTES // SHARDS
    source_offset = ((byte // shard_bytes) * num_rows + row) * shard_bytes
    source_offset += byte % shard_bytes
    value = tl.load(scratch + scratch_offset + source_offset, mask, 0)
    destination_row = tl.cast(slot_base, tl.int64) + (ring_start + row) % CAPACITY
    tl.store(pointer + destination_row * ROW_BYTES + byte, value, mask)


class DraftWindowHeadMerger:
    """One fixed scratch shared by ordered receives, independent of request count."""

    def __init__(self, pointers, row_bytes, capacity: int, device):
        if (
            capacity <= 0
            or len(pointers) != len(row_bytes)
            or not pointers
            or min(row_bytes) <= 0
        ):
            raise ValueError("Invalid draft window K/V regions")
        self.capacity = capacity
        self.scratch = torch.empty(
            capacity * sum(row_bytes), dtype=torch.uint8, device=device
        )
        offsets = list(accumulate([0] + [capacity * n for n in row_bytes]))[:-1]
        self.groups = []
        for width in sorted(set(row_bytes)):
            indices = [i for i, n in enumerate(row_bytes) if n == width]
            metadata = torch.tensor(
                [pointers[i] for i in indices] + [offsets[i] for i in indices],
                dtype=torch.uint64,
                device=device,
            )
            self.groups.append((metadata, len(indices), width))
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))

    def restore(self, slot_base: int, ring_start: int, num_rows: int, shards: int):
        """Run on the current stream; suitable for independent graph verification."""
        if not 0 < num_rows <= self.capacity or shards <= 1:
            raise ValueError("Invalid packed draft window receive")
        if any(width % shards for _, _, width in self.groups):
            raise ValueError("Draft row does not split into whole head shards")
        for metadata, count, width in self.groups:
            grid = (triton.cdiv(num_rows * width, 2048), count)
            _copy_packed_window[grid](
                metadata,
                self.scratch,
                slot_base,
                num_rows,
                ENTRIES=count,
                ROW_BYTES=width,
                BLOCK=2048,
            )
            _restore_window_heads[grid](
                metadata,
                self.scratch,
                slot_base,
                ring_start,
                num_rows,
                ENTRIES=count,
                ROW_BYTES=width,
                SHARDS=shards,
                CAPACITY=self.capacity,
                BLOCK=2048,
            )

    def enqueue(self, span, shards: int):
        # Source data and destination overlap: the snapshot and restore must be
        # separate kernels. The private stream also orders scratch reuse.
        with torch.cuda.stream(self.stream):
            self.restore(*span, shards)
            done = torch.cuda.Event()
            done.record(self.stream)
        return done
