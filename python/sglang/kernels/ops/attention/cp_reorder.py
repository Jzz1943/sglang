"""Single-pass conversion between rank-major and interleaved token order."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["src_rows", "local_rows"])
def _cp_reorder_kernel(
    src,
    dst,
    src_rows,
    local_rows,
    WIDTH: tl.constexpr,
    CP_SIZE: tl.constexpr,
    INVERSE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if INVERSE:
        src_row = (row % local_rows) * CP_SIZE + row // local_rows
    else:
        src_row = (row % CP_SIZE) * local_rows + row // CP_SIZE
    valid = cols < WIDTH
    value = tl.load(src + src_row * WIDTH + cols, valid & (src_row < src_rows), 0)
    tl.store(dst + row * WIDTH + cols, value, valid)


def cp_reorder(
    hidden_states: torch.Tensor,
    cp_size: int,
    output_rows: int,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Copy a contiguous 2D tensor to the other CP order, zeroing absent rows.

    Forward consumes equal-sized rank-major shards and removes tail padding.
    Inverse consumes sequence order and restores padded rank-major shards.
    Callers with per-request gather indices must use their indexed path instead.
    """
    assert hidden_states.is_cuda and hidden_states.ndim == 2
    assert hidden_states.is_contiguous() and cp_size > 0 and output_rows >= 0
    source_rows, width = hidden_states.shape
    gathered_rows = output_rows if inverse else source_rows
    assert gathered_rows % cp_size == 0
    if inverse:
        assert source_rows <= output_rows
    else:
        assert output_rows <= source_rows
    output = hidden_states.new_empty((output_rows, width))
    if output.numel() == 0:
        return output
    _cp_reorder_kernel[(output_rows, triton.cdiv(width, 1024))](
        hidden_states,
        output,
        source_rows,
        gathered_rows // cp_size,
        width,
        cp_size,
        inverse,
        1024,
        num_warps=4,
    )
    return output


@triton.jit
def _cp_reorder_fp8_kernel(
    src_q,
    src_scale,
    dst_q,
    dst_scale,
    local_rows,
    WIDTH: tl.constexpr,
    CP_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    src_row = (row % CP_SIZE) * local_rows + row // CP_SIZE
    value = tl.load(src_q + src_row * WIDTH + cols, cols < WIDTH, 0)
    tl.store(dst_q + row * WIDTH + cols, value, cols < WIDTH)
    if tl.program_id(1) == 0:
        tl.store(dst_scale + row, tl.load(src_scale + src_row))


def cp_reorder_fp8(
    q: torch.Tensor,
    scale: torch.Tensor,
    cp_size: int,
    output_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Restore token order for FP8 bytes and their per-token FP32 scales.

    Match the forward CP reorder: trim to live rows in eager execution or keep
    physical padding for Graphs. Padding values are copied, never cleared.
    """
    assert q.is_cuda and q.ndim == 2 and q.dtype == torch.float8_e4m3fn
    assert scale.device == q.device and scale.dtype == torch.float32
    assert q.is_contiguous() and scale.is_contiguous()
    assert scale.shape == (q.shape[0], 1)
    assert cp_size > 0 and q.shape[0] % cp_size == 0
    assert 0 <= output_rows <= q.shape[0]
    output_q = q.new_empty((output_rows, q.shape[1]))
    output_scale = scale.new_empty((output_rows, 1))
    if output_rows and q.shape[1]:
        _cp_reorder_fp8_kernel[(output_rows, triton.cdiv(q.shape[1], 1024))](
            q.view(torch.uint8),
            scale,
            output_q.view(torch.uint8),
            output_scale,
            q.shape[0] // cp_size,
            q.shape[1],
            cp_size,
            1024,
            num_warps=4,
        )
    return output_q, output_scale
