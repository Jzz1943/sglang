from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_per_token_quant_fp8_module(dtype: torch.dtype) -> Module:
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError(
            f"Unsupported dtype {dtype}. Supported: float16, bfloat16, float32"
        )
    use_fast_math = current_arch().is_sm(9, 0)
    math_mode = "fast_math" if use_fast_math else "precise_math"
    args = make_cpp_args(dtype)
    return load_jit(
        "per_token_quant_fp8",
        math_mode,
        *args,
        cuda_files=["gemm/per_token_quant_fp8.cuh"],
        cuda_wrappers=[
            (
                "per_token_quant_fp8_with_dispatch",
                f"per_token_quant_fp8_with_dispatch<{args}>",
            ),
            ("per_token_quant_fp8", f"per_token_quant_fp8<{args}>"),
        ],
        extra_cuda_cflags=["--use_fast_math"] if use_fast_math else [],
    )


@register_custom_op(
    op_name="per_token_quant_fp8",
    mutates_args=["output_q", "output_s"],
)
def per_token_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    dispatch_num_tokens: int = -1,
) -> None:
    """Quantize rows to FP8 E4M3, optionally retaining a global dispatch count.

    CP shards use the token count after gathering/reordering so CTA/warp
    selection, including zero-scale behavior, matches the ordinary quantizer.
    The default selects by the local input's row count as before.
    """
    if dispatch_num_tokens < -1:
        raise ValueError("dispatch_num_tokens must be -1 or nonnegative")
    module = _jit_per_token_quant_fp8_module(input.dtype)
    output_s = output_s.view(output_s.shape[0], 1)
    if dispatch_num_tokens == -1:
        module.per_token_quant_fp8(input, output_q, output_s)
    else:
        module.per_token_quant_fp8_with_dispatch(
            input, output_q, output_s, dispatch_num_tokens
        )
