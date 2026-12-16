# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

"""Grouped rank-32 LoRA expansion for BF16 paged decode."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _expand(
        low_rank,
        weight,
        base,
        remaining,
        output,
        remaining_output,
        rows: tl.constexpr,
        first_width: tl.constexpr,
        second_width: tl.constexpr,
        total_width: tl.constexpr,
        input_stride: tl.constexpr,
        base_width: tl.constexpr,
        scale: tl.constexpr,
        block_n: tl.constexpr,
    ):
        row = tl.program_id(0) * 16 + tl.arange(0, 16)
        start = tl.program_id(1) * block_n
        col = start + tl.arange(0, block_n)
        reduction = tl.arange(0, 32)
        group = (start >= first_width).to(tl.int32)
        if first_width + second_width < total_width:
            group += (start >= first_width + second_width).to(tl.int32)
        a = tl.load(
            low_rank + row[:, None] * input_stride + group * 32 + reduction[None, :],
            row[:, None] < rows,
            0,
        )
        b = tl.load(weight + col[None, :] * 32 + reduction[:, None])
        # Preserve the BF16 rounding after expansion, then after scaling.
        delta = tl.dot(a, b).to(tl.bfloat16).to(tl.float32)
        delta = (delta * scale).to(tl.bfloat16).to(tl.float32)
        if base_width < total_width:
            use_remaining = start >= base_width
            source = tl.where(use_remaining, remaining, base)
            dest = tl.where(use_remaining, remaining_output, output)
            stride = tl.where(use_remaining, total_width - base_width, base_width)
            local_col = col - tl.where(use_remaining, base_width, 0)
        else:
            source = base
            dest = output
            stride = base_width
            local_col = col
        offset = row[:, None] * stride + local_col[None, :]
        value = tl.load(source + offset, row[:, None] < rows, 0).to(tl.float32)
        tl.store(dest + offset, value + delta, row[:, None] < rows)


def available() -> bool:
    return triton is not None and torch.version.hip is None


def expand_grouped_lora(low_rank, weight, widths, scale, base, remaining=None):
    """Add independently expanded LoRA slices to one or two contiguous base outputs."""
    output = torch.empty_like(base)
    remaining_output = torch.empty_like(remaining) if remaining is not None else output
    rows = base.numel() // base.size(-1)
    block_n = 32
    total_width = sum(widths)
    _expand[(triton.cdiv(rows, 16), total_width // block_n)](
        low_rank,
        weight,
        base,
        remaining if remaining is not None else base,
        output,
        remaining_output,
        rows,
        widths[0],
        widths[1],
        total_width,
        low_rank.size(-1),
        base.size(-1),
        scale,
        block_n,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output, remaining_output if remaining is not None else None
