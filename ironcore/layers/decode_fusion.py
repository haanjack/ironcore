# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

"""Triton operations for the single-token CUDA Graph decode path."""

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _rotate_halves(x1, x2, sine, cosine, dtype: tl.constexpr):
        # Match the eager BF16 product rounding before the sum or subtraction.
        first = (x1 * cosine).to(dtype).to(tl.float32) - (x2 * sine).to(dtype).to(tl.float32)
        second = (x1 * sine).to(dtype).to(tl.float32) + (x2 * cosine).to(dtype).to(tl.float32)
        return first, second

    @triton.jit
    def _rope_qk(
        query_ptr,
        key_ptr,
        position_ptr,
        sin_ptr,
        cos_ptr,
        query_out,
        key_out,
        query_row_stride: tl.constexpr,
        key_row_stride: tl.constexpr,
        sin_row_stride: tl.constexpr,
        cos_row_stride: tl.constexpr,
        query_width: tl.constexpr,
        key_width: tl.constexpr,
        half: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0)
        pairs = tl.program_id(1) * block + tl.arange(0, block)
        query = pairs < query_width
        key = (pairs >= query_width) & (pairs < query_width + key_width)
        pair_in_head = pairs % half
        query_col = (pairs // half) * (2 * half) + pair_in_head
        key_col = ((pairs - query_width) // half) * (2 * half) + pair_in_head
        position = tl.load(position_ptr + row)
        dtype: tl.constexpr = query_ptr.dtype.element_ty
        sine = tl.load(sin_ptr + position * sin_row_stride + pair_in_head).to(dtype).to(tl.float32)
        cosine = (
            tl.load(cos_ptr + position * cos_row_stride + pair_in_head).to(dtype).to(tl.float32)
        )

        q_offset = row * query_row_stride + query_col
        k_offset = row * key_row_stride + key_col
        first = tl.where(
            query, tl.load(query_ptr + q_offset, query, 0), tl.load(key_ptr + k_offset, key, 0)
        )
        second = tl.where(
            query,
            tl.load(query_ptr + q_offset + half, query, 0),
            tl.load(key_ptr + k_offset + half, key, 0),
        )
        first, second = _rotate_halves(
            first.to(tl.float32), second.to(tl.float32), sine, cosine, dtype
        )
        q_dest = row * (2 * query_width) + query_col
        k_dest = row * (2 * key_width) + key_col
        tl.store(query_out + q_dest, first, query)
        tl.store(query_out + q_dest + half, second, query)
        tl.store(key_out + k_dest, first, key)
        tl.store(key_out + k_dest + half, second, key)

    @triton.jit
    def _cuda_rms_sum(value, channels: tl.constexpr):
        # ATen's CUDA RMSNorm reduces vec4 packets in a four-warp block.
        lanes = tl.arange(0, 128)
        partial = tl.full((128,), 0, tl.float32)
        for packet in tl.static_range(triton.cdiv(channels, 512)):
            for offset in tl.static_range(4):
                item = tl.gather(value, packet * 512 + lanes * 4 + offset, axis=0)
                partial = tl.fma(item, item, partial)
        warps = tl.sum(partial.reshape(4, 32), axis=1)
        even, odd = tl.split(warps.reshape(2, 2))
        return tl.sum(even, axis=0) + tl.sum(odd, axis=0)

    @triton.jit
    def _add_rms_norm(
        input_ptr,
        addend_ptr,
        weight_ptr,
        residual_ptr,
        output_ptr,
        channels: tl.constexpr,
        epsilon: tl.constexpr,
        add_residual: tl.constexpr,
        block: tl.constexpr,
    ):
        col = tl.arange(0, block)
        offset = tl.program_id(0) * channels + col
        value = tl.load(input_ptr + offset, col < channels, 0).to(tl.float32)
        if add_residual:
            delta = tl.load(addend_ptr + offset, col < channels, 0).to(tl.float32)
            residual = (value + delta).to(input_ptr.dtype.element_ty)
            tl.store(residual_ptr + offset, residual, col < channels)
            value = residual.to(tl.float32)
        total = _cuda_rms_sum(value, channels)
        inv_rms = tl.rsqrt(tl.div_rn(total, channels) + epsilon)
        weight = tl.load(weight_ptr + col, col < channels, 0).to(tl.float32)
        tl.store(output_ptr + offset, (value * inv_rms) * weight, col < channels)

    @triton.jit
    def _swiglu(input_ptr, output_ptr, width: tl.constexpr, block: tl.constexpr):
        row = tl.program_id(0)
        col = tl.program_id(1) * block + tl.arange(0, block)
        valid = col < width
        gate = tl.load(input_ptr + row * 2 * width + col, valid, 0).to(tl.float32)
        up = tl.load(input_ptr + row * 2 * width + width + col, valid, 0).to(tl.float32)
        # Eager SiLU stores a BF16 intermediate before multiplying by up.
        silu = tl.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(tl.bfloat16).to(tl.float32)
        tl.store(output_ptr + row * width + col, silu * up, valid)


def try_fused_decode_swiglu(x: torch.Tensor) -> torch.Tensor | None:
    """Apply SiLU and multiply in one launch with eager BF16 rounding."""
    if (
        triton is None
        or not x.is_cuda
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or x.dtype != torch.bfloat16
        or x.ndim != 3
        or x.size(1) != 1
        or not x.is_contiguous()
        or x.numel() == 0
        or x.size(-1) % 2
    ):
        return None
    width = x.size(-1) // 2
    output = torch.empty((*x.shape[:-1], width), device=x.device, dtype=x.dtype)
    block = 256
    _swiglu[(x.size(0), triton.cdiv(width, block))](
        x, output, width, block, num_warps=4, enable_fp_fusion=False
    )
    return output


def try_fused_decode_rope(query, key, positions, sin, cos):
    """Fuse the two rotary transforms while retaining their BF16 arithmetic."""
    if (
        triton is None
        or not query.is_cuda
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or query.dtype != torch.bfloat16
        or key.dtype != query.dtype
        or query.ndim != 4
        or key.ndim != 4
        or query.size(0) == 0
        or query.size(0) != key.size(0)
        or positions.shape != query.shape[:2]
        or positions.dtype not in (torch.int32, torch.int64)
        or any(t.device != query.device for t in (key, positions, sin, cos))
        or query.size(1) != 1
        or key.size(1) != 1
        or query.size(-1) != key.size(-1)
        or query.size(-1) not in (64, 128)
        or query.stride(-1) != 1
        or key.stride(-1) != 1
        or query.stride(-2) != query.size(-1)
        or key.stride(-2) != key.size(-1)
        or not positions.is_contiguous()
        or sin.stride(-1) != 1
        or cos.stride(-1) != 1
    ):
        return None
    half = query.size(-1) // 2
    query_width = query.size(-2) * half
    key_width = key.size(-2) * half
    query_out = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    key_out = torch.empty(key.shape, device=key.device, dtype=key.dtype)
    block = 128
    _rope_qk[(query.size(0), triton.cdiv(query_width + key_width, block))](
        query,
        key,
        positions,
        sin,
        cos,
        query_out,
        key_out,
        query.stride(0),
        key.stride(0),
        sin.stride(0),
        cos.stride(0),
        query_width,
        key_width,
        half,
        block,
        enable_fp_fusion=False,
    )
    return query_out, key_out


def try_fused_decode_rms_norm(x, weight, epsilon, addend=None, *, bf16_output=False):
    """Compute RMSNorm in FP32 and optionally round at the projection input."""
    if (
        triton is None
        or not x.is_cuda
        or torch.version.hip is not None
        or torch.is_grad_enabled()
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.numel() == 0
        or weight.device != x.device
        or not weight.is_contiguous()
        or weight.shape != x.shape[-1:]
        or weight.dtype not in (torch.bfloat16, torch.float32)
        or x.size(-1) < 512
        or x.size(-1) % 4 != 0
        or x.size(-1) > 8192
        or (
            addend is not None
            and (
                addend.device != x.device
                or addend.dtype != x.dtype
                or addend.shape != x.shape
                or not addend.is_contiguous()
            )
        )
    ):
        return None
    channels = x.size(-1)
    residual = torch.empty_like(x) if addend is not None else x
    output = torch.empty_like(x, dtype=torch.bfloat16 if bf16_output else torch.float32)
    _add_rms_norm[(x.numel() // channels,)](
        x,
        addend if addend is not None else x,
        weight,
        residual,
        output,
        channels,
        epsilon,
        addend is not None,
        triton.next_power_of_2(channels),
        enable_fp_fusion=False,
    )
    return residual, output
