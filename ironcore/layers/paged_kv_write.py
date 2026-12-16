# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

"""Device slot lookup and single-launch K/V writes for reserved paged decode."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _decode_slots(
        seq_ids,
        token_positions,
        block_tables,
        tokens_written,
        positions,
        slots,
        rows: tl.constexpr,
        table_stride: tl.constexpr,
        page_size: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0) * block + tl.arange(0, block)
        valid = row < rows
        seq = tl.load(seq_ids + row, valid, 0)
        pos = tl.load(token_positions + seq, valid, 0)
        page = tl.load(block_tables + seq * table_stride + pos // page_size, valid, 0)
        tl.store(positions + row, pos, valid)
        tl.store(slots + row, page * page_size + pos % page_size, valid)
        tl.store(tokens_written + seq, pos + 1, valid)

    @triton.jit
    def _write_kv(
        slots,
        key,
        value,
        key_cache,
        value_cache,
        key_stride: tl.constexpr,
        value_stride: tl.constexpr,
        features: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0)
        feature = tl.program_id(1) * block + tl.arange(0, block)
        valid = feature < features
        slot = tl.load(slots + row)
        k = tl.load(key + row * key_stride + feature, valid, 0)
        v = tl.load(value + row * value_stride + feature, valid, 0)
        dest = slot * features + feature
        tl.store(key_cache + dest, k, valid)
        tl.store(value_cache + dest, v, valid)


def prepare_paged_decode_slots(seq_ids, token_positions, block_tables, tokens_written, page_size):
    """Resolve RoPE positions and flat destination slots once for all layers."""
    if (
        triton is None
        or not seq_ids.is_cuda
        or torch.version.hip is not None
        or seq_ids.device != token_positions.device
        or seq_ids.dtype != torch.int64
        or not seq_ids.is_contiguous()
        or seq_ids.numel() == 0
    ):
        return None
    rows = seq_ids.numel()
    positions = torch.empty_like(seq_ids)
    slots = torch.empty_like(seq_ids)
    block = 32
    _decode_slots[(triton.cdiv(rows, block),)](
        seq_ids,
        token_positions,
        block_tables,
        tokens_written,
        positions,
        slots,
        rows,
        block_tables.stride(0),
        page_size,
        block,
        num_warps=1,
    )
    return positions, slots


def write_kv_at_slots(slots, key, value, key_cache, value_cache):
    """Write both K and V, including any projection-to-cache dtype conversion."""
    if (
        key.stride(-1) != 1
        or value.stride(-1) != 1
        or key.stride(-2) != key.size(-1)
        or value.stride(-2) != value.size(-1)
    ):
        key_cache.flatten(0, 1).index_copy_(0, slots, key.to(key_cache))
        value_cache.flatten(0, 1).index_copy_(0, slots, value.to(value_cache))
        return
    features = key.size(-2) * key.size(-1)
    block = min(256, triton.next_power_of_2(features))
    _write_kv[(slots.numel(), triton.cdiv(features, block))](
        slots,
        key,
        value,
        key_cache,
        value_cache,
        key.stride(0),
        value.stride(0),
        features,
        block,
        num_warps=4,
    )
