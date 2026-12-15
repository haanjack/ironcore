# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0
#
# Paged attention utilities for block-based KV cache.

"""Direct paged decode and dense KV gathering for standard attention."""

import warnings
from functools import cache

import torch

_DECODE_PAGE_SIZE = 16
_DECODE_KV_TILE = 64


class PagedDecodeUnavailableError(RuntimeError):
    """A reserved-page decode cannot use the direct TileLang kernel."""


@cache
def _load_tilelang_compiler():
    try:
        from ironcore.layers.tilelang_paged_attention import compile_paged_decode
    except (ImportError, OSError, RuntimeError) as exc:
        if getattr(exc, "name", None) != "tilelang":
            warnings.warn(f"TileLang paged decode unavailable, using PyTorch: {exc}", stacklevel=2)
        return None
    return compile_paged_decode


@cache
def tilelang_paged_decode_backend(device, dtype, page_size, head_dim):
    """Resolve the optional compiler and CUDA target for a cache layout."""
    if (
        device.type != "cuda"
        or torch.version.hip is not None
        or dtype not in (torch.float16, torch.bfloat16)
        or page_size != _DECODE_PAGE_SIZE
        or head_dim not in (64, 128)
    ):
        return None
    major, minor = torch.cuda.get_device_capability(device)
    if major != 8 and ((major, minor) != (7, 5) or dtype != torch.float16):
        return None
    compiler = _load_tilelang_compiler()
    return (compiler, f"sm_{major}{minor}") if compiler is not None else None


def try_paged_decode(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    block_tables: torch.Tensor,
    tokens_written: torch.Tensor,
    seq_ids: torch.Tensor | int,
    attention_mask: torch.Tensor | None,
    softmax_scale: float | None = None,
) -> torch.Tensor | None:
    """Return TileLang's [batch, 1, hidden] output if the input is supported."""
    batch, q_len, heads, head_dim = query.shape
    _, page_size, kv_heads, _ = keys.shape
    heads_per_group, remainder = divmod(heads, kv_heads)
    if q_len != 1 or batch == 0 or remainder or not 1 <= heads_per_group <= 16:
        return None

    backend = tilelang_paged_decode_backend(query.device, keys.dtype, page_size, head_dim)
    if backend is None:
        return None
    compile_kernel, arch = backend
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else query.dtype
    if dtype != keys.dtype:
        return None

    if attention_mask is not None:
        if attention_mask.shape[:-1] != (batch, 1, 1) or attention_mask.dtype != torch.bool:
            return None
        max_length = attention_mask.size(-1)
    else:
        max_length = block_tables.size(1) * page_size

    # More splits expose work to more SMs when the batch has few KV heads.
    groups = batch * kv_heads
    if groups <= 4:
        target_splits = 32
    elif groups <= 32:
        target_splits = 16
    elif groups <= 64:
        target_splits = 8
    else:
        target_splits = 4
    tiles = max(1, (max_length + _DECODE_KV_TILE - 1) // _DECODE_KV_TILE)
    splits = min(target_splits, 1 << (tiles.bit_length() - 1))
    scale = head_dim**-0.5 if softmax_scale is None else softmax_scale
    dtype_name = "float16" if dtype == torch.float16 else "bfloat16"
    kernel = compile_kernel(
        arch,
        kv_heads,
        heads_per_group,
        head_dim,
        dtype_name,
        splits,
        scale,
        attention_mask is not None,
    )
    if kernel is None:
        return None

    q = query.squeeze(1).to(dtype=dtype).contiguous()
    if isinstance(seq_ids, int):
        seq_ids = torch.tensor([seq_ids], device=query.device, dtype=torch.long)
    mask = (
        attention_mask.reshape(batch, -1).contiguous()
        if attention_mask is not None
        else torch.empty((batch, 1), device=query.device, dtype=torch.bool)
    )
    with torch.cuda.device(query.device):
        return kernel(q, keys, values, block_tables, tokens_written, seq_ids, mask).reshape(
            batch, 1, heads * head_dim
        )


def gather_kv_blocks(
    physical_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    num_valid_blocks: int,
    total_tokens: int,
    block_size: int,
) -> torch.Tensor:
    """Gather a sequence's KV blocks into a contiguous tensor.

    Args:
        physical_cache: [num_physical_blocks, block_size, num_groups, head_dim]
        block_table_row: [max_num_blocks_per_seq] logical→physical block mapping
        num_valid_blocks: Number of allocated blocks for this sequence
        total_tokens: Total number of tokens to gather (may be < num_valid_blocks * block_size
                       for a partially-filled last block)
        block_size: Tokens per block

    Returns:
        [1, total_tokens, num_groups, head_dim] contiguous KV tensor
    """
    if total_tokens == 0:
        return physical_cache.new_zeros(1, 0, physical_cache.shape[2], physical_cache.shape[3])

    num_full_blocks = total_tokens // block_size
    remainder = total_tokens % block_size

    valid_indices = block_table_row[:num_valid_blocks].long()

    if num_full_blocks == 0:
        # Only a partial first block
        idx = valid_indices[0]
        gathered = physical_cache[idx, :remainder].unsqueeze(0)
    elif remainder == 0:
        # All blocks fully filled — index by num_full_blocks, not num_valid_blocks,
        # to avoid over-gathering pre-allocated-but-not-yet-written blocks.
        full_indices = block_table_row[:num_full_blocks].long()
        gathered = physical_cache[full_indices].reshape(
            1, total_tokens, -1, physical_cache.shape[3]
        )
    else:
        # Full blocks + partial last block
        full_indices = valid_indices[:num_full_blocks]
        last_idx = valid_indices[num_full_blocks]

        full_blocks = physical_cache[full_indices].reshape(
            -1, physical_cache.shape[2], physical_cache.shape[3]
        )
        partial_block = physical_cache[last_idx, :remainder]

        gathered = torch.cat([full_blocks, partial_block], dim=0).unsqueeze(0)

    return gathered


def gather_kv_blocks_batched(
    physical_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_ids: list[int],
    num_valid_blocks: list[int],
    token_positions: list[int],
    block_size: int,
) -> torch.Tensor:
    """Gather KV blocks for multiple sequences into a padded batched tensor.

    Vectorized alternative to calling gather_kv_blocks in a Python loop.
    Uses advanced indexing to gather all sequences' blocks simultaneously.

    Args:
        physical_cache: [num_physical_blocks, block_size, num_groups, head_dim]
        block_tables: [max_batch_size, max_num_blocks_per_seq] logical→physical mapping
        seq_ids: List of sequence IDs to gather
        num_valid_blocks: Number of allocated blocks per sequence (len == len(seq_ids))
        token_positions: Total tokens written per sequence (len == len(seq_ids))
        block_size: Tokens per block

    Returns:
        [batch, max_seq_len, num_groups, head_dim] padded contiguous KV tensor
    """
    if len(seq_ids) == 0:
        return physical_cache.new_zeros(0, 0, physical_cache.shape[2], physical_cache.shape[3])

    batch_size = len(seq_ids)
    ng = physical_cache.shape[2]
    hd = physical_cache.shape[3]
    device = physical_cache.device
    dtype = physical_cache.dtype

    max_len = max(token_positions) if token_positions else 0

    if max_len == 0:
        return physical_cache.new_zeros(batch_size, 0, ng, hd)

    # Collect (num_full_blocks, remainder) per sequence and gather all full block
    # indices into one flat list for a single advanced-indexing operation.
    per_seq_full_count: list[int] = []
    per_seq_remainder: list[int] = []
    flat_tensors: list[torch.Tensor] = []

    for i, sid in enumerate(seq_ids):
        total = token_positions[i]
        num_full = total // block_size
        remainder = total % block_size
        per_seq_full_count.append(num_full)
        per_seq_remainder.append(remainder)
        if num_full > 0:
            flat_tensors.append(block_tables[sid, :num_full].long())

    # Single gather for all full blocks — stays on-device, no Python list round-trip
    if flat_tensors:
        flat_idx = torch.cat(flat_tensors, dim=0)
        gathered_flat = physical_cache[flat_idx]  # [total_full_blocks, block_size, ng, hd]
    else:
        gathered_flat = physical_cache.new_zeros(0, block_size, ng, hd)

    # Build padded output
    result = torch.zeros(batch_size, max_len, ng, hd, device=device, dtype=dtype)
    flat_offset = 0

    for i in range(batch_size):
        sid = seq_ids[i]
        num_full = per_seq_full_count[i]
        remainder = per_seq_remainder[i]

        # Write full blocks from flat gather
        if num_full > 0:
            blocks = gathered_flat[flat_offset : flat_offset + num_full]
            tokens = num_full * block_size
            result[i, :tokens] = blocks.reshape(tokens, ng, hd)
            flat_offset += num_full

        # Write partial last block
        if remainder > 0:
            partial_block_idx = block_tables[sid, num_full]
            result[i, num_full * block_size : num_full * block_size + remainder] = physical_cache[
                partial_block_idx, :remainder
            ]

    return result
