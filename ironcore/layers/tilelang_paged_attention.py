# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

"""TileLang single-token attention over IronCore's physical KV pages."""

import math
import warnings
from functools import lru_cache

import tilelang
import tilelang.language as T

from ironcore.layers.paged_attention import _DECODE_KV_TILE as _KV_TILE
from ironcore.layers.paged_attention import _DECODE_PAGE_SIZE as _PAGE_SIZE


def _paged_decode_kernel(kv_heads, heads_per_group, head_dim, dtype, splits, scale, has_mask):
    batch, num_pages, num_slots, table_width, mask_width = T.dynamic(
        "batch, num_pages, num_slots, table_width, mask_width"
    )
    heads = kv_heads * heads_per_group
    head_tile = 16
    log2_scale = scale * math.log2(math.e)

    @T.prim_func
    def decode(
        query: T.Tensor((batch, heads, head_dim), dtype),
        keys: T.Tensor((num_pages, _PAGE_SIZE, kv_heads, head_dim), dtype),
        values: T.Tensor((num_pages, _PAGE_SIZE, kv_heads, head_dim), dtype),
        page_table: T.Tensor((num_slots, table_width), "int64"),
        lengths: T.Tensor((num_slots,), "int64"),
        seq_ids: T.Tensor((batch,), "int64"),
        mask: T.Tensor((batch, mask_width), "bool"),
        output: T.Tensor((batch, heads, head_dim), dtype),
    ):
        partial_output = T.alloc_global((batch, heads, splits, head_dim), "float32")
        partial_lse = T.alloc_global((batch, heads, splits), "float32")

        with T.Kernel(kv_heads, batch, splits, threads=128) as (group, row, split):
            q_shared = T.alloc_shared((head_tile, head_dim), dtype)
            k_shared = T.alloc_shared((_KV_TILE, head_dim), dtype)
            v_shared = T.alloc_shared((_KV_TILE, head_dim), dtype)
            logits = T.alloc_fragment((head_tile, _KV_TILE), "float32")
            probs = T.alloc_shared((head_tile, _KV_TILE), dtype)
            acc = T.alloc_fragment((head_tile, head_dim), "float32")
            running_max = T.alloc_fragment((head_tile,), "float32")
            running_sum = T.alloc_fragment((head_tile,), "float32")
            tile_max = T.alloc_fragment((head_tile,), "float32")
            tile_sum = T.alloc_fragment((head_tile,), "float32")
            rescale = T.alloc_fragment((head_tile,), "float32")

            seq_id = T.if_then_else(seq_ids[row] >= 0, seq_ids[row], num_slots + seq_ids[row])
            length = T.Cast("int32", lengths[seq_id])
            n_tiles = T.ceildiv(length, _KV_TILE)
            tiles_per_split = T.ceildiv(n_tiles, splits)
            first_tile = split * tiles_per_split

            for h, d in T.Parallel(head_tile, head_dim):
                q_shared[h, d] = T.if_then_else(
                    h < heads_per_group, query[row, group * heads_per_group + h, d], 0
                )
            T.clear(acc)
            T.clear(running_sum)
            T.fill(running_max, -T.infinity("float32"))

            for tile in T.serial(first_tile, T.min(first_tile + tiles_per_split, n_tiles)):
                for p in T.unroll(_KV_TILE // _PAGE_SIZE):
                    start = p * _PAGE_SIZE
                    page_start = tile * _KV_TILE + start
                    if page_start + _PAGE_SIZE <= length:
                        page = page_table[seq_id, page_start // _PAGE_SIZE]
                        T.copy(keys[page, :, group, :], k_shared[start : start + _PAGE_SIZE, :])
                        T.copy(values[page, :, group, :], v_shared[start : start + _PAGE_SIZE, :])
                    else:
                        for i, d in T.Parallel(_PAGE_SIZE, head_dim):
                            if page_start + i < length:
                                tail = page_table[seq_id, page_start // _PAGE_SIZE]
                                k_shared[start + i, d] = keys[tail, i, group, d]
                                v_shared[start + i, d] = values[tail, i, group, d]
                            else:
                                k_shared[start + i, d] = 0
                                v_shared[start + i, d] = 0

                T.clear(logits)
                T.gemm(q_shared, k_shared, logits, transpose_B=True)
                for h, i in T.Parallel(head_tile, _KV_TILE):
                    position = tile * _KV_TILE + i
                    if has_mask:
                        mask_col = T.if_then_else(mask_width == 1, 0, position)
                        visible = T.if_then_else(
                            (position < length) & (mask_col < mask_width),
                            mask[row, mask_col],
                            False,
                        )
                        logits[h, i] = T.if_then_else(
                            visible, logits[h, i] * log2_scale, -T.infinity("float32")
                        )
                    else:
                        logits[h, i] = T.if_then_else(
                            position < length, logits[h, i] * log2_scale, -T.infinity("float32")
                        )
                T.reduce_max(logits, tile_max, dim=1)
                for h in T.Parallel(head_tile):
                    new_max = T.max(running_max[h], tile_max[h])
                    rescale[h] = T.if_then_else(
                        running_sum[h] > 0, T.exp2(running_max[h] - new_max), 0
                    )
                    running_max[h] = new_max
                for h, i in T.Parallel(head_tile, _KV_TILE):
                    logits[h, i] = T.if_then_else(
                        logits[h, i] > -T.infinity("float32"),
                        T.exp2(logits[h, i] - running_max[h]),
                        0,
                    )
                T.reduce_sum(logits, tile_sum, dim=1)
                for h in T.Parallel(head_tile):
                    running_sum[h] = running_sum[h] * rescale[h] + tile_sum[h]
                for h, d in T.Parallel(head_tile, head_dim):
                    acc[h, d] *= rescale[h]
                T.copy(logits, probs)
                T.gemm(probs, v_shared, acc)

            for h, d in T.Parallel(head_tile, head_dim):
                if h < heads_per_group:
                    q_head = group * heads_per_group + h
                    normalized = acc[h, d] / T.if_then_else(running_sum[h] > 0, running_sum[h], 1)
                    if splits > 1:
                        partial_output[row, q_head, split, d] = normalized
                    else:
                        output[row, q_head, d] = normalized
            if splits > 1:
                for h in T.Parallel(head_tile):
                    if h < heads_per_group:
                        partial_lse[row, group * heads_per_group + h, split] = running_max[
                            h
                        ] + T.log2(running_sum[h])

        if splits > 1:
            # Weight each partial result by its share of the global softmax denominator.
            with T.Kernel(heads, batch, threads=32) as (head, row):
                lse = T.alloc_fragment((splits,), "float32")
                weights = T.alloc_fragment((splits,), "float32")
                max_lse = T.alloc_fragment((1,), "float32")
                total = T.alloc_fragment((1,), "float32")
                weighted_values = T.alloc_fragment((splits, head_dim), "float32")
                result = T.alloc_fragment((head_dim,), "float32")

                T.copy(partial_lse[row, head, :], lse)
                T.reduce_max(lse, max_lse, dim=0)
                for s in T.Parallel(splits):
                    weights[s] = T.if_then_else(
                        max_lse[0] > -T.infinity("float32"), T.exp2(lse[s] - max_lse[0]), 0
                    )
                T.reduce_sum(weights, total, dim=0)
                for s, d in T.Parallel(splits, head_dim):
                    weighted_values[s, d] = weights[s] * partial_output[row, head, s, d]
                T.reduce_sum(weighted_values, result, dim=0)
                for d in T.Parallel(head_dim):
                    output[row, head, d] = result[d] / T.if_then_else(total[0] > 0, total[0], 1)

    return decode


@lru_cache(maxsize=128)
def compile_paged_decode(arch, kv_heads, heads_per_group, head_dim, dtype, splits, scale, has_mask):
    try:
        return tilelang.compile(
            _paged_decode_kernel(
                kv_heads, heads_per_group, head_dim, dtype, splits, scale, has_mask
            ),
            out_idx=[7],
            target={"kind": "cuda", "arch": arch},
        )
    except Exception as exc:
        message = str(exc).split("\n", 1)[0]
        warnings.warn(
            f"TileLang paged decode compilation failed, using PyTorch: {message}", stacklevel=2
        )
        return None
