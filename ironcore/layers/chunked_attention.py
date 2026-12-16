# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

"""Query-block SDPA shared by native attention backends."""

import torch
import torch.nn.functional as F

from ironcore.parallel.random import checkpoint_with_tensor_parallel_rng


def chunked_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    chunk_size: int,
    attention_mask: torch.Tensor | None = None,
    causal_offset: int | None = None,
    sliding_window: int | None = None,
    scale: float | None = None,
    dropout_p: float = 0.0,
    recompute: bool = False,
) -> torch.Tensor:
    """Attend in query blocks with sequence-first head layout [B, S, H, D].

    When causal_offset is given, query zero aligns to that key position.
    Pairwise masks can also encode arbitrary query-to-key visibility.
    """
    length = query.size(1)
    repeats = query.size(2) // key.size(2)
    outputs = []

    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        if causal_offset is None:
            lo, hi = 0, key.size(1)
        else:
            lo = max(0, causal_offset + start - sliding_window + 1) if sliding_window else 0
            hi = min(causal_offset + end, key.size(1))

        mask = attention_mask
        if mask is not None:
            mask = mask[..., lo:hi] if mask.size(-2) == 1 else mask[..., start:end, lo:hi]

        def attend(q, k, v, mask, start=start, lo=lo):
            if causal_offset is not None:
                q_pos = causal_offset + start + torch.arange(q.size(1), device=q.device)
                k_pos = lo + torch.arange(k.size(1), device=q.device)
                allowed = k_pos[None, :] <= q_pos[:, None]
                if sliding_window is not None:
                    allowed &= k_pos[None, :] > q_pos[:, None] - sliding_window
                mask = allowed if mask is None else allowed & mask
            k, v = k.transpose(1, 2), v.transpose(1, 2)
            if repeats != 1:
                k = k.repeat_interleave(repeats, dim=1)
                v = v.repeat_interleave(repeats, dim=1)
            return F.scaled_dot_product_attention(
                q.transpose(1, 2), k, v, attn_mask=mask, dropout_p=dropout_p, scale=scale
            ).transpose(1, 2)

        args = query[:, start:end], key[:, lo:hi], value[:, lo:hi], mask
        if recompute and torch.is_grad_enabled():
            output = checkpoint_with_tensor_parallel_rng(attend, *args, use_reentrant=False)
        else:
            output = attend(*args)
        outputs.append(output)

    return torch.cat(outputs, dim=1)
