# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn


class RotaryPositionalEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 4096,
        base: int = 10000,
        scale: float = 1.0,
        offset: int = 0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.rope_base = base
        self.offset = offset
        self.scale = scale

        theta = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("theta", theta)
        self._update_rope_cache(max_seq_len)

    def _update_rope_cache(self, max_seq_len):
        # create position indexes
        self.max_seq_len_cached = max_seq_len
        position = torch.arange(
            self.offset,
            self.offset + self.max_seq_len_cached,
            dtype=torch.float32,
            device=self.theta.device,
        )

        position *= self.scale

        idx_theta = torch.einsum("i,j->ij", position, self.theta)
        # cache sin and cos
        self.register_buffer("sin_emb", torch.sin(idx_theta), persistent=False)
        self.register_buffer("cos_emb", torch.cos(idx_theta), persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor | None = None):
        # x: [batch_size, seq_len, num_heads, head_dim]
        batch_size, seq_len = x.shape[0], x.shape[1]

        if position_ids is None:
            # Fallback: assume sequential positions starting from 0
            position_ids = (
                torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
            )

        max_pos = position_ids.max().item()
        if max_pos >= self.max_seq_len_cached:
            self._update_rope_cache(int(max_pos) + 1)

        # Ensure buffers are on the same device as x (handles weight streaming
        # where model params stay on CPU but activations are on GPU).
        # Cache device-transferred buffers to avoid redundant H2D copies.
        if (
            not hasattr(self, "_sin_emb_cached")
            or self._sin_emb_cached.device != x.device
            or self._sin_emb_cached.shape != self.sin_emb.shape
        ):
            self._sin_emb_cached = self.sin_emb.to(device=x.device, dtype=torch.float32)
            self._cos_emb_cached = self.cos_emb.to(device=x.device, dtype=torch.float32)
        sin_emb = self._sin_emb_cached[position_ids].unsqueeze(2).to(x.dtype)
        cos_emb = self._cos_emb_cached[position_ids].unsqueeze(2).to(x.dtype)

        x = self.apply_rotary_pos_emb(x, sin_emb, cos_emb)

        return x

    def forward_with_cached_positions(self, x: torch.Tensor, position_ids: torch.Tensor):
        """Apply RoPE when the caller has bounded positions and the tables are on device."""
        sin = self.sin_emb[position_ids].unsqueeze(2).to(x.dtype)
        cos = self.cos_emb[position_ids].unsqueeze(2).to(x.dtype)
        return self.apply_rotary_pos_emb(x, sin, cos)

    def forward_decode_pair(
        self, query: torch.Tensor, key: torch.Tensor, position_ids: torch.Tensor
    ):
        from ironcore.layers.decode_fusion import try_fused_decode_rope

        fused = try_fused_decode_rope(query, key, position_ids, self.sin_emb, self.cos_emb)
        if fused is not None:
            return fused
        return (
            self.forward_with_cached_positions(query, position_ids),
            self.forward_with_cached_positions(key, position_ids),
        )

    def apply_rotary_pos_emb(self, x: torch.Tensor, sin_emb: torch.Tensor, cos_emb: torch.Tensor):
        # x: [batch_size, seq_len, num_heads, head_dim]
        # sin_emb/cos_emb: [batch, seq_len, 1, head_dim//2]
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]

        # Rotation: [x1*cos - x2*sin, x1*sin + x2*cos]
        x_rotated = torch.cat([x1 * cos_emb - x2 * sin_emb, x1 * sin_emb + x2 * cos_emb], dim=-1)
        return x_rotated
