"""Small PyTorch attention references for comparing MLA layer schedules."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

WIDTH = 32
HEADS = 4
HEAD_DIM = WIDTH // HEADS
ROPE_DIM = 4
WINDOW = 16
TOP_K = 8
INDEX_DIM = 8
VOCAB_SIZE = 40
VALUE_COUNT = 8
MLA_SCALE = (HEAD_DIM + ROPE_DIM) ** -0.5


def heads(tensor: Tensor, count: int = HEADS) -> Tensor:
    return tensor.unflatten(-1, (count, -1)).transpose(1, 2)


def merge_heads(tensor: Tensor) -> Tensor:
    return tensor.transpose(1, 2).flatten(2)


def rotary(tensor: Tensor, positions: Tensor) -> Tensor:
    left, right = tensor.chunk(2, dim=-1)
    rates = 10_000 ** (-torch.arange(left.size(-1), device=tensor.device) / left.size(-1))
    angles = positions[:, None] * rates
    cos, sin = angles.cos().to(tensor.dtype), angles.sin().to(tensor.dtype)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


def visibility(query: Tensor, keys: Tensor, window: int | None = None) -> Tensor:
    gap = query[:, None] - keys[None, :]
    return gap >= 0 if window is None else (gap >= 0) & (gap < window)


def keep_top(scores: Tensor, legal: Tensor, count: int) -> Tensor:
    indices = scores.masked_fill(~legal, -torch.inf).topk(min(count, scores.size(-1))).indices
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, True) & legal


class GroupedAttention(nn.Module):
    """RoPE GQA with two KV heads as the equal-cache-budget baseline."""

    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(WIDTH, WIDTH, bias=False)
        self.kv = nn.Linear(WIDTH, WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        key, value = self.kv(x).chunk(2, dim=-1)
        key = rotary(heads(key, 2), positions).repeat_interleave(2, dim=1)
        value = heads(value, 2).repeat_interleave(2, dim=1)
        query = rotary(heads(self.q(x)), positions)
        output = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        return self.out(merge_heads(output)), x.new_zeros(())


class MLA(nn.Module):
    """Joint latent KV with a decoupled RoPE key shared by all query heads."""

    def __init__(self, rank: int, kind: str = "M") -> None:
        super().__init__()
        self.rank = rank
        self.kind = kind
        self.q = nn.Linear(WIDTH, WIDTH, bias=False)
        self.q_rope = nn.Linear(WIDTH, HEADS * ROPE_DIM, bias=False)
        self.down = nn.Linear(WIDTH, rank, bias=False)
        self.k_rope = nn.Linear(WIDTH, ROPE_DIM, bias=False)
        self.up_k = nn.Linear(rank, WIDTH, bias=False)
        self.up_v = nn.Linear(rank, WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        if kind == "S":
            self.index_q = nn.Linear(WIDTH, INDEX_DIM, bias=False)
            self.index_k = nn.Linear(WIDTH, INDEX_DIM, bias=False)

    def project(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        query = heads(self.q(x))
        q_rope = rotary(heads(self.q_rope(x)), positions)
        k_rope = rotary(self.k_rope(x), positions)
        cache = torch.cat((self.down(x), k_rope), dim=-1)
        return query, q_rope, cache

    def reconstruct(self, query: Tensor, q_rope: Tensor, cache: Tensor, mask: Tensor) -> Tensor:
        """Expand each cached latent into per-head K and V before SDPA."""
        latent, k_rope = cache.split((self.rank, ROPE_DIM), dim=-1)
        key = torch.cat(
            (heads(self.up_k(latent)), k_rope[:, None].expand(-1, HEADS, -1, -1)), dim=-1
        )
        output = F.scaled_dot_product_attention(
            torch.cat((query, q_rope), dim=-1),
            key,
            heads(self.up_v(latent)),
            attn_mask=mask,
            scale=MLA_SCALE,
        )
        return self.out(merge_heads(output))

    def absorb(self, query: Tensor, q_rope: Tensor) -> Tensor:
        key_weights = self.up_k.weight.reshape(HEADS, HEAD_DIM, self.rank)
        content = torch.einsum("bhtd,hdr->bhtr", query, key_weights)
        return torch.cat((content, q_rope), dim=-1)

    def latent_attention(self, query: Tensor, cache: Tensor, mask: Tensor) -> Tensor:
        """Read shared latent values and expand only the attention output."""
        memory = cache[:, None].expand(-1, HEADS, -1, -1)
        output = F.scaled_dot_product_attention(
            query, memory, memory[..., : self.rank], attn_mask=mask, scale=MLA_SCALE
        )
        value_weights = self.up_v.weight.reshape(HEADS, HEAD_DIM, self.rank)
        expanded = torch.einsum("bhtr,hdr->bhtd", output, value_weights)
        return self.out(merge_heads(expanded))

    def sparse_mask(
        self, x: Tensor, query: Tensor, cache: Tensor, legal: Tensor
    ) -> tuple[Tensor, Tensor]:
        index_scores = (self.index_q(x) @ self.index_k(x).transpose(-1, -2)) * INDEX_DIM**-0.5
        selected = keep_top(index_scores, legal, TOP_K)
        auxiliary = x.new_zeros(())
        if self.training:
            with torch.no_grad():
                teacher_scores = (query @ cache[:, None].transpose(-1, -2)) * MLA_SCALE
                teacher = teacher_scores.float().masked_fill(~legal, -torch.inf).softmax(-1)
                teacher = teacher.mean(dim=1)
            # A finite sentinel keeps masked terms well-defined as zero times log P.
            index_logprob = index_scores.float().masked_fill(~legal, -1e9).log_softmax(-1)
            auxiliary = -(teacher * index_logprob).sum(-1).mean()
        return selected[:, None], auxiliary

    def pooled(self, query: Tensor, cache: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        """Pool complete older blocks and keep raw tokens in the local window."""
        stride = 4 if self.kind == "P" else 16
        blocks = cache.size(1) // stride
        pooled = cache[:, : blocks * stride].unflatten(1, (blocks, stride)).mean(dim=2)
        ends = positions[stride - 1 :: stride]
        old = ends[None, :] <= positions[:, None] - WINDOW
        local = visibility(positions, positions, WINDOW).expand(cache.size(0), -1, -1)
        old = old.expand(cache.size(0), -1, -1)
        if self.kind == "P" and blocks:
            scores = query.mean(dim=1) @ pooled.transpose(-1, -2)
            old = keep_top(scores, old, TOP_K)
        return torch.cat((cache, pooled), dim=1), torch.cat((local, old), dim=-1)[:, None]

    def forward(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        query, q_rope, cache = self.project(x, positions)
        query = self.absorb(query, q_rope)
        window = WINDOW if self.kind == "W" else None
        mask = visibility(positions, positions, window)
        auxiliary = x.new_zeros(())
        if self.kind == "S":
            mask, auxiliary = self.sparse_mask(x, query, cache, mask)
        elif self.kind in "PH":
            cache, mask = self.pooled(query, cache, positions)
        return self.latent_attention(query, cache, mask), auxiliary


def delta_parallel(query: Tensor, key: Tensor, value: Tensor, gate: Tensor, beta: Tensor) -> Tensor:
    # Solve for the delta-rule corrections, then apply the same decay to the read.
    cumulative = gate.log().cumsum(dim=-2).exp()
    decayed_keys = key / cumulative
    left = (key * cumulative) @ decayed_keys.transpose(-1, -2)
    left = (left * beta).tril(diagonal=-1)
    corrections = torch.linalg.solve_triangular(left, beta * value, upper=False, unitriangular=True)
    reads = ((query * cumulative) @ decayed_keys.transpose(-1, -2)).tril()
    return reads @ corrections


def delta_recurrent(
    query: Tensor, key: Tensor, value: Tensor, gate: Tensor, beta: Tensor
) -> Tensor:
    """Sequential gated delta rule for short-sequence parity tests."""
    state = query.new_zeros((*query.shape[:2], query.size(-1), value.size(-1)))
    outputs = []
    for q, k, v, g, b in zip(
        *(tensor.unbind(dim=-2) for tensor in (query, key, value, gate, beta)), strict=True
    ):
        state = state * g.unsqueeze(-1)
        error = b * (v - (k.unsqueeze(-2) @ state).squeeze(-2))
        state = state + k.unsqueeze(-1) * error.unsqueeze(-2)
        outputs.append((q.unsqueeze(-2) @ state).squeeze(-2))
    return torch.stack(outputs, dim=-2)


class ChannelGatedDelta(nn.Module):
    """KDA-style recurrent rule with channel-wise decay and a scalar update gate."""

    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.decay = nn.Linear(WIDTH, WIDTH)
        self.beta = nn.Linear(WIDTH, HEADS)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        del positions
        query, key, value = (heads(t).float() for t in self.qkv(x).chunk(3, dim=-1))
        gate = 0.90 + 0.099 * heads(self.decay(x)).float().sigmoid()
        beta = heads(self.beta(x)).float().sigmoid()
        with torch.autocast(x.device.type, enabled=False):
            output = delta_parallel(
                F.normalize(query, dim=-1), F.normalize(key, dim=-1), value, gate, beta
            )
        return self.out(merge_heads(output)), x.new_zeros(())


@dataclass(frozen=True)
class Configuration:
    schedule: str
    rank: int = 8

    @property
    def name(self) -> str:
        return self.schedule if set(self.schedule) <= {"D", "G"} else f"{self.schedule}-{self.rank}"

    def cache_budget(self, length: int, bytes_per_element: int = 2) -> int:
        """Estimated persistent bytes per sequence for incremental implementations."""
        latent = (self.rank + ROPE_DIM) * bytes_per_element
        local = min(length, WINDOW)
        old = length - local
        state = {
            "M": length * latent,
            "W": local * latent,
            "G": length * WIDTH * bytes_per_element,
            "S": length * (latent + INDEX_DIM * bytes_per_element),
            "P": (local + old % 4 + old // 4) * latent,
            "H": (local + old % 16 + old // 16) * latent,
            "D": HEADS * HEAD_DIM * HEAD_DIM * 4,
        }
        return sum(state[layer] for layer in self.schedule)


class Block(nn.Module):
    def __init__(self, kind: str, rank: int) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(WIDTH)
        self.ffn_norm = nn.LayerNorm(WIDTH)
        if kind == "D":
            self.mixer = ChannelGatedDelta()
        elif kind == "G":
            self.mixer = GroupedAttention()
        else:
            self.mixer = MLA(rank, kind)
        self.ffn = nn.Sequential(
            nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH)
        )

    def forward(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor]:
        y, auxiliary = self.mixer(self.attn_norm(x), positions)
        x = x + y
        return x + self.ffn(self.ffn_norm(x)), auxiliary


class RetrievalModel(nn.Module):
    def __init__(self, config: Configuration) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, WIDTH)
        self.blocks = nn.ModuleList(Block(kind, config.rank) for kind in config.schedule)
        self.readout = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, VALUE_COUNT))

    def forward(self, tokens: Tensor, *, all_positions: bool = False) -> tuple[Tensor, Tensor]:
        positions = torch.arange(tokens.size(1), device=tokens.device)
        features = self.embed(tokens)
        auxiliary = []
        for block in self.blocks:
            features, penalty = block(features, positions)
            auxiliary.append(penalty)
        target = features if all_positions else features[:, -1]
        return self.readout(target), torch.stack(auxiliary).mean()
