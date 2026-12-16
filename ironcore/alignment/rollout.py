# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

"""Rollout utilities for GRPO with prefix KV-cache sharing.

This module provides efficient batched generation for GRPO rollouts,
expanding the KV-cache from [B] prompts to [B×G] completions after
prefill for parallel generation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ironcore.config.config_blockwise import get_attention_chunk_size
from ironcore.language_model import LanguageModel
from ironcore.layers.kv_cache import KVCacheManager
from ironcore.parallel import parallel_states
from ironcore.utils import profile_context

from .buffer import RolloutBuffer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .paged_graph import PagedRolloutGraph


def _build_rollout_output(
    prompt_ids: torch.Tensor,
    generated: torch.Tensor,
    log_probs_list: list[torch.Tensor],
    response_lengths: torch.Tensor,
    group_size: int,
    metadata: list[dict],
    prompt_attention_mask: torch.Tensor | None = None,
) -> RolloutBuffer:
    """Build RolloutBuffer from generation outputs (shared by both rollout paths)."""
    B, prompt_len = prompt_ids.shape
    G = group_size
    total_samples = B * G
    device = prompt_ids.device

    actual_len = len(log_probs_list)
    generated = generated[:, :actual_len]
    response_lengths = response_lengths.clamp(max=actual_len)

    expanded_prompts = prompt_ids.unsqueeze(1).expand(B, G, -1).reshape(total_samples, prompt_len)
    completion_ids = torch.cat([expanded_prompts, generated], dim=1)

    log_probs_stacked = torch.stack(log_probs_list, dim=1)
    old_log_probs = log_probs_stacked.sum(dim=1)

    # Offset by dp_rank * B so group_ids are globally unique across the data-parallel
    # group. compute_advantages() all-gathers rewards/group_ids across ranks and
    # normalizes per unique group_id; without this offset, group 0 on rank 0 and
    # group 0 on rank 1 (different prompts) would be pooled together.
    dp_rank = parallel_states.get_data_parallel_group_rank()
    group_ids = torch.arange(B, device=device).unsqueeze(1).expand(B, G).reshape(-1) + dp_rank * B

    expanded_metadata = []
    for meta in metadata:
        expanded_metadata.extend([meta.copy() for _ in range(G)])

    return RolloutBuffer(
        prompt_ids=prompt_ids,
        prompt_attention_mask=prompt_attention_mask
        if prompt_attention_mask is not None
        else torch.ones_like(prompt_ids),
        completion_ids=completion_ids,
        response_ids=generated,
        old_log_probs=old_log_probs,
        old_token_log_probs=log_probs_stacked,
        rewards=torch.zeros(total_samples, device=device),
        advantages=torch.zeros(total_samples, device=device),
        group_ids=group_ids,
        metadata=expanded_metadata,
        response_lengths=response_lengths,
    )


def _fsdp_done_check(done_mask: torch.Tensor, device: torch.device) -> bool | None:
    """Coordinate decode loop termination across FSDP data-parallel ranks.

    FSDP requires all ranks to call model.forward() the same number of times.
    When one rank's sequences finish before another's, the finished rank must
    keep issuing dummy forwards until all ranks are done.

    Must be called every decode step by ALL ranks simultaneously so the
    underlying dist.all_reduce collective is always balanced.

    Returns:
        True  — all FSDP ranks are done; break the loop.
        False — this rank is done but at least one other rank isn't; do a dummy forward.
        None  — this rank still has active sequences; proceed normally.
    """
    locally_active = not done_mask.all()

    if not dist.is_initialized():
        return None if locally_active else True

    # All ranks participate every step: 1 = still active, 0 = done.
    active_signal = torch.tensor(1 if locally_active else 0, dtype=torch.int8, device=device)
    dist.all_reduce(active_signal, op=dist.ReduceOp.MAX)

    any_rank_active = active_signal.item() > 0
    if not any_rank_active:
        return True  # Every rank finished — safe to break.
    if not locally_active:
        return False  # This rank is done but others aren't — dummy forward.
    return None  # This rank still has active sequences.


def _expand_kv_cache(
    past_key_values: Sequence[tuple[torch.Tensor, torch.Tensor]],
    group_size: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Expand KV-cache from [B, ...] to [B×G, ...].

    Each prompt's KV cache is replicated G times to generate G completions.

    Args:
        past_key_values: List of (key, value) tuples per layer
            key: [B, prompt_len, num_heads, head_dim]
        group_size: Number of completions per prompt (G)

    Returns:
        Expanded KV-cache list with [B×G, prompt_len, num_heads, head_dim]
    """
    expanded_kv = []

    for layer_kv in past_key_values:
        key, value = layer_kv
        # key: [B, prompt_len, num_heads, head_dim]

        # Optimization: repeat each sample G times.
        # repeat_interleave ensures contiguous layout which is safer for optimized attention kernels.
        expanded_key = key.repeat_interleave(group_size, dim=0)
        expanded_value = value.repeat_interleave(group_size, dim=0)

        expanded_kv.append((expanded_key, expanded_value))

    return expanded_kv


def _sample_tokens_batched(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    top_k: int,
    do_sample: bool,
    tp_group=None,
) -> torch.Tensor:
    """Sample tokens for entire batch at once.

    Args:
        logits: [batch, vocab] unnormalized logits
        temperature: Sampling temperature
        top_p: Nucleus sampling threshold
        top_k: Top-k cutoff (0 = disabled)
        do_sample: If False, use greedy decoding
        tp_group: Tensor parallel group for broadcast (if sampling)

    Returns:
        [batch, 1] sampled token IDs
    """
    if not do_sample:
        return logits.argmax(dim=-1, keepdim=True)

    return _sample_filtered_logits(_filter_logits(logits, temperature, top_p, top_k), tp_group)


def _sample_filtered_logits(logits: torch.Tensor, tp_group) -> torch.Tensor:
    sampled = torch.multinomial(logits.softmax(dim=-1), num_samples=1)
    # Under TP with stochastic sampling, broadcast from rank 0
    # (greedy is deterministic so all ranks agree without communication)
    if tp_group is not None:
        dist.broadcast(sampled, src=0, group=tp_group)

    return sampled


def _filter_logits(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    top_k: int,
) -> torch.Tensor:
    """Apply the same temperature / top-k / top-p filtering used at sample time.

    ``_compute_token_log_probs_batched`` MUST be called on these filtered
    logits so the recorded ``old_log_probs`` correspond to the behaviour
    policy that actually generated the tokens (temperature-scaled, top-p
    filtered). Using raw logits makes the IS-ratio denominator describe a
    different distribution. (Fable issue #70.)
    """
    if temperature != 1.0:
        logits = logits / temperature
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        kth_vals = logits.topk(top_k, dim=-1).values[..., -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < kth_vals, float("-inf"))
    if top_p < 1.0:
        sorted_logits, sorted_idx = logits.sort(dim=-1, descending=True)
        sorted_probs = sorted_logits.softmax(dim=-1)
        cumprobs = sorted_probs.cumsum(dim=-1)
        remove = cumprobs - sorted_probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = logits.scatter(-1, sorted_idx, sorted_logits)
    return logits


def _compute_token_log_probs_batched(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute log probability of token_ids from logits.

    Args:
        logits: [batch, vocab] logits (already temperature/top-p/top-k filtered
            by the sampling path — see _filter_logits)
        token_ids: [batch] token IDs

    Returns:
        [batch] log probabilities
    """
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return log_probs.gather(dim=-1, index=token_ids.unsqueeze(-1)).squeeze(-1)


def _sample_with_log_probs(logits, temperature, top_p, top_k, do_sample, tp_group):
    filtered = _filter_logits(logits, temperature, top_p, top_k)
    tokens = (
        _sample_filtered_logits(filtered, tp_group)
        if do_sample
        else logits.argmax(dim=-1, keepdim=True)
    )
    return tokens, _compute_token_log_probs_batched(filtered, tokens.squeeze(-1))


def _left_padded_prefill_kwargs(
    mask: torch.Tensor, *, chunked_attention: bool = False
) -> dict[str, torch.Tensor]:
    attention_mask = mask[:, None, None, :]
    if not chunked_attention:
        width = mask.size(1)
        attention_mask = (
            attention_mask & torch.ones(width, width, device=mask.device, dtype=torch.bool).tril()
        )
    return {
        "position_ids": (mask.long().cumsum(-1) - 1).clamp(min=0),
        "attention_mask": attention_mask,
    }


def _prefill_rollout(model, prompt_ids, padding_mask=None, **kwargs):
    """Preserve external policy APIs and configure native prefill."""
    policy = getattr(model, "module", model)
    chunk_size = None
    if isinstance(policy, LanguageModel):
        chunk_size = get_attention_chunk_size(policy.config)
        if not policy.training:
            kwargs["last_token_logits"] = True
    if padding_mask is not None:
        kwargs.update(
            _left_padded_prefill_kwargs(
                padding_mask,
                chunked_attention=chunk_size is not None and prompt_ids.size(1) > chunk_size,
            )
        )
    return model(prompt_ids, labels=None, use_cache=True, **kwargs)


@torch.no_grad()
def generate_rollouts_batched(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    group_size: int,
    metadata: list[dict],
    max_new_tokens: int = 512,
    temperature: float = 1.0,
    top_p: float = 0.9,
    top_k: int = 0,
    do_sample: bool = True,
    eos_token_id: int | None = None,
    prompt_attention_mask: torch.Tensor | None = None,
    *,
    use_preallocated_kv: bool = False,
) -> RolloutBuffer:
    """Generate G completions per prompt with BATCHED prefix KV-cache.

    Algorithm:
    1. Prefill prompts [B, prompt_len] -> prefix_kv, prefill_logits
    2. Expand prefix_kv: [B, ...] -> [B×G, ...] by repeating each G times
    3. Sample first tokens from prefill_logits (batched)
    4. Autoregressively generate all B×G sequences in parallel

    Args:
        model: Language model with forward(use_cache=True) support
        prompt_ids: [B, prompt_len] prompt token IDs
        group_size: Number of completions per prompt (G)
        metadata: List of metadata dicts for each prompt [B]
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling threshold
        top_k: Top-k cutoff
        do_sample: If False, use greedy decoding
        eos_token_id: EOS token ID for early stopping
        use_preallocated_kv: Seed a dense cache and append decode KV in place.

    Returns:
        RolloutBuffer with completions, log probs, and metadata
    """
    B, prompt_len = prompt_ids.shape
    G = group_size
    device = prompt_ids.device
    cache = None
    if use_preallocated_kv:
        config = getattr(model, "module", model).config
        if model.training or config.model.is_gemma4:
            raise ValueError("Preallocated rollout KV requires an eval-mode non-Gemma4 model")
        cache = KVCacheManager(config)
    padded = prompt_attention_mask is not None and not bool(prompt_attention_mask.all())
    mask = None
    if padded:
        mask = prompt_attention_mask.to(device).bool()
        if (mask[:, 1:].int() < mask[:, :-1].int()).any() or (~mask[:, -1]).any():
            raise ValueError("Batched rollout requires nonempty, left-padded prompts")
    total_samples = B * G

    # Get TP group if applicable
    tp_group = None
    if (
        dist.is_initialized()
        and parallel_states.is_model_parallel_initialized()
        and parallel_states.get_tensor_model_parallel_world_size() > 1
    ):
        tp_group = parallel_states.get_tensor_model_parallel_group()

    # === Step 1: Prefill all prompts ===
    # The cache is local to this call. Always prefill from the live policy,
    # so an optimizer step cannot leave a reusable prefix from older weights.
    with profile_context("grpo_prefill"):
        prefill_logits, prefix_kv = _prefill_rollout(
            model, prompt_ids, padding_mask=mask, past_key_values=None
        )
    # prefill_logits: [B, 1, vocab] for the native inference path
    # prefix_kv: List of (key, value) per layer
    #   key: [B, prompt_len, num_heads, head_dim]

    # === Step 2: Expand KV-cache to [B×G, ...] ===
    with profile_context("grpo_kv_expand"):
        if cache is None:
            past_kv = _expand_kv_cache(prefix_kv, G)
        else:
            if max_new_tokens > 1:
                cache.initialize_from_prefix(prefix_kv, G, prompt_len + max_new_tokens - 1)
            past_kv = None
        del prefix_kv

    # === Step 3: Sample first tokens ===
    with profile_context("grpo_sampling"):
        # Get logits at last position
        last_logits = prefill_logits[:, -1, :]  # [B, vocab]

        # Expand logits for G samples per prompt: [B, vocab] -> [B*G, vocab]
        expanded_logits = last_logits.unsqueeze(1).expand(B, G, -1).reshape(total_samples, -1)

        # Sample first tokens for all B×G
        first_tokens = _sample_tokens_batched(
            expanded_logits, temperature, top_p, top_k, do_sample, tp_group
        )
        # first_tokens: [B×G, 1]

        # Compute log probs for first tokens — use the SAME filtered logits
        # that sampling used, so old_log_probs describe the behaviour policy.
        # (Fable issue #70.)
        filtered_logits = _filter_logits(expanded_logits, temperature, top_p, top_k)
        first_log_probs = _compute_token_log_probs_batched(
            filtered_logits, first_tokens.squeeze(-1)
        )

    # === Step 4: Autoregressive generation (batched) ===
    # Pre-allocate tensors for efficiency
    generated = torch.zeros((total_samples, max_new_tokens), dtype=torch.long, device=device)
    generated[:, 0] = first_tokens.squeeze(-1)

    log_probs_list = [first_log_probs]
    done_mask = torch.zeros(total_samples, dtype=torch.bool, device=device)
    # response_lengths[i] = number of tokens generated for sequence i (EOS inclusive, padding exclusive)
    response_lengths = torch.full((total_samples,), max_new_tokens, dtype=torch.long, device=device)
    # Check if any first tokens are EOS
    if eos_token_id is not None:
        newly_done = first_tokens.squeeze(-1) == eos_token_id
        response_lengths[newly_done] = 1
        done_mask = done_mask | newly_done

    with profile_context("grpo_decode_loop"):
        # When using FSDP with multiple ranks, different prompts can produce
        # different generation lengths.  Without synchronisation the rank that
        # finishes early skips FSDP all-gathers, deadlocking the other rank.
        # We communicate done status via all_reduce on the default process group
        # (separate from FSDP's PG) before each forward, so both ranks always
        # call forward the same number of times.

        for t in range(1, max_new_tokens):
            decode_kwargs = {}
            if padded:
                expanded_mask = mask.repeat_interleave(G, dim=0)
                keys = torch.cat(
                    [expanded_mask, torch.ones(total_samples, t, device=device, dtype=torch.bool)],
                    dim=1,
                )
                decode_kwargs = {
                    "attention_mask": keys[:, None, None, :],
                    "position_ids": expanded_mask.sum(-1, keepdim=True) + t - 1,
                }
            done_result = _fsdp_done_check(done_mask, device)
            if done_result is True:
                break

            if cache is None:
                decode_kwargs.update(use_cache=True, past_key_values=past_kv)
            else:
                decode_kwargs.update(kv_cache_manager=cache, cache_position=prompt_len + t - 1)

            logits, past_kv = model.forward(
                generated[:, t - 1 : t],  # Only last token
                labels=None,
                **decode_kwargs,
            )
            if done_result is False:
                # Dummy forward to keep FSDP collective ordering in sync.
                continue
            # logits: [B×G, 1, vocab]

            next_logits = logits[:, 0, :]  # [B×G, vocab]

            next_tokens = _sample_tokens_batched(
                next_logits, temperature, top_p, top_k, do_sample, tp_group
            )
            # next_tokens: [B×G, 1]

            # Compute log probs from filtered logits matching the sampling
            # distribution. (Fable issue #70.)
            filtered_next = _filter_logits(next_logits, temperature, top_p, top_k)
            next_log_probs = _compute_token_log_probs_batched(
                filtered_next, next_tokens.squeeze(-1)
            )

            # Mask log probs for sequences that are already done
            if eos_token_id is not None:
                newly_done = (~done_mask) & (next_tokens.squeeze(-1) == eos_token_id)
                response_lengths[newly_done] = t + 1  # +1: EOS token is included
                log_probs_list.append(next_log_probs * (~done_mask).float())
                done_mask = done_mask | newly_done
            else:
                log_probs_list.append(next_log_probs)

            generated[:, t] = next_tokens.squeeze(-1)

    return _build_rollout_output(
        prompt_ids,
        generated,
        log_probs_list,
        response_lengths,
        group_size,
        metadata,
        prompt_attention_mask=prompt_attention_mask,
    )


# Alias for backward compatibility
generate_rollouts_with_prefix_cache = generate_rollouts_batched


@torch.no_grad()
def generate_rollouts_paged(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    group_size: int,
    metadata: list[dict],
    max_new_tokens: int = 512,
    temperature: float = 1.0,
    top_p: float = 0.9,
    top_k: int = 0,
    do_sample: bool = True,
    eos_token_id: int | None = None,
    prompt_lengths: torch.Tensor | None = None,
    prompt_attention_mask: torch.Tensor | None = None,
    *,
    paged_graph: PagedRolloutGraph | None = None,
) -> RolloutBuffer:
    """Generate G completions per prompt using block-based paged KV cache.

    Algorithm:
    1. Prefill the batch and import valid KV into block cache (seq_id=0..B-1)
    2. Share prefix blocks: for each prompt, replicate block table to G destinations
        (full blocks are shared and partial tail blocks are copied)
    3. Autoregressively decode all B×G sequences in parallel
    4. Free all sequences

    Args:
        model: Language model with block_kv_cache_manager support
        prompt_ids: [B, prompt_len] prompt token IDs. Padded inputs require
            ``prompt_attention_mask`` or right-padded ``prompt_lengths``.
        group_size: Number of completions per prompt (G)
        metadata: List of metadata dicts for each prompt [B]
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling threshold
        top_k: Top-k cutoff
        do_sample: If False, use greedy decoding
        eos_token_id: EOS token ID for early stopping
        prompt_lengths: Optional [B] int tensor of true (unpadded) prompt lengths.
            Without a mask, these lengths describe right-padded inputs.
        prompt_attention_mask: Optional [B, prompt_len] mask of valid tokens.
            Padding is masked during prefill. The buffer stores left-padded
            prompts and their mask for consistent training-time rescoring.
        paged_graph: Optional trainer-owned decode graph and persistent page pool.

    Returns:
        RolloutBuffer with completions, log probs, and metadata
    """
    B, prompt_len = prompt_ids.shape
    G = group_size
    device = prompt_ids.device
    total_samples = B * G
    if B == 0 or prompt_len == 0 or G <= 0 or max_new_tokens <= 0:
        raise ValueError("Paged rollout requires nonempty prompts and positive generation sizes")
    if len(metadata) != B:
        raise ValueError("Paged rollout metadata must contain one entry per prompt")
    if prompt_lengths is not None:
        if prompt_lengths.dtype == torch.bool or prompt_lengths.is_floating_point():
            raise ValueError("Prompt lengths must be an integer tensor")
        if prompt_lengths.shape != (B,) or bool(
            ((prompt_lengths <= 0) | (prompt_lengths > prompt_len)).any()
        ):
            raise ValueError("Prompt lengths must be in [1, prompt width]")
    if prompt_attention_mask is not None:
        if prompt_attention_mask.shape != prompt_ids.shape:
            raise ValueError("Prompt attention mask must match prompt IDs")
        prompt_mask = prompt_attention_mask.to(device=device, dtype=torch.bool)
        lengths = prompt_mask.sum(-1)
        if prompt_lengths is not None and not torch.equal(lengths, prompt_lengths.to(device)):
            raise ValueError("Prompt lengths disagree with the attention mask")
    elif prompt_lengths is not None:
        lengths = prompt_lengths.to(device=device, dtype=torch.long)
        prompt_mask = torch.arange(prompt_len, device=device)[None, :] < lengths[:, None]
    else:
        lengths = torch.full((B,), prompt_len, device=device, dtype=torch.long)
        prompt_mask = torch.ones_like(prompt_ids, dtype=torch.bool)
    true_lengths = lengths.tolist()
    if min(true_lengths) == 0:
        raise ValueError("Paged rollout prompts must contain at least one valid token")
    padded = min(true_lengths) < prompt_len
    if padded:
        # Preserve the response boundary at prompt_len for loss masks and
        # behavior-policy log probabilities, regardless of input padding side.
        normalized = torch.zeros_like(prompt_ids)
        for row, length in enumerate(true_lengths):
            normalized[row, -length:] = prompt_ids[row, prompt_mask[row]]
        prompt_ids = normalized
        prompt_mask = torch.arange(prompt_len, device=device)[None, :] >= (
            prompt_len - lengths[:, None]
        )

    unwrapped_model = model
    if hasattr(model, "module"):
        unwrapped_model = model.module

    # Switch to eval mode so block_kv_cache_manager path is active in forward()
    was_training = model.training
    if was_training:
        model.eval()

    allocated_seq_ids = []
    bkv = paged_graph.cache if paged_graph is not None else unwrapped_model.block_kv_cache_manager
    share_prefix = (
        bkv.share_prefix if paged_graph is not None else unwrapped_model.share_prefix_cache
    )
    free_sequence = (
        bkv.free_sequence if paged_graph is not None else unwrapped_model.free_sequence_cache
    )
    decode_model = paged_graph.policy if paged_graph is not None else model
    decode_kwargs = {"block_kv_cache_manager": bkv} if paged_graph is not None else {}
    try:
        if was_training and bkv is not None and not bkv.is_initialized:
            unwrapped_model.initialize_cache(B + total_samples, device)
        if bkv is None or not bkv.is_initialized:
            raise RuntimeError(
                "Block KV cache not available. Set kv_cache.use_paged=true in config."
            )
        if bkv.block_tables.size(0) < B + total_samples:
            raise ValueError("Paged rollout cache must hold B prompts plus B*G completions")
        if bool(bkv.num_valid_blocks[: B + total_samples].any()):
            raise ValueError("Paged rollout requires empty prompt and completion cache slots")

        # Get TP group if applicable
        tp_group = None
        if (
            dist.is_initialized()
            and parallel_states.is_model_parallel_initialized()
            and parallel_states.get_tensor_model_parallel_world_size() > 1
        ):
            tp_group = parallel_states.get_tensor_model_parallel_group()

        # === Step 1: Prefill the batch and write only valid KV into pages ===
        with profile_context("grpo_paged_prefill"):
            logits, prefix_kv = _prefill_rollout(
                model, prompt_ids, padding_mask=prompt_mask if padded else None
            )
            prompt_seq_ids = list(range(B))
            allocated_seq_ids.extend(prompt_seq_ids)
            bkv.write_prefill_batched(prompt_seq_ids, true_lengths, prefix_kv)
            prefill_logits = logits[:, -1, :].clone()
            del logits, prefix_kv

        # === Step 2: Share prefix blocks ===
        # Completion seq_ids live at [B, B+total_samples) so they don't collide
        # with prompt seq_ids [0, B).
        completion_seq_ids = list(range(B, B + total_samples))
        with profile_context("grpo_paged_share"):
            for i in range(B):
                src = i
                dsts = list(range(B + i * G, B + i * G + G))
                allocated_seq_ids.extend(dsts)
                share_prefix(src, dsts)

        # === Step 3: Sample first tokens (batched) ===
        with profile_context("grpo_paged_sampling"):
            expanded_logits = (
                prefill_logits.unsqueeze(1).expand(B, G, -1).reshape(total_samples, -1)
            )
            first_tokens, first_log_probs = _sample_with_log_probs(
                expanded_logits, temperature, top_p, top_k, do_sample, tp_group
            )

        # === Step 4: Autoregressive decode (all B×G in parallel) ===
        generated = torch.zeros((total_samples, max_new_tokens), dtype=torch.long, device=device)
        generated[:, 0] = first_tokens.squeeze(-1)

        log_probs_list = [first_log_probs]
        done_mask = torch.zeros(total_samples, dtype=torch.bool, device=device)
        response_lengths = torch.full(
            (total_samples,), max_new_tokens, dtype=torch.long, device=device
        )

        if eos_token_id is not None:
            newly_done = first_tokens.squeeze(-1) == eos_token_id
            response_lengths.masked_fill_(newly_done, 1)
            done_mask = done_mask | newly_done

        use_graph = False
        if paged_graph is not None and max_new_tokens > 1:
            device_seq_ids = torch.arange(B, B + total_samples, device=device)
            use_graph = paged_graph.prepare(
                device_seq_ids,
                [length + max_new_tokens - 1 for length in true_lengths for _ in range(G)],
            )

        with profile_context("grpo_paged_decode_loop"):
            for t in range(1, max_new_tokens):
                if eos_token_id is None:
                    done_result = None
                elif paged_graph is not None:
                    # The native replicated policy has no decode collectives.
                    done_result = True if done_mask.all() else None
                else:
                    done_result = _fsdp_done_check(done_mask, device)
                if done_result is True:
                    break
                if done_result is False:
                    # Dummy forward: use full batch with all completion seq_ids
                    # to keep FSDP param-gather shapes consistent across ranks.
                    # Done sequences write into cache but results are ignored.
                    model.forward(
                        generated[:, t - 1 : t],
                        labels=None,
                        seq_id=completion_seq_ids,
                    )
                    continue

                cur_tokens = generated[:, t - 1 : t]
                active_mask = ~done_mask

                with profile_context("grpo_paged_decode_forward"):
                    logits = paged_graph.decode(cur_tokens) if use_graph else None
                    if logits is None:
                        use_graph = False
                        logits, _ = decode_model.forward(
                            cur_tokens, labels=None, seq_id=completion_seq_ids, **decode_kwargs
                        )

                    # Forward the full batch for FSDP and for static graph shapes.
                    # Advance only sequences that were active for this token.
                    if paged_graph is not None:
                        bkv.token_positions.index_add_(0, device_seq_ids, active_mask.long())
                    elif eos_token_id is None:
                        unwrapped_model.advance_cache_position(completion_seq_ids, 1)
                    else:
                        active_seq_ids = [
                            sid
                            for sid, done in zip(completion_seq_ids, done_mask, strict=True)
                            if not done
                        ]
                        if active_seq_ids:
                            unwrapped_model.advance_cache_position(active_seq_ids, 1)

                with profile_context("grpo_paged_sampling"):
                    next_logits = logits[:, 0, :]
                    if eos_token_id is not None:
                        next_logits = next_logits.masked_fill(~active_mask[:, None], 0.0)
                    next_tokens, next_log_probs = _sample_with_log_probs(
                        next_logits, temperature, top_p, top_k, do_sample, tp_group
                    )

                # Always mask log probs for done sequences
                log_probs_list.append(next_log_probs * active_mask.float())

                if eos_token_id is not None:
                    newly_done = active_mask & (next_tokens.squeeze(-1) == eos_token_id)
                    response_lengths.masked_fill_(newly_done, t + 1)
                    done_mask = done_mask | newly_done

                generated[:, t] = next_tokens.squeeze(-1)

        return _build_rollout_output(
            prompt_ids,
            generated,
            log_probs_list,
            response_lengths,
            group_size,
            metadata,
            prompt_attention_mask=prompt_mask,
        )
    finally:
        try:
            for sid in reversed(allocated_seq_ids):
                free_sequence(sid)
        finally:
            if was_training:
                model.train()
