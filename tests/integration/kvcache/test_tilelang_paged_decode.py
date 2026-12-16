# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from tests.fixtures.config_fixtures import create_test_config
from torch.nn import functional as F

from ironcore.alignment.rollout import generate_rollouts_paged
from ironcore.config.config_model import KVCacheConfig, PositionalEmbeddingConfig
from ironcore.global_vars import global_states_cleanup, set_global_states
from ironcore.language_model import LanguageModel
from ironcore.layers.paged_attention import try_paged_decode
from ironcore.models import transformer
from ironcore.parallel import parallel_states

pytestmark = pytest.mark.cuda


def require_tilelang(dtype):
    if torch.version.hip is not None:
        pytest.skip("TileLang paged decode requires NVIDIA CUDA")
    major, minor = torch.cuda.get_device_capability()
    if major != 8 and ((major, minor) != (7, 5) or dtype != torch.float16):
        pytest.skip("Unsupported CUDA architecture for this dtype")
    pytest.importorskip("tilelang")


@pytest.mark.parametrize("dtype,head_dim", [(torch.float16, 128), (torch.bfloat16, 64)])
@pytest.mark.parametrize("explicit_mask", [False, True])
@torch.no_grad()
def test_tilelang_reads_noncontiguous_pages_and_applies_masks(dtype, head_dim, explicit_mask):
    require_tilelang(dtype)
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(42)
    lengths = torch.tensor([35, 0, 15, 171], device=device)
    table = torch.randperm(48, device=device, generator=generator).view(4, 12)
    table[0, 3:] = -1
    table[1] = -1
    table[2, 1:] = -1
    table[3, 11:] = -1
    keys = torch.randn((48, 16, 2, head_dim), device=device, dtype=dtype, generator=generator)
    values = torch.randn(keys.shape, device=device, dtype=dtype, generator=generator)
    query = torch.randn((3, 1, 6, head_dim), device=device, dtype=dtype, generator=generator)
    ids = torch.tensor([3, 0, 2], device=device)
    positions = torch.arange(171, device=device)
    valid = positions < lengths[ids, None]
    mask = None
    if explicit_mask:
        valid = valid & (positions % 3 != 0)
        valid[0, :64] = False  # An empty split followed by valid tokens.
        valid[1] = False
        mask = valid[:, None, None, :]

    def contiguous(cache):
        return cache[table[ids].clamp_min(0)].flatten(1, 2)[:, :171].transpose(1, 2).float()

    scale = 0.19
    expected = F.scaled_dot_product_attention(
        query.transpose(1, 2).float(),
        contiguous(keys).repeat_interleave(3, dim=1),
        contiguous(values).repeat_interleave(3, dim=1),
        attn_mask=valid[:, None, None, :],
        scale=scale,
    ).reshape(query.shape[0], 1, -1)
    actual = try_paged_decode(query, keys, values, table, lengths, ids, mask, scale)
    assert actual is not None
    torch.testing.assert_close(actual.float(), expected, atol=0.006, rtol=0.02)
    if explicit_mask:
        assert actual[1].count_nonzero() == 0


@torch.no_grad()
def test_grpo_paged_decode_dispatch_and_fallback(monkeypatch):
    dtype = torch.float16
    require_tilelang(dtype)
    device = torch.device("cuda")
    config = create_test_config(
        d_model=256,
        d_ffn=384,
        num_layers=2,
        num_attention_heads=4,
        num_attention_groups=2,
        head_dim=64,
        max_seq_len=64,
        precision="float16",
    )
    config.model.positional_embedding = PositionalEmbeddingConfig(type="rope")
    config.model.kv_cache = KVCacheConfig(use_paged=True, max_batch_size=6, max_seq_length=64)
    tokenizer = SimpleNamespace(vocab_size=128, padded_vocab_size=128)
    monkeypatch.setattr("ironcore.global_vars.build_tokenizer", lambda _: tokenizer)
    set_global_states(config)
    parallel_states.initialize_model_parallel(1, 1)
    try:
        model = LanguageModel(config).to(device=device, dtype=dtype).eval()
        shared_weight = model.embedding.word_embeddings.weight
        model.initialize_cache(6, device, dtype)
        ids = torch.arange(66, device=device).view(2, 33) + 3
        lengths = torch.tensor([15, 33], device=device)

        def rollout(backend):
            config.model.kv_cache.paged_decode_backend = backend
            return generate_rollouts_paged(
                model, ids, 2, [{}, {}], max_new_tokens=4, do_sample=False, prompt_lengths=lengths
            )

        original_forward = model.forward
        projection_lengths = []

        def record_projection(_module, inputs):
            projection_lengths.append(inputs[0].size(1))

        def full_logits_forward(*args, **kwargs):
            kwargs.pop("last_token_logits", None)
            return original_forward(*args, **kwargs)

        with monkeypatch.context() as full_logits:
            full_logits.setattr(model, "forward", full_logits_forward)
            reference = rollout("torch")

        handle = model.output_layernorm.register_forward_pre_hook(record_projection)
        try:
            reduced = rollout("torch")
        finally:
            handle.remove()
        assert projection_lengths[0] == 1
        torch.testing.assert_close(reduced.response_ids, reference.response_ids)
        torch.testing.assert_close(
            reduced.old_token_log_probs, reference.old_token_log_probs, atol=0.003, rtol=0
        )
        config.trainer.attention_chunk_size = 8
        chunked = rollout("torch")
        torch.testing.assert_close(chunked.response_ids, reduced.response_ids)
        torch.testing.assert_close(
            chunked.old_token_log_probs, reduced.old_token_log_probs, atol=0.003, rtol=0
        )
        calls = []

        def verify_tilelang(*args):
            assert args[6] is None  # The cache lengths supply the implicit mask.
            result = try_paged_decode(*args)
            assert result is not None
            calls.append(result.shape)
            return result

        monkeypatch.setattr(transformer, "try_paged_decode", verify_tilelang)
        actual = rollout("auto")
        assert calls == [(4, 1, 256)] * 6
        torch.testing.assert_close(actual.response_ids, reference.response_ids)
        torch.testing.assert_close(
            actual.old_token_log_probs, reference.old_token_log_probs, atol=0.003, rtol=0
        )

        monkeypatch.setattr(transformer, "try_paged_decode", lambda *args: None)
        fallback = rollout("auto")
        torch.testing.assert_close(fallback.response_ids, reference.response_ids)
        torch.testing.assert_close(
            fallback.old_token_log_probs, chunked.old_token_log_probs, atol=0, rtol=0
        )

        config.model.kv_cache.paged_decode_backend = "torch"
        served_reference = model.generate(ids[:1, :15], max_new_tokens=4)
        config.model.kv_cache.paged_decode_backend = "auto"
        monkeypatch.setattr(transformer, "try_paged_decode", verify_tilelang)
        calls.clear()
        served = model.generate(ids[:1, :15], max_new_tokens=4)
        torch.testing.assert_close(served, served_reference)
        assert calls == [(1, 1, 256)] * 6
        cache = model.block_kv_cache_manager
        assert cache is not None and not cache.is_initialized
        assert not cache.physical_key_caches and not cache.physical_value_caches

        with monkeypatch.context() as failing_decode:

            def fail_decode(*args):
                raise RuntimeError("injected paged decode error")

            failing_decode.setattr(transformer, "try_paged_decode", fail_decode)
            with pytest.raises(RuntimeError, match="injected paged decode error"):
                model.generate(ids[:1, :15], max_new_tokens=4)
        assert not cache.is_initialized

        model.initialize_cache(2, device, dtype)
        assert cache.is_initialized
        with torch.enable_grad(), pytest.raises(ValueError, match="gradients disabled"):
            model(ids[:1, :8], seq_id=0)
        model.train()
        assert not cache.is_initialized
        with pytest.raises(ValueError, match="Initialize the paged KV cache in eval mode"):
            model.initialize_cache(2, device, dtype)
        with torch.enable_grad():
            loss = model(ids[:, :8], labels=ids[:, :8])
            loss.backward()
        assert model.embedding.word_embeddings.weight is shared_weight
        assert shared_weight.grad is not None and shared_weight.grad.isfinite().all()
        assert len(calls) == 6
    finally:
        parallel_states.destroy_model_parallel()
        global_states_cleanup()
