# Copyright (c) 2025-2026 Jaegeun Han
# SPDX-License-Identifier: Apache-2.0
"""FlashAttention must follow SDPA's AMP boundary for FP32 master parameters."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from tests.fixtures.config_fixtures import create_small_test_config

from ironcore.layers import attention as module


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("cached_kv", [False, True])
def test_flash_autocast_accepts_promoted_queries_and_preserves_gradients(
    monkeypatch: pytest.MonkeyPatch, device: str, cached_kv: bool
) -> None:
    config = create_small_test_config(
        d_model=32, num_attention_heads=2, num_attention_groups=1, head_dim=16, max_seq_len=16
    )
    attention = module.Attention(config).to(device)
    backend = module.flash_attn_varlen_func
    if device == "cuda" and backend is None:
        pytest.skip("Optional FlashAttention is not installed")
    calls = []

    def checked_backend(query, key, value, *args, **kwargs):
        assert query.dtype == key.dtype == value.dtype == torch.bfloat16
        calls.append(query.dtype)
        if device == "cuda":
            return backend(query, key, value, *args, **kwargs)
        query = query.reshape(2, 7, 2, 16).transpose(1, 2)
        key = key.reshape(2, 7, 1, 16).transpose(1, 2).repeat_interleave(2, 1)
        value = value.reshape(2, 7, 1, 16).transpose(1, 2).repeat_interleave(2, 1)
        return (
            F.scaled_dot_product_attention(query, key, value, is_causal=True)
            .transpose(1, 2)
            .reshape(14, 2, 16)
        )

    monkeypatch.setattr(module, "flash_attn_varlen_func", checked_backend)
    torch.manual_seed(47)
    q = torch.randn(2, 7, 2, 16, device=device, requires_grad=True)
    kv_dtype = torch.bfloat16 if cached_kv else torch.float32
    k = torch.randn(2, 7, 1, 16, device=device, dtype=kv_dtype, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    reference = [tensor.detach().clone().requires_grad_() for tensor in (q, k, v)]
    with torch.autocast(device, dtype=torch.bfloat16):
        if device == "cuda":
            config.trainer.use_flash_attn = True
            actual = attention(q, k, v)
        else:
            actual = attention._flash_attention(q, k, v, 7, 7)
        rq, rk, rv = reference
        rq, rk, rv = (tensor.to(torch.bfloat16) for tensor in (rq, rk, rv))
        expected = (
            F.scaled_dot_product_attention(
                rq.transpose(1, 2),
                rk.transpose(1, 2).repeat_interleave(2, 1),
                rv.transpose(1, 2).repeat_interleave(2, 1),
                is_causal=True,
            )
            .transpose(1, 2)
            .reshape(2, 7, 32)
        )
    assert calls == [torch.bfloat16]
    coefficient = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(actual, (q, k, v), coefficient)
    expected_grads = torch.autograd.grad(expected, reference, coefficient)
    for result, target in [(actual, expected), *zip(actual_grads, expected_grads, strict=True)]:
        if device == "cpu":
            torch.testing.assert_close(result, target, atol=0, rtol=0)
        else:
            assert torch.isfinite(result).all()
            assert (result.float() - target.float()).norm() <= 0.02 * target.float().norm() + 1e-3


def test_float32_attention_uses_sdpa_when_flash_is_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = create_small_test_config(
        d_model=32, num_attention_heads=2, num_attention_groups=2, head_dim=16, max_seq_len=16
    )
    config.trainer.use_flash_attn = True

    def reject_flash(*args, **kwargs):
        pytest.fail("FP32 attention must retain full precision through SDPA")

    monkeypatch.setattr(module, "flash_attn_varlen_func", reject_flash)
    attention = module.Attention(config)
    query = torch.randn(1, 7, 2, 16)
    actual = attention(query, query, query)
    expected = (
        F.scaled_dot_product_attention(
            query.transpose(1, 2), query.transpose(1, 2), query.transpose(1, 2), is_causal=True
        )
        .transpose(1, 2)
        .reshape(1, 7, 32)
    )
    torch.testing.assert_close(actual, expected)
