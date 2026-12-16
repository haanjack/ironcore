# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.nn import functional as F

from ironcore.layers.decode_fusion import (
    try_fused_decode_rms_norm,
    try_fused_decode_rope,
    try_fused_decode_swiglu,
)
from ironcore.layers.paged_kv_write import prepare_paged_decode_slots, write_kv_at_slots
from ironcore.layers.positional_embedding.rotary import RotaryPositionalEmbedding

pytestmark = pytest.mark.cuda


@pytest.fixture
def cuda_generator():
    if torch.version.hip is not None or not torch.cuda.is_bf16_supported():
        pytest.skip("Decode fusion requires NVIDIA BF16")
    pytest.importorskip("triton")
    return torch.Generator(device="cuda").manual_seed(129)


@pytest.mark.parametrize("head_dim", [64, 128])
@torch.no_grad()
def test_decode_rope_preserves_bf16_rounding_with_a_strided_key(cuda_generator, head_dim):
    options = {"device": "cuda", "dtype": torch.bfloat16, "generator": cuda_generator}
    rope = RotaryPositionalEmbedding(head_dim, max_seq_len=512).to("cuda")
    query = torch.randn((16, 1, 14, head_dim), **options)
    key, _ = torch.randn((16, 1, 4, head_dim), **options).chunk(2, dim=2)
    assert not key.is_contiguous()
    positions = torch.randint(512, (16, 1), device="cuda", generator=cuda_generator)
    actual = try_fused_decode_rope(query, key, positions, rope.sin_emb, rope.cos_emb)
    assert actual is not None
    for fused, original in zip(actual, (query, key), strict=True):
        reference = rope.forward_with_cached_positions(original, positions)
        torch.testing.assert_close(fused, reference, atol=0, rtol=0)


@pytest.mark.parametrize("width", [896, 1536, 3584])
@pytest.mark.parametrize("add_residual", [False, True])
@pytest.mark.parametrize("bf16_output", [False, True])
@torch.no_grad()
def test_decode_rms_norm_matches_autocast_rounding(
    cuda_generator, width, add_residual, bf16_output
):
    options = {"device": "cuda", "dtype": torch.bfloat16, "generator": cuda_generator}
    x = torch.randn((16, 1, width), **options)
    weight = torch.randn((width,), **options)
    addend = torch.randn(x.shape, **options) if add_residual else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        original_residual = x + addend if addend is not None else x
        original_norm = F.rms_norm(original_residual, (width,), weight, 1e-6)
        result = try_fused_decode_rms_norm(x, weight, 1e-6, addend, bf16_output=bf16_output)
    assert result is not None
    actual_residual, actual_norm = result
    expected_norm = original_norm.to(torch.bfloat16) if bf16_output else original_norm
    torch.testing.assert_close(actual_residual, original_residual, atol=0, rtol=0)
    torch.testing.assert_close(actual_norm, expected_norm, atol=0, rtol=0)


@torch.no_grad()
def test_decode_swiglu_preserves_bf16_activation_rounding(cuda_generator):
    bits = torch.arange(1 << 16, device="cuda", dtype=torch.int32).to(torch.int16)
    gate = bits.view(torch.bfloat16)
    gate = gate[torch.isfinite(gate)].reshape(1, 1, -1)
    up = torch.randn(gate.shape, device="cuda", dtype=gate.dtype, generator=cuda_generator)
    actual = try_fused_decode_swiglu(torch.cat((gate, up), dim=-1))
    assert actual is not None
    torch.testing.assert_close(actual, F.silu(gate) * up, atol=0, rtol=0)


@pytest.mark.parametrize("source_dtype", [torch.bfloat16, torch.float32])
@torch.no_grad()
def test_reserved_decode_slots_and_strided_kv_match_paged_writes(cuda_generator, source_dtype):
    device = torch.device("cuda")
    sequence_ids = torch.tensor([2, 0, 3], device=device)
    token_positions = torch.tensor([15, 2, 16, 33], device=device)
    block_tables = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]], device=device)
    written = token_positions.clone()
    positions, slots = prepare_paged_decode_slots(
        sequence_ids, token_positions, block_tables, written, 16
    )
    torch.testing.assert_close(positions, token_positions[sequence_ids])
    torch.testing.assert_close(written[sequence_ids], positions + 1)
    pages = block_tables[sequence_ids, positions // 16]
    offsets = positions % 16
    torch.testing.assert_close(slots, pages * 16 + offsets)
    assert written[1].item() == token_positions[1].item()

    # K and V share the larger row stride of the combined KV projection.
    for _ in range(2):
        packed = torch.randn(
            (3, 4, 64), device=device, dtype=source_dtype, generator=cuda_generator
        )
        key, value = packed.chunk(2, dim=1)
        key_cache = torch.zeros((12, 16, 2, 64), device=device, dtype=torch.bfloat16)
        value_cache = torch.zeros_like(key_cache)
        expected_key, expected_value = key_cache.clone(), value_cache.clone()
        expected_key[pages, offsets] = key.to(key_cache.dtype)
        expected_value[pages, offsets] = value.to(value_cache.dtype)
        write_kv_at_slots(slots, key, value, key_cache, value_cache)
        torch.testing.assert_close(key_cache, expected_key, atol=0, rtol=0)
        torch.testing.assert_close(value_cache, expected_value, atol=0, rtol=0)
