# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.nn import functional as F

from ironcore.layers.decode_fusion import try_fused_decode_rms_norm, try_fused_decode_rope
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
@torch.no_grad()
def test_decode_rms_norm_matches_autocast_rounding(cuda_generator, width, add_residual):
    options = {"device": "cuda", "dtype": torch.bfloat16, "generator": cuda_generator}
    x = torch.randn((16, 1, width), **options)
    weight = torch.randn((width,), **options)
    addend = torch.randn(x.shape, **options) if add_residual else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        original_residual = x + addend if addend is not None else x
        original_norm = F.rms_norm(original_residual, (width,), weight, 1e-6)
        result = try_fused_decode_rms_norm(x, weight, 1e-6, addend)
    assert result is not None
    actual_residual, actual_norm = result
    torch.testing.assert_close(actual_residual, original_residual, atol=0, rtol=0)
    torch.testing.assert_close(actual_norm, original_norm, atol=0, rtol=0)
