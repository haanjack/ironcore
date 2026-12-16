# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.nn import functional as F

from ironcore.peft.grouped_decode import expand_grouped_lora
from ironcore.peft.lora import LoRALinear, grouped_decode_layout

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("widths,split", [((896, 128, 128), True), ((4864, 4864), False)])
@pytest.mark.parametrize("rows", [1, 16])
@torch.no_grad()
def test_packed_qwen_lora_matches_independent_projections(widths, split, rows):
    if torch.version.hip is not None or not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("Grouped LoRA decode requires NVIDIA BF16")
    pytest.importorskip("triton")
    generator = torch.Generator(device="cuda").manual_seed(3407)
    adapters = tuple(LoRALinear(896, width, 32, 64).to("cuda").eval() for width in widths)
    prepared = grouped_decode_layout(adapters)
    assert prepared is not None
    (a, b), layouts = prepared
    assert all(
        left.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()
        and right.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
        for left, right in layouts.values()
    )
    x = torch.randn((rows, 1, 896), device="cuda", generator=generator)
    base = torch.randn(
        (rows, 1, sum(widths)), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    for _ in range(2):
        for adapter, (left, right) in layouts.items():
            adapter.lora_A.normal_(std=0.03, generator=generator)
            adapter.lora_B.normal_(std=0.01, generator=generator)
            left.copy_(adapter.lora_A.T)
            right.copy_(adapter.lora_B.T)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            independent = [
                adapter.scaling * F.linear(F.linear(x, left), right)
                for adapter, (left, right) in layouts.items()
            ]
            low_rank = F.linear(x, a)
            if split:
                query, kv = (
                    part.contiguous() for part in base.split((widths[0], sum(widths[1:])), dim=-1)
                )
                first, rest = expand_grouped_lora(low_rank, b, widths, 2.0, query, kv)
                actual = torch.cat((first, rest), dim=-1)
            else:
                actual, _ = expand_grouped_lora(low_rank, b, widths, 2.0, base)
            expected = base + torch.cat(independent, dim=-1)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
