# Copyright (c) 2025-2026 Jaegeun Han
# SPDX-License-Identifier: Apache-2.0
"""LoRA initialization and derived decode operand tests."""

import math

import torch
from tests.fixtures.config_fixtures import create_small_test_config
from torch import nn

from ironcore.alignment.paged_graph import PagedRolloutGraph
from ironcore.parallel import parallel_states
from ironcore.peft.lora import LoRALinear, use_lora_decode_layouts


def test_lora_a_initialization_uses_input_width_and_keeps_zero_output():
    torch.manual_seed(71)
    adapter = LoRALinear(1024, 128, rank=8, alpha=16)
    bound = 1 / math.sqrt(1024)
    assert float(adapter.lora_A.detach().abs().max()) <= bound
    expected_std = bound / math.sqrt(3)
    assert abs(float(adapter.lora_A.detach().std()) - expected_std) < expected_std * 0.05
    assert torch.count_nonzero(adapter.lora_B) == 0
    assert torch.count_nonzero(adapter(torch.randn(2, 1024))) == 0
    first = adapter.lora_A.detach().clone()
    generator = torch.Generator().manual_seed(37)
    adapter._init_weights(generator)
    expected = adapter.lora_A.detach().clone()
    assert not torch.equal(first, expected)
    adapter._init_weights(torch.Generator().manual_seed(37))
    assert torch.equal(adapter.lora_A, expected)


def test_bf16_decode_layouts_follow_fp32_optimizer_updates_in_place(monkeypatch):
    monkeypatch.setattr(parallel_states, "_TENSOR_MODEL_PARALLEL_WORLD_SIZE", 1)
    adapter = LoRALinear(16, 24, rank=4, alpha=8).float()
    policy = nn.Sequential(adapter)
    policy.config = create_small_test_config()
    graph = PagedRolloutGraph(policy)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.1)
    x = torch.ones((2, 16))

    graph._prepare_lora_layouts(True, torch.bfloat16)
    weight_a, weight_b = graph._lora_layouts[adapter]
    layout_addresses = weight_a.data_ptr(), weight_b.data_ptr()
    parameter_addresses = tuple(p.data_ptr() for p in adapter.parameters())

    # The graph operands are still zero-output. Backpropagation reads the FP32
    # adapter and updates it through the original optimizer parameters.
    with use_lora_decode_layouts(graph._lora_layouts):
        adapter.forward_row(x, seed=0).sum().backward()
    optimizer.step()
    assert torch.count_nonzero(weight_b) == 0

    graph.refresh_lora_layouts()
    assert layout_addresses == tuple(t.data_ptr() for t in graph._lora_layouts[adapter])
    assert parameter_addresses == tuple(p.data_ptr() for p in adapter.parameters())
    assert set(adapter.state_dict()) == {"lora_A", "lora_B"}
    torch.testing.assert_close(weight_a, adapter.lora_A.T.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(weight_b, adapter.lora_B.T.bfloat16(), rtol=0, atol=0)

    adapter.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        expected = adapter.forward_column(x, seed=0)
        assert torch.count_nonzero(expected)
        with use_lora_decode_layouts(graph._lora_layouts):
            torch.testing.assert_close(adapter.forward_column(x, seed=0), expected, rtol=0, atol=0)
            torch.testing.assert_close(adapter.forward_row(x, seed=0), expected, rtol=0, atol=0)

    graph.close()
    assert not graph._lora_layouts
