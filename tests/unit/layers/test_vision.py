# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.nn import functional as F

from ironcore.checkpointing.hf_interop import export_to_huggingface
from ironcore.config.config_vision import VisionPatchConfig
from ironcore.dataloader.collator import UniversalCollator
from ironcore.layers.vision import VisionPatchProjection


@pytest.mark.parametrize("projector", ("linear", "mlp"))
def test_token_budgets_pool_the_same_spatial_features(projector):
    full = VisionPatchProjection(VisionPatchConfig(projector=projector), hidden_size=16)
    pooled = VisionPatchProjection(
        VisionPatchConfig(pool_size=2, projector=projector), hidden_size=16
    )
    pooled.load_state_dict(full.state_dict())

    pixels = torch.randint(256, (2, 3, 16, 16), dtype=torch.uint8)
    features = full(pixels)
    assert features.shape == (2, 64, 16)
    expected = F.avg_pool2d(features.transpose(1, 2).reshape(2, 16, 8, 8), 2)
    result = pooled(pixels)
    assert result.shape == (2, 16, 16)
    torch.testing.assert_close(result, expected.flatten(2).transpose(1, 2))
    result.square().mean().backward()
    assert all(parameter.grad is not None for parameter in pooled.parameters())


def test_unpacked_sft_keeps_images_aligned_when_sorting_prompts():
    collate = UniversalCollator(mode="sft", max_seq_len=8, pad_token_id=9, pack_sequences=False)
    short = {
        "token_ids": [0, 0, 1, 2, 9],
        "metadata": {"mask_ranges": [(0, 3)]},
        "pixel_values": torch.zeros((3, 16, 16), dtype=torch.uint8),
    }
    long = {
        "token_ids": [0, 0, 3, 4, 5, 6, 9],
        "metadata": {"mask_ranges": [(0, 5)]},
        "pixel_values": torch.ones((3, 16, 16), dtype=torch.uint8),
    }

    batch = collate([short, long])
    torch.testing.assert_close(batch["pixel_values"][0], long["pixel_values"])
    torch.testing.assert_close(batch["pixel_values"][1], short["pixel_values"])
    assert batch["labels"].tolist() == [
        [-100, -100, -100, -100, 6, 9, -100, -100],
        [-100, -100, 2, 9, -100, -100, -100, -100],
    ]


def test_text_checkpoint_export_does_not_drop_vision_weights(tmp_path):
    vision = VisionPatchProjection(VisionPatchConfig(), hidden_size=16)
    output = tmp_path / "export"
    with pytest.raises(ValueError, match="preserve Vision weights"):
        export_to_huggingface(vision, output, architecture="gpt2")
    assert not output.exists()
