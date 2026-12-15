# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from torch.nn import functional as F

from ironcore.config.config_vision import VisionPatchConfig


class VisionPatchProjection(nn.Module):
    """Project a row-major RGB patch grid into decoder embeddings."""

    def __init__(self, config: VisionPatchConfig, hidden_size: int):
        super().__init__()
        config.validate()
        self.config = config
        self.patch_grid = config.image_size // config.patch_size
        patch_features = 3 * config.patch_size**2
        self.projector = nn.Linear(patch_features, hidden_size)
        if config.projector == "mlp":
            self.projector = nn.Sequential(
                self.projector, nn.GELU(), nn.Linear(hidden_size, hidden_size)
            )
        self.row_embedding = nn.Embedding(self.patch_grid, hidden_size)
        self.column_embedding = nn.Embedding(self.patch_grid, hidden_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        size = self.config.image_size
        if pixel_values.ndim != 4 or pixel_values.shape[1:] != (3, size, size):
            raise ValueError(f"Expected RGB pixel_values shaped [batch, 3, {size}, {size}]")
        if pixel_values.dtype != torch.uint8 and not pixel_values.is_floating_point():
            raise ValueError("Vision pixels must be uint8 or normalized floating point")

        weight = self.row_embedding.weight
        pixels = pixel_values.to(device=weight.device, dtype=weight.dtype, non_blocking=True)
        if pixel_values.dtype == torch.uint8:
            pixels = pixels / 255
        patch_size = self.config.patch_size
        patches = F.unfold(pixels, kernel_size=patch_size, stride=patch_size)
        positions = (weight[:, None] + self.column_embedding.weight[None, :]).flatten(0, 1)
        visual = self.projector(patches.transpose(1, 2)) + positions
        if self.config.pool_size > 1:
            visual = (
                F.avg_pool2d(
                    visual.transpose(1, 2).reshape(
                        pixels.size(0), -1, self.patch_grid, self.patch_grid
                    ),
                    kernel_size=self.config.pool_size,
                )
                .flatten(2)
                .transpose(1, 2)
            )
        return visual
