# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Literal

from .config import BaseConfig


@dataclass
class VisionPatchConfig(BaseConfig):
    """Fixed-resolution RGB patch prefix for native image-conditioned SFT."""

    enabled: bool = False
    image_size: int = 16
    patch_size: int = 2
    pool_size: int = 1
    projector: Literal["linear", "mlp"] = "linear"

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size // self.pool_size

    @property
    def num_tokens(self) -> int:
        return self.grid_size**2

    def validate(self) -> None:
        if min(self.image_size, self.patch_size, self.pool_size) < 1:
            raise ValueError("Vision image, patch, and pooling sizes must be positive")
        if self.image_size % (self.patch_size * self.pool_size):
            raise ValueError("Vision image size must be divisible by patch size × pooling size")
        if self.projector not in ("linear", "mlp"):
            raise ValueError("Vision projector must be linear or mlp")
