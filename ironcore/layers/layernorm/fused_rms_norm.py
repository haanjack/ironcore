# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from ironcore.layers.module import BaseModule


class RmsNorm(BaseModule):
    """HF-compatible Llama rounding with a frozen-scale CUDA fused path."""

    def __init__(self, config):
        super().__init__(config)

        self.layernorm = nn.RMSNorm(config.model.d_model, eps=float(config.model.ln_eps))

    def forward(self, x):
        if self.config.model.hf_model_type == "llama" or self.config.model.is_granitemoe:
            from .rms_norm_kernel import frozen_scale_rms_norm

            result = frozen_scale_rms_norm(
                x,
                self.layernorm.weight,
                self.layernorm.eps,
                round_before_scale=True,
                torch_compatible=self.config.model.is_granitemoe,
            )
            if result is not None:
                return result
            # Llama rounds the normalized values to the input dtype before
            # applying the scale. nn.RMSNorm is autocast to FP32 on CUDA,
            # which changes this checkpoint's low-precision forward path.
            values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
            values = values * torch.rsqrt(
                values.square().mean(-1, keepdim=True) + self.layernorm.eps
            )
            return self.layernorm.weight * values.to(x.dtype)
        return self.layernorm(x)

    def forward_paged_decode(self, x, addend=None, *, bf16_output=False):
        """Return the residual stream and its normalization for Qwen2 decode."""
        if self.config.model.hf_model_type == "qwen2":
            from ironcore.layers.decode_fusion import try_fused_decode_rms_norm

            fused = try_fused_decode_rms_norm(
                x, self.layernorm.weight, self.layernorm.eps, addend, bf16_output=bf16_output
            )
            if fused is not None:
                return fused
        residual = x + addend if addend is not None else x
        return residual, self(residual)
