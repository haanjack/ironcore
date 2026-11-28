# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn

from ironcore import get_tokenizer
from ironcore.config import MainConfig
from ironcore.layers.module import BaseModule
from ironcore.layers.vision import VisionPatchProjection
from ironcore.parallel.random import tensor_parallel_rng_fork
from ironcore.parallel.tensor_parallel import VocabParallelEmbedding


class LanguageModelEmbedding(BaseModule):
    def __init__(self, config: MainConfig):
        super().__init__(config)

        tokenizer = get_tokenizer()

        self.add_position_embedding = config.model.positional_embedding.type == "absolute"
        self.fp32_residual_connection = config.model.fp32_residual_connection

        self.word_embeddings = VocabParallelEmbedding(
            config,
            tokenizer.padded_vocab_size,
            config.model.d_model,
            padding_start_idx=tokenizer.vocab_size,
            parallel_output=True,
        )
        if self.add_position_embedding:
            self.position_embedding = nn.Embedding(
                config.model.max_seq_len,
                config.model.d_model,
            )
        self.embedding_dropout = nn.Dropout(config.model.dropout_embd)
        self.vision = (
            VisionPatchProjection(config.model.vision, config.model.d_model)
            if config.model.vision.enabled
            else None
        )

    def forward(self, input_ids, position_ids, pixel_values=None):
        # Embeddings.
        output = self.word_embeddings(input_ids)
        if self.config.model.is_granitemoe:
            output = output * self.config.model.granitemoe.embedding_multiplier
        if self.config.model.is_gemma4:
            # Match Gemma's dtype-rounded sqrt(hidden_size) embedding scale.
            scale = torch.tensor(
                self.config.model.d_model**0.5,
                device=output.device,
                dtype=output.dtype,
            )
            output = output * scale

        if pixel_values is not None:
            if self.vision is None:
                raise ValueError("pixel_values require model.vision.enabled")
            num_tokens = self.vision.config.num_tokens
            if (
                pixel_values.ndim != 4
                or pixel_values.size(0) != input_ids.size(0)
                or input_ids.size(1) <= num_tokens
            ):
                raise ValueError("Each image needs its reserved prefix and a nonempty text prompt")
            visual = self.vision(pixel_values).to(dtype=output.dtype)
            output = torch.cat((visual, output[:, num_tokens:]), dim=1)

        # apply position embedding
        if self.add_position_embedding:
            output = output + self.position_embedding(position_ids)

        # If the input flag for fp32 residual connection is set, convert for float.
        if self.fp32_residual_connection:
            output = output.float()

        # Dropout.
        if self.config.model.dropout_embd > 0.0:
            with tensor_parallel_rng_fork(self.config.init.seed, output.device):
                output = self.embedding_dropout(output)

        return output
