# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0
"""Programmatic entrypoint for exporting IronCore checkpoints to HuggingFace format."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ironcore.config import MainConfig


def export(
    config: MainConfig,
    output_dir: str | Path,
    *,
    checkpoint: str | Path | None = None,
    architecture: str | None = None,
    use_safetensors: bool = True,
    shard_size: int | None = None,
) -> dict:
    """Export an IronCore checkpoint to HuggingFace format.

    Args:
        config: Fully resolved MainConfig (from ``load_full_config``).
        output_dir: Directory to write the HF checkpoint into.
        checkpoint: Override checkpoint path (sets ``config.trainer.model_path``).
        architecture: Target HF architecture name.  Auto-detected from
            ``config.model.hf_model_type`` when *None*.
        use_safetensors: Write safetensors files instead of PyTorch binaries.
        shard_size: Maximum shard size in **bytes**.  No sharding when *None*.

    Returns:
        Dict with export metadata (``files``, ``config_file``).
    """
    from ironcore._inference import inference_runtime, load_inference_model
    from ironcore.checkpointing.hf_interop import export_to_huggingface

    if checkpoint is not None:
        config.trainer.model_path = str(checkpoint)
    if not config.trainer.model_path:
        raise ValueError(
            "No checkpoint path specified. Pass checkpoint= or set trainer.model_path in config."
        )

    with inference_runtime(config) as runtime_config:
        model, step = load_inference_model(runtime_config)
        arch = architecture or runtime_config.model.hf_model_type or "llama"
        result = export_to_huggingface(
            model,
            output_dir,
            architecture=arch,
            use_safetensors=use_safetensors,
            shard_size=shard_size,
            ironcore_config=runtime_config,
        )
        result["step"] = step
        result["num_params"] = sum(p.numel() for p in model.parameters())
        result["output_dir"] = Path(output_dir)
        return result
