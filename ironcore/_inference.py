# Copyright (c) 2025-2026 Jaegeun Han
# SPDX-License-Identifier: Apache-2.0
"""Owned single-rank runtime for the public generation and export APIs."""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist

from ironcore import global_vars
from ironcore.config import MainConfig
from ironcore.language_model import LanguageModel
from ironcore.parallel import parallel_states
from ironcore.utils import get_device, get_model_dtype


@contextmanager
def inference_runtime(config: MainConfig) -> Iterator[MainConfig]:
    """Initialize missing resources and restore the caller's state on exit."""
    if (
        config.parallel.world_size != 1
        or config.trainer.tensor_model_parallel_size != 1
        or config.trainer.context_parallel_size != 1
        or config.model.moe.expert_model_parallel_size != 1
        or config.parallel.use_fsdp
        or (dist.is_initialized() and dist.get_world_size() != 1)
    ):
        raise ValueError("Generation and export APIs require an unsharded single-rank config")
    if parallel_states.is_model_parallel_initialized() and (
        parallel_states.get_tensor_model_parallel_world_size() != 1
        or parallel_states.get_context_parallel_world_size() != 1
    ):
        raise ValueError("Generation and export APIs require single-rank parallel state")

    config = copy.deepcopy(config)
    config.parallel.rank = 0
    config.parallel.local_rank = torch.cuda.current_device() if torch.cuda.is_available() else 0
    previous_states = global_vars.GLOBAL_STATES
    environment = {
        key: os.environ.get(key)
        for key in ("MASTER_ADDR", "MASTER_PORT", "RANK", "LOCAL_RANK", "WORLD_SIZE")
    }
    own_process = not dist.is_initialized()
    own_parallel = not parallel_states.is_model_parallel_initialized()
    global_vars.GLOBAL_STATES = None
    try:
        global_vars.set_global_states(config)
        with TemporaryDirectory(prefix="ironcore-inference-") as rendezvous:
            if own_process:
                os.environ.update(
                    RANK="0", LOCAL_RANK=str(config.parallel.local_rank), WORLD_SIZE="1"
                )
                device = None
                backend = "gloo"
                if torch.cuda.is_available():
                    torch.cuda.set_device(config.parallel.local_rank)
                    device = torch.device("cuda", config.parallel.local_rank)
                    backend = config.parallel.dist_backend
                dist.init_process_group(
                    backend=backend,
                    init_method=Path(rendezvous, "store").as_uri(),
                    rank=0,
                    world_size=1,
                    device_id=device,
                    timeout=timedelta(minutes=config.parallel.timeout_minute),
                )
            if own_parallel:
                parallel_states.initialize_model_parallel(1, timeout_in_minutes=10.0)
            yield config
    finally:
        try:
            if own_parallel:
                parallel_states.destroy_model_parallel()
            if own_process and dist.is_initialized():
                dist.destroy_process_group()
        finally:
            try:
                global_vars.global_states_cleanup()
            finally:
                global_vars.GLOBAL_STATES = previous_states
                for key, value in environment.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value


def load_inference_model(config: MainConfig) -> tuple[LanguageModel, int]:
    """Load a complete base model, rejecting absent checkpoints."""
    from ironcore.checkpointing.native import load_checkpoint

    model = LanguageModel(config).to(device=get_device(), dtype=get_model_dtype(config)).eval()
    step = -1
    if config.trainer.model_path:
        source = Path(config.trainer.model_path)
        explicit_step = re.fullmatch(r"step_(\d+)", source.name)
        if explicit_step and source.is_dir() and not (source / "latest_step.txt").exists():
            config.trainer.model_path = str(source.parent)
            step = load_checkpoint(config, model, step=int(explicit_step[1]), restore_rng=False)
        else:
            step = load_checkpoint(config, model, restore_rng=False)
        if step < 0:
            raise FileNotFoundError(f"No native checkpoint found in {source}")
    elif config.trainer.load_from_hf:
        from huggingface_hub import snapshot_download

        from ironcore.checkpointing.hf_interop import (
            load_from_huggingface,
            validate_imported_base_parameters,
        )

        source = config.trainer.load_from_hf
        path = str(Path(source).resolve()) if Path(source).is_dir() else snapshot_download(source)
        result = load_from_huggingface(
            path, model, architecture=config.model.hf_model_type, strict=False
        )
        validate_imported_base_parameters(model, result["missing_keys"])
    else:
        raise ValueError("Specify trainer.model_path or trainer.load_from_hf for inference")
    if config.peft.method == "lora" and config.peft.lora.adapter_path:
        from ironcore.peft import load_lora_adapter

        load_lora_adapter(model, config.peft.lora.adapter_path)
    return model, step
