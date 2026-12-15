# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

"""Prepared image and text samples for the native SFT collator."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

from ironcore import get_tokenizer
from ironcore.config import MainConfig
from ironcore.config.config_vision import VisionPatchConfig
from ironcore.dataloader.collator import UniversalCollator
from ironcore.dataloader.stateful import CheckpointableIterator
from ironcore.parallel.parallel_states import (
    get_data_parallel_group_rank,
    get_data_parallel_world_size,
)


class VisionSFTDataset(Dataset):
    def __init__(self, path: Path, vision: VisionPatchConfig, max_seq_len: int):
        with np.load(path, allow_pickle=False) as data:
            pixels = data["pixel_values"]
            prompts = data["prompts"]
            responses = data["responses"]
        size = vision.image_size
        if (
            pixels.dtype != np.uint8
            or pixels.ndim != 4
            or pixels.shape[1:] != (3, size, size)
            or len(pixels) == 0
            or prompts.shape != (len(pixels),)
            or responses.shape != prompts.shape
            or prompts.dtype.kind != "U"
            or responses.dtype.kind != "U"
        ):
            raise ValueError(
                f"Invalid image-text split {path}. Expected uint8 RGB and Unicode text"
            )

        tokenizer = get_tokenizer()
        prefix_id = 0 if tokenizer.eos_token_id != 0 else 1
        prefix = [prefix_id] * vision.num_tokens
        prompts = tokenizer(prompts.tolist(), add_special_tokens=False)["input_ids"]
        responses = tokenizer(responses.tolist(), add_special_tokens=False)["input_ids"]
        self.pixels = torch.from_numpy(pixels)
        self.prompt_ids = []
        self.response_ids = responses
        self.samples = []
        for prompt, response in zip(prompts, responses, strict=True):
            if not prompt or not response:
                raise ValueError(f"Vision SFT requires nonempty prompts and responses in {path}")
            prompt_ids = prefix + prompt
            tokens = prompt_ids + response + [tokenizer.eos_token_id]
            if len(tokens) - 1 > max_seq_len:
                raise ValueError(f"Image prefix and text exceed data.seq_length in {path}")
            self.prompt_ids.append(torch.tensor(prompt_ids, dtype=torch.long))
            self.samples.append(
                {
                    "token_ids": torch.tensor(tokens, dtype=torch.long),
                    "metadata": {"mask_ranges": [(0, len(prompt_ids))]},
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        return {**self.samples[index], "pixel_values": self.pixels[index]}


def _pad_for_dp(dataset: VisionSFTDataset, replicas: int) -> Dataset:
    padding_count = -len(dataset) % replicas
    if not padding_count:
        return dataset
    # Give every rank the same number of batches without counting duplicate targets.
    padding = dataset[0]
    padding["metadata"] = {"mask_ranges": [(0, len(padding["token_ids"]))]}
    return ConcatDataset([dataset, [padding] * padding_count])


def get_vision_sft_iterators(config: MainConfig, pad_token_id: int) -> dict:
    vision = config.model.vision
    if config.data.task_type != "sft" or not vision.enabled:
        raise ValueError("vision_sft_dir requires SFT and model.vision.enabled")
    replicas = config.parallel.world_size
    if replicas > 1 and get_data_parallel_world_size() != replicas:
        raise ValueError("Prepared Vision SFT supports Data Parallelism with TP=CP=1")
    if config.data.seq_length > config.model.max_seq_len:
        raise ValueError("Vision SFT data.seq_length exceeds model.max_seq_len")
    vision.validate()
    root = Path(config.data.vision_sft_dir)
    collator = UniversalCollator(
        mode="sft",
        max_seq_len=config.data.seq_length,
        pad_token_id=pad_token_id,
        pack_sequences=False,
    )
    iterators = {}
    for split, name in (("train", "train"), ("eval", "validation"), ("test", "test")):
        path = root / f"{name}.npz"
        if not path.is_file() and (
            split == "test" or (split == "eval" and not config.trainer.do_eval)
        ):
            continue
        training = split == "train"
        batch_size = config.trainer.micro_batch_size
        if not training:
            batch_size = config.trainer.eval_batch_size or batch_size
        workers = config.trainer.num_workers
        dataset = VisionSFTDataset(path, vision, config.data.seq_length)
        sampler = None
        if replicas > 1:
            dataset = _pad_for_dp(dataset, replicas)
            sampler = StatefulDistributedSampler(
                dataset,
                num_replicas=replicas,
                rank=get_data_parallel_group_rank(),
                shuffle=training,
                seed=config.init.seed,
            )
        loader = StatefulDataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=training and sampler is None,
            sampler=sampler,
            collate_fn=collator,
            num_workers=workers,
            multiprocessing_context="spawn" if workers else None,
            snapshot_every_n_steps=1,
            generator=torch.Generator().manual_seed(config.init.seed),
        )
        iterators[split] = CheckpointableIterator(loader, cycle=training)
    return iterators
