# Copyright (c) 2025-2026 Jaegeun Han
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ironcore.config.config_vision import VisionPatchConfig
from ironcore.dataloader import vision_sft


@pytest.mark.parametrize("workers", [0, 2])
def test_vision_dp_shards_are_disjoint_and_resume_across_epochs(tmp_path, monkeypatch, workers):
    ids = np.arange(1, 6, dtype=np.uint8)
    pixels = np.broadcast_to(ids[:, None, None, None], (len(ids), 3, 16, 16)).copy()
    for split in ("train", "validation"):
        np.savez(
            tmp_path / f"{split}.npz",
            pixel_values=pixels,
            prompts=np.full(len(ids), "what color?"),
            responses=np.full(len(ids), " blue"),
        )

    class Tokenizer:
        eos_token_id = 9

        def __call__(self, text, *, add_special_tokens):
            return {"input_ids": [[2] for _ in text]}

    monkeypatch.setattr(vision_sft, "get_tokenizer", Tokenizer)
    monkeypatch.setattr(vision_sft, "get_data_parallel_world_size", lambda: 2)
    config = SimpleNamespace(
        model=SimpleNamespace(vision=VisionPatchConfig(enabled=True), max_seq_len=72),
        data=SimpleNamespace(task_type="sft", seq_length=72, vision_sft_dir=tmp_path),
        parallel=SimpleNamespace(world_size=2),
        trainer=SimpleNamespace(
            do_eval=True, micro_batch_size=2, eval_batch_size=2, num_workers=workers
        ),
        init=SimpleNamespace(seed=42),
    )

    def make_rank(rank):
        monkeypatch.setattr(vision_sft, "get_data_parallel_group_rank", lambda: rank)
        return vision_sft.get_vision_sft_iterators(config, pad_token_id=9)

    def sample_ids(batch):
        valid = batch["labels"].ne(-100).any(dim=1)
        return batch["pixel_values"][valid, 0, 0, 0].tolist()

    ranks = [make_rank(rank) for rank in (0, 1)]
    assert [list(map(sample_ids, rank["eval"])) for rank in ranks] == [
        [[1, 3], [5]],
        [[2, 4], []],
    ]

    training = [rank["train"] for rank in ranks]
    first_epoch = [sample_ids(next(loader)) + sample_ids(next(loader)) for loader in training]
    assert sorted(first_epoch[0] + first_epoch[1]) == ids.tolist()
    second_epoch = []
    for rank, loader in enumerate(training):
        second_epoch_start = sample_ids(next(loader))
        state = loader.state_dict()
        assert state["epoch"] == 1
        restored = make_rank(rank)["train"]
        restored.load_state_dict(state)
        expected_batches = [next(loader) for _ in range(5)]
        second_epoch.append(second_epoch_start + sample_ids(expected_batches[0]))
        for expected in expected_batches:
            actual = next(restored)
            for key in ("input_ids", "labels", "pixel_values"):
                torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        assert loader.epoch == restored.epoch == 3
        if workers:
            loader.iterator._shutdown_workers()
            restored.iterator._shutdown_workers()
    assert sorted(second_epoch[0] + second_epoch[1]) == ids.tolist()
    assert first_epoch != second_epoch
