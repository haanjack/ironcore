# Copyright (c) 2025-2026 Jaegeun Han
# SPDX-License-Identifier: Apache-2.0
"""The numerical validator accepts single-GPU cases without faking a device."""

from __future__ import annotations

import os
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest
import torch
from scripts import validate_trainers


@pytest.mark.parametrize(
    "devices,cases,accepted",
    [
        (0, "full,accum", False),
        (1, "full,accum", True),
        (1, "full,dp2", False),
        (1, "full,tp2", False),
        (1, "full,ep2", False),
        (2, "full,accum,dp2,tp2", True),
    ],
)
def test_validator_requires_only_devices_used_by_selected_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, devices: int, cases: str, accepted: bool
) -> None:
    class ResourceCheckPassedError(Exception):
        pass

    def stop_before_tokenizer_download(path: Path) -> None:
        raise ResourceCheckPassedError

    monkeypatch.setattr(torch.cuda, "device_count", lambda: devices)
    monkeypatch.setattr(validate_trainers, "create_tokenizer", stop_before_tokenizer_download)
    args = Namespace(output=tmp_path / "validation", device="cuda", cases=cases)
    if accepted:
        with pytest.raises(ResourceCheckPassedError):
            validate_trainers.run(args)
    else:
        with pytest.raises(RuntimeError, match="no CPU fallback"):
            validate_trainers.run(args)


def test_test_runner_counts_visible_pytorch_devices(tmp_path: Path) -> None:
    python = tmp_path / "python"
    python.write_text("#!/bin/sh\nprintf '1\\n'\n")
    python.chmod(0o755)
    nvidia = tmp_path / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\nprintf 'GPU 0\\nGPU 1\\nGPU 2\\n'\n")
    nvidia.chmod(0o755)
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    script = Path(__file__).resolve().parents[2] / "scripts/run_tests.sh"
    result = subprocess.run(
        ["bash", str(script), "--help"], env=env, capture_output=True, text=True, check=True
    )
    assert "Detected GPUs: 1" in result.stdout


@pytest.mark.parametrize("task", ["pretrain", "sft"])
def test_stateful_validator_compares_identical_worker_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str
) -> None:
    import copy

    from tests.fixtures.config_fixtures import create_small_test_config

    from ironcore.parallel import parallel_states

    validate_trainers.create_stateful_fixture(tmp_path / "data")
    monkeypatch.setattr(parallel_states, "get_data_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parallel_states, "get_data_parallel_group_rank", lambda: 0)
    config = create_small_test_config()
    config._stateful_data = True
    config.model.vocab_name_or_path = str(tmp_path / "tokenizer")
    config.data.task_type = task
    config.trainer.num_workers = 2
    config.trainer.train_batch_size = 8
    config.trainer.micro_batch_size = 8
    full = validate_trainers.data_batches(config)
    config.trainer.micro_batch_size = 2
    micro = validate_trainers.data_batches(config)
    restored = validate_trainers.data_batches(config)
    try:
        for _ in range(3):
            expected = next(full)
            actual = [next(micro) for _ in range(4)]
            for key in ("input_ids", "labels", "attention_mask", "position_ids"):
                if key in expected:
                    torch.testing.assert_close(
                        torch.cat([batch[key] for batch in actual]), expected[key], atol=0, rtol=0
                    )
        restored.load_state_dict(copy.deepcopy(micro.state_dict()))
        for _ in range(3):
            expected, actual = next(micro), next(restored)
            for key, value in expected.items():
                torch.testing.assert_close(actual[key], value, atol=0, rtol=0)
    finally:
        for iterator in (full, micro, restored):
            worker = iterator.source.iterator
            if worker is not None:
                worker._shutdown_workers()
