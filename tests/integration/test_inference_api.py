# Copyright (c) 2025-2026 Jaegeun Han
# SPDX-License-Identifier: Apache-2.0
"""Public APIs must work from a fresh process and round-trip trained weights."""

from __future__ import annotations

import copy
import os
import socket
from collections.abc import Iterator
from itertools import repeat
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from scripts.validate_trainers import create_tokenizer
from tests.fixtures.config_fixtures import create_small_test_config

from ironcore import global_vars
from ironcore._inference import inference_runtime, load_inference_model
from ironcore.config import MainConfig
from ironcore.config.config_model import BiasConfig, KVCacheConfig, PositionalEmbeddingConfig
from ironcore.export import export
from ironcore.generate import generate
from ironcore.parallel import parallel_states
from ironcore.trainers import LanguageModelTrainer
from ironcore.training_utils import forward_step, get_loss_func


def _config(path: Path) -> MainConfig:
    tokenizer = path / "tokenizer"
    create_tokenizer(tokenizer)
    config = create_small_test_config(
        d_model=32,
        d_ffn=64,
        num_layers=1,
        num_attention_heads=4,
        num_attention_groups=2,
        head_dim=8,
        max_seq_len=16,
    )
    config.model.ln_type = "rmsnorm"
    config.model.activation_type = "swiglu"
    config.model.positional_embedding = PositionalEmbeddingConfig(type="rope")
    config.model.bias = BiasConfig.none()
    config.model.layernorm_bias = False
    config.model.untie_embed = True
    config.model.hf_model_type = "llama"
    config.model.hf_architecture = "LlamaForCausalLM"
    config.model.tokenizer_type = "sentencepiece"
    config.model.vocab_name_or_path = str(tokenizer)
    config.model.kv_cache = KVCacheConfig(enabled=True, max_batch_size=1, max_seq_length=16)
    config.data.vocab_name_or_path = str(tokenizer)
    config.trainer.vocab_padding_unit = 2
    config.trainer.micro_batch_size = 2
    config.trainer.train_batch_size = 2
    config.trainer.gradient_accumulation_steps = 1
    config.trainer.save_checkpoint_steps = 1
    config.trainer.model_path = str(path / "checkpoint")
    config.operation.train_steps = 2
    config.operation.eval_samples = 0
    config.utils.report_memory_usage = False
    return config


@pytest.fixture
def fresh_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    assert not dist.is_initialized()
    assert global_vars.GLOBAL_STATES is None
    parallel_states.destroy_model_parallel()
    with socket.socket() as listener:
        listener.bind(("", 0))
        port = str(listener.getsockname()[1])
    for key, value in {
        "MASTER_ADDR": "localhost",
        "MASTER_PORT": port,
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
    }.items():
        monkeypatch.setenv(key, value)
    yield
    parallel_states.destroy_model_parallel()
    if dist.is_initialized():
        dist.destroy_process_group()
    global_vars.global_states_cleanup()


def test_trained_checkpoint_generate_export_and_hf_reload(
    tmp_path: Path, fresh_runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    tokens = torch.tensor([[3, 4, 5, 6], [4, 5, 6, 7]])

    class Trainer(LanguageModelTrainer):
        def _get_data_iterator(self):
            return {
                "train": repeat({"input_ids": tokens, "labels": tokens.roll(-1, -1)}),
                "eval": iter(()),
            }

    with Trainer(config, forward_step, get_loss_func("pretrain")) as trainer:
        trainer.train()
        expected = {
            name: value.detach().cpu().clone() for name, value in trainer.model.state_dict().items()
        }
    parallel_states.destroy_model_parallel()
    assert not dist.is_initialized()
    original_environment = dict(os.environ)
    text = generate(config, "t3 t4", max_new_tokens=3, do_sample=False)
    assert isinstance(text, str)
    assert not dist.is_initialized()
    assert not parallel_states.is_model_parallel_initialized()
    assert global_vars.GLOBAL_STATES is None
    assert dict(os.environ) == original_environment
    assert text == generate(copy.deepcopy(config), "t3 t4", max_new_tokens=3, do_sample=False)
    config.trainer.load_from_hf = "unused/source-before-native-resume"
    with monkeypatch.context() as patch:

        def reject_download(*args: object, **kwargs: object) -> None:
            raise AssertionError("A native checkpoint must not download its original base model")

        def reject_resume_rng(*args: object, **kwargs: object) -> None:
            raise AssertionError("Inference must not restore the checkpoint's training RNG")

        patch.setattr("huggingface_hub.snapshot_download", reject_download)
        patch.setattr("ironcore.checkpointing.native.random.setstate", reject_resume_rng)
        assert text == generate(config, "t3 t4", max_new_tokens=3, do_sample=False)
        assert text == generate(
            config,
            "t3 t4",
            checkpoint=str(Path(config.trainer.model_path) / "step_2"),
            max_new_tokens=3,
            do_sample=False,
        )

    result = export(config, tmp_path / "hf")
    assert result["step"] == 2
    hf_config = copy.deepcopy(config)
    hf_config.trainer.model_path = ""
    hf_config.trainer.load_from_hf = str(result["output_dir"])
    with inference_runtime(hf_config) as active:
        restored, _ = load_inference_model(active)
        for name, value in restored.state_dict().items():
            torch.testing.assert_close(value.cpu(), expected[name], atol=0, rtol=0)
    assert text == generate(hf_config, "t3 t4", max_new_tokens=3, do_sample=False)


@pytest.mark.parametrize("operation", ["generate", "export"])
def test_missing_checkpoint_fails_and_cleans_runtime(
    tmp_path: Path, fresh_runtime, operation: str
) -> None:
    config = _config(tmp_path)
    before = dict(os.environ)
    with pytest.raises(FileNotFoundError, match="No native checkpoint"):
        if operation == "generate":
            generate(config, "t3", max_new_tokens=2)
        else:
            export(config, tmp_path / "output")
    assert not dist.is_initialized()
    assert global_vars.GLOBAL_STATES is None
    assert not parallel_states.is_model_parallel_initialized()
    assert dict(os.environ) == before
    assert not (tmp_path / "output").exists()


def test_inference_preserves_existing_runtime(tmp_path: Path, fresh_runtime) -> None:
    config = _config(tmp_path)
    with inference_runtime(config):
        previous = global_vars.GLOBAL_STATES
        group = dist.distributed_c10d._get_default_group()
        other = _config(tmp_path / "other")
        with inference_runtime(other):
            assert global_vars.GLOBAL_STATES is not previous
            assert global_vars.get_tokenizer().vocab_size == 32
        assert global_vars.GLOBAL_STATES is previous
        assert dist.distributed_c10d._get_default_group() is group
        assert parallel_states.is_model_parallel_initialized()
    assert not dist.is_initialized()
    assert global_vars.GLOBAL_STATES is None
