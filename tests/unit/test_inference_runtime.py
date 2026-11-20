# Copyright (c) 2025-2026 Jaegeun Han
# SPDX-License-Identifier: Apache-2.0
"""Reject unsupported inference topologies before acquiring any resources."""

from __future__ import annotations

import pytest
from tests.fixtures.config_fixtures import create_small_test_config

from ironcore import global_vars
from ironcore._inference import inference_runtime


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("parallel", "world_size", 2),
        ("parallel", "use_fsdp", True),
        ("trainer", "tensor_model_parallel_size", 2),
        ("trainer", "context_parallel_size", 2),
        ("moe", "expert_model_parallel_size", 2),
    ],
)
def test_reject_sharded_inference_config(section: str, field: str, value: int | bool) -> None:
    config = create_small_test_config()
    target = config.model.moe if section == "moe" else getattr(config, section)
    setattr(target, field, value)
    previous = global_vars.GLOBAL_STATES
    with pytest.raises(ValueError, match="unsharded single-rank"):
        with inference_runtime(config):
            pytest.fail("Unsupported runtime was acquired")
    assert global_vars.GLOBAL_STATES is previous
