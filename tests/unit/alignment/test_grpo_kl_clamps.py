# Copyright (c) 2025-2026 Jaegeun Han
#
# SPDX-License-Identifier: Apache-2.0

"""Check the GRPO token KL and its gradient independently of model forward."""

import pytest
import torch

from ironcore.alignment.loss.kl import kl_divergence_approx
from ironcore.config.config_alignment import AlignmentConfig


@pytest.mark.parametrize(
    ("ratio", "cap"),
    [(10.0, 10.0), (20.0, 10.0), (6.0, None), (2.0, 9.0), (20.0, 0.5)],
)
def test_token_clamps_and_gradient(ratio, cap):
    delta = torch.tensor([[-31.0, -15.0, -7.0, -0.2], [0.0, 0.4, 4.0, 30.0]])
    mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    policy = (-delta).requires_grad_()
    actual = kl_divergence_approx(
        policy, torch.zeros_like(policy), mask, log_ratio_clamp=ratio, k3_clamp=cap
    )
    z = delta.clamp(-ratio, ratio)
    raw = z.exp() - z - 1
    active = mask & (delta.abs() <= ratio)
    if cap is not None:
        active &= raw.abs() <= cap
        raw = raw.clamp(-cap, cap)
    torch.testing.assert_close(actual, (raw * mask).sum(-1))
    actual.sum().backward()
    torch.testing.assert_close(policy.grad, (1 - z.exp()) * active)


def test_grpo_default_clamps_match_function():
    config = AlignmentConfig(method="grpo", reward_manager={})
    assert config.grpo_kl_log_ratio_clamp == config.grpo_kl_k3_clamp == 10.0
    policy = torch.tensor([[18.0, -18.0, -5.0]])
    # The first token is limited before exp. Each of the others is capped at 10.
    actual = kl_divergence_approx(policy, torch.zeros_like(policy))
    torch.testing.assert_close(actual, torch.tensor([29.0]) + torch.exp(torch.tensor(-10.0)))


def test_grpo_legacy_setting_from_yaml(tmp_path):
    path = tmp_path / "alignment.yaml"
    path.write_text(
        "method: grpo\nreward_manager: {}\ngrpo_kl_log_ratio_clamp: 6\ngrpo_kl_k3_clamp: null\n"
    )
    config = AlignmentConfig.from_yaml(path)
    assert config.grpo_kl_log_ratio_clamp == 6 and config.grpo_kl_k3_clamp is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mixed_precision_exp_is_finite(dtype):
    policy = torch.tensor([[-19.0, -16.0]], dtype=dtype, requires_grad=True)
    actual = kl_divergence_approx(policy, torch.zeros_like(policy), log_ratio_clamp=20.0)
    assert actual.item() == 20.0
    actual.backward()
    assert torch.equal(policy.grad, torch.zeros_like(policy))


@pytest.mark.parametrize("key", ["grpo_kl_log_ratio_clamp", "grpo_kl_k3_clamp"])
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, "10"])
def test_reject_invalid_bounds(key, value):
    with pytest.raises(ValueError, match=key):
        AlignmentConfig(method="grpo", reward_manager={}, **{key: value})


@pytest.mark.parametrize("value", [None, 89])
def test_reject_unsafe_log_ratio_bound(value):
    with pytest.raises(ValueError, match="grpo_kl_log_ratio_clamp"):
        AlignmentConfig(method="grpo", reward_manager={}, grpo_kl_log_ratio_clamp=value)
