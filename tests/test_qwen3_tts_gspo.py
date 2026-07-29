from types import SimpleNamespace

import pytest
import torch

from recipe.qwen3_tts.grpo_trainer import (
    codec_branch_token_weights,
    grpo_loss_from_token_log_probs,
    policy_loss_from_token_log_probs,
    split_policy_minibatches,
    temporal_action_advantages,
)


def _args(**overrides):
    values = {
        "clip_ratio": 0.2,
        "clip_ratio_low": 0.0003,
        "clip_ratio_high": 0.0004,
        "ratio_clip_min": -10.0,
        "ratio_clip_max": 10.0,
        "kl_coef": 0.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_gspo_token_on_policy_gradient_is_token_normalized():
    old_log_probs = torch.tensor([-0.2, -0.3, -0.4])
    log_probs = old_log_probs.clone().requires_grad_(True)

    loss, sequence_ratio, kl = policy_loss_from_token_log_probs(
        log_probs,
        torch.tensor(2.0),
        old_log_probs,
        None,
        _args(),
    )
    loss.backward()

    assert loss.item() == pytest.approx(-2.0)
    assert sequence_ratio.item() == pytest.approx(1.0)
    assert kl is None
    assert log_probs.grad.tolist() == pytest.approx([-2.0 / 3.0] * 3)


def test_gspo_token_uses_geometric_mean_sequence_ratio_and_clipping():
    old_log_probs = torch.zeros(2)
    log_probs = torch.full((2,), float(torch.log(torch.tensor(1.01))), requires_grad=True)

    loss, sequence_ratio, _ = policy_loss_from_token_log_probs(
        log_probs,
        torch.tensor(1.0),
        old_log_probs,
        None,
        _args(),
    )

    assert sequence_ratio.item() == pytest.approx(1.01)
    assert loss.item() == pytest.approx(-1.0004)


def test_gspo_token_accepts_per_token_advantages():
    old_log_probs = torch.tensor([-0.2, -0.3])
    log_probs = old_log_probs.clone().requires_grad_(True)

    loss, _, _ = policy_loss_from_token_log_probs(
        log_probs,
        torch.tensor([1.0, -1.0]),
        old_log_probs,
        None,
        _args(),
    )
    loss.backward()

    assert loss.item() == pytest.approx(0.0)
    assert log_probs.grad.tolist() == pytest.approx([-0.5, 0.5])


def test_gspo_sequence_ratio_is_length_normalized():
    old_log_probs = torch.zeros(2)
    log_probs = torch.tensor([torch.log(torch.tensor(2.0)), torch.log(torch.tensor(0.5))])

    _, sequence_ratio, _ = policy_loss_from_token_log_probs(
        log_probs,
        torch.tensor(1.0),
        old_log_probs,
        None,
        _args(),
    )

    assert sequence_ratio.item() == pytest.approx(1.0)


def test_gspo_codec_branch_weights_have_fixed_one_to_point_three_totals():
    codec_0_log_probs = torch.zeros(2)
    sub_talker_log_probs = torch.zeros(30)

    weights = codec_branch_token_weights(codec_0_log_probs, sub_talker_log_probs, 0.3)

    assert weights.sum().item() == pytest.approx(1.0)
    assert weights[:2].sum().item() == pytest.approx(1.0 / 1.3)
    assert weights[2:].sum().item() == pytest.approx(0.3 / 1.3)


def test_gspo_weighted_gradient_preserves_codec_branch_ratio():
    old_log_probs = torch.zeros(32)
    log_probs = old_log_probs.clone().requires_grad_(True)
    weights = codec_branch_token_weights(log_probs[:2], log_probs[2:], 0.3)

    loss, sequence_ratio, _ = policy_loss_from_token_log_probs(
        log_probs,
        torch.tensor(1.0),
        old_log_probs,
        None,
        _args(),
        token_weights=weights,
    )
    loss.backward()

    codec_0_gradient = log_probs.grad[:2].abs().sum().item()
    sub_talker_gradient = log_probs.grad[2:].abs().sum().item()
    assert sequence_ratio.item() == pytest.approx(1.0)
    assert codec_0_gradient / sub_talker_gradient == pytest.approx(1.0 / 0.3)


def test_policy_minibatches_keep_fixed_distributed_step_count():
    assert split_policy_minibatches(list(range(8)), 4) == [[0, 4], [1, 5], [2, 6], [3, 7]]
    assert split_policy_minibatches([0, 1], 4) == [[0], [1], [], []]


def test_temporal_grpo_uses_independent_action_ratios():
    old_log_probs = torch.zeros(2)
    log_probs = torch.tensor([0.0, 0.0], requires_grad=True)
    loss, ratio, kl = grpo_loss_from_token_log_probs(
        log_probs,
        torch.tensor([1.0, -1.0]),
        old_log_probs,
        None,
        _args(clip_ratio_low=0.2, clip_ratio_high=0.2),
    )
    loss.backward()

    assert loss.item() == pytest.approx(0.0)
    assert ratio.item() == pytest.approx(1.0)
    assert kl is None
    assert log_probs.grad.tolist() == pytest.approx([-0.5, 0.5])


def test_temporal_frame_credit_expands_to_codec_and_sub_talker_actions():
    codes = torch.zeros((2, 16), dtype=torch.long)
    outputs = temporal_action_advantages(
        [{"score": 0.5, "frame_rewards": [1.0, -1.0, 0.5]}],
        torch.tensor([2.0]),
        [codes],
        local_weight=0.25,
    )

    advantages = outputs[0]
    assert len(advantages) == 3 + 2 * 15
    assert advantages[:3] == pytest.approx([2.5, 1.5, 2.25])
    assert advantages[3:18] == pytest.approx([2.5] * 15)
    assert advantages[18:] == pytest.approx([1.5] * 15)


def test_temporal_credit_cannot_create_gradient_for_a_tied_group():
    codes = torch.zeros((1, 16), dtype=torch.long)
    outputs = temporal_action_advantages(
        [{"score": 0.5, "frame_rewards": [1.0, -1.0]}],
        torch.tensor([0.0]),
        [codes],
        local_weight=0.25,
    )

    assert outputs[0] == pytest.approx([0.0] * 17)
