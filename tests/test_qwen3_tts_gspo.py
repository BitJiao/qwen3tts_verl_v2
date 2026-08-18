from types import SimpleNamespace

import pytest
import torch

from recipe.qwen3_tts.grpo_trainer import (
    codec_branch_token_weights,
    component_group_advantages,
    grpo_loss_from_token_log_probs,
    group_advantages,
    hybrid_component_group_advantages,
    policy_loss_from_token_log_probs,
    reward_diagnostic_summary,
    split_policy_minibatches,
    temporal_action_advantages,
)


def _reward_result(substitutions, deletions, insertions, reference_length=10, score=0.0):
    return {
        "score": score,
        "diagnostics": {
            "valid": True,
            "reference_length": reference_length,
            "substitutions": substitutions,
            "deletions": deletions,
            "insertions": insertions,
        },
    }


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


def test_component_advantage_rewards_fewer_insertions_independently():
    advantages, active = component_group_advantages(
        [
            _reward_result(0, 0, 1),
            _reward_result(0, 0, 0),
        ],
        eps=1e-6,
    )

    assert advantages[0].item() < 0
    assert advantages[1].item() > 0
    assert active == {
        "substitutions": False,
        "deletions": False,
        "insertions": True,
    }


def test_component_advantage_does_not_let_substitution_magnitude_hide_insertion():
    advantages, active = component_group_advantages(
        [
            _reward_result(0, 0, 1),
            _reward_result(4, 0, 0),
        ],
        eps=1e-6,
    )

    assert advantages.tolist() == pytest.approx([0.0, 0.0], abs=2e-5)
    assert active["substitutions"] is True
    assert active["insertions"] is True
    assert active["deletions"] is False


def test_component_advantage_falls_back_for_invalid_audio():
    results = [
        _reward_result(0, 0, 0, score=1.0),
        {"score": -1.0, "diagnostics": {"valid": False}},
    ]

    advantages, active = component_group_advantages(results, eps=1e-6)

    assert advantages[0].item() > 0
    assert advantages[1].item() < 0
    assert active == {"scalar_fallback": True}


def test_hybrid_component_advantage_keeps_scalar_anchor_and_clips_residual():
    results = [
        _reward_result(substitutions, 0, insertions, score=score)
        for score, substitutions, insertions in [
            (0.9, 1, 0),
            (0.8, 0, 2),
            (0.7, 3, 0),
            (0.6, 0, 8),
        ]
    ]
    scalar = group_advantages([result["score"] for result in results], eps=1e-6)
    component, _ = component_group_advantages(results, eps=1e-6)
    hybrid, active = hybrid_component_group_advantages(
        [result["score"] for result in results],
        results,
        eps=1e-6,
        residual_weight=0.25,
        component_clip=0.5,
    )

    expected = (scalar + 0.25 * component.clamp(-0.5, 0.5)) / 1.25
    assert torch.allclose(hybrid, expected)
    assert active == {"substitutions": True, "deletions": False, "insertions": True}


def test_hybrid_component_advantage_does_not_double_scalar_fallback():
    results = [{"score": 0.2}, {"score": 0.8}]
    hybrid, active = hybrid_component_group_advantages(
        [0.2, 0.8],
        results,
        eps=1e-6,
        residual_weight=0.25,
        component_clip=2.0,
    )

    assert torch.allclose(hybrid, group_advantages([0.2, 0.8], eps=1e-6))
    assert active == {"scalar_fallback": True}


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


def test_reward_diagnostic_summary_aggregates_edit_and_frame_signals():
    summary = reward_diagnostic_summary(
        [
            {
                "score": 1.0,
                "diagnostics": {
                    "valid": True,
                    "substitutions": 0,
                    "deletions": 0,
                    "insertions": 0,
                    "precision": 1.0,
                    "recall": 1.0,
                },
                "frame_rewards": [1.0, 1.0, 1.0],
            },
            {
                "score": 0.5,
                "diagnostics": {
                    "valid": True,
                    "substitutions": 0,
                    "deletions": 0,
                    "insertions": 1,
                    "precision": 0.5,
                    "recall": 1.0,
                },
                "frame_rewards": [1.0, -1.0, 1.0],
            },
        ]
    )

    assert summary["reward_valid_fraction"] == 1.0
    assert summary["reward_insertions_mean"] == 0.5
    assert summary["reward_precision_mean"] == 0.75
    assert summary["reward_exact_match_fraction"] == 0.5
    assert summary["reward_negative_frame_fraction"] == 0.25
    assert summary["reward_negative_eos_fraction"] == 0.0
