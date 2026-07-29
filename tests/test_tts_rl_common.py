import numpy as np
import torch

from recipe.tts_rl.common import (
    categorical_action_log_probs,
    clipped_grpo_loss,
    f5_sde_mean_std,
    gaussian_transition_log_prob,
    group_advantages,
)


def test_group_advantages_are_centered_and_scaled():
    advantages = group_advantages([0.1, 0.3, 0.8, 0.4])
    assert torch.allclose(advantages.mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(advantages.std(unbiased=False), torch.tensor(1.0), atol=1e-4)


def test_initial_policy_ratio_is_exactly_one():
    logits = torch.tensor([[1.0, 0.5, -2.0], [0.0, 0.3, 0.1]])
    actions = torch.tensor([0, 1])
    old = categorical_action_log_probs(logits, actions, top_k=2)
    current = categorical_action_log_probs(logits, actions, top_k=2)
    loss, metrics = clipped_grpo_loss(current, old, torch.tensor([1.0, -1.0]), 0.2)
    assert torch.isfinite(loss)
    assert metrics["ratio_mean"] == 1.0
    assert metrics["clip_fraction"] == 0.0


def test_f5_zero_noise_matches_euler_ode():
    torch.manual_seed(3)
    state = torch.randn(2, 7, 4)
    velocity = torch.randn_like(state)
    step = 0.125
    mean, std = f5_sde_mean_std(state, velocity, time=0.25, step_size=step, noise_level=0.0)
    assert torch.allclose(mean, state + velocity * step)
    assert torch.count_nonzero(std) == 0


def test_recomputed_gaussian_transition_has_ratio_one():
    torch.manual_seed(4)
    state = torch.randn(3, 5, 2)
    velocity = torch.randn_like(state)
    mean, std = f5_sde_mean_std(state, velocity, time=0.3, step_size=0.1, noise_level=0.7)
    next_state = mean + std * torch.randn_like(mean)
    mask = torch.tensor([[False, True, True, True, True]]).expand(3, -1)
    old = gaussian_transition_log_prob(next_state, mean, std, mask)
    current = gaussian_transition_log_prob(next_state, mean, std, mask)
    _, metrics = clipped_grpo_loss(current, old, torch.ones_like(old), 0.01)
    assert np.isclose(metrics["ratio_mean"], 1.0)
