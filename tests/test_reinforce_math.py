# tests/test_reinforce_math.py
"""Mathematical regression tests for the REINFORCE policy-gradient estimator."""

import math

import pytest
import torch
from torch.distributions import Categorical

import config.reinforce as REINFORCE_CONFIG
import config.simulation as SIM_CONFIG
from src.algorithms.reinforce import (
    PolicyNetwork,
    compute_leave_one_out_baselines,
    compute_policy_loss,
    compute_returns,
    compute_temporal_discount_weights,
    compute_trajectory_loss,
)


# A. Reward-to-go
def test_reward_to_go_exact_hand_calculation():
    rewards = [1.0, 2.0, 4.0]
    gamma = 0.5
    # G_2 = 4.0
    # G_1 = 2.0 + 0.5 * 4.0 = 4.0
    # G_0 = 1.0 + 0.5 * 4.0 = 3.0
    expected = [3.0, 4.0, 4.0]
    actual = compute_returns(rewards, gamma)
    assert actual == pytest.approx(expected, abs=1e-12)


# B. Temporal discount weights
def test_temporal_discount_weights():
    gamma = 0.8
    weights = compute_temporal_discount_weights(5, gamma, discount_policy_gradient=True, dtype=torch.float64)
    expected = torch.tensor([1.0, 0.8, 0.64, 0.512, 0.4096], dtype=torch.float64)
    assert torch.allclose(weights, expected, atol=1e-12)
    assert not weights.requires_grad

    historical = compute_temporal_discount_weights(5, gamma, discount_policy_gradient=False, dtype=torch.float64)
    assert torch.equal(historical, torch.ones(5, dtype=torch.float64))
    assert not historical.requires_grad


def test_temporal_discount_weights_gamma_zero_starts_at_one():
    weights = compute_temporal_discount_weights(3, 0.0, discount_policy_gradient=True)
    assert torch.equal(weights, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32))


# C. Exact policy loss (both modes)
def test_exact_policy_loss_both_modes():
    log_probs = torch.tensor([-0.5, -1.2, -0.3], dtype=torch.float64, requires_grad=True)
    rewards = [2.0, -1.0, 4.0]
    gamma = 0.5
    returns_list = compute_returns(rewards, gamma)  # [2.5, 1.0, 4.0]
    returns = torch.tensor(returns_list, dtype=torch.float64)

    # Discounted policy gradient: -(1 * 2.5 * (-0.5) + 0.5 * 1.0 * (-1.2) + 0.25 * 4.0 * (-0.3))
    weights = compute_temporal_discount_weights(3, gamma, discount_policy_gradient=True, dtype=torch.float64)
    loss_discounted = compute_policy_loss(log_probs, returns, discount_weights=weights)
    expected_discounted = -(1.0 * 2.5 * (-0.5) + 0.5 * 1.0 * (-1.2) + 0.25 * 4.0 * (-0.3))
    assert math.isclose(loss_discounted.item(), expected_discounted, rel_tol=1e-12)

    # Historical estimator: -(2.5 * (-0.5) + 1.0 * (-1.2) + 4.0 * (-0.3))
    weights_hist = compute_temporal_discount_weights(3, gamma, discount_policy_gradient=False, dtype=torch.float64)
    loss_historical = compute_policy_loss(log_probs, returns, discount_weights=weights_hist)
    expected_historical = -(2.5 * (-0.5) + 1.0 * (-1.2) + 4.0 * (-0.3))
    assert math.isclose(loss_historical.item(), expected_historical, rel_tol=1e-12)


# D. Policy gradients vs analytical / finite differences
def test_policy_gradients_match_finite_differences():
    torch.manual_seed(42)
    policy = PolicyNetwork().double()
    gamma = 0.85

    trajectory = {
        "states": [[0.1 * (t + 1)] * SIM_CONFIG.OBSERVATION_DIM for t in range(3)],
        "actions": [[t % 3] * len(SIM_CONFIG.JOINTS) for t in range(3)],
        "rewards": [1.0, -0.5, 2.0],
        "episode_length": 3,
    }

    for mode in (True, False):
        policy.zero_grad()
        loss = compute_trajectory_loss(policy, trajectory, gamma, discount_policy_gradient=mode)
        loss.backward()

        # Check several parameter entries against central finite differences in float64
        eps = 1e-6
        param = policy.output.weight
        grad = param.grad.detach().clone()
        for idx in [(0, 0), (5, 10), (17, 63)]:
            with torch.no_grad():
                orig = param[idx].item()
                param[idx] = orig + eps
                loss_plus = compute_trajectory_loss(policy, trajectory, gamma, discount_policy_gradient=mode).item()
                param[idx] = orig - eps
                loss_minus = compute_trajectory_loss(policy, trajectory, gamma, discount_policy_gradient=mode).item()
                param[idx] = orig

            fd_grad = (loss_plus - loss_minus) / (2.0 * eps)
            assert math.isclose(grad[idx].item(), fd_grad, rel_tol=1e-6, abs_tol=1e-8)


# E. Exact expected gradient on an enumerable finite-horizon MDP
def test_expected_gradient_matches_exact_objective_and_differs_from_historical():
    """2-step binary-action MDP where all 4 trajectories are enumerated exactly.

    State s_0 -> action a_0 in {0, 1} -> reward r_0(a_0), state s_1 = a_0
    State s_1 -> action a_1 in {0, 1} -> reward r_1(s_1, a_1), terminal.
    Policy: pi_theta(a=1 | s) = sigmoid(theta[s]), pi_theta(a=0 | s) = 1 - sigmoid(theta[s]).
    """
    gamma = 0.6
    r0 = {0: 1.0, 1: -0.5}
    r1 = {(0, 0): 0.2, (0, 1): 2.0, (1, 0): -1.0, (1, 1): 3.0}

    theta_init = torch.tensor([0.3, -0.4], dtype=torch.float64)

    # 1. Exact analytical gradient of J_gamma(theta) = E[r_0 + gamma * r_1]
    theta_exact = theta_init.clone().requires_grad_(True)
    p_a1 = torch.sigmoid(theta_exact)
    expected_return = torch.tensor(0.0, dtype=torch.float64)
    for a0 in (0, 1):
        prob0 = p_a1[0] if a0 == 1 else (1.0 - p_a1[0])
        for a1 in (0, 1):
            prob1 = p_a1[a0] if a1 == 1 else (1.0 - p_a1[a0])
            traj_return = r0[a0] + gamma * r1[(a0, a1)]
            expected_return = expected_return + prob0 * prob1 * traj_return

    exact_grad = torch.autograd.grad(expected_return, theta_exact)[0]

    # 2. Probability-weighted REINFORCE estimator (negated loss gradient = ascent gradient)
    def expected_reinforce_grad(discount_policy_gradient: bool) -> torch.Tensor:
        theta = theta_init.clone().requires_grad_(True)
        total_grad = torch.zeros_like(theta)
        with torch.no_grad():
            p_fixed = torch.sigmoid(theta_init)

        for a0 in (0, 1):
            prob0 = (p_fixed[0] if a0 == 1 else (1.0 - p_fixed[0])).item()
            for a1 in (0, 1):
                prob1 = (p_fixed[a0] if a1 == 1 else (1.0 - p_fixed[a0])).item()
                traj_prob = prob0 * prob1

                logits0 = torch.stack([torch.tensor(0.0, dtype=torch.float64), theta[0]])
                logits1 = torch.stack([torch.tensor(0.0, dtype=torch.float64), theta[a0]])
                lp0 = Categorical(logits=logits0).log_prob(torch.tensor(a0))
                lp1 = Categorical(logits=logits1).log_prob(torch.tensor(a1))
                log_probs = torch.stack([lp0, lp1])

                rewards = [r0[a0], r1[(a0, a1)]]
                returns = torch.tensor(compute_returns(rewards, gamma), dtype=torch.float64)
                weights = compute_temporal_discount_weights(
                    2, gamma, discount_policy_gradient=discount_policy_gradient, dtype=torch.float64
                )
                loss = compute_policy_loss(log_probs, returns, discount_weights=weights)
                # Ascent gradient is -d(loss)/d(theta)
                grad = -torch.autograd.grad(loss, theta)[0]
                total_grad = total_grad + traj_prob * grad

        return total_grad

    corrected_grad = expected_reinforce_grad(discount_policy_gradient=True)
    historical_grad = expected_reinforce_grad(discount_policy_gradient=False)

    # Corrected estimator matches exact grad_theta J_gamma(theta)
    assert torch.allclose(corrected_grad, exact_grad, atol=1e-12, rtol=1e-12)

    # Historical estimator differs from exact grad_theta J_gamma(theta) when gamma < 1
    assert not torch.allclose(historical_grad, exact_grad, atol=1e-3)


# F. Episode boundaries & variable-length trajectories
def test_temporal_discounting_resets_at_episode_boundaries():
    torch.manual_seed(7)
    policy = PolicyNetwork()
    gamma = 0.7

    traj_short = {
        "states": [[0.2] * SIM_CONFIG.OBSERVATION_DIM for _ in range(2)],
        "actions": [[1] * len(SIM_CONFIG.JOINTS) for _ in range(2)],
        "rewards": [1.0, 2.0],
        "episode_length": 2,
    }
    traj_long = {
        "states": [[-0.3] * SIM_CONFIG.OBSERVATION_DIM for _ in range(4)],
        "actions": [[2] * len(SIM_CONFIG.JOINTS) for _ in range(4)],
        "rewards": [0.5, -0.5, 1.0, 3.0],
        "episode_length": 4,
    }

    # Each trajectory's loss is computed independently starting at gamma^0 = 1
    loss_short = compute_trajectory_loss(policy, traj_short, gamma, discount_policy_gradient=True)
    loss_long = compute_trajectory_loss(policy, traj_long, gamma, discount_policy_gradient=True)

    # Verify the first step of traj_long uses weight 1.0 (not gamma^2)
    returns_long = compute_returns(traj_long["rewards"], gamma)
    expected_long = 0.0
    for t, (s, a, G) in enumerate(zip(traj_long["states"], traj_long["actions"], returns_long)):
        lp = Categorical(logits=policy(torch.tensor(s, dtype=torch.float32))).log_prob(
            torch.tensor(a, dtype=torch.long)
        ).sum()
        expected_long += -(gamma ** t) * G * lp.item()

    assert math.isfinite(loss_short.item())
    assert math.isclose(loss_long.item(), expected_long, rel_tol=1e-5)


# G. Undiscounted equivalence (gamma = 1.0)
def test_undiscounted_equivalence():
    torch.manual_seed(11)
    policy = PolicyNetwork()
    trajectory = {
        "states": [[0.1 * t] * SIM_CONFIG.OBSERVATION_DIM for t in range(5)],
        "actions": [[t % 3] * len(SIM_CONFIG.JOINTS) for t in range(5)],
        "rewards": [-1.0, -0.8, -0.6, -0.4, -0.2],
        "episode_length": 5,
    }

    policy.zero_grad()
    loss_true = compute_trajectory_loss(policy, trajectory, gamma=1.0, discount_policy_gradient=True)
    loss_true.backward()
    grads_true = [p.grad.detach().clone() for p in policy.parameters()]

    policy.zero_grad()
    loss_false = compute_trajectory_loss(policy, trajectory, gamma=1.0, discount_policy_gradient=False)
    loss_false.backward()
    grads_false = [p.grad.detach().clone() for p in policy.parameters()]

    assert torch.allclose(loss_true, loss_false, atol=1e-7)
    for g1, g2 in zip(grads_true, grads_false):
        assert torch.allclose(g1, g2, atol=1e-7)


# H. Historical compatibility
def test_historical_mode_matches_unweighted_returns_to_go():
    torch.manual_seed(13)
    policy = PolicyNetwork()
    gamma = REINFORCE_CONFIG.GAMMA
    trajectory = {
        "states": [[0.05 * t] * SIM_CONFIG.OBSERVATION_DIM for t in range(6)],
        "actions": [[(t + 1) % 3] * len(SIM_CONFIG.JOINTS) for t in range(6)],
        "rewards": [-1.2, -1.1, -1.0, -0.9, -0.8, -0.7],
        "episode_length": 6,
    }

    loss_hist = compute_trajectory_loss(policy, trajectory, gamma, discount_policy_gradient=False)

    states = torch.tensor(trajectory["states"], dtype=torch.float32)
    actions = torch.tensor(trajectory["actions"], dtype=torch.long)
    returns = torch.tensor(compute_returns(trajectory["rewards"], gamma), dtype=torch.float32)
    log_probs = Categorical(logits=policy(states)).log_prob(actions).sum(dim=-1)
    expected = -(log_probs * returns).sum()

    assert torch.allclose(loss_hist, expected, atol=1e-6)


# I. Numerical behaviour on realistic 200-step trajectory & autograd detachment
def test_numerical_behaviour_200_step_trajectory():
    torch.manual_seed(99)
    policy = PolicyNetwork()
    T = SIM_CONFIG.MAX_EPISODE_STEPS
    trajectory = {
        "states": [[0.01 * (t % 10)] * SIM_CONFIG.OBSERVATION_DIM for t in range(T)],
        "actions": [[t % 3] * len(SIM_CONFIG.JOINTS) for t in range(T)],
        "rewards": [-1.5] * T,
        "episode_length": T,
    }

    for mode in (True, False):
        policy.zero_grad()
        loss = compute_trajectory_loss(
            policy, trajectory, REINFORCE_CONFIG.GAMMA, discount_policy_gradient=mode
        )
        assert math.isfinite(loss.item())
        loss.backward()
        for param in policy.parameters():
            assert param.grad is not None
            assert torch.all(torch.isfinite(param.grad))


def test_returns_and_weights_detached_from_autograd():
    log_probs = torch.tensor([-0.5, -0.7], requires_grad=True)
    returns = torch.tensor([1.0, 2.0], requires_grad=True)
    weights = torch.tensor([1.0, 0.9], requires_grad=True)

    loss = compute_policy_loss(log_probs, returns, discount_weights=weights)
    loss.backward()

    assert log_probs.grad is not None
    assert returns.grad is None
    assert weights.grad is None


# J. Reward offset & leave-one-out baseline regression tests
def test_reward_offset_shifts_returns_by_exact_finite_horizon_constant():
    rewards = [-1.5, -1.0, -0.5, -2.0]
    gamma = 0.9
    offset = 1.5
    T = len(rewards)

    orig = compute_returns(rewards, gamma, reward_offset=0.0)
    shifted = compute_returns(rewards, gamma, reward_offset=offset)

    for t in range(T):
        remaining = T - t
        expected_shift = offset * (1.0 - gamma ** remaining) / (1.0 - gamma)
        assert math.isclose(shifted[t] - orig[t], expected_shift, rel_tol=1e-12, abs_tol=1e-12)


def test_leave_one_out_baselines_exact_and_independent_of_own_trajectory():
    batch = [
        [10.0, 20.0],
        [4.0, 8.0],
        [1.0, 2.0],
    ]
    baselines = compute_leave_one_out_baselines(batch)
    # For i=0: mean([4, 1]) = 2.5, mean([8, 2]) = 5.0
    # For i=1: mean([10, 1]) = 5.5, mean([20, 2]) = 11.0
    # For i=2: mean([10, 4]) = 7.0, mean([20, 8]) = 14.0
    assert baselines[0] == pytest.approx([2.5, 5.0])
    assert baselines[1] == pytest.approx([5.5, 11.0])
    assert baselines[2] == pytest.approx([7.0, 14.0])

    # Changing trajectory 0 must not change baseline[0]
    batch_modified = [
        [999.0, -999.0],
        [4.0, 8.0],
        [1.0, 2.0],
    ]
    baselines_modified = compute_leave_one_out_baselines(batch_modified)
    assert baselines_modified[0] == pytest.approx(baselines[0])


def test_leave_one_out_baseline_validation_errors():
    with pytest.raises(ValueError, match="at least 2 trajectories"):
        compute_leave_one_out_baselines([[1.0, 2.0]])

    with pytest.raises(ValueError, match="equal-length"):
        compute_leave_one_out_baselines([[1.0, 2.0], [1.0]])
