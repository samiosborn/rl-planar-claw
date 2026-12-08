# tests/test_reproducibility.py
"""Tests for seed management, config validation, evaluation isolation, and checkpoint provenance."""

import random

import numpy as np
import pytest
import torch

import config.reinforce as REINFORCE_CONFIG
from scripts.train_reinforce import ReinforceTrainingConfig, parse_args, run_training
from src.algorithms.reinforce import PolicyNetwork
from src.checkpoint import save_reinforce_checkpoint
from src.evaluation import evaluate_policy
from src.seeding import derive_episode_seed, derive_eval_seed, seed_everything


def test_seed_everything_reproduces_policy_initialisation():
    seed_everything(123)
    p1 = PolicyNetwork()
    seed_everything(123)
    p2 = PolicyNetwork()

    for (_, t1), (_, t2) in zip(p1.state_dict().items(), p2.state_dict().items()):
        assert torch.equal(t1, t2)


def test_episode_seed_derivation_is_deterministic_and_distinct():
    s0 = derive_episode_seed(42, 0)
    s1 = derive_episode_seed(42, 1)
    s0_again = derive_episode_seed(42, 0)
    s0_other_run = derive_episode_seed(43, 0)

    assert s0 == s0_again
    assert s0 != s1
    assert s0 != s0_other_run
    assert derive_eval_seed(42, 0) != s0


def test_config_validation_catches_invalid_and_conflicting_budgets():
    with pytest.raises(ValueError, match="Conflicting budgets"):
        ReinforceTrainingConfig(num_episodes=100, num_updates=3, num_trajectories=20).resolve_and_validate()

    with pytest.raises(ValueError, match="num_workers"):
        ReinforceTrainingConfig(num_workers=0).resolve_and_validate()

    with pytest.raises(ValueError, match="gamma"):
        ReinforceTrainingConfig(gamma=1.5).resolve_and_validate()

    with pytest.raises(ValueError, match="learning_rate"):
        ReinforceTrainingConfig(learning_rate=-1e-3).resolve_and_validate()

    resolved = ReinforceTrainingConfig(num_updates=250, num_trajectories=20).resolve_and_validate()
    assert resolved["resolved_episodes"] == 5000
    assert resolved["resolved_updates"] == 250
    assert resolved["expected_transitions"] == 1_000_000


def test_cli_flag_for_discount_policy_gradient():
    cfg_default = parse_args([])
    assert cfg_default.discount_policy_gradient is True

    cfg_hist = parse_args(["--no-discount-policy-gradient"])
    assert cfg_hist.discount_policy_gradient is False


def test_evaluation_does_not_perturb_training_rng():
    seed_everything(7)
    policy = PolicyNetwork()

    # Record RNG states before evaluation
    py_before = random.getstate()
    np_before = np.random.get_state()
    torch_before = torch.get_rng_state()

    res1 = evaluate_policy(
        policy,
        gamma=REINFORCE_CONFIG.GAMMA,
        num_stochastic_episodes=2,
        eval_seed=999,
        include_greedy=True,
        success_threshold=0.05,
    )

    # Outer RNG states must be identical after evaluation
    assert random.getstate() == py_before
    assert np.array_equal(np.random.get_state()[1], np_before[1])
    assert torch.equal(torch.get_rng_state(), torch_before)

    # Repeating evaluation with the same eval_seed gives identical results
    res2 = evaluate_policy(
        policy,
        gamma=REINFORCE_CONFIG.GAMMA,
        num_stochastic_episodes=2,
        eval_seed=999,
        include_greedy=True,
        success_threshold=0.05,
    )
    assert res1["greedy"]["discounted_return"] == res2["greedy"]["discounted_return"]
    assert res1["stochastic"]["mean_discounted_return"] == res2["stochastic"]["mean_discounted_return"]
    assert res1["metadata"]["success_threshold_rad"] == 0.05


def test_checkpoint_provenance_and_weights_only_load(tmp_path):
    seed_everything(5)
    policy = PolicyNetwork()
    optimiser = torch.optim.Adam(policy.parameters(), lr=1e-3)

    path = save_reinforce_checkpoint(
        policy,
        optimiser,
        completed_updates=2,
        episodes_sampled=40,
        directory=tmp_path,
        transitions_sampled=8000,
        training_seed=5,
        config={"gamma": 0.99, "discount_policy_gradient": True},
        discount_policy_gradient=True,
        rng_states={"torch_rng_state": torch.get_rng_state()},
    )

    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert loaded["checkpoint_format_version"] == 2
    assert loaded["transitions_sampled"] == 8000
    assert loaded["training_seed"] == 5
    assert loaded["discount_policy_gradient"] is True
    assert "provenance" in loaded
    assert "dependency_versions" in loaded["provenance"]
    assert "torch_rng_state" in loaded["rng_states"]


def test_end_to_end_reproducibility_with_fixed_seed(tmp_path):
    cfg1 = ReinforceTrainingConfig(
        seed=21,
        num_updates=2,
        num_trajectories=2,
        num_workers=1,
        checkpoint_interval=2,
        eval_interval=0,
        log_interval=1,
        output_dir=tmp_path / "run1",
    )
    cfg2 = ReinforceTrainingConfig(
        seed=21,
        num_updates=2,
        num_trajectories=2,
        num_workers=1,
        checkpoint_interval=2,
        eval_interval=0,
        log_interval=1,
        output_dir=tmp_path / "run2",
    )

    res1 = run_training(cfg1)
    res2 = run_training(cfg2)

    assert len(res1["train_rows"]) == 2
    for r1, r2 in zip(res1["train_rows"], res2["train_rows"]):
        assert r1["mean_discounted_return"] == pytest.approx(r2["mean_discounted_return"], abs=1e-6)
        assert r1["policy_loss"] == pytest.approx(r2["policy_loss"], abs=1e-5)
        assert r1["gradient_norm"] == pytest.approx(r2["gradient_norm"], abs=1e-5)
