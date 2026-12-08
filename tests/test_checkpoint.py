# tests/test_checkpoint.py

import torch

import config.ppo as PPO_CONFIG
import config.reinforce as REINFORCE_CONFIG
import config.simulation as SIM_CONFIG
from src.algorithms.ppo import ValueNetwork
from src.algorithms.reinforce import PolicyNetwork
from src.checkpoint import (
    checkpoint_path,
    save_ppo_checkpoint,
    save_reinforce_checkpoint,
    should_print_progress,
    should_save_checkpoint,
)


# Test the initial untrained policy (update 0) is checkpointed
def test_checkpoint_at_update_zero():
    assert should_save_checkpoint(0, REINFORCE_CONFIG.CHECKPOINT_INTERVAL_UPDATES)


# Test checkpoints follow the configured update interval
def test_checkpoint_uses_configured_interval():
    interval = REINFORCE_CONFIG.CHECKPOINT_INTERVAL_UPDATES

    assert not should_save_checkpoint(interval - 1, REINFORCE_CONFIG.CHECKPOINT_INTERVAL_UPDATES)
    assert should_save_checkpoint(interval, REINFORCE_CONFIG.CHECKPOINT_INTERVAL_UPDATES)
    assert should_save_checkpoint(2 * interval, REINFORCE_CONFIG.CHECKPOINT_INTERVAL_UPDATES)


# Test checkpoint timing is independent of trajectories per update
def test_checkpoint_timing_independent_of_num_trajectories(monkeypatch):
    baseline = [should_save_checkpoint(update, REINFORCE_CONFIG.CHECKPOINT_INTERVAL_UPDATES) for update in range(401)]

    for num_trajectories in (1, 7, 20, 33, 1000):
        monkeypatch.setattr(REINFORCE_CONFIG, "NUM_TRAJECTORIES", num_trajectories)
        assert [should_save_checkpoint(update, REINFORCE_CONFIG.CHECKPOINT_INTERVAL_UPDATES) for update in range(401)] == baseline


# Test progress printing follows its independently configured update interval
def test_progress_printing_uses_configured_interval():
    interval = REINFORCE_CONFIG.PRINT_INTERVAL_UPDATES

    assert should_print_progress(0, REINFORCE_CONFIG.PRINT_INTERVAL_UPDATES)
    assert not should_print_progress(interval - 1, REINFORCE_CONFIG.PRINT_INTERVAL_UPDATES)
    assert should_print_progress(interval, REINFORCE_CONFIG.PRINT_INTERVAL_UPDATES)
    assert should_print_progress(2 * interval, REINFORCE_CONFIG.PRINT_INTERVAL_UPDATES)


# Test filenames use the _update_<N>.pt suffix
def test_checkpoint_filenames_use_updates(tmp_path):
    timestamp = "2026-09-19_160023"

    assert checkpoint_path(tmp_path, timestamp, 0).name == f"{timestamp}_update_0.pt"
    assert checkpoint_path(tmp_path, timestamp, 100).name == f"{timestamp}_update_100.pt"
    assert checkpoint_path(tmp_path, timestamp, 200).name == f"{timestamp}_update_200.pt"


# Test saved REINFORCE metadata records completed updates, sampled episodes, policy and optimiser state
def test_reinforce_checkpoint_metadata_and_restore(tmp_path):
    policy = PolicyNetwork()
    optimiser = torch.optim.Adam(policy.parameters(), lr=REINFORCE_CONFIG.LEARNING_RATE)

    # 100 updates of 20 trajectories is 2000 sampled episodes, stored separately
    path = save_reinforce_checkpoint(policy, optimiser, 100, 2000, tmp_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    assert path.parent == tmp_path
    assert path.name.endswith("_update_100.pt")
    assert checkpoint["update"] == 100
    assert checkpoint["episodes_sampled"] == 2000
    assert "episode" not in checkpoint
    assert "timestamp" in checkpoint
    assert set(checkpoint["policy_state_dict"]) == set(policy.state_dict())
    assert "optimiser_state_dict" in checkpoint

    # Verify restoration produces identical inference outputs
    restored_policy = PolicyNetwork()
    restored_policy.load_state_dict(checkpoint["policy_state_dict"])
    sample_state = torch.zeros(SIM_CONFIG.OBSERVATION_DIM, dtype=torch.float32)
    with torch.no_grad():
        assert torch.equal(policy(sample_state), restored_policy(sample_state))


# Test the update 0 REINFORCE checkpoint holds the untrained policy
def test_initial_reinforce_checkpoint_holds_untrained_policy(tmp_path):
    policy = PolicyNetwork()
    optimiser = torch.optim.Adam(policy.parameters(), lr=REINFORCE_CONFIG.LEARNING_RATE)

    path = save_reinforce_checkpoint(policy, optimiser, 0, 0, tmp_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    assert path.name.endswith("_update_0.pt")
    assert checkpoint["update"] == 0
    assert checkpoint["episodes_sampled"] == 0

    for name, tensor in policy.state_dict().items():
        assert torch.equal(checkpoint["policy_state_dict"][name], tensor)


# Test saved PPO metadata records policy, value network, both optimisers, and counters
def test_ppo_checkpoint_metadata_and_restore(tmp_path):
    policy = PolicyNetwork()
    value_network = ValueNetwork()
    policy_optimiser = torch.optim.Adam(policy.parameters(), lr=PPO_CONFIG.POLICY_LEARNING_RATE)
    value_optimiser = torch.optim.Adam(value_network.parameters(), lr=PPO_CONFIG.VALUE_LEARNING_RATE)

    path = save_ppo_checkpoint(
        policy,
        value_network,
        policy_optimiser,
        value_optimiser,
        50,
        2000,
        tmp_path,
    )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    assert path.parent == tmp_path
    assert path.name.endswith("_update_50.pt")
    assert checkpoint["update"] == 50
    assert checkpoint["episodes_sampled"] == 2000
    assert "timestamp" in checkpoint
    assert set(checkpoint["policy_state_dict"]) == set(policy.state_dict())
    assert set(checkpoint["value_state_dict"]) == set(value_network.state_dict())
    assert "policy_optimiser_state_dict" in checkpoint
    assert "value_optimiser_state_dict" in checkpoint

    # Verify restoration produces identical inference outputs for both actor and critic
    restored_policy = PolicyNetwork()
    restored_value = ValueNetwork()
    restored_policy.load_state_dict(checkpoint["policy_state_dict"])
    restored_value.load_state_dict(checkpoint["value_state_dict"])

    sample_state = torch.zeros(SIM_CONFIG.OBSERVATION_DIM, dtype=torch.float32)
    with torch.no_grad():
        assert torch.equal(policy(sample_state), restored_policy(sample_state))
        assert torch.equal(value_network(sample_state), restored_value(sample_state))
