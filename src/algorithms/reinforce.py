# src/algorithms/reinforce.py
"""Monte Carlo REINFORCE policy-gradient implementation for the planar claw task.

Mathematical background
-----------------------
1. Discounted return objective:
       J_gamma(theta) = E_{tau ~ pi_theta} [ sum_{t=0}^{T-1} gamma^t r_t ]

2. Discounted reward-to-go from timestep t:
       G_t = sum_{k=t}^{T-1} gamma^{k-t} r_k

3. Score-function policy-gradient estimator for J_gamma(theta):
   Differentiating J_gamma(theta) with respect to theta and applying causality
   (future rewards do not depend on past actions) yields:
       grad_theta J_gamma(theta)
           = E_{tau ~ pi_theta} [ sum_{t=0}^{T-1} gamma^t grad_theta log pi_theta(a_t | s_t) G_t ].

4. Why the leading gamma^t factor appears:
   Inside J_gamma(theta), reward r_k is weighted by gamma^k = gamma^t * gamma^{k-t}.
   Factoring out gamma^t leaves G_t = sum_{k=t}^{T-1} gamma^{k-t} r_k multiplied by
   the leading temporal discount weight gamma^t. Without gamma^t, the estimator does
   not match grad_theta J_gamma(theta) when gamma < 1.

5. Historical implementation difference:
   The historical estimator omitted the leading gamma^t factor while still using
   discounted returns-to-go G_t:
       g_historical = (1/N) sum_i sum_t grad_theta log pi_theta(a_{i,t} | s_{i,t}) G_{i,t}.
   When gamma < 1, g_historical is neither the exact gradient of J_gamma(theta) nor
   the exact gradient of the undiscounted episodic objective (because G_t is still
   discounted). When gamma = 1.0, both estimators coincide.

6. Configuration:
   Select the estimator via `DISCOUNT_POLICY_GRADIENT` in `config/reinforce.py`
   (or the `discount_policy_gradient` argument):
   - True (default): apply the leading gamma^t factor.
   - False: reproduce the historical estimator without the leading gamma^t factor.
"""

import math

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

import config.simulation as SIM_CONFIG


class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        # Hidden layer
        self.hidden = nn.Linear(SIM_CONFIG.OBSERVATION_DIM, 64)

        # Output layer
        self.output = nn.Linear(64, len(SIM_CONFIG.JOINTS) * len(SIM_CONFIG.JOINT_ACTION_VELOCITIES))

    # Forward pass
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        # Hidden layer (tanh activation)
        hidden = torch.tanh(self.hidden(state))

        # Output (logits)
        output = self.output(hidden)

        # Reshape into one categorical distribution per joint
        logits = output.reshape(
            *state.shape[:-1],
            len(SIM_CONFIG.JOINTS),
            len(SIM_CONFIG.JOINT_ACTION_VELOCITIES),
        )

        return logits


# Sample action from policy for a single state
def sample_action(policy: PolicyNetwork, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Get policy logits
    logits = policy.forward(state)

    # Convert into probabilities
    probs = torch.softmax(logits, dim=-1)

    # Create categorical distribution for each joint
    distribution = Categorical(probs=probs)

    # Sample one action for each joint
    actions = distribution.sample()

    # Log probability of joint action
    log_prob = distribution.log_prob(actions).sum()

    return actions, log_prob


# Select deterministic greedy action from policy for a single state
def greedy_action(policy: PolicyNetwork, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logits = policy.forward(state)
    distribution = Categorical(logits=logits)
    actions = torch.argmax(logits, dim=-1)
    log_prob = distribution.log_prob(actions).sum()
    return actions, log_prob


# Score already-chosen actions under the current policy
def compute_action_log_probs(policy: PolicyNetwork, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    # Logits for every timestep in one forward pass
    logits = policy.forward(states)

    # Categorical distribution per joint, per timestep
    distribution = Categorical(logits=logits)

    # Log probability of each joint's chosen action
    joint_log_probs = distribution.log_prob(actions)

    # log pi(a_t | s_t) = sum_j log pi(a_t,j | s_t)
    return joint_log_probs.sum(dim=-1)


# Compute per-timestep policy entropy summed across the factorised joint distributions (in nats)
def compute_policy_entropy(policy: PolicyNetwork, states: torch.Tensor) -> torch.Tensor:
    logits = policy.forward(states)
    distribution = Categorical(logits=logits)
    return distribution.entropy().sum(dim=-1)


SUPPORTED_BASELINE_MODES = ("none", "leave_one_out_timestep")


# Compute returns-to-go G_t = sum_{k=t}^{T-1} gamma^{k-t} (r_k + reward_offset)
def compute_returns(rewards, gamma: float, reward_offset: float = 0.0) -> list[float]:
    # Initialise
    G = 0.0
    returns = []

    # Compute return-to-go backwards
    for reward in reversed(rewards):
        G = (reward + reward_offset) + gamma * G
        returns.append(G)

    # Restore chronological order
    returns.reverse()

    return returns


# Compute leave-one-out per-timestep Monte Carlo baselines b_{i,t} = (1/(N-1)) sum_{j!=i} G_{j,t}
def compute_leave_one_out_baselines(batch_returns: list[list[float]]) -> list[list[float]]:
    n = len(batch_returns)
    if n < 2:
        raise ValueError(f"leave_one_out_timestep baseline requires at least 2 trajectories, got {n}")
    lengths = {len(r) for r in batch_returns}
    if len(lengths) != 1:
        raise ValueError(
            f"leave_one_out_timestep baseline requires equal-length trajectories, got lengths {sorted(lengths)}"
        )
    arr = np.asarray(batch_returns, dtype=np.float64)
    col_sums = arr.sum(axis=0, keepdims=True)
    baselines = (col_sums - arr) / float(n - 1)
    return baselines.tolist()


# Compute leading temporal discount weights [1, gamma, gamma^2, ...] for a single trajectory
def compute_temporal_discount_weights(
    length: int,
    gamma: float,
    discount_policy_gradient: bool = True,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return non-differentiable per-timestep weights starting at gamma^0 = 1.

    When `discount_policy_gradient` is True, returns [gamma^0, gamma^1, ..., gamma^{T-1}].
    When False, returns all ones [1, 1, ..., 1] to reproduce the historical estimator.
    """
    if length < 0:
        raise ValueError(f"Trajectory length must be non-negative, got {length}")

    if not discount_policy_gradient:
        return torch.ones(length, dtype=dtype, device=device)

    if length == 0:
        return torch.empty(0, dtype=dtype, device=device)

    exponents = torch.arange(length, dtype=dtype, device=device)
    weights = torch.pow(torch.full((length,), float(gamma), dtype=dtype, device=device), exponents)
    weights[0] = 1.0
    return weights


# Compute policy loss from per-timestep log-probabilities, returns-to-go, and optional temporal weights
def compute_policy_loss(
    log_probs: torch.Tensor,
    returns: torch.Tensor,
    discount_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute negative Monte Carlo policy-gradient objective for a single trajectory.

    Returns:
        -sum_t w_t * G_t * log pi_theta(a_t | s_t)
    where w_t = gamma^t when `discount_weights` is provided, or w_t = 1 otherwise.
    Neither `returns` nor `discount_weights` participates in autograd.
    """
    detached_returns = returns.detach().to(dtype=log_probs.dtype, device=log_probs.device)

    if discount_weights is None:
        weighted_returns = detached_returns
    else:
        detached_weights = discount_weights.detach().to(dtype=log_probs.dtype, device=log_probs.device)
        weighted_returns = detached_weights * detached_returns

    policy_objective = (log_probs * weighted_returns).sum()

    # Gradient descent on negative objective = gradient ascent on objective
    return -policy_objective


# Compute the REINFORCE loss for one complete trajectory
def compute_trajectory_loss(
    policy: PolicyNetwork,
    trajectory: dict,
    gamma: float,
    discount_policy_gradient: bool = True,
) -> torch.Tensor:
    """Compute the REINFORCE minimisation loss for a single trajectory.

    When `discount_policy_gradient=True`:
        L_i(theta) = -sum_{t=0}^{T_i-1} gamma^t G_{i,t} log pi_theta(a_{i,t} | s_{i,t})
    When `discount_policy_gradient=False` (historical estimator):
        L_i(theta) = -sum_{t=0}^{T_i-1} G_{i,t} log pi_theta(a_{i,t} | s_{i,t})
    """
    # Stored states and actions as tensors, via a single numpy array first
    param_dtype = next(policy.parameters()).dtype
    states = torch.tensor(np.array(trajectory["states"]), dtype=param_dtype)
    actions = torch.tensor(np.array(trajectory["actions"]), dtype=torch.long)

    # Recompute log pi_theta(a_t | s_t) for every timestep in one forward pass
    log_probs = compute_action_log_probs(policy, states, actions)

    # Returns-to-go and temporal discount weights (detached from autograd)
    returns = torch.tensor(
        compute_returns(trajectory["rewards"], gamma),
        dtype=log_probs.dtype,
        device=log_probs.device,
    )
    discount_weights = compute_temporal_discount_weights(
        len(trajectory["rewards"]),
        gamma,
        discount_policy_gradient=discount_policy_gradient,
        dtype=log_probs.dtype,
        device=log_probs.device,
    )

    return compute_policy_loss(log_probs, returns, discount_weights=discount_weights)


# Run episode
def run_episode(
    env,
    policy: PolicyNetwork,
    gamma: float,
    discount_policy_gradient: bool = True,
):
    # Import episode sampler
    from src.rollout import sample_episode

    # Sample trajectory and compute loss
    trajectory = sample_episode(env, policy, sample_action)
    loss = compute_trajectory_loss(
        policy,
        trajectory,
        gamma,
        discount_policy_gradient=discount_policy_gradient,
    )

    # Return trajectory and loss
    return trajectory, loss


def _final_abs_angle_error(trajectory: dict) -> float:
    if "final_angle_error" in trajectory:
        return abs(float(trajectory["final_angle_error"]))
    final_state = trajectory.get("final_state")
    if final_state is not None and len(final_state) >= 16:
        angle = math.atan2(float(final_state[14]), float(final_state[15]))
        diff = SIM_CONFIG.TARGET_CUBE_ANGLE - angle
        return abs(math.atan2(math.sin(diff), math.cos(diff)))
    return float("nan")


# Train policy from a batch of complete trajectories
def train_batch(
    pool,
    policy: PolicyNetwork,
    optimiser,
    gamma: float,
    batch_size: int,
    seed_start: int,
    discount_policy_gradient: bool = True,
    success_threshold: float = 0.05,
    episode_seeds: list[int] | None = None,
    reward_offset: float = 0.0,
    baseline_mode: str = "none",
):
    if baseline_mode not in SUPPORTED_BASELINE_MODES:
        raise ValueError(
            f"Unsupported baseline_mode {baseline_mode!r}; expected one of {SUPPORTED_BASELINE_MODES}"
        )

    # Local import avoids a circular import
    from src.parallel_rollout import collect_trajectories_parallel

    # Clear gradients once for the whole batch
    optimiser.zero_grad()

    # Freeze one explicit CPU copy of the current policy parameters for trajectory sampling (on-policy)
    policy_state_dict = {
        name: tensor.detach().cpu().clone()
        for name, tensor in policy.state_dict().items()
    }

    # Sample batch_size complete trajectories in parallel
    if episode_seeds is None:
        trajectories = collect_trajectories_parallel(
            pool,
            policy_state_dict,
            batch_size,
            seed_start,
        )
    else:
        trajectories = collect_trajectories_parallel(
            pool,
            policy_state_dict,
            batch_size,
            seed_start,
            episode_seeds=episode_seeds,
        )

    # Compute original (unshifted) and training (optionally shifted) returns-to-go
    orig_returns_batch = [compute_returns(t["rewards"], gamma, reward_offset=0.0) for t in trajectories]
    if reward_offset != 0.0:
        train_returns_batch = [compute_returns(t["rewards"], gamma, reward_offset=reward_offset) for t in trajectories]
    else:
        train_returns_batch = orig_returns_batch

    if baseline_mode == "leave_one_out_timestep":
        baselines_batch = compute_leave_one_out_baselines(train_returns_batch)
    else:
        baselines_batch = None

    # Initialise per-trajectory diagnostics
    losses = []
    episode_lengths = []
    undiscounted_returns = []
    discounted_returns = []
    final_abs_errors = []
    mean_entropies = []

    # Recompute log pi_theta(a_t | s_t) with autograd and accumulate gradients
    for idx, trajectory in enumerate(trajectories):
        states = torch.tensor(np.array(trajectory["states"]), dtype=torch.float32)
        actions = torch.tensor(np.array(trajectory["actions"]), dtype=torch.long)

        logits = policy.forward(states)
        distribution = Categorical(logits=logits)
        log_probs = distribution.log_prob(actions).sum(dim=-1)

        with torch.no_grad():
            mean_entropies.append(distribution.entropy().sum(dim=-1).mean().item())

        train_returns_list = train_returns_batch[idx]
        if baselines_batch is not None:
            effective_returns_list = [g - b for g, b in zip(train_returns_list, baselines_batch[idx])]
        else:
            effective_returns_list = train_returns_list

        returns = torch.tensor(effective_returns_list, dtype=log_probs.dtype, device=log_probs.device)
        discount_weights = compute_temporal_discount_weights(
            len(trajectory["rewards"]),
            gamma,
            discount_policy_gradient=discount_policy_gradient,
            dtype=log_probs.dtype,
            device=log_probs.device,
        )

        # Recompute the REINFORCE loss for this trajectory
        loss = compute_policy_loss(log_probs, returns, discount_weights=discount_weights)

        # Average trajectory losses by backpropagating loss / N for each trajectory
        (loss / len(trajectories)).backward()

        # Record diagnostics (always under original unshifted environment rewards)
        losses.append(loss.item())
        episode_lengths.append(trajectory["episode_length"])
        undiscounted_returns.append(float(sum(trajectory["rewards"])))
        discounted_returns.append(float(orig_returns_batch[idx][0]))
        final_abs_errors.append(_final_abs_angle_error(trajectory))

    # Gradient norm measured before optimiser.step() (no gradient clipping)
    gradient_norm_squared = 0.0

    for parameter in policy.parameters():
        if parameter.grad is not None:
            gradient_norm_squared += parameter.grad.pow(2).sum().item()

    # Update policy parameters
    optimiser.step()

    num_episodes = len(trajectories)
    discounted_arr = np.asarray(discounted_returns, dtype=np.float64)
    undiscounted_arr = np.asarray(undiscounted_returns, dtype=np.float64)
    error_arr = np.asarray(final_abs_errors, dtype=np.float64)
    valid_errors = error_arr[np.isfinite(error_arr)]
    success_rate = float(np.mean(valid_errors <= success_threshold)) if len(valid_errors) > 0 else float("nan")

    # Debug and training diagnostics
    return {
        "num_episodes": num_episodes,
        "num_transitions": int(sum(episode_lengths)),
        "episode_lengths": episode_lengths,
        "mean_loss": float(sum(losses) / num_episodes),
        "mean_undiscounted_return": float(np.mean(undiscounted_arr)),
        "std_undiscounted_return": float(np.std(undiscounted_arr)),
        "mean_discounted_return": float(np.mean(discounted_arr)),
        "std_discounted_return": float(np.std(discounted_arr)),
        "min_discounted_return": float(np.min(discounted_arr)),
        "max_discounted_return": float(np.max(discounted_arr)),
        "final_abs_angle_errors": final_abs_errors,
        "mean_final_abs_angle_error": float(np.mean(valid_errors)) if len(valid_errors) > 0 else float("nan"),
        "training_success_rate": success_rate,
        "policy_entropy": float(sum(mean_entropies) / num_episodes),
        "gradient_norm": float(gradient_norm_squared ** 0.5),
        "discount_policy_gradient": discount_policy_gradient,
    }
