# src/evaluation.py
"""Reusable evaluation protocol for planar claw policies (REINFORCE and PPO).

Distinguishes four distinct success concepts:
- final_state_success: |wrap(pi/4 - theta_T)| <= success_threshold at the final step.
- momentary_success: |wrap(pi/4 - theta_t)| <= success_threshold at any step t.
- sustained_success: at least `sustained_steps` consecutive steps within threshold.
- Physical manipulation success is not claimed from orientation error alone.
"""

import random

import numpy as np
import torch

from src.algorithms.reinforce import greedy_action, sample_action
from src.env import PlanarClawEnv
from src.rollout import rollout_episode
from src.seeding import derive_eval_seed


def _max_consecutive_below(values: list[float], threshold: float) -> int:
    best = 0
    current = 0
    for v in values:
        if v <= threshold:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best


def _summarise_episode(
    rollout: dict,
    final_angle: float,
    success_threshold: float,
    sustained_steps: int,
) -> dict:
    abs_errors = [abs(float(e)) for e in rollout["angle_errors"]]
    final_abs_error = abs_errors[-1]
    min_abs_error = min(abs_errors)

    final_state_success = final_abs_error <= success_threshold
    momentary_success = min_abs_error <= success_threshold
    max_sustained = _max_consecutive_below(abs_errors, success_threshold)
    sustained_success = max_sustained >= sustained_steps

    if final_state_success:
        failure_mode = "none"
    elif momentary_success:
        failure_mode = "reached_but_lost_target"
    else:
        failure_mode = "never_reached_target"

    return {
        "discounted_return": float(rollout["discounted_return"]),
        "undiscounted_return": float(sum(rollout["rewards"])),
        "final_angle": float(final_angle),
        "final_abs_angle_error": float(final_abs_error),
        "min_abs_angle_error": float(min_abs_error),
        "final_state_success": bool(final_state_success),
        "momentary_success": bool(momentary_success),
        "sustained_success": bool(sustained_success),
        "max_sustained_steps": int(max_sustained),
        "episode_length": int(len(rollout["rewards"])),
        "failure_mode": failure_mode,
    }


def evaluate_policy(
    policy,
    *,
    gamma: float,
    num_stochastic_episodes: int = 25,
    eval_seed: int = 10000,
    include_greedy: bool = True,
    success_threshold: float = 0.05,
    sustained_steps: int = 10,
) -> dict:
    """Evaluate a policy with isolated evaluation RNGs so training RNG is untouched."""
    if num_stochastic_episodes < 0:
        raise ValueError(f"num_stochastic_episodes must be >= 0, got {num_stochastic_episodes}")
    if success_threshold <= 0.0:
        raise ValueError(f"success_threshold must be > 0, got {success_threshold}")
    if sustained_steps < 1:
        raise ValueError(f"sustained_steps must be >= 1, got {sustained_steps}")

    # Save outer RNG states so evaluation never perturbs the training random stream
    py_state = random.getstate()
    np_state = np.random.get_state()

    env = PlanarClawEnv(gui=False)
    try:
        with torch.random.fork_rng():
            greedy_result = None
            if include_greedy:
                rollout = rollout_episode(env, policy, greedy_action, gamma)
                greedy_result = _summarise_episode(
                    rollout,
                    env.cube.get_angle(),
                    success_threshold,
                    sustained_steps,
                )

            stochastic_results = []
            for ep_idx in range(num_stochastic_episodes):
                ep_seed = derive_eval_seed(eval_seed, ep_idx)
                random.seed(ep_seed)
                np.random.seed(ep_seed % (2**32))
                torch.manual_seed(ep_seed)

                rollout = rollout_episode(env, policy, sample_action, gamma)
                summary = _summarise_episode(
                    rollout,
                    env.cube.get_angle(),
                    success_threshold,
                    sustained_steps,
                )
                summary["eval_episode_seed"] = ep_seed
                stochastic_results.append(summary)
    finally:
        env.close()
        random.setstate(py_state)
        np.random.set_state(np_state)

    def _agg(key: str) -> tuple[float, float]:
        if not stochastic_results:
            return float("nan"), float("nan")
        arr = np.asarray([r[key] for r in stochastic_results], dtype=np.float64)
        return float(np.mean(arr)), float(np.std(arr))

    mean_disc, std_disc = _agg("discounted_return")
    mean_undisc, std_undisc = _agg("undiscounted_return")
    mean_err, std_err = _agg("final_abs_angle_error")
    final_success_rate, _ = _agg("final_state_success")
    momentary_success_rate, _ = _agg("momentary_success")
    sustained_success_rate, _ = _agg("sustained_success")

    failure_counts: dict[str, int] = {}
    for r in stochastic_results:
        mode = r["failure_mode"]
        failure_counts[mode] = failure_counts.get(mode, 0) + 1

    return {
        "metadata": {
            "gamma": float(gamma),
            "eval_seed": int(eval_seed),
            "num_stochastic_episodes": int(num_stochastic_episodes),
            "include_greedy": bool(include_greedy),
            "success_threshold_rad": float(success_threshold),
            "sustained_steps": int(sustained_steps),
        },
        "greedy": greedy_result,
        "stochastic": {
            "mean_discounted_return": mean_disc,
            "std_discounted_return": std_disc,
            "mean_undiscounted_return": mean_undisc,
            "std_undiscounted_return": std_undisc,
            "mean_final_abs_angle_error": mean_err,
            "std_final_abs_angle_error": std_err,
            "final_state_success_rate": final_success_rate,
            "momentary_success_rate": momentary_success_rate,
            "sustained_success_rate": sustained_success_rate,
            "failure_mode_counts": failure_counts,
            "episodes": stochastic_results,
        },
    }
