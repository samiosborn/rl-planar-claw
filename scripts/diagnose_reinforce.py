# scripts/diagnose_reinforce.py
"""Bounded diagnostic audit of frozen REINFORCE checkpoints: contacts, entropy, and gradient SNR."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import numpy as np
import pybullet as p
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
    greedy_action,
    sample_action,
)
from src.env import PlanarClawEnv
from src.parallel_rollout import collect_trajectories_parallel, init_worker
from src.seeding import derive_episode_seed


def load_checkpoint(run_dir: Path, update: int) -> tuple[PolicyNetwork, dict, Path]:
    matches = sorted((run_dir / "checkpoints").glob(f"*_update_{update}.pt"))
    if not matches:
        raise FileNotFoundError(f"No update_{update} checkpoint in {run_dir / 'checkpoints'}")
    path = matches[0]
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    policy = PolicyNetwork()
    policy.load_state_dict(ckpt["policy_state_dict"])
    policy.eval()
    return policy, ckpt, path


def inspect_checkpoint_behaviour(policy: PolicyNetwork, env: PlanarClawEnv, num_stoch: int = 10) -> dict:
    # Deterministic rollout with detailed physical & policy diagnostics
    state = env.reset()
    angles = [float(env.cube.get_angle())]
    contact_steps = 0
    total_contact_force = 0.0
    per_joint_entropies = []
    tanh_sat_fracs = []
    max_abs_logits = []
    rewards = []

    done = False
    with torch.no_grad():
        while not done:
            st = torch.tensor(state, dtype=torch.float32)
            h = torch.tanh(policy.hidden(st))
            tanh_sat_fracs.append(float((h.abs() > 0.95).float().mean().item()))
            logits = policy.forward(st)
            max_abs_logits.append(float(logits.abs().max().item()))
            dist = Categorical(logits=logits)
            per_joint_entropies.append(dist.entropy().tolist())

            act, _ = greedy_action(policy, st)
            state, rew, done = env.step(act.tolist())
            rewards.append(float(rew))
            angles.append(float(env.cube.get_angle()))

            pts = p.getContactPoints(env.claw_id, env.cube_id, physicsClientId=env.physics_client_id)
            if pts:
                contact_steps += 1
                total_contact_force += sum(float(pt[9]) for pt in pts)

    mean_joint_ent = np.mean(np.asarray(per_joint_entropies, dtype=np.float64), axis=0).tolist()

    # Stochastic final-angle distribution
    final_angles = []
    stoch_contact_fracs = []
    for i in range(num_stoch):
        torch.manual_seed(50000 + i)
        state = env.reset()
        done = False
        c_steps = 0
        with torch.no_grad():
            while not done:
                st = torch.tensor(state, dtype=torch.float32)
                act, _ = sample_action(policy, st)
                state, _, done = env.step(act.tolist())
                if p.getContactPoints(env.claw_id, env.cube_id, physicsClientId=env.physics_client_id):
                    c_steps += 1
        final_angles.append(float(env.cube.get_angle()))
        stoch_contact_fracs.append(c_steps / SIM_CONFIG.MAX_EPISODE_STEPS)

    def _classify_angle(a: float) -> str:
        if abs(a) < 0.05:
            return "0_deg"
        if abs(a - math.pi / 2) < 0.05:
            return "+90_deg"
        if abs(a + math.pi / 2) < 0.05:
            return "-90_deg"
        if abs(a - math.pi / 4) < 0.05:
            return "+45_deg"
        return "other"

    angle_bins: dict[str, int] = {}
    for a in final_angles:
        b = _classify_angle(a)
        angle_bins[b] = angle_bins.get(b, 0) + 1

    return {
        "det_undiscounted_return": float(sum(rewards)),
        "det_final_angle_rad": float(angles[-1]),
        "det_final_angle_deg": float(math.degrees(angles[-1])),
        "det_contact_step_fraction": float(contact_steps / SIM_CONFIG.MAX_EPISODE_STEPS),
        "det_mean_contact_force_n": float(total_contact_force / max(contact_steps, 1)),
        "det_tanh_saturation_frac": float(np.mean(tanh_sat_fracs)),
        "det_max_abs_logit": float(np.max(max_abs_logits)),
        "det_per_joint_entropy_nats": mean_joint_ent,
        "det_total_entropy_nats": float(sum(mean_joint_ent)),
        "det_angles_rad": angles,
        "stoch_final_angle_bins": angle_bins,
        "stoch_mean_contact_fraction": float(np.mean(stoch_contact_fracs)),
    }


def batch_gradient_vector(
    policy: PolicyNetwork,
    trajectories: list[dict],
    gamma: float,
    *,
    discount_policy_gradient: bool,
    reward_offset: float,
    baseline_mode: str,
) -> np.ndarray:
    policy.zero_grad()
    returns_batch = [compute_returns(t["rewards"], gamma, reward_offset=reward_offset) for t in trajectories]
    baselines = compute_leave_one_out_baselines(returns_batch) if baseline_mode == "leave_one_out_timestep" else None

    for idx, traj in enumerate(trajectories):
        states = torch.tensor(np.array(traj["states"]), dtype=torch.float32)
        actions = torch.tensor(np.array(traj["actions"]), dtype=torch.long)
        logits = policy.forward(states)
        log_probs = Categorical(logits=logits).log_prob(actions).sum(dim=-1)
        eff = [g - b for g, b in zip(returns_batch[idx], baselines[idx])] if baselines is not None else returns_batch[idx]
        ret = torch.tensor(eff, dtype=log_probs.dtype)
        w = compute_temporal_discount_weights(len(traj["rewards"]), gamma, discount_policy_gradient=discount_policy_gradient)
        loss = compute_policy_loss(log_probs, ret, discount_weights=w)
        (loss / len(trajectories)).backward()

    # Ascent gradient = -grad(loss)
    grads = [-p.grad.detach().reshape(-1).numpy().astype(np.float64) for p in policy.parameters()]
    return np.concatenate(grads)


def summarise_gradient_batches(grad_matrix: np.ndarray, ref_grad: np.ndarray) -> dict:
    # grad_matrix: (K, D)
    mean_g = grad_matrix.mean(axis=0)
    mean_g_norm = float(np.linalg.norm(mean_g))
    batch_norms = np.linalg.norm(grad_matrix, axis=1)
    centered = grad_matrix - mean_g[None, :]
    cov_trace = float(np.sum(centered**2) / max(len(grad_matrix) - 1, 1))
    snr = mean_g_norm / math.sqrt(max(cov_trace, 1e-18))

    # Pairwise cosine similarity
    normed = grad_matrix / np.maximum(batch_norms[:, None], 1e-18)
    cos_mat = normed @ normed.T
    k = len(grad_matrix)
    triu = cos_mat[np.triu_indices(k, k=1)]
    ref_norm = ref_grad / max(float(np.linalg.norm(ref_grad)), 1e-18)
    cos_to_ref = normed @ ref_norm

    return {
        "mean_grad_norm": mean_g_norm,
        "mean_batch_grad_norm": float(np.mean(batch_norms)),
        "std_batch_grad_norm": float(np.std(batch_norms)),
        "cov_trace": cov_trace,
        "snr": float(snr),
        "mean_pairwise_cosine": float(np.mean(triu)),
        "mean_cosine_to_ref": float(np.mean(cos_to_ref)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gamma = REINFORCE_CONFIG.GAMMA

    # 1. Inspect behaviour at updates 0, 200, 600, 1200, 1800, 2400
    env = PlanarClawEnv(gui=False)
    behaviour = {}
    try:
        for upd in (0, 200, 600, 1200, 1800, 2400):
            pol, _, _ = load_checkpoint(args.run_dir, upd)
            behaviour[str(upd)] = inspect_checkpoint_behaviour(pol, env, num_stoch=10)
    finally:
        env.close()

    # 2. Gradient SNR diagnostics at updates 0, 600, 2400
    estimators = {
        "A_discounted": dict(discount_policy_gradient=True, reward_offset=0.0, baseline_mode="none"),
        "B_historical": dict(discount_policy_gradient=False, reward_offset=0.0, baseline_mode="none"),
        "C_offset_1p5": dict(discount_policy_gradient=True, reward_offset=1.5, baseline_mode="none"),
        "D_loo_baseline": dict(discount_policy_gradient=True, reward_offset=0.0, baseline_mode="leave_one_out_timestep"),
    }

    grad_diagnostics = {}
    total_diag_transitions = 0

    pool = ProcessPoolExecutor(
        max_workers=args.num_workers,
        initializer=init_worker,
        initargs=(PolicyNetwork, sample_action),
    )
    try:
        for upd in (0, 600, 2400):
            pol, _, _ = load_checkpoint(args.run_dir, upd)
            sd = {k: v.detach().cpu().clone() for k, v in pol.state_dict().items()}
            batches = []
            for b in range(args.num_batches):
                seeds = [derive_episode_seed(777000 + upd, b * args.batch_size + i) for i in range(args.batch_size)]
                trajs = collect_trajectories_parallel(pool, sd, args.batch_size, 0, episode_seeds=seeds)
                batches.append(trajs)
                total_diag_transitions += sum(t["episode_length"] for t in trajs)

            # High-sample reference gradient using LOO over all trajectories combined (unbiased, lowest variance)
            all_trajs = [t for batch in batches for t in batch]
            ref_grad = batch_gradient_vector(
                pol, all_trajs, gamma, discount_policy_gradient=True, reward_offset=0.0, baseline_mode="leave_one_out_timestep"
            )

            upd_stats = {}
            for name, kw in estimators.items():
                g_mat = np.stack([batch_gradient_vector(pol, batch, gamma, **kw) for batch in batches])
                upd_stats[name] = summarise_gradient_batches(g_mat, ref_grad)
            grad_diagnostics[str(upd)] = upd_stats
    finally:
        pool.shutdown(wait=True)

    result = {
        "diagnostic_transitions": total_diag_transitions,
        "num_batches_per_checkpoint": args.num_batches,
        "batch_size": args.batch_size,
        "behaviour": behaviour,
        "gradient_diagnostics": grad_diagnostics,
    }
    (args.out_dir / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")

    print(f"Diagnostic transitions: {total_diag_transitions}")
    for upd, b in behaviour.items():
        print(
            f"upd={upd:>4s} | det_ang={b['det_final_angle_deg']:5.1f}deg | contact={b['det_contact_step_fraction']:.2f} | "
            f"tanh_sat={b['det_tanh_saturation_frac']:.2f} | max_logit={b['det_max_abs_logit']:.2f} | "
            f"ent={b['det_total_entropy_nats']:.2f} | stoch_bins={b['stoch_final_angle_bins']}"
        )
    for upd, g in grad_diagnostics.items():
        print(f"=== Gradient SNR at update {upd} ===")
        for name, s in g.items():
            print(
                f"  {name:15s}: ||E[g]||={s['mean_grad_norm']:7.1f} | batch_norm={s['mean_batch_grad_norm']:7.1f} | "
                f"SNR={s['snr']:.3f} | pair_cos={s['mean_pairwise_cosine']:+.3f} | ref_cos={s['mean_cosine_to_ref']:+.3f}"
            )


if __name__ == "__main__":
    main()
