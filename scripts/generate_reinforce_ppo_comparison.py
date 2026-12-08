# scripts/generate_reinforce_ppo_comparison.py
"""Matched evaluation and scientific figure generation for REINFORCE vs historical PPO."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pybullet as p
import torch

import config.reinforce as REINFORCE_CONFIG
import config.simulation as SIM_CONFIG
from src.algorithms.reinforce import PolicyNetwork, greedy_action, sample_action
from src.env import PlanarClawEnv
from src.evaluation import evaluate_policy
from src.rollout import rollout_episode

mpl.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

NAVY = "#1F4E79"
CORAL = "#C05020"
SLATE = "#4A5568"
TEAL = "#2A7B76"
LIGHT_GRID = "#E2E8F0"


def discover_checkpoints(checkpoint_dir: Path) -> list[Path]:
    paths = list(checkpoint_dir.glob("*_update_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    return sorted(paths, key=lambda path: int(path.stem.split("_update_")[-1]))


def load_policy(checkpoint_path: Path) -> tuple[PolicyNetwork, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    policy = PolicyNetwork()
    policy.load_state_dict(checkpoint["policy_state_dict"])
    policy.eval()
    return policy, checkpoint


def render_scene(
    env: PlanarClawEnv,
    width: int = 960,
    height: int = 720,
    distance: float = 0.48,
    target: tuple[float, float, float] = (0.0, 0.0, 0.135),
) -> np.ndarray:
    view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=list(target),
        distance=distance,
        yaw=SIM_CONFIG.CAMERA_YAW,
        pitch=SIM_CONFIG.CAMERA_PITCH,
        roll=0.0,
        upAxisIndex=2,
        physicsClientId=env.physics_client_id,
    )
    proj_matrix = p.computeProjectionMatrixFOV(
        fov=45.0,
        aspect=width / height,
        nearVal=0.02,
        farVal=5.0,
        physicsClientId=env.physics_client_id,
    )
    _, _, rgba, _, seg = p.getCameraImage(
        width=width,
        height=height,
        viewMatrix=view_matrix,
        projectionMatrix=proj_matrix,
        lightDirection=[1.0, -0.4, 1.2],
        lightColor=[1.0, 1.0, 1.0],
        lightAmbientCoeff=0.65,
        lightDiffuseCoeff=0.55,
        lightSpecularCoeff=0.15,
        shadow=0,
        renderer=p.ER_TINY_RENDERER,
        physicsClientId=env.physics_client_id,
    )
    rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3].copy()
    seg_arr = np.asarray(seg, dtype=np.int32).reshape(height, width)
    rgb[seg_arr < 0] = 255
    return rgb


def rollout_with_frames(
    policy: PolicyNetwork,
    capture_steps: tuple[int, ...] = (0, 60, 130, 200),
    deterministic: bool = True,
) -> dict:
    env = PlanarClawEnv(gui=False)
    try:
        state = env.reset()
        angles = [float(env.cube.get_angle())]
        angle_errors = [float(env.get_angle_error())]
        frames: dict[int, tuple[np.ndarray, float]] = {}
        if 0 in capture_steps:
            frames[0] = (render_scene(env), float(env.cube.get_angle()))

        done = False
        step = 0
        with torch.no_grad():
            while not done:
                state_tensor = torch.tensor(state, dtype=torch.float32)
                if deterministic:
                    action_tensor, _ = greedy_action(policy, state_tensor)
                else:
                    action_tensor, _ = sample_action(policy, state_tensor)
                state, _, done = env.step(action_tensor.tolist())
                step += 1
                angles.append(float(env.cube.get_angle()))
                angle_errors.append(float(env.get_angle_error()))
                if step in capture_steps:
                    frames[step] = (render_scene(env), float(env.cube.get_angle()))
        return {
            "angles_rad": angles,
            "angle_errors_rad": angle_errors,
            "frames": frames,
        }
    finally:
        env.close()


def evaluate_checkpoint_dir(
    checkpoint_dir: Path,
    *,
    gamma: float,
    eval_seed: int,
    num_stochastic: int,
    success_threshold: float,
    sustained_steps: int,
) -> list[dict]:
    rows = []
    for path in discover_checkpoints(checkpoint_dir):
        policy, ckpt = load_policy(path)
        update = int(ckpt["update"])
        episodes = int(ckpt["episodes_sampled"])
        transitions = int(ckpt.get("transitions_sampled", episodes * SIM_CONFIG.MAX_EPISODE_STEPS))

        res = evaluate_policy(
            policy,
            gamma=gamma,
            num_stochastic_episodes=num_stochastic,
            eval_seed=eval_seed,
            include_greedy=True,
            success_threshold=success_threshold,
            sustained_steps=sustained_steps,
        )
        greedy = res["greedy"]
        stoch = res["stochastic"]

        rows.append(
            {
                "checkpoint": path.name,
                "update": update,
                "episodes_sampled": episodes,
                "transitions": transitions,
                "det_discounted_return": greedy["discounted_return"],
                "det_undiscounted_return": greedy["undiscounted_return"],
                "det_final_angle_rad": greedy["final_angle"],
                "det_final_abs_error_rad": greedy["final_abs_angle_error"],
                "det_final_success": int(greedy["final_state_success"]),
                "det_momentary_success": int(greedy["momentary_success"]),
                "det_sustained_success": int(greedy["sustained_success"]),
                "det_failure_mode": greedy["failure_mode"],
                "stoch_discounted_return_mean": stoch["mean_discounted_return"],
                "stoch_discounted_return_std": stoch["std_discounted_return"],
                "stoch_undiscounted_return_mean": stoch["mean_undiscounted_return"],
                "stoch_undiscounted_return_std": stoch["std_undiscounted_return"],
                "stoch_final_abs_error_mean_rad": stoch["mean_final_abs_angle_error"],
                "stoch_final_abs_error_std_rad": stoch["std_final_abs_angle_error"],
                "stoch_final_success_rate": stoch["final_state_success_rate"],
                "stoch_momentary_success_rate": stoch["momentary_success_rate"],
                "stoch_sustained_success_rate": stoch["sustained_success_rate"],
                "stoch_failure_modes": json.dumps(stoch["failure_mode_counts"], sort_keys=True),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_reinforce_training(train_rows: list[dict], eval_rows: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), dpi=150)

    t_m = np.array([float(r["transitions_sampled"]) / 1e6 for r in train_rows])
    t_disc = np.array([float(r["mean_discounted_return"]) for r in train_rows])
    t_undisc = np.array([float(r["mean_undiscounted_return"]) for r in train_rows])
    t_ent = np.array([float(r["policy_entropy_nats"]) for r in train_rows])
    t_grad = np.array([float(r["gradient_norm"]) for r in train_rows])

    e_m = np.array([float(r["transitions"]) / 1e6 for r in eval_rows])
    e_stoch_ret = np.array([float(r["stoch_undiscounted_return_mean"]) for r in eval_rows])
    e_stoch_std = np.array([float(r["stoch_undiscounted_return_std"]) for r in eval_rows])
    e_det_ret = np.array([float(r["det_undiscounted_return"]) for r in eval_rows])
    e_err = np.array([float(r["stoch_final_abs_error_mean_rad"]) for r in eval_rows])
    e_err_std = np.array([float(r["stoch_final_abs_error_std_rad"]) for r in eval_rows])
    e_succ = np.array([float(r["stoch_final_success_rate"]) * 100.0 for r in eval_rows])
    e_sust = np.array([float(r["stoch_sustained_success_rate"]) * 100.0 for r in eval_rows])

    # Panel A: Training return
    ax = axes[0, 0]
    ax.plot(t_m, t_undisc, color=CORAL, alpha=0.35, lw=0.8, label="Undiscounted (per update)")
    ax.plot(t_m, t_disc, color=NAVY, alpha=0.5, lw=0.9, label="Discounted (per update)")
    ax.set_title("A. Training Rollout Return")
    ax.set_xlabel("Cumulative environment transitions (millions)")
    ax.set_ylabel("Episodic return")
    ax.grid(color=LIGHT_GRID, lw=0.6)
    ax.legend(frameon=False)

    # Panel B: Independent evaluation return
    ax = axes[0, 1]
    ax.fill_between(e_m, e_stoch_ret - e_stoch_std, e_stoch_ret + e_stoch_std, color=CORAL, alpha=0.18)
    ax.plot(e_m, e_stoch_ret, "o-", color=CORAL, lw=1.6, ms=4, label="Stochastic mean ± SD (n=25)")
    ax.plot(e_m, e_det_ret, "s--", color=NAVY, lw=1.4, ms=4, label="Deterministic greedy")
    ax.set_title("B. Independent Checkpoint Evaluation Return")
    ax.set_xlabel("Cumulative environment transitions (millions)")
    ax.set_ylabel("Undiscounted return")
    ax.grid(color=LIGHT_GRID, lw=0.6)
    ax.legend(frameon=False)

    # Panel C: Final orientation error & success rate
    ax = axes[1, 0]
    ax.fill_between(e_m, np.maximum(0.0, e_err - e_err_std), e_err + e_err_std, color=CORAL, alpha=0.18)
    ax.plot(e_m, e_err, "o-", color=CORAL, lw=1.6, ms=4, label="Stochastic |error| mean ± SD")
    ax.axhline(0.05, color=SLATE, ls=":", lw=1.1, label="Success threshold (0.05 rad)")
    ax.set_title("C. Final Orientation Error & Success Rate")
    ax.set_xlabel("Cumulative environment transitions (millions)")
    ax.set_ylabel("Final |orientation error| (rad)", color=CORAL)
    ax.grid(color=LIGHT_GRID, lw=0.6)
    ax2 = ax.twinx()
    ax2.plot(e_m, e_succ, "^-", color=TEAL, lw=1.2, ms=4, label="Final-state success (%)")
    ax2.plot(e_m, e_sust, "v:", color=NAVY, lw=1.2, ms=4, label="Sustained success (%)")
    ax2.set_ylabel("Success rate (%)", color=TEAL)
    ax2.set_ylim(-5, 105)
    ax2.spines["top"].set_visible(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="best", fontsize=7.5)

    # Panel D: Entropy and gradient norm
    ax = axes[1, 1]
    ax.plot(t_m, t_ent, color=NAVY, lw=1.2, label="Policy entropy (nats, 6 joints)")
    ax.set_title("D. Policy Entropy & Pre-Step Gradient Norm")
    ax.set_xlabel("Cumulative environment transitions (millions)")
    ax.set_ylabel("Entropy (nats)", color=NAVY)
    ax.grid(color=LIGHT_GRID, lw=0.6)
    ax2 = ax.twinx()
    ax2.plot(t_m, t_grad, color=CORAL, alpha=0.45, lw=0.8, label="L2 gradient norm")
    ax2.set_ylabel("L2 gradient norm", color=CORAL)
    ax2.spines["top"].set_visible(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="best", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ppo_vs_reinforce(ppo_rows: list[dict], reinf_rows: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), dpi=150)

    p_m = np.array([float(r["transitions"]) / 1e6 for r in ppo_rows])
    r_m = np.array([float(r["transitions"]) / 1e6 for r in reinf_rows])

    # Panel A: Stochastic evaluation return
    ax = axes[0, 0]
    p_sr = np.array([float(r["stoch_undiscounted_return_mean"]) for r in ppo_rows])
    p_ss = np.array([float(r["stoch_undiscounted_return_std"]) for r in ppo_rows])
    r_sr = np.array([float(r["stoch_undiscounted_return_mean"]) for r in reinf_rows])
    r_ss = np.array([float(r["stoch_undiscounted_return_std"]) for r in reinf_rows])
    ax.fill_between(p_m, p_sr - p_ss, p_sr + p_ss, color=NAVY, alpha=0.16)
    ax.plot(p_m, p_sr, "o-", color=NAVY, lw=1.7, ms=4, label="PPO (historical, 1 seed)")
    ax.fill_between(r_m, r_sr - r_ss, r_sr + r_ss, color=CORAL, alpha=0.16)
    ax.plot(r_m, r_sr, "s-", color=CORAL, lw=1.7, ms=4, label="REINFORCE (discounted, seed 42)")
    ax.set_title("A. Stochastic Evaluation Return (n=25 rollouts)")
    ax.set_xlabel("Cumulative environment transitions (millions)")
    ax.set_ylabel("Undiscounted return (mean ± SD)")
    ax.grid(color=LIGHT_GRID, lw=0.6)
    ax.legend(frameon=False)

    # Panel B: Deterministic evaluation return
    ax = axes[0, 1]
    ax.plot(p_m, [float(r["det_undiscounted_return"]) for r in ppo_rows], "o-", color=NAVY, lw=1.7, ms=4, label="PPO")
    ax.plot(r_m, [float(r["det_undiscounted_return"]) for r in reinf_rows], "s-", color=CORAL, lw=1.7, ms=4, label="REINFORCE")
    ax.set_title("B. Deterministic Greedy Evaluation Return")
    ax.set_xlabel("Cumulative environment transitions (millions)")
    ax.set_ylabel("Undiscounted return")
    ax.grid(color=LIGHT_GRID, lw=0.6)
    ax.legend(frameon=False)

    # Panel C: Final orientation error
    ax = axes[1, 0]
    p_er = np.array([float(r["stoch_final_abs_error_mean_rad"]) for r in ppo_rows])
    p_es = np.array([float(r["stoch_final_abs_error_std_rad"]) for r in ppo_rows])
    r_er = np.array([float(r["stoch_final_abs_error_mean_rad"]) for r in reinf_rows])
    r_es = np.array([float(r["stoch_final_abs_error_std_rad"]) for r in reinf_rows])
    ax.fill_between(p_m, np.maximum(0.0, p_er - p_es), p_er + p_es, color=NAVY, alpha=0.16)
    ax.plot(p_m, p_er, "o-", color=NAVY, lw=1.7, ms=4, label="PPO (stochastic)")
    ax.fill_between(r_m, np.maximum(0.0, r_er - r_es), r_er + r_es, color=CORAL, alpha=0.16)
    ax.plot(r_m, r_er, "s-", color=CORAL, lw=1.7, ms=4, label="REINFORCE (stochastic)")
    ax.axhline(0.05, color=SLATE, ls=":", lw=1.1, label="Threshold (0.05 rad)")
    ax.set_title("C. Final Absolute Orientation Error")
    ax.set_xlabel("Cumulative environment transitions (millions)")
    ax.set_ylabel("Final |error| (rad)")
    ax.grid(color=LIGHT_GRID, lw=0.6)
    ax.legend(frameon=False)

    # Panel D: Success rate
    ax = axes[1, 1]
    ax.plot(p_m, [float(r["stoch_final_success_rate"]) * 100 for r in ppo_rows], "o-", color=NAVY, lw=1.7, ms=4, label="PPO final-state")
    ax.plot(p_m, [float(r["stoch_sustained_success_rate"]) * 100 for r in ppo_rows], "o:", color=NAVY, lw=1.1, ms=3, alpha=0.7, label="PPO sustained (10 steps)")
    ax.plot(r_m, [float(r["stoch_final_success_rate"]) * 100 for r in reinf_rows], "s-", color=CORAL, lw=1.7, ms=4, label="REINFORCE final-state")
    ax.plot(r_m, [float(r["stoch_sustained_success_rate"]) * 100 for r in reinf_rows], "s:", color=CORAL, lw=1.1, ms=3, alpha=0.7, label="REINFORCE sustained (10 steps)")
    ax.set_title("D. Evaluation Success Rate (< 0.05 rad)")
    ax.set_xlabel("Cumulative environment transitions (millions)")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(-5, 105)
    ax.grid(color=LIGHT_GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_trajectories(
    reinforce_trajs: dict[int, list[float]],
    ppo_trajs: dict[int, list[float]],
    out_reinf: Path,
    out_comp: Path,
) -> None:
    steps = np.arange(SIM_CONFIG.MAX_EPISODE_STEPS + 1)
    target_deg = math.degrees(SIM_CONFIG.TARGET_CUBE_ANGLE)

    # REINFORCE progression
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    palette = ["#94A3B8", "#64748B", "#2A7B76", "#1F4E79", "#C05020"]
    for color, (upd, angles) in zip(palette, sorted(reinforce_trajs.items())):
        ax.plot(steps, [math.degrees(a) for a in angles], lw=1.5, color=color, label=f"Update {upd} ({upd * 4000 / 1e6:.1f}M)")
    ax.axhline(target_deg, color=SLATE, ls="--", lw=1.1, label=f"Target ({target_deg:.0f}°)")
    ax.set_title("REINFORCE Deterministic Greedy Cube-Angle Trajectories")
    ax.set_xlabel("Control step (30 Hz)")
    ax.set_ylabel("Cube angle (degrees)")
    ax.grid(color=LIGHT_GRID, lw=0.6)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_reinf, bbox_inches="tight")
    plt.close(fig)

    # Matched PPO vs REINFORCE trajectories
    matched_updates = [600, 1200, 1800, 2400]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.5), dpi=150, sharex=True, sharey=True)
    for ax, upd in zip(axes.flat, matched_updates):
        if upd in ppo_trajs:
            ax.plot(steps, [math.degrees(a) for a in ppo_trajs[upd]], color=NAVY, lw=1.7, label="PPO")
        if upd in reinforce_trajs:
            ax.plot(steps, [math.degrees(a) for a in reinforce_trajs[upd]], color=CORAL, lw=1.7, label="REINFORCE")
        ax.axhline(target_deg, color=SLATE, ls="--", lw=1.0, label="Target (45°)")
        ax.set_title(f"Update {upd} ({upd * 4000 / 1e6:.1f}M transitions)")
        ax.grid(color=LIGHT_GRID, lw=0.6)
        ax.legend(frameon=False, loc="best")
    axes[1, 0].set_xlabel("Control step (30 Hz)")
    axes[1, 1].set_xlabel("Control step (30 Hz)")
    axes[0, 0].set_ylabel("Cube angle (degrees)")
    axes[1, 0].set_ylabel("Cube angle (degrees)")
    fig.tight_layout()
    fig.savefig(out_comp, bbox_inches="tight")
    plt.close(fig)


def plot_policy_sequences(
    reinf_frames: dict[int, tuple[np.ndarray, float]],
    ppo_frames: dict[int, tuple[np.ndarray, float]],
    out_reinf: Path,
    out_comp: Path,
) -> None:
    capture_steps = sorted(reinf_frames.keys())

    # Single-row REINFORCE sequence
    fig, axes = plt.subplots(1, len(capture_steps), figsize=(12, 3.2), dpi=150)
    for ax, step in zip(axes, capture_steps):
        img, angle = reinf_frames[step]
        ax.imshow(img)
        ax.set_title(f"Step {step} ({step / SIM_CONFIG.CONTROL_HZ:.1f}s)\nθ = {math.degrees(angle):.1f}°")
        ax.axis("off")
    fig.suptitle("Final REINFORCE Policy (Update 2400, 9.6M transitions)", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(out_reinf, bbox_inches="tight")
    plt.close(fig)

    # Two-row PPO vs REINFORCE comparison
    fig, axes = plt.subplots(2, len(capture_steps), figsize=(12, 6.2), dpi=150)
    for col, step in enumerate(capture_steps):
        p_img, p_ang = ppo_frames[step]
        r_img, r_ang = reinf_frames[step]
        axes[0, col].imshow(p_img)
        axes[0, col].set_title(f"PPO | Step {step} | θ = {math.degrees(p_ang):.1f}°", fontsize=9)
        axes[0, col].axis("off")
        axes[1, col].imshow(r_img)
        axes[1, col].set_title(f"REINFORCE | Step {step} | θ = {math.degrees(r_ang):.1f}°", fontsize=9)
        axes[1, col].axis("off")
    fig.suptitle("Final Policies at 9.6M Transitions (Update 2400, Target = 45.0°)", fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(out_comp, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate REINFORCE and historical PPO and generate comparison figures.")
    parser.add_argument("--reinforce-dir", type=Path, required=True)
    parser.add_argument("--ppo-dir", type=Path, default=Path("checkpoints/ppo"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--num-stochastic", type=int, default=25)
    parser.add_argument("--success-threshold", type=float, default=0.05)
    parser.add_argument("--sustained-steps", type=int, default=10)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    reinf_ckpt_dir = args.reinforce_dir / "checkpoints"

    print("Evaluating REINFORCE checkpoints...")
    reinf_rows = evaluate_checkpoint_dir(
        reinf_ckpt_dir,
        gamma=REINFORCE_CONFIG.GAMMA,
        eval_seed=args.eval_seed,
        num_stochastic=args.num_stochastic,
        success_threshold=args.success_threshold,
        sustained_steps=args.sustained_steps,
    )
    write_csv(args.out_dir / "reinforce_evaluation.csv", reinf_rows)

    print("Evaluating historical PPO checkpoints under identical protocol...")
    ppo_rows = evaluate_checkpoint_dir(
        args.ppo_dir,
        gamma=REINFORCE_CONFIG.GAMMA,
        eval_seed=args.eval_seed,
        num_stochastic=args.num_stochastic,
        success_threshold=args.success_threshold,
        sustained_steps=args.sustained_steps,
    )
    write_csv(args.out_dir / "ppo_evaluation_matched.csv", ppo_rows)

    with (args.reinforce_dir / "train_metrics.csv").open() as f:
        train_rows = list(csv.DictReader(f))

    # Representative trajectories & simulator frames
    reinf_ckpt_map = {int(p.stem.split("_update_")[-1]): p for p in discover_checkpoints(reinf_ckpt_dir)}
    ppo_ckpt_map = {int(p.stem.split("_update_")[-1]): p for p in discover_checkpoints(args.ppo_dir)}

    reinf_trajs: dict[int, list[float]] = {}
    ppo_trajs: dict[int, list[float]] = {}
    reinf_final_frames = None
    ppo_final_frames = None

    for upd in (0, 600, 1200, 1800, 2400):
        if upd in reinf_ckpt_map:
            pol, _ = load_policy(reinf_ckpt_map[upd])
            res = rollout_with_frames(pol, capture_steps=(0, 60, 130, 200) if upd == 2400 else ())
            reinf_trajs[upd] = res["angles_rad"]
            if upd == 2400:
                reinf_final_frames = res["frames"]
        if upd in ppo_ckpt_map:
            pol, _ = load_policy(ppo_ckpt_map[upd])
            res = rollout_with_frames(pol, capture_steps=(0, 60, 130, 200) if upd == 2400 else ())
            ppo_trajs[upd] = res["angles_rad"]
            if upd == 2400:
                ppo_final_frames = res["frames"]

    (args.out_dir / "representative_trajectories.json").write_text(
        json.dumps(
            {
                "reinforce_angles_rad": {str(k): v for k, v in reinf_trajs.items()},
                "ppo_angles_rad": {str(k): v for k, v in ppo_trajs.items()},
            },
            indent=2,
        )
        + "\n"
    )

    plot_reinforce_training(train_rows, reinf_rows, args.out_dir / "reinforce_training_curves.pdf")
    plot_ppo_vs_reinforce(ppo_rows, reinf_rows, args.out_dir / "ppo_vs_reinforce_comparison.pdf")
    plot_trajectories(
        reinf_trajs,
        ppo_trajs,
        args.out_dir / "reinforce_trajectories.pdf",
        args.out_dir / "ppo_vs_reinforce_trajectories.pdf",
    )
    if reinf_final_frames is not None and ppo_final_frames is not None:
        plot_policy_sequences(
            reinf_final_frames,
            ppo_final_frames,
            args.out_dir / "reinforce_policy_sequence.png",
            args.out_dir / "ppo_vs_reinforce_final_sequence.png",
        )

    summary = {
        "eval_seed": args.eval_seed,
        "num_stochastic": args.num_stochastic,
        "success_threshold_rad": args.success_threshold,
        "sustained_steps": args.sustained_steps,
        "reinforce_best_stochastic": max(reinf_rows, key=lambda r: r["stoch_undiscounted_return_mean"]),
        "reinforce_final": reinf_rows[-1],
        "reinforce_initial": reinf_rows[0],
        "ppo_best_stochastic": max(ppo_rows, key=lambda r: r["stoch_undiscounted_return_mean"]),
        "ppo_final": ppo_rows[-1],
    }
    (args.out_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done. Wrote evaluation data and figures to {args.out_dir}")


if __name__ == "__main__":
    main()
