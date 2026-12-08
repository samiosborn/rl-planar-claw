# scripts/generate_three_way_comparison.py
"""Three-way matched comparison: Vanilla REINFORCE vs LOO-REINFORCE vs Historical PPO (9.6M)."""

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
from torch.distributions import Categorical

import config.reinforce as REINFORCE_CONFIG
import config.simulation as SIM_CONFIG
from src.algorithms.reinforce import PolicyNetwork, greedy_action, sample_action
from src.env import PlanarClawEnv
from src.evaluation import evaluate_policy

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
TEAL = "#0D9488"
SLATE = "#4A5568"
LIGHT_GRID = "#E2E8F0"


def load_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def collect_loo_checkpoints(pilot_d_dir: Path, cont_dir: Path) -> list[tuple[int, Path]]:
    by_update: dict[int, Path] = {}
    for d in (pilot_d_dir / "checkpoints", cont_dir / "checkpoints"):
        for path in sorted(d.glob("*_update_*.pt")):
            upd = int(path.stem.split("_update_")[-1])
            if upd % 200 == 0:
                by_update[upd] = path
    return sorted(by_update.items())


def inspect_behaviour(policy: PolicyNetwork, env: PlanarClawEnv, num_stoch: int = 10) -> dict:
    state = env.reset()
    angles = [float(env.cube.get_angle())]
    contact_steps = 0
    per_joint_ent = []
    done = False
    with torch.no_grad():
        while not done:
            st = torch.tensor(state, dtype=torch.float32)
            logits = policy.forward(st)
            per_joint_ent.append(Categorical(logits=logits).entropy().tolist())
            act, _ = greedy_action(policy, st)
            state, _, done = env.step(act.tolist())
            angles.append(float(env.cube.get_angle()))
            if p.getContactPoints(env.claw_id, env.cube_id, physicsClientId=env.physics_client_id):
                contact_steps += 1

    final_angles = []
    for i in range(num_stoch):
        torch.manual_seed(60000 + i)
        state = env.reset()
        done = False
        with torch.no_grad():
            while not done:
                st = torch.tensor(state, dtype=torch.float32)
                act, _ = sample_action(policy, st)
                state, _, done = env.step(act.tolist())
        final_angles.append(float(env.cube.get_angle()))

    def _bin(a: float) -> str:
        if abs(a) < 0.05:
            return "0_deg"
        if abs(a - math.pi / 2) < 0.05:
            return "+90_deg"
        if abs(a - math.pi / 4) < 0.05:
            return "+45_deg"
        return "other"

    bins: dict[str, int] = {}
    for a in final_angles:
        b = _bin(a)
        bins[b] = bins.get(b, 0) + 1

    mean_joint_ent = np.mean(np.asarray(per_joint_ent, dtype=np.float64), axis=0).tolist()
    return {
        "det_contact_fraction": float(contact_steps / SIM_CONFIG.MAX_EPISODE_STEPS),
        "det_final_angle_deg": float(math.degrees(angles[-1])),
        "det_total_entropy_nats": float(sum(mean_joint_ent)),
        "det_per_joint_entropy_nats": mean_joint_ent,
        "det_angles_rad": angles,
        "stoch_final_angle_bins": bins,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-d-dir", type=Path, required=True)
    parser.add_argument("--loo-cont-dir", type=Path, required=True)
    parser.add_argument("--vanilla-csv", type=Path, required=True)
    parser.add_argument("--ppo-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpts = collect_loo_checkpoints(args.pilot_d_dir, args.loo_cont_dir)

    loo_rows = []
    behaviour = {}
    loaded_policies = {}
    for upd, path in ckpts:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        pol = PolicyNetwork()
        pol.load_state_dict(ckpt["policy_state_dict"])
        pol.eval()

        res = evaluate_policy(
            pol,
            gamma=REINFORCE_CONFIG.GAMMA,
            num_stochastic_episodes=25,
            eval_seed=10000,
            include_greedy=True,
            success_threshold=0.05,
            sustained_steps=10,
        )
        g, s = res["greedy"], res["stochastic"]
        loo_rows.append(
            {
                "checkpoint": path.name,
                "update": upd,
                "episodes_sampled": int(ckpt["episodes_sampled"]),
                "transitions": int(ckpt.get("transitions_sampled", int(ckpt["episodes_sampled"]) * 200)),
                "det_discounted_return": g["discounted_return"],
                "det_undiscounted_return": g["undiscounted_return"],
                "det_final_angle_rad": g["final_angle"],
                "det_final_abs_error_rad": g["final_abs_angle_error"],
                "det_final_success": int(g["final_state_success"]),
                "det_momentary_success": int(g["momentary_success"]),
                "det_sustained_success": int(g["sustained_success"]),
                "stoch_discounted_return_mean": s["mean_discounted_return"],
                "stoch_discounted_return_std": s["std_discounted_return"],
                "stoch_undiscounted_return_mean": s["mean_undiscounted_return"],
                "stoch_undiscounted_return_std": s["std_undiscounted_return"],
                "stoch_final_abs_error_mean_rad": s["mean_final_abs_angle_error"],
                "stoch_final_abs_error_std_rad": s["std_final_abs_angle_error"],
                "stoch_final_success_rate": s["final_state_success_rate"],
                "stoch_momentary_success_rate": s["momentary_success_rate"],
                "stoch_sustained_success_rate": s["sustained_success_rate"],
            }
        )
        if upd in (0, 600, 1200, 1800, 2400):
            loaded_policies[upd] = pol

    env = PlanarClawEnv(gui=False)
    try:
        for upd, pol in sorted(loaded_policies.items()):
            behaviour[str(upd)] = inspect_behaviour(pol, env, num_stoch=10)
    finally:
        env.close()

    write_csv(args.out_dir / "reinforce_loo_evaluation.csv", loo_rows)

    vanilla_rows = load_csv(args.vanilla_csv)
    ppo_rows = load_csv(args.ppo_csv)

    # 3-way comparison figure
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=150)

    def _plot_series(ax, rows, col, marker, label, key_mean, key_std=None, scale=1.0):
        x = np.array([float(r["transitions"]) / 1e6 for r in rows])
        y = np.array([float(r[key_mean]) * scale for r in rows])
        if key_std is not None:
            sd = np.array([float(r[key_std]) * scale for r in rows])
            ax.fill_between(x, y - sd, y + sd, color=col, alpha=0.14)
        ax.plot(x, y, f"{marker}-", color=col, lw=1.7, ms=4, label=label)

    _plot_series(axes[0, 0], ppo_rows, NAVY, "o", "PPO (historical, 1 seed)", "stoch_undiscounted_return_mean", "stoch_undiscounted_return_std")
    _plot_series(axes[0, 0], loo_rows, TEAL, "^", "REINFORCE + LOO baseline (seed 42)", "stoch_undiscounted_return_mean", "stoch_undiscounted_return_std")
    _plot_series(axes[0, 0], vanilla_rows, CORAL, "s", "Vanilla REINFORCE (seed 42)", "stoch_undiscounted_return_mean", "stoch_undiscounted_return_std")
    axes[0, 0].set_title("A. Stochastic Evaluation Return (n=25)")
    axes[0, 0].set_ylabel("Undiscounted return (mean ± SD)")

    _plot_series(axes[0, 1], ppo_rows, NAVY, "o", "PPO", "det_undiscounted_return")
    _plot_series(axes[0, 1], loo_rows, TEAL, "^", "REINFORCE + LOO", "det_undiscounted_return")
    _plot_series(axes[0, 1], vanilla_rows, CORAL, "s", "Vanilla REINFORCE", "det_undiscounted_return")
    axes[0, 1].set_title("B. Deterministic Greedy Evaluation Return")
    axes[0, 1].set_ylabel("Undiscounted return")

    _plot_series(axes[1, 0], ppo_rows, NAVY, "o", "PPO", "stoch_final_abs_error_mean_rad", "stoch_final_abs_error_std_rad")
    _plot_series(axes[1, 0], loo_rows, TEAL, "^", "REINFORCE + LOO", "stoch_final_abs_error_mean_rad", "stoch_final_abs_error_std_rad")
    _plot_series(axes[1, 0], vanilla_rows, CORAL, "s", "Vanilla REINFORCE", "stoch_final_abs_error_mean_rad", "stoch_final_abs_error_std_rad")
    axes[1, 0].axhline(0.05, color=SLATE, ls=":", lw=1.1, label="Threshold (0.05 rad)")
    axes[1, 0].set_title("C. Final Absolute Orientation Error")
    axes[1, 0].set_ylabel("Final |error| (rad)")

    _plot_series(axes[1, 1], ppo_rows, NAVY, "o", "PPO final-state", "stoch_final_success_rate", scale=100.0)
    _plot_series(axes[1, 1], loo_rows, TEAL, "^", "LOO final-state", "stoch_final_success_rate", scale=100.0)
    _plot_series(axes[1, 1], vanilla_rows, CORAL, "s", "Vanilla final-state", "stoch_final_success_rate", scale=100.0)
    axes[1, 1].set_title("D. Final-State Success Rate (< 0.05 rad)")
    axes[1, 1].set_ylabel("Success rate (%)")
    axes[1, 1].set_ylim(-5, 105)

    for ax in axes.flat:
        ax.set_xlabel("Cumulative environment transitions (millions)")
        ax.grid(color=LIGHT_GRID, lw=0.6)
        ax.legend(frameon=False, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(args.out_dir / "three_way_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    best_loo = max(loo_rows, key=lambda r: r["stoch_undiscounted_return_mean"])
    summary = {
        "loo_initial": loo_rows[0],
        "loo_best_stochastic": best_loo,
        "loo_final": loo_rows[-1],
        "loo_behaviour": behaviour,
    }
    (args.out_dir / "three_way_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote 3-way comparison and LOO evaluation to {args.out_dir}")


if __name__ == "__main__":
    main()
