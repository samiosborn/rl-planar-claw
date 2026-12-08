# scripts/generate_diagnostic_figures.py
"""Generate diagnostic and pilot-comparison vector PDF figures for REINFORCE failure audit."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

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

COLORS = {
    "A": "#C05020",
    "B": "#7C3AED",
    "C": "#0D9488",
    "D": "#1F4E79",
    "PPO": "#334155",
}
LIGHT_GRID = "#E2E8F0"


def load_eval_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open() as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def load_train_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def plot_gradient_snr(diag: dict, out_path: Path) -> None:
    updates = ["0", "600", "2400"]
    est_keys = ["A_discounted", "B_historical", "C_offset_1p5", "D_loo_baseline"]
    est_labels = ["A: Discounted", "B: Historical", "C: Offset +1.5", "D: LOO Baseline"]
    est_colors = [COLORS["A"], COLORS["B"], COLORS["C"], COLORS["D"]]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), dpi=150)
    x = np.arange(len(updates))
    width = 0.2

    for i, (key, label, col) in enumerate(zip(est_keys, est_labels, est_colors)):
        norms = [diag["gradient_diagnostics"][u][key]["mean_batch_grad_norm"] for u in updates]
        snrs = [diag["gradient_diagnostics"][u][key]["snr"] for u in updates]
        ref_cos = [diag["gradient_diagnostics"][u][key]["mean_cosine_to_ref"] for u in updates]
        offset = (i - 1.5) * width
        axes[0].bar(x + offset, norms, width=width, color=col, label=label)
        axes[1].bar(x + offset, snrs, width=width, color=col, label=label)
        axes[2].bar(x + offset, ref_cos, width=width, color=col, label=label)

    axes[0].set_title("A. Mean Batch L2 Gradient Norm")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("||g||_2 (log scale)")

    axes[1].set_title("B. Gradient Signal-to-Noise Ratio")
    axes[1].set_ylabel("SNR = ||E[g]|| / sqrt(tr(Cov[g]))")

    axes[2].set_title("C. Cosine Similarity to 400-Ep Reference")
    axes[2].set_ylabel("Mean cosine similarity")
    axes[2].axhline(0.0, color="#64748B", lw=0.8, ls="--")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"Update {u}" for u in updates])
        ax.grid(axis="y", color=LIGHT_GRID, lw=0.6)

    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_checkpoint_behaviour(diag: dict, out_path: Path) -> None:
    updates = ["0", "200", "600", "1200", "1800", "2400"]
    x = np.array([int(u) * 4000 / 1e6 for u in updates])
    contacts = [diag["behaviour"][u]["det_contact_step_fraction"] * 100 for u in updates]
    entropies = [diag["behaviour"][u]["det_total_entropy_nats"] for u in updates]
    max_logits = [diag["behaviour"][u]["det_max_abs_logit"] for u in updates]
    per_joint = np.array([diag["behaviour"][u]["det_per_joint_entropy_nats"] for u in updates])

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), dpi=150)

    axes[0].plot(x, contacts, "o-", color=COLORS["A"], lw=1.7)
    axes[0].set_title("A. Finger–Cube Contact Fraction (Det.)")
    axes[0].set_xlabel("Cumulative transitions (millions)")
    axes[0].set_ylabel("Steps with contact (%)")
    axes[0].grid(color=LIGHT_GRID, lw=0.6)

    axes[1].plot(x, entropies, "o-", color=COLORS["D"], lw=1.7, label="Total entropy (nats)")
    axes[1].set_title("B. Total Entropy & Max |Logit|")
    axes[1].set_xlabel("Cumulative transitions (millions)")
    axes[1].set_ylabel("Entropy (nats)", color=COLORS["D"])
    axes[1].grid(color=LIGHT_GRID, lw=0.6)
    ax2 = axes[1].twinx()
    ax2.plot(x, max_logits, "s--", color=COLORS["A"], lw=1.4, label="Max |logit|")
    ax2.set_ylabel("Max |logit|", color=COLORS["A"])
    ax2.spines["top"].set_visible(False)

    joint_names = ["L1", "L2", "L3", "R1", "R2", "R3"]
    for j in range(6):
        axes[2].plot(x, per_joint[:, j], "o-", lw=1.3, ms=3.5, label=joint_names[j])
    axes[2].set_title("C. Per-Joint Categorical Entropy")
    axes[2].set_xlabel("Cumulative transitions (millions)")
    axes[2].set_ylabel("Entropy (nats)")
    axes[2].grid(color=LIGHT_GRID, lw=0.6)
    axes[2].legend(frameon=False, ncol=3, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_pilots(pilots_dir: Path, out_path: Path, summary_path: Path) -> None:
    pilots = [
        ("A", "Pilot A: Baseline (discounted)", pilots_dir / "pilot_A_baseline"),
        ("B", "Pilot B: Historical (no gamma^t)", pilots_dir / "pilot_B_historical"),
        ("C", "Pilot C: Reward offset (+1.5)", pilots_dir / "pilot_C_offset_1p5"),
        ("D", "Pilot D: LOO timestep baseline", pilots_dir / "pilot_D_loo_baseline"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=150)
    summary = {}

    for code, label, pdir in pilots:
        col = COLORS[code]
        evals = load_eval_jsonl(pdir / "eval_metrics.jsonl")
        train = load_train_csv(pdir / "train_metrics.csv")

        em = np.array([e["transitions_sampled"] / 1e6 for e in evals])
        ret_mean = np.array([e["evaluation"]["stochastic"]["mean_undiscounted_return"] for e in evals])
        ret_std = np.array([e["evaluation"]["stochastic"]["std_undiscounted_return"] for e in evals])
        err_mean = np.array([e["evaluation"]["stochastic"]["mean_final_abs_angle_error"] for e in evals])
        succ_final = np.array([e["evaluation"]["stochastic"]["final_state_success_rate"] * 100 for e in evals])
        succ_sust = np.array([e["evaluation"]["stochastic"]["sustained_success_rate"] * 100 for e in evals])

        tm = np.array([float(r["transitions_sampled"]) / 1e6 for r in train])
        ent = np.array([float(r["policy_entropy_nats"]) for r in train])

        axes[0, 0].fill_between(em, ret_mean - ret_std, ret_mean + ret_std, color=col, alpha=0.12)
        axes[0, 0].plot(em, ret_mean, "o-", color=col, lw=1.7, ms=4, label=label)

        axes[0, 1].plot(em, err_mean, "o-", color=col, lw=1.7, ms=4, label=label)

        axes[1, 0].plot(em, succ_final, "o-", color=col, lw=1.7, ms=4, label=f"{code} final-state")
        axes[1, 0].plot(em, succ_sust, "s:", color=col, lw=1.1, ms=3, alpha=0.75, label=f"{code} sustained")

        axes[1, 1].plot(tm, ent, color=col, lw=1.3, label=label)

        best_idx = int(np.argmax(ret_mean))
        summary[code] = {
            "label": label,
            "initial": {
                "update": evals[0]["update"],
                "stoch_undisc_return": float(ret_mean[0]),
                "stoch_final_abs_err": float(err_mean[0]),
                "final_success_rate": float(succ_final[0] / 100.0),
                "sustained_success_rate": float(succ_sust[0] / 100.0),
            },
            "best": {
                "update": evals[best_idx]["update"],
                "stoch_undisc_return": float(ret_mean[best_idx]),
                "stoch_final_abs_err": float(err_mean[best_idx]),
                "final_success_rate": float(succ_final[best_idx] / 100.0),
                "sustained_success_rate": float(succ_sust[best_idx] / 100.0),
                "momentary_success_rate": float(evals[best_idx]["evaluation"]["stochastic"]["momentary_success_rate"]),
            },
            "final": {
                "update": evals[-1]["update"],
                "stoch_undisc_return": float(ret_mean[-1]),
                "stoch_disc_return": float(evals[-1]["evaluation"]["stochastic"]["mean_discounted_return"]),
                "stoch_final_abs_err": float(err_mean[-1]),
                "det_final_abs_err": float(evals[-1]["evaluation"]["greedy"]["final_abs_angle_error"]),
                "final_success_rate": float(succ_final[-1] / 100.0),
                "sustained_success_rate": float(succ_sust[-1] / 100.0),
                "momentary_success_rate": float(evals[-1]["evaluation"]["stochastic"]["momentary_success_rate"]),
                "final_entropy_nats": float(ent[-1]),
                "wall_time_s": float(train[-1]["elapsed_wall_time_s"]),
            },
        }

    axes[0, 0].set_title("A. Stochastic Eval Return (Original Rewards, n=25)")
    axes[0, 0].set_xlabel("Cumulative transitions (millions)")
    axes[0, 0].set_ylabel("Undiscounted return (mean ± SD)")
    axes[0, 0].grid(color=LIGHT_GRID, lw=0.6)
    axes[0, 0].legend(frameon=False, fontsize=7.5)

    axes[0, 1].axhline(0.05, color="#64748B", ls=":", lw=1.1, label="Threshold (0.05 rad)")
    axes[0, 1].set_title("B. Final Absolute Orientation Error")
    axes[0, 1].set_xlabel("Cumulative transitions (millions)")
    axes[0, 1].set_ylabel("Final |error| (rad)")
    axes[0, 1].grid(color=LIGHT_GRID, lw=0.6)
    axes[0, 1].legend(frameon=False, fontsize=7.5)

    axes[1, 0].set_title("C. Evaluation Success Rate (< 0.05 rad)")
    axes[1, 0].set_xlabel("Cumulative transitions (millions)")
    axes[1, 0].set_ylabel("Success rate (%)")
    axes[1, 0].set_ylim(-5, 105)
    axes[1, 0].grid(color=LIGHT_GRID, lw=0.6)
    axes[1, 0].legend(frameon=False, ncol=2, fontsize=7.0)

    axes[1, 1].set_title("D. Policy Entropy During Training")
    axes[1, 1].set_xlabel("Cumulative transitions (millions)")
    axes[1, 1].set_ylabel("Entropy (nats, 6 joints)")
    axes[1, 1].grid(color=LIGHT_GRID, lw=0.6)
    axes[1, 1].legend(frameon=False, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diag-json", type=Path, required=True)
    parser.add_argument("--pilots-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    diag = json.loads(args.diag_json.read_text())
    plot_gradient_snr(diag, args.out_dir / "reinforce_gradient_snr.pdf")
    plot_checkpoint_behaviour(diag, args.out_dir / "reinforce_checkpoint_behaviour.pdf")
    plot_pilots(args.pilots_dir, args.out_dir / "reinforce_pilots_comparison.pdf", args.out_dir / "pilots_summary.json")
    print(f"Wrote diagnostic and pilot figures to {args.out_dir}")


if __name__ == "__main__":
    main()
