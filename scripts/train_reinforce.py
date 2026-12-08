# scripts/train_reinforce.py
"""Reproducible REINFORCE training entrypoint with structured logging and evaluation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import time

import torch

import config.reinforce as REINFORCE_CONFIG
import config.simulation as SIM_CONFIG
from src.algorithms.reinforce import (
    SUPPORTED_BASELINE_MODES,
    PolicyNetwork,
    sample_action,
    train_batch,
)
from src.checkpoint import (
    collect_provenance_metadata,
    save_reinforce_checkpoint,
    should_print_progress,
    should_save_checkpoint,
)
from src.evaluation import evaluate_policy
from src.parallel_rollout import init_worker
from src.seeding import derive_episode_seed, seed_everything


TRAIN_METRICS_FIELDNAMES = [
    "update",
    "episodes_sampled",
    "transitions_sampled",
    "mean_discounted_return",
    "std_discounted_return",
    "mean_undiscounted_return",
    "std_undiscounted_return",
    "final_abs_angle_error_last_episode",
    "mean_final_abs_angle_error",
    "training_success_rate",
    "success_threshold_rad",
    "policy_entropy_nats",
    "gradient_norm",
    "policy_loss",
    "learning_rate",
    "gamma",
    "discount_policy_gradient",
    "elapsed_wall_time_s",
    "rollout_throughput_transitions_per_s",
]


@dataclass
class ReinforceTrainingConfig:
    seed: int = REINFORCE_CONFIG.TRAINING_SEED
    num_episodes: int | None = None
    num_updates: int | None = None
    num_trajectories: int = REINFORCE_CONFIG.NUM_TRAJECTORIES
    num_workers: int = REINFORCE_CONFIG.NUM_WORKERS
    learning_rate: float = REINFORCE_CONFIG.LEARNING_RATE
    gamma: float = REINFORCE_CONFIG.GAMMA
    discount_policy_gradient: bool = REINFORCE_CONFIG.DISCOUNT_POLICY_GRADIENT
    reward_offset: float = REINFORCE_CONFIG.REWARD_OFFSET
    baseline_mode: str = REINFORCE_CONFIG.BASELINE_MODE
    init_checkpoint: Path | None = None
    resume_checkpoint: Path | None = None
    checkpoint_interval: int = REINFORCE_CONFIG.CHECKPOINT_INTERVAL_UPDATES
    eval_interval: int = REINFORCE_CONFIG.EVALUATION_INTERVAL_UPDATES
    log_interval: int = REINFORCE_CONFIG.PRINT_INTERVAL_UPDATES
    eval_seed: int = REINFORCE_CONFIG.EVALUATION_SEED
    eval_episodes: int = REINFORCE_CONFIG.EVALUATION_STOCHASTIC_EPISODES
    success_threshold: float = REINFORCE_CONFIG.SUCCESS_THRESHOLD_RAD
    output_dir: Path | None = None

    def resolve_and_validate(self) -> dict:
        if SIM_CONFIG.MAX_EPISODE_STEPS <= 0:
            raise ValueError(f"Episode horizon must be positive, got {SIM_CONFIG.MAX_EPISODE_STEPS}")
        if self.num_workers <= 0:
            raise ValueError(f"num_workers must be positive, got {self.num_workers}")
        if self.num_trajectories <= 0:
            raise ValueError(f"num_trajectories must be positive, got {self.num_trajectories}")
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.checkpoint_interval < 0:
            raise ValueError(f"checkpoint_interval must be >= 0, got {self.checkpoint_interval}")
        if self.eval_interval < 0:
            raise ValueError(f"eval_interval must be >= 0, got {self.eval_interval}")
        if self.log_interval <= 0:
            raise ValueError(f"log_interval must be positive, got {self.log_interval}")
        if self.eval_episodes < 0:
            raise ValueError(f"eval_episodes must be >= 0, got {self.eval_episodes}")
        if self.success_threshold <= 0.0:
            raise ValueError(f"success_threshold must be positive, got {self.success_threshold}")
        if self.baseline_mode not in SUPPORTED_BASELINE_MODES:
            raise ValueError(
                f"baseline_mode must be one of {SUPPORTED_BASELINE_MODES}, got {self.baseline_mode!r}"
            )
        if self.baseline_mode == "leave_one_out_timestep" and self.num_trajectories < 2:
            raise ValueError(
                f"leave_one_out_timestep baseline requires num_trajectories >= 2, got {self.num_trajectories}"
            )

        # Resolve episode and update budgets without allowing silent disagreement
        if self.num_episodes is None and self.num_updates is None:
            resolved_episodes = REINFORCE_CONFIG.NUM_TRAINING_EPISODES
            resolved_updates = (resolved_episodes + self.num_trajectories - 1) // self.num_trajectories
        elif self.num_episodes is not None and self.num_updates is None:
            if self.num_episodes <= 0:
                raise ValueError(f"num_episodes must be positive, got {self.num_episodes}")
            resolved_episodes = self.num_episodes
            resolved_updates = (resolved_episodes + self.num_trajectories - 1) // self.num_trajectories
        elif self.num_episodes is None and self.num_updates is not None:
            if self.num_updates <= 0:
                raise ValueError(f"num_updates must be positive, got {self.num_updates}")
            resolved_updates = self.num_updates
            resolved_episodes = resolved_updates * self.num_trajectories
        else:
            if self.num_episodes <= 0 or self.num_updates <= 0:
                raise ValueError("num_episodes and num_updates must both be positive")
            expected_updates = (self.num_episodes + self.num_trajectories - 1) // self.num_trajectories
            if self.num_updates != expected_updates:
                raise ValueError(
                    f"Conflicting budgets: num_episodes={self.num_episodes} with "
                    f"num_trajectories={self.num_trajectories} requires {expected_updates} updates, "
                    f"but num_updates={self.num_updates} was requested."
                )
            resolved_episodes = self.num_episodes
            resolved_updates = self.num_updates

        if self.output_dir is None:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
            mode_tag = "discounted" if self.discount_policy_gradient else "historical"
            output_dir = REINFORCE_CONFIG.OUTPUT_DIR / f"{timestamp}_{mode_tag}_seed{self.seed}"
        else:
            output_dir = Path(self.output_dir)

        resolved = asdict(self)
        resolved["output_dir"] = str(output_dir)
        resolved["init_checkpoint"] = str(self.init_checkpoint) if self.init_checkpoint is not None else None
        resolved["resume_checkpoint"] = str(self.resume_checkpoint) if self.resume_checkpoint is not None else None
        resolved["episode_horizon"] = SIM_CONFIG.MAX_EPISODE_STEPS
        resolved["requested_episodes"] = self.num_episodes
        resolved["requested_updates"] = self.num_updates
        resolved["resolved_episodes"] = resolved_episodes
        resolved["resolved_updates"] = resolved_updates
        resolved["expected_transitions"] = resolved_episodes * SIM_CONFIG.MAX_EPISODE_STEPS
        return resolved


def parse_args(argv: list[str] | None = None) -> ReinforceTrainingConfig:
    parser = argparse.ArgumentParser(description="Train a planar claw policy with REINFORCE.")
    parser.add_argument("--seed", type=int, default=REINFORCE_CONFIG.TRAINING_SEED)
    parser.add_argument("--episodes", type=int, default=None, dest="num_episodes")
    parser.add_argument("--updates", type=int, default=None, dest="num_updates")
    parser.add_argument("--num-trajectories", type=int, default=REINFORCE_CONFIG.NUM_TRAJECTORIES)
    parser.add_argument("--num-workers", type=int, default=REINFORCE_CONFIG.NUM_WORKERS)
    parser.add_argument("--learning-rate", type=float, default=REINFORCE_CONFIG.LEARNING_RATE)
    parser.add_argument("--gamma", type=float, default=REINFORCE_CONFIG.GAMMA)
    parser.add_argument(
        "--discount-policy-gradient",
        action=argparse.BooleanOptionalAction,
        default=REINFORCE_CONFIG.DISCOUNT_POLICY_GRADIENT,
        help="Apply leading gamma^t temporal discount factor (default: True).",
    )
    parser.add_argument("--reward-offset", type=float, default=REINFORCE_CONFIG.REWARD_OFFSET)
    parser.add_argument(
        "--baseline-mode",
        type=str,
        choices=SUPPORTED_BASELINE_MODES,
        default=REINFORCE_CONFIG.BASELINE_MODE,
    )
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=REINFORCE_CONFIG.CHECKPOINT_INTERVAL_UPDATES)
    parser.add_argument("--eval-interval", type=int, default=REINFORCE_CONFIG.EVALUATION_INTERVAL_UPDATES)
    parser.add_argument("--log-interval", type=int, default=REINFORCE_CONFIG.PRINT_INTERVAL_UPDATES)
    parser.add_argument("--eval-seed", type=int, default=REINFORCE_CONFIG.EVALUATION_SEED)
    parser.add_argument("--eval-episodes", type=int, default=REINFORCE_CONFIG.EVALUATION_STOCHASTIC_EPISODES)
    parser.add_argument("--success-threshold", type=float, default=REINFORCE_CONFIG.SUCCESS_THRESHOLD_RAD)
    parser.add_argument("--output-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    return ReinforceTrainingConfig(**vars(args))


def run_training(cfg: ReinforceTrainingConfig) -> dict:
    resolved = cfg.resolve_and_validate()
    output_dir = Path(resolved["output_dir"])
    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic initialisation of policy and main-process RNGs
    seed_everything(cfg.seed)
    policy = PolicyNetwork()
    optimiser = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate)

    episodes_completed = 0
    transitions_completed = 0
    completed_updates = 0

    if cfg.resume_checkpoint is not None:
        resume_ckpt = torch.load(cfg.resume_checkpoint, map_location="cpu", weights_only=True)
        policy.load_state_dict(resume_ckpt["policy_state_dict"])
        optimiser.load_state_dict(resume_ckpt["optimiser_state_dict"])
        completed_updates = int(resume_ckpt["update"])
        episodes_completed = int(resume_ckpt["episodes_sampled"])
        transitions_completed = int(
            resume_ckpt.get("transitions_sampled", episodes_completed * SIM_CONFIG.MAX_EPISODE_STEPS)
        )
        if "rng_states" in resume_ckpt and "torch_rng_state" in resume_ckpt["rng_states"]:
            torch.set_rng_state(resume_ckpt["rng_states"]["torch_rng_state"])
    elif cfg.init_checkpoint is not None:
        init_ckpt = torch.load(cfg.init_checkpoint, map_location="cpu", weights_only=True)
        policy.load_state_dict(init_ckpt["policy_state_dict"])

    # Save resolved configuration and provenance
    config_payload = {
        "config": resolved,
        "provenance": collect_provenance_metadata(),
    }
    (output_dir / "config.json").write_text(json.dumps(config_payload, indent=2) + "\n")

    train_csv_path = output_dir / "train_metrics.csv"
    eval_jsonl_path = output_dir / "eval_metrics.jsonl"

    target_episodes = resolved["resolved_episodes"]
    saved_checkpoints: list[Path] = []
    eval_records: list[dict] = []
    train_rows: list[dict] = []

    run_start_time = time.perf_counter()

    pool = ProcessPoolExecutor(
        max_workers=cfg.num_workers,
        initializer=init_worker,
        initargs=(PolicyNetwork, sample_action),
    )

    try:
        with train_csv_path.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=TRAIN_METRICS_FIELDNAMES)
            writer.writeheader()

            while episodes_completed < target_episodes:
                if should_save_checkpoint(completed_updates, cfg.checkpoint_interval):
                    ckpt_path = save_reinforce_checkpoint(
                        policy,
                        optimiser,
                        completed_updates,
                        episodes_completed,
                        checkpoint_dir,
                        transitions_sampled=transitions_completed,
                        training_seed=cfg.seed,
                        config=resolved,
                        discount_policy_gradient=cfg.discount_policy_gradient,
                        rng_states={"torch_rng_state": torch.get_rng_state()},
                    )
                    saved_checkpoints.append(ckpt_path)

                if cfg.eval_interval > 0 and completed_updates % cfg.eval_interval == 0:
                    eval_res = evaluate_policy(
                        policy,
                        gamma=cfg.gamma,
                        num_stochastic_episodes=cfg.eval_episodes,
                        eval_seed=cfg.eval_seed,
                        include_greedy=True,
                        success_threshold=cfg.success_threshold,
                    )
                    eval_entry = {
                        "update": completed_updates,
                        "episodes_sampled": episodes_completed,
                        "transitions_sampled": transitions_completed,
                        "evaluation": eval_res,
                    }
                    eval_records.append(eval_entry)
                    with eval_jsonl_path.open("a") as f:
                        f.write(json.dumps(eval_entry) + "\n")

                episodes_remaining = target_episodes - episodes_completed
                batch_size = min(cfg.num_trajectories, episodes_remaining)

                episode_seeds = [
                    derive_episode_seed(cfg.seed, episodes_completed + i)
                    for i in range(batch_size)
                ]

                update_start = time.perf_counter()
                diagnostics = train_batch(
                    pool,
                    policy,
                    optimiser,
                    cfg.gamma,
                    batch_size,
                    seed_start=episodes_completed,
                    discount_policy_gradient=cfg.discount_policy_gradient,
                    success_threshold=cfg.success_threshold,
                    episode_seeds=episode_seeds,
                    reward_offset=cfg.reward_offset,
                    baseline_mode=cfg.baseline_mode,
                )
                update_duration = max(time.perf_counter() - update_start, 1e-9)

                episode_start = episodes_completed
                episode_end = episodes_completed + batch_size - 1

                episodes_completed += batch_size
                transitions_completed += diagnostics["num_transitions"]
                completed_updates += 1
                elapsed_wall = time.perf_counter() - run_start_time
                throughput = diagnostics["num_transitions"] / update_duration

                row = {
                    "update": completed_updates,
                    "episodes_sampled": episodes_completed,
                    "transitions_sampled": transitions_completed,
                    "mean_discounted_return": diagnostics["mean_discounted_return"],
                    "std_discounted_return": diagnostics["std_discounted_return"],
                    "mean_undiscounted_return": diagnostics["mean_undiscounted_return"],
                    "std_undiscounted_return": diagnostics["std_undiscounted_return"],
                    "final_abs_angle_error_last_episode": diagnostics["final_abs_angle_errors"][-1],
                    "mean_final_abs_angle_error": diagnostics["mean_final_abs_angle_error"],
                    "training_success_rate": diagnostics["training_success_rate"],
                    "success_threshold_rad": cfg.success_threshold,
                    "policy_entropy_nats": diagnostics["policy_entropy"],
                    "gradient_norm": diagnostics["gradient_norm"],
                    "policy_loss": diagnostics["mean_loss"],
                    "learning_rate": cfg.learning_rate,
                    "gamma": cfg.gamma,
                    "discount_policy_gradient": cfg.discount_policy_gradient,
                    "elapsed_wall_time_s": elapsed_wall,
                    "rollout_throughput_transitions_per_s": throughput,
                }
                writer.writerow(row)
                csv_file.flush()
                train_rows.append(row)

                if should_print_progress(completed_updates - 1, cfg.log_interval):
                    print(
                        f"Update {completed_updates:4d} | "
                        f"episodes {episode_start:4d}-{episode_end:<4d} | "
                        f"mean return {diagnostics['mean_discounted_return']:8.2f} | "
                        f"loss {diagnostics['mean_loss']:10.2f} | "
                        f"grad {diagnostics['gradient_norm']:8.2f} | "
                        f"ent {diagnostics['policy_entropy']:5.2f}"
                    )

        # Save final checkpoint after the last optimiser update
        final_ckpt = save_reinforce_checkpoint(
            policy,
            optimiser,
            completed_updates,
            episodes_completed,
            checkpoint_dir,
            transitions_sampled=transitions_completed,
            training_seed=cfg.seed,
            config=resolved,
            discount_policy_gradient=cfg.discount_policy_gradient,
            rng_states={"torch_rng_state": torch.get_rng_state()},
        )
        saved_checkpoints.append(final_ckpt)

        # Final evaluation if periodic evaluation is enabled and not just run
        if cfg.eval_interval > 0:
            eval_res = evaluate_policy(
                policy,
                gamma=cfg.gamma,
                num_stochastic_episodes=cfg.eval_episodes,
                eval_seed=cfg.eval_seed,
                include_greedy=True,
                success_threshold=cfg.success_threshold,
            )
            eval_entry = {
                "update": completed_updates,
                "episodes_sampled": episodes_completed,
                "transitions_sampled": transitions_completed,
                "evaluation": eval_res,
            }
            eval_records.append(eval_entry)
            with eval_jsonl_path.open("a") as f:
                f.write(json.dumps(eval_entry) + "\n")

    finally:
        pool.shutdown(wait=True)

    total_wall = time.perf_counter() - run_start_time
    return {
        "output_dir": str(output_dir),
        "completed_updates": completed_updates,
        "episodes_sampled": episodes_completed,
        "transitions_sampled": transitions_completed,
        "total_wall_time_s": total_wall,
        "train_metrics_path": str(train_csv_path),
        "eval_metrics_path": str(eval_jsonl_path) if eval_records else None,
        "checkpoints": [str(p) for p in saved_checkpoints],
        "train_rows": train_rows,
        "eval_records": eval_records,
    }


if __name__ == "__main__":
    config = parse_args()
    run_training(config)
