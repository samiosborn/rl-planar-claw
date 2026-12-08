# src/checkpoint.py

from datetime import datetime
import platform
import subprocess

import numpy as np
import pybullet
import torch


CHECKPOINT_FORMAT_VERSION = 2


# Whether to print at this update count
def should_print_progress(completed_updates: int, interval: int) -> bool:
    return interval > 0 and completed_updates % interval == 0


# Whether to checkpoint at this update count
def should_save_checkpoint(completed_updates: int, interval: int) -> bool:
    return interval > 0 and completed_updates % interval == 0


# Build update-based checkpoint path
def checkpoint_path(directory, timestamp, completed_updates: int):
    return directory / f"{timestamp}_update_{completed_updates}.pt"


def collect_provenance_metadata() -> dict:
    """Collect lightweight Git and dependency provenance for checkpoint metadata."""
    git_revision = None
    git_dirty = None
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        git_revision = rev.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        git_dirty = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass

    return {
        "git_revision": git_revision,
        "git_dirty": git_dirty,
        "dependency_versions": {
            "python": str(platform.python_version()),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "pybullet": str(getattr(pybullet, "__version__", "unknown")),
        },
    }


# Save REINFORCE checkpoint
def save_reinforce_checkpoint(
    policy,
    optimiser,
    completed_updates: int,
    episodes_sampled: int,
    directory,
    *,
    transitions_sampled: int | None = None,
    training_seed: int | None = None,
    config: dict | None = None,
    discount_policy_gradient: bool | None = None,
    rng_states: dict | None = None,
    include_provenance: bool = True,
):
    # Current date and time
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")

    # Checkpoint path
    path = checkpoint_path(
        directory,
        timestamp,
        completed_updates,
    )

    payload = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "algorithm": "reinforce",
        "update": completed_updates,
        "episodes_sampled": episodes_sampled,
        "timestamp": timestamp,
        "policy_state_dict": policy.state_dict(),
        "optimiser_state_dict": optimiser.state_dict(),
    }

    if transitions_sampled is not None:
        payload["transitions_sampled"] = int(transitions_sampled)
    if training_seed is not None:
        payload["training_seed"] = int(training_seed)
    if config is not None:
        payload["config"] = config
    if discount_policy_gradient is not None:
        payload["discount_policy_gradient"] = bool(discount_policy_gradient)
    if rng_states is not None:
        payload["rng_states"] = rng_states
    if include_provenance:
        payload["provenance"] = collect_provenance_metadata()

    # Save training state
    torch.save(payload, path)

    print(f"Saved checkpoint: {path}")

    return path


# Save PPO checkpoint
def save_ppo_checkpoint(
    policy,
    value_network,
    policy_optimiser,
    value_optimiser,
    completed_updates: int,
    episodes_sampled: int,
    directory,
):
    # Current date and time
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")

    # Checkpoint path
    path = checkpoint_path(
        directory,
        timestamp,
        completed_updates,
    )

    # Save training state
    torch.save(
        {
            "update": completed_updates,
            "episodes_sampled": episodes_sampled,
            "timestamp": timestamp,
            "policy_state_dict": policy.state_dict(),
            "value_state_dict": value_network.state_dict(),
            "policy_optimiser_state_dict": policy_optimiser.state_dict(),
            "value_optimiser_state_dict": value_optimiser.state_dict(),
        },
        path,
    )

    print(f"Saved checkpoint: {path}")

    return path
