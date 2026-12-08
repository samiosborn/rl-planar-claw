# src/seeding.py
"""Deterministic seed management for reproducible training and evaluation."""

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU RNGs in the current process."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int % (2**32))
    torch.manual_seed(seed_int)


def derive_episode_seed(training_seed: int, episode_index: int) -> int:
    """Derive a deterministic 32-bit episode seed from (training_seed, episode_index).

    Uses NumPy's SeedSequence to produce independent, non-overlapping per-episode
    seeds regardless of batch size or worker scheduling order.
    """
    if episode_index < 0:
        raise ValueError(f"episode_index must be non-negative, got {episode_index}")
    seq = np.random.SeedSequence([int(training_seed), int(episode_index), 0])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def derive_eval_seed(eval_seed: int, episode_index: int) -> int:
    """Derive a deterministic 32-bit evaluation seed isolated from training streams."""
    if episode_index < 0:
        raise ValueError(f"episode_index must be non-negative, got {episode_index}")
    seq = np.random.SeedSequence([int(eval_seed), int(episode_index), 1])
    return int(seq.generate_state(1, dtype=np.uint32)[0])
