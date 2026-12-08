# Matched PPO vs REINFORCE comparison (2026-12-08, v1)

- **Archive**: `samiosborn/rl-planar-claw` (`model`, private)
- **Hub folder**: `experimental/evidence/reinforce_ppo_comparison_2026-12-08_v1/`
- **Immutable Hub revision**: `e91b4fcb4ccff207c62d3eb233732fed2df84dba`
- **REINFORCE checkpoints**: `model-checkpoints/reinforce/2026-12-08_discounted_seed42_9p6m/` (`2d26f0d7ef0cb7ea7befb5196503f9eecd564ef5`)
- **Historical PPO checkpoints**: `model-checkpoints/ppo/historical_2026-09-30/` (`663ab203d0a621e48a7f82054ebf5539e3969ebe`)

## Contents

- `reinforce_training_curves.pdf`, `reinforce_trajectories.pdf`, `reinforce_policy_sequence.png`
- `ppo_vs_reinforce_comparison.pdf`, `ppo_vs_reinforce_trajectories.pdf`, `ppo_vs_reinforce_final_sequence.png`
- `reinforce_evaluation.csv`, `ppo_evaluation_matched.csv`, `comparison_summary.json`, `representative_trajectories.json`
- `provenance.json`, `bundle-manifest.json`

## Summary & limitations

Under the matched frozen evaluation harness (`eval_seed=10000`, 1 greedy + 25 stochastic rollouts, `0.05 rad` threshold, `10` sustained steps):
- **Vanilla REINFORCE (discounted, seed 42)** did not achieve final-state or sustained success at any checkpoint (`0%` success; final stochastic return `-291.44 ± 4.60`, final `|error| = 0.7854 rad`), with policy entropy collapsing from `6.43` to `2.59` nats.
- **Historical PPO** achieved `72%` final-state / `92%` sustained success at `update_2200` (`-20.01 ± 6.56`, deterministic `|error| = 0.000814 rad`) and `64%` final-state / `76%` sustained success at `update_2400`.
- **Limitations**: Single training seed per algorithm (no statistical significance claim); PPO uses a learned value critic, GAE, clipped surrogate objective, multiple epochs, and different learning rates; historical PPO seed provenance is incomplete.

## Restoration

```bash
uv run python -m scripts.maintenance.hub_artifacts fetch \
  docs/figures/reinforce_ppo_comparison_2026-12-08_v1/artifacts.json \
  --into artifacts-cache/restored-comparison-v1
```
