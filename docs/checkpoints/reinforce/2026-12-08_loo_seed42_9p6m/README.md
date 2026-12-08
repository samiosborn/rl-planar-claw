# REINFORCE with leave-one-out Monte Carlo baseline (2026-12-08, seed 42, 9.6M transitions)

- **Archive**: `samiosborn/rl-planar-claw` (`model`, private)
- **Hub folder**: `model-checkpoints/reinforce/2026-12-08_loo_seed42_9p6m/`
- **Immutable Hub revision**: `63767d1bcfe71cd7ece4e39666afcd6f2990d4fe`

## Contents

16 checkpoints (`update_0, 100, 200, 300, 400, 500` from Pilot D + `update_600, 800, ..., 2400` from the 7.6M-transition continuation), `config.json`, `train_metrics.csv`, `eval_metrics.jsonl`, `reinforce_loo_evaluation.csv`, `three_way_summary.json`, `three_way_comparison.pdf`, `provenance.json`, and `bundle-manifest.json`.

## Summary

Continuing Pilot D (`DISCOUNT_POLICY_GRADIENT=True`, `BASELINE_MODE="leave_one_out_timestep"`, `REWARD_OFFSET=0.0`, seed 42) from `update_500` to `update_2400` (9.6M total transitions):
- Preserved high exploration (`5.31` nats at update 1,200) before breaking out of the `0°`/`+90°` resting-face strategy around update 1,400 (5.6M transitions).
- Increased finger–cube contact from `1%` (`update_600`) to `98%–99%` (`update_1800–2400`).
- Reached `64%` sustained / `28%` final-state stochastic success at `update_2200` and `-68.31 ± 42.46` undiscounted return (`0.1663 rad` final error, `96%` momentary / `44%` sustained / `20%` final-state) at `update_2400`, vs. `0%` for Vanilla REINFORCE and `72%` final-state / `92%` sustained for Historical PPO at `update_2200`.

## Restoration

```bash
uv run python -m scripts.maintenance.hub_artifacts fetch \
  docs/checkpoints/reinforce/2026-12-08_loo_seed42_9p6m/artifacts.json \
  --into artifacts-cache/restored-reinforce-loo-9p6m
```
