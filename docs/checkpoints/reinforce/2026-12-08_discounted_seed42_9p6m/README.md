# REINFORCE checkpoints (2026-12-08, discounted, seed 42, 9.6M transitions)

- **Archive**: `samiosborn/rl-planar-claw` (`model`, private)
- **Hub folder**: `model-checkpoints/reinforce/2026-12-08_discounted_seed42_9p6m/`
- **Immutable Hub revision**: `2d26f0d7ef0cb7ea7befb5196503f9eecd564ef5`
- **Source revision**: `87e472eba4830c79a8e912403b843d42b9da8dd2`

## Contents

13 checkpoints (`update_0` through `update_2400` at 200-update intervals), `config.json`, `train_metrics.csv`, `eval_metrics.jsonl`, `provenance.json`, and `bundle-manifest.json`.

## Training command

```bash
uv run python -m scripts.train_reinforce \
  --seed 42 --episodes 48000 --updates 2400 --num-trajectories 20 --num-workers 8 \
  --gamma 0.99 --learning-rate 0.001 --discount-policy-gradient \
  --checkpoint-interval 200 --eval-interval 200 --eval-seed 10000 --eval-episodes 25 \
  --success-threshold 0.05 --log-interval 200 \
  --output-dir out/reinforce/2026-12-08_reinforce_discounted_seed42_9p6m
```

## Restoration

```bash
uv run python -m scripts.maintenance.hub_artifacts fetch \
  docs/checkpoints/reinforce/2026-12-08_discounted_seed42_9p6m/artifacts.json \
  --into artifacts-cache/restored-reinforce-9p6m
```
