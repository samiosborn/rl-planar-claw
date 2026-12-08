# REINFORCE failure diagnostics and controlled 2M-transition pilots (2026-12-08, v1)

- **Archive**: `samiosborn/rl-planar-claw` (`model`, private)
- **Hub folder**: `experimental/evidence/reinforce_failure_diagnostics_2026-12-08_v1/`
- **Immutable Hub revision**: `a5cae8f8eefe4af018f8adcb2bb3fdf3c0cc8122`

## Contents

- `diagnostics.json`: checkpoint contact/entropy/logit audit (`update_0..2400`) and 4-estimator gradient SNR/variance analysis (240,000 diagnostic transitions).
- `pilots_summary.json`: initial, best, and final evaluation metrics for Pilots A, B, C, and D (2M transitions each, 8M total, all initialised from seed-42 `update_0`).
- `reinforce_gradient_snr.pdf`, `reinforce_checkpoint_behaviour.pdf`, `reinforce_pilots_comparison.pdf`.
- `pilot_{A,B,C,D}_*/{config.json,train_metrics.csv,eval_metrics.jsonl}` and `provenance.json`, `bundle-manifest.json`.

## Restoration

```bash
uv run python -m scripts.maintenance.hub_artifacts fetch \
  docs/figures/reinforce_failure_diagnostics_2026-12-08_v1/artifacts.json \
  --into artifacts-cache/restored-diagnostics-v1
```
