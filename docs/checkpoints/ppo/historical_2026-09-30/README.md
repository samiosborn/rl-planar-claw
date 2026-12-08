# Historical PPO Checkpoints (2026-09-30)

This directory contains the lightweight `artifacts.json` pointer to the 12 historical PPO checkpoints archived on the private Hugging Face repository `samiosborn/rl-planar-claw` (type: `model`).

- **Hub folder:** `model-checkpoints/ppo/historical_2026-09-30/`
- **Immutable Hub revision:** `663ab203d0a621e48a7f82054ebf5539e3969ebe`
- **Checkpoints:** Updates 200 through 2400 (every 200 updates; `episodes_sampled` 4,000 through 48,000)

## Restoration

Using the repository helper:

```bash
uv run python -m scripts.maintenance.hub_artifacts fetch \
  docs/checkpoints/ppo/historical_2026-09-30/artifacts.json \
  --into checkpoints/ppo
```

Or downloading a single checkpoint directly with `hf download`:

```bash
hf download samiosborn/rl-planar-claw \
  model-checkpoints/ppo/historical_2026-09-30/2026-09-30_094650_update_2400.pt \
  --repo-type model \
  --revision 663ab203d0a621e48a7f82054ebf5539e3969ebe \
  --local-dir checkpoints/ppo
```

## Provenance and Limitations

- **Verified:** All 12 files contain `update`, `episodes_sampled`, `timestamp`, `policy_state_dict`, `value_state_dict`, `policy_optimiser_state_dict`, and `value_optimiser_state_dict`, and load cleanly with `torch.load(..., weights_only=True)` into `src.algorithms.ppo.PolicyNetwork` and `ValueNetwork`.
- **Inferred / Unknown:** Exact source Git revision (inferred `402a472`), training command (inferred `uv run python -m scripts.train_ppo`), random seed (`null`), and exact environment step counts (`null`).
- **Verification claim:** Independent `restore-verify` confirms byte-identical archival restoration only; it does not establish experimental reproducibility or byte-identical regeneration.
