# REINFORCE trajectory figure

Grid of trajectories sampled from the stochastic REINFORCE policy at several training checkpoints (one panel per checkpoint, titled by update number). A qualitative illustration of how sampled behaviour changes during training on the planar two-finger claw / cube rotation task.

## Archive

| Field | Value |
|---|---|
| Hub repository | `samiosborn/rl-planar-claw` (model, private) |
| Hub folder | `experimental/evidence/reinforce_trajectories_2026-12-08_v1/` |
| Hub revision | `0a68d7b25c13fef85a545d2fd232991459a8a0ce` |
| Figure | `reinforce_trajectories.png`, 291013 bytes, SHA-256 `76c7f547583d95b76c704f70626cab243e058983e4e847c59e1dbb83b059526c` |
| Pointer | [`artifacts.json`](artifacts.json) (3 files, 294832 bytes) |

The archived figure contains the exact bytes first committed at `out/visualisations/reinforce_trajectories.png` in `1e0c379` (2026-09-21). That file is still tracked in Git as a historical asset. The figure was archived on 2026-12-08. That date is not the date the experiment ran. On 2026-12-08, all three archived files were restored into an empty directory using a new Hub cache and a new Xet cache, and each file matched its recorded size and SHA-256.

```bash
# Restore the bundle (or one file with --file reinforce_trajectories.png)
uv run python -m scripts.maintenance.hub_artifacts fetch docs/figures/reinforce_trajectories/artifacts.json --into artifacts-cache/reinforce_trajectories
```

## Provenance

- **Generator:** `scripts/plot_rollout_reinforce.py`. The revision is *inferred* to be `7f3c8d13cd659d529490c2754e01b3819ad7abf3`, the last commit to touch the script before the figure commit. It has not been verified as the code that produced the figure.
- **Unknown:** the exact command, checkpoint files, episode count, seed, `--alpha-by-return` setting, generation date, working-tree state and environment. The script's default output name differs from the archived filename, so a non-default invocation was used.
- **Inputs:** the REINFORCE checkpoints (`checkpoints/reinforce/`) are not preserved, so the figure **cannot currently be regenerated**.
- `provenance.json` in the bundle records all of this, with unknown values set to `null`.

## Interpretation limits

| Claim | Status |
|---|---|
| Scientific validity | Not established by archival |
| Experimental reproducibility | Unverified |
| Figure-generation reproducibility | Unverified (inputs unavailable) |
| Byte-identical regeneration | Not attempted |
| Exact archival restoration | Verified (fresh cache, 3/3 files) |

The figure shows sampled stochastic rollouts. It is not a success-rate evaluation and says nothing about the later PPO agent.
