# Planar claw cube rotation in simulation

Figure F01b for the 9 December 2026 research update uses the original
`out/figures/planar_claw_policy_sequence.png` bytes. The four PyBullet
frames show the two articulated fingers making contact with the cube as
its displayed angle changes from 0° to 45° over 3.33 s. The standalone
`planar_claw_environment.png` shows the reset scene before policy actions.
The sequence was selected because it also shows physical interaction.

## Provenance

The untracked local generator, `scripts/generate_ppo_figures.py`, renders
with PyBullet TinyRenderer and composes the sequence in Matplotlib. Its
rollout loads trained PPO weights and selects the argmax action at each
control step. The matching filenames, frame layout and time labels support
this interpretation of the existing images. The generator defaults identify
`2026-09-30_094427_update_2200.pt` as a candidate checkpoint and steps
0, 7, 15 and 100 as the likely captures at 30 Hz. The original invocation,
actual checkpoint, generation environment, seeds and historical source and
generator revisions are unknown. The pinned `provenance.json` records the
inspected script and candidate checkpoint hashes.

The figure illustrates one trained PPO rollout. It provides no evidence of
REINFORCE performance or aggregate PPO performance.

## Restoration

From the repository root, choose a new directory under the ignored
`artifacts-cache/` and restore the bundle:

```bash
verification=$(mktemp -d artifacts-cache/verify-planar-claw-XXXXXX)
HF_XET_CACHE="$verification/xet" uv run --no-project --with 'huggingface_hub>=1.33' \
  python scripts/maintenance/hub_artifacts.py restore-verify \
  docs/figures/planar_claw_simulation/artifacts.json \
  --into "$verification/restored" --cache-dir "$verification/hub"
```

Independent restoration used an empty destination and fresh Hub and Xet
caches. All three archived files matched their pinned sizes and SHA-256
hashes. The restored PNG also matched the original local PNG byte for byte.

## Regeneration

The historical generation command is unknown. No regeneration or training
was performed. Figure-generation and experimental reproducibility were
not assessed, and exact restoration does not establish scientific validity
or byte-identical regeneration.
