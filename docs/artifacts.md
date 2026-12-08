# Research artifact storage

**Git** holds source code, tests, configuration, essential simulation assets (`assets/`), Markdown documentation and `artifacts.json` pointers.

**The private Hugging Face repository `samiosborn/rl-planar-claw` (type: `model`)** holds generated research artifacts such as figures, renders, evaluation data and policy checkpoints. Each file is pinned to an immutable 40-hex Hub commit and recorded with its size and SHA-256. This repository publishes only its own artifacts.

A pinned revision identifies exact bytes. It does not guarantee access if the Hub repository is deleted or its permissions change.

## Hub layout

| Path | Contents |
|---|---|
| `experimental/evidence/<name>_<YYYY-MM-DD>_v<N>/` | Figure and evidence bundles: the artifacts, `provenance.json` and `bundle-manifest.json`. The date is the archive date, not the experiment date. |
| `model-checkpoints/<algorithm>_<run>/` | Future home for policy checkpoints, with config, source commit, training command and evaluation summary. |
| `evaluations/<name>_<YYYY-MM-DD>_v<N>/` | Future home for evaluation datasets and tables. |

Folders are created only when they have content. A published folder is never modified. A corrected or superseded bundle goes in a new `_v<N+1>` folder, and its README names the version it replaces. Earlier versions stay published. A figure reused in several documents is referenced again, not uploaded again.

## Local directories (all Git-ignored)

- `out/`: generated figures and evaluation outputs. The historical file `out/visualisations/reinforce_trajectories.png` stays tracked.
- `checkpoints/`: training checkpoints.
- `artifacts-cache/`: bundle staging (`staging/<bundle>/`), restorations and fresh verification caches.

## Pointer schema (`artifacts.json`)

These pointers use the `tactile-hub-artifact-pointer` schema, version 1, from `samiosborn/tactile-adaptation-rl`. The original fields keep their meanings:

- `repository`: Hub repo id.
- `files[]`: each entry has `path` (destination relative to the pointer or `--into`), `hub_path`, `revision` (40-hex), `sha256` (64 lowercase hex) and `size_bytes`.

Compatible optional extensions:

| Field | Meaning |
|---|---|
| `repo_type` | `model` or `dataset`. If absent, it is treated as `model` for compatibility with older pointers. New pointers must set it. |
| `source_repository` | The GitHub `owner/repo` that generated and owns the artifacts. |
| `provenance` | Path to the provenance documentation. |
| `generator_revision` | Verified generator commit, or `null`. Use `generator_revision_inferred` for unverified guesses. |
| `regeneration_command` | Known command, or `null`. |
| `files[].description` | Scientific description of the file. |

Bundle `bundle-manifest.json` fields: `bundle`, `description`, `source_revision` (the repository `HEAD` when the manifest was written; this is *not* the experiment revision), and `files{path: {sha256, size_bytes}}`. `provenance.json` holds the experiment and generator provenance. Unknown values are set to `null` with a note. It also records each verification claim separately: scientific validity, experimental reproducibility, figure-generation reproducibility, byte-identical regeneration, and archival restoration.

## Tool: `scripts/maintenance/hub_artifacts.py`

The tool needs only the standard library and `huggingface_hub`. It needs no GPU, simulator or torch. Use `uv run python -m scripts.maintenance.hub_artifacts …`. Without the project environment, use `uv run --no-project --with 'huggingface_hub>=1.33' python scripts/maintenance/hub_artifacts.py …`.

```bash
B=artifacts-cache/staging/<bundle>
hub_artifacts manifest $B --description "..."        # write bundle-manifest.json
hub_artifacts verify $B                              # size + SHA-256 + exact file set
hub_artifacts publish $B --repo-id samiosborn/rl-planar-claw --repo-type model \
    --hub-dir experimental/evidence/<bundle> --parent-commit <current head>   # dry run
hub_artifacts publish ... --confirm                  # upload; prints the 40-hex commit
hub_artifacts restore-verify <pointer> --into artifacts-cache/verify-<ts> --cache-dir artifacts-cache/verify-<ts>-cache [--file <path>]
hub_artifacts fetch <pointer> [--into DIR] [--file <path>]    # normal restoration
```

`publish` refuses to upload unless the repo is private and of the stated type. It also refuses if the remote head differs from `--parent-commit`, or if `--hub-dir` already holds any file. It passes `parent_commit` to the upload. If the head has moved, inspect the new commits, confirm the folder is still unused, and retry with the new head. Never overwrite.

`restore-verify` requires an empty destination and an empty cache directory. Set `HF_XET_CACHE` to a fresh directory as well, so no chunk cache is reused. A warm-cache download does not prove that the bytes are on the Hub.

`fetch` reuses identical local files and refuses to overwrite conflicting ones.

Authentication uses the local `hf auth login` token (`~/.cache/huggingface/token`) or `HF_TOKEN`. Never print or commit it. Changing `--cache-dir` does not change where the token is read from.

## Consumer references

Other repositories, such as `samiosborn/personal-ai`, copy `repository`, `repo_type`, `hub_path`, `revision`, `sha256` and `size_bytes` from a pointer. They can retrieve a file without cloning this repository:

```bash
hf download samiosborn/rl-planar-claw <hub_path> --repo-type model --revision <revision> --local-dir <dest>
sha256sum <dest>/<hub_path>   # must equal the pointer's sha256; size must equal size_bytes
```

## Recovery after local loss

Run `hub_artifacts fetch` on the relevant `artifacts.json`.

## Archived bundles

| Pointer | Hub folder | Revision |
|---|---|---|
| `docs/figures/reinforce_trajectories/artifacts.json` | `experimental/evidence/reinforce_trajectories_2026-12-08_v1/` | `0a68d7b25c13fef85a545d2fd232991459a8a0ce` |
| `docs/checkpoints/ppo/historical_2026-09-30/artifacts.json` | `model-checkpoints/ppo/historical_2026-09-30/` | `663ab203d0a621e48a7f82054ebf5539e3969ebe` |
| `docs/checkpoints/reinforce/2026-12-08_discounted_seed42_9p6m/artifacts.json` | `model-checkpoints/reinforce/2026-12-08_discounted_seed42_9p6m/` | `2d26f0d7ef0cb7ea7befb5196503f9eecd564ef5` |
| `docs/figures/reinforce_ppo_comparison_2026-12-08_v1/artifacts.json` | `experimental/evidence/reinforce_ppo_comparison_2026-12-08_v1/` | `e91b4fcb4ccff207c62d3eb233732fed2df84dba` |
| `docs/figures/reinforce_failure_diagnostics_2026-12-08_v1/artifacts.json` | `experimental/evidence/reinforce_failure_diagnostics_2026-12-08_v1/` | `a5cae8f8eefe4af018f8adcb2bb3fdf3c0cc8122` |
| `docs/checkpoints/reinforce/2026-12-08_loo_seed42_9p6m/artifacts.json` | `model-checkpoints/reinforce/2026-12-08_loo_seed42_9p6m/` | `63767d1bcfe71cd7ece4e39666afcd6f2990d4fe` |
