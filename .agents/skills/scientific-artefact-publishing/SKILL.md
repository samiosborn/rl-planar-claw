---
name: scientific-artefact-publishing
description: Use when generating scientific figures or simulator renders, archiving trained policies or model checkpoints, publishing evaluation results or experimental datasets, preparing figures and evidence for presentations or papers, or restoring previously published research artefacts. Covers provenance, private repository-owned Hugging Face archival, independent restoration verification, artifacts.json pointers and Git storage hygiene.
---

# Scientific artefact publishing

The repository-specific archive ID, layout, pointer schema and commands are in `docs/artifacts.md`. The tool is `scripts/maintenance/hub_artifacts.py`. Read both before starting.

## Workflow

1. **Identify the experiment.** Name the scientific question, the experiment, and which outputs are approved for archival.
2. **Inspect provenance.** Record the source and generator commits (`git log -- <script>`), the dirty state (`git status`), the inputs and their checksums, the command, the seed and the environment. Mark every value as *verified*, *inferred* or *unknown* (`null`).
3. **Generate or locate the outputs.** If approved outputs already exist, archive them as they are. Do not regenerate them unless asked.
4. **Keep outputs ignored.** Outputs live in Git-ignored directories. Check with `git check-ignore -v <file>`.
5. **State interpretation and limitations.** Say what the figure shows and what it does not show.
6. **Stage the bundle.** Put it under `artifacts-cache/staging/<name>_<archive-date>_v<N>/` with the exact bytes, `provenance.json`, and then `hub_artifacts manifest` followed by `hub_artifacts verify`.
7. **Identify the archive.** Use this repository's own private archive. Never publish to another project's archive.
8. **Publish only when explicitly authorised.** Run `publish` as a dry run first, then with `--confirm` and `--parent-commit`.
9. **Use a fresh `_v<N>` folder** that does not yet exist on the Hub.
10. **Preserve what is already published.** Never overwrite or delete it.
11. **Restore and verify.** Run `restore-verify` into an empty directory with an empty `--cache-dir` and a fresh `HF_XET_CACHE`. Every file must match its size and SHA-256.
12. **Record the 40-hex commit** that the upload returned.
13. **Write or update `artifacts.json`** only after verification succeeds, and set `repo_type` explicitly.
14. **Document restoration and regeneration commands** in the bundle README next to the pointer.
15. **Check Git hygiene.** Review `git status`, `git diff --cached --stat` and staged sizes. Only text should be staged, with no generated binaries.
16. **Return consumer references:** `repo_id`, `repo_type`, `path`, `revision`, `sha256`, `size_bytes`, a description, an `hf download` command and the caveats.

## Situations

- **Dirty checkout or concurrent work.** Never stash, reset or commit unrelated changes. Record the dirty state and mark provenance as dirty or unknown. Work on a feature branch.
- **Missing historical evidence.** Record `null` with an explanatory note. Do not reconstruct or guess it.
- **Non-deterministic GPU simulation or rendering.** Archive the approved bytes. Claim byte-identical regeneration only after comparing SHA-256 values. Otherwise report what did match, for example pixels or a CSV.
- **Failed upload.** Nothing is pinned. Inspect the remote head and the destination, then retry with the current head as parent. Never write a pointer for an unverified upload.
- **Checksum failure** (local or restored). Stop and report both hashes. Do not modify the source files.
- **An equivalent archive already exists** with the same SHA-256 in this repository's archive. Reference it instead of uploading a duplicate.
- **Corrected or superseded figure.** Publish a new `_v<N+1>` folder and record what it replaces. Leave the old version in place.
- **Model checkpoints.** Use `model-checkpoints/<algorithm>_<run>/`. Include the config, source commit, training command, seed, update number and evaluation summary, with the same verification steps.

## Claims are separate

Scientific validity, experimental reproducibility, figure-generation reproducibility, byte-identical regeneration, and exact archival restoration are five different claims. A verified archive establishes only the last.
