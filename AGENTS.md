# Agent instructions

## Scientific artefact storage (mandatory)

- Git holds source, tests, configuration, documentation and lightweight `artifacts.json` pointers only.
- Generated figures, renders, checkpoints, replay buffers, evaluation data and other substantial experimental outputs belong in this repository's own private Hugging Face archive `samiosborn/rl-planar-claw` (model). Write them to Git-ignored directories (`out/`, `checkpoints/`, `artifacts-cache/`), and never `git add -f` them.
- Document scientific provenance. Never invent missing history such as checkpoints, seeds, commands or revisions; record it as unknown.
- Every published artefact must be referenced by an immutable 40-hex Hub revision, its size in bytes and its SHA-256. It must be independently verified by restoring it into a fresh cache and an empty directory.
- Never overwrite or delete published artefacts. Publish corrections to a new `_v<N>` path.
- Archival verification does not establish scientific validity, experimental reproducibility or byte-identical regeneration. Report each claim separately.
- Publishing, creating Hub repositories, making an archive public, Git LFS and Git history rewriting each require explicit human authorisation.
- Before every commit, inspect `git diff --cached --stat` and the size of every staged file.
- For any task that generates, archives or restores scientific artefacts, follow `.agents/skills/scientific-artefact-publishing/SKILL.md`. The technical reference is `docs/artifacts.md`.
