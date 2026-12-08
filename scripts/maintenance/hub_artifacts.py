# scripts/maintenance/hub_artifacts.py

"""Checksummed research-artifact bundles on the Hub, and Git pointers that restore them.

Adapted from samiosborn/tactile-adaptation-rl (scripts/maintenance/hub_artifacts.py @ 49bc0f3e).
Generated research artifacts live in this repository's private Hugging Face archive; Git keeps
Markdown documentation and an ``artifacts.json`` pointer. Subcommands:

``manifest DIR``
    Write ``DIR/bundle-manifest.json`` listing the SHA-256 and size of every other file.
``verify DIR``
    Check every file of ``DIR`` against its ``bundle-manifest.json``.
``publish DIR --repo-id ID --repo-type TYPE --hub-dir PATH [--parent-commit SHA] [--confirm]``
    Verify ``DIR``, check the Hub repository is private and of the stated type, refuse an
    already-used ``--hub-dir``, and upload with a parent-commit guard. Without ``--confirm`` it
    only reports what it would do. Prints the resulting 40-hex Hub commit.
``fetch POINTER [--into DIR] [--file PATH ...] [--cache-dir DIR]``
    Download pointer files from their pinned commits, verify size and SHA-256, and place them with
    atomic no-clobber placement. Identical existing files are reused; conflicting files fail.
``restore-verify POINTER --into EMPTY_DIR --cache-dir FRESH_DIR [--file PATH ...]``
    ``fetch`` into an empty directory using a brand-new Hub cache, proving the remote bytes.

Pointer format (``artifacts.json``), schema ``tactile-hub-artifact-pointer`` version 1::

    {"schema": "tactile-hub-artifact-pointer", "schema_version": 1,
     "repository": "<hub repo id>", "repo_type": "model|dataset",   # repo_type optional: model
     ...optional: source_repository, provenance, generator_revision, regeneration_command...
     "files": [{"path": "<relative local path>", "hub_path": "<path in Hub repo>",
                "revision": "<40-hex commit>", "sha256": "<64-hex>", "size_bytes": n,
                "description": "<optional>"}, ...]}
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST = "bundle-manifest.json"
POINTER_SCHEMA = "tactile-hub-artifact-pointer"
POINTER_SCHEMA_VERSION = 1
DEFAULT_REPO_TYPE = "model"  # legacy pointers without repo_type refer to model repositories
REPO_TYPES = ("model", "dataset")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ArtifactError(RuntimeError):
    """Raised when a pointer, manifest, destination path, upload or download is invalid."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sanitised(exc: BaseException) -> str:
    """Describe a Hub/client error without echoing headers or credentials."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    text = str(exc).splitlines()[0] if str(exc) else ""
    text = re.sub(r"hf_[A-Za-z0-9]{8,}", "hf_***", text)
    return f"{type(exc).__name__}" + (f" (HTTP {status})" if status else "") + f": {text}"


def validate_relative_posix_path(raw: Any, *, field: str = "path") -> PurePosixPath:
    """Validate a clean relative POSIX path with no traversal, drive, or empty segments."""
    if not isinstance(raw, str) or not raw:
        raise ArtifactError(f"Invalid {field}: expected non-empty string, got {raw!r}")
    if "\\" in raw or "\x00" in raw:
        raise ArtifactError(f"Invalid {field}: disallowed separator or NUL in {raw!r}")
    posix = PurePosixPath(raw)
    if posix.is_absolute() or raw.startswith("/"):
        raise ArtifactError(f"Invalid {field}: absolute path not allowed: {raw!r}")
    if any(part in ("", ".", "..") for part in raw.split("/")):
        raise ArtifactError(f"Invalid {field}: unsafe path component in {raw!r}")
    return posix


def validate_repo_type(raw: Any, *, source: str = "artifacts.json") -> str:
    if raw is None:
        return DEFAULT_REPO_TYPE
    if raw not in REPO_TYPES:
        raise ArtifactError(f"{source}: repo_type must be one of {REPO_TYPES}, got {raw!r}")
    return raw


def validate_pointer_doc(doc: Any, *, source: str = "artifacts.json") -> list[dict[str, Any]]:
    """Validate an ``artifacts.json`` document and return its normalised file entries."""
    if not isinstance(doc, Mapping):
        raise ArtifactError(f"{source}: pointer root must be a JSON object")
    if doc.get("schema") != POINTER_SCHEMA:
        raise ArtifactError(
            f"{source}: expected schema {POINTER_SCHEMA!r}, got {doc.get('schema')!r}"
        )
    if doc.get("schema_version") != POINTER_SCHEMA_VERSION:
        raise ArtifactError(
            f"{source}: expected schema_version {POINTER_SCHEMA_VERSION}, "
            f"got {doc.get('schema_version')!r}"
        )
    repo = doc.get("repository")
    if not isinstance(repo, str) or not repo.strip() or "/" not in repo:
        raise ArtifactError(f"{source}: invalid repository {repo!r}")
    validate_repo_type(doc.get("repo_type"), source=source)
    files = doc.get("files")
    if not isinstance(files, list) or not files:
        raise ArtifactError(f"{source}: 'files' must be a non-empty list")

    seen_paths: set[str] = set()
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(files):
        if not isinstance(item, Mapping):
            raise ArtifactError(f"{source}: files[{idx}] must be an object")
        rel = validate_relative_posix_path(item.get("path"), field=f"{source}:files[{idx}].path")
        rel_str = rel.as_posix()
        if rel_str in seen_paths:
            raise ArtifactError(f"{source}: duplicate destination path {rel_str!r}")
        seen_paths.add(rel_str)
        hub_rel = validate_relative_posix_path(
            item.get("hub_path"), field=f"{source}:files[{idx}].hub_path"
        )
        rev = item.get("revision")
        if not isinstance(rev, str) or not _HEX40.fullmatch(rev):
            raise ArtifactError(
                f"{source}: files[{idx}] revision must be a 40-hex commit, got {rev!r}"
            )
        digest = item.get("sha256")
        if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
            raise ArtifactError(
                f"{source}: files[{idx}] sha256 must be 64 lowercase hex chars, got {digest!r}"
            )
        size = item.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ArtifactError(
                f"{source}: files[{idx}] size_bytes must be a non-negative int, got {size!r}"
            )
        validated.append(
            {
                "path": rel_str,
                "hub_path": hub_rel.as_posix(),
                "revision": rev,
                "sha256": digest,
                "size_bytes": size,
            }
        )
    return validated


def _safe_target(base: Path, rel_posix: str) -> Path:
    """Resolve ``base / rel_posix`` while rejecting symlinks and any escape outside ``base``."""
    posix = validate_relative_posix_path(rel_posix)
    if base.is_symlink():
        raise ArtifactError(f"Destination base directory cannot be a symlink: {base}")
    base_resolved = base.resolve()
    current = base
    for part in posix.parts:
        current = current / part
        if current.is_symlink():
            raise ArtifactError(f"Refusing symlink in destination path: {current}")
    resolved = current.resolve()
    if not resolved.is_relative_to(base_resolved) or resolved == base_resolved:
        raise ArtifactError(f"Destination path escapes base directory: {rel_posix!r}")
    return current


def _publish_no_clobber(src_verified: Path, target: Path) -> None:
    """Atomically place ``src_verified`` at ``target`` without overwriting an existing file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".hub-artifact-", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst, src_verified.open("rb") as src:
            shutil.copyfileobj(src, dst, length=1 << 20)
            dst.flush()
            os.fsync(dst.fileno())
        try:
            os.link(tmp_path, target)
        except FileExistsError as exc:
            raise ArtifactError(
                f"Refusing to overwrite destination created concurrently: {target}"
            ) from exc
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV, errno.EMLINK):
                raise
            out_fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                with os.fdopen(out_fd, "wb") as dst, tmp_path.open("rb") as src:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                    dst.flush()
                    os.fsync(dst.fileno())
            except BaseException:
                target.unlink(missing_ok=True)
                raise
    finally:
        tmp_path.unlink(missing_ok=True)


def _files(root: Path) -> list[Path]:
    out: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ArtifactError(f"Bundle directory contains a symlink: {path}")
        if path.is_file() and path.name != MANIFEST:
            out.append(path)
    return out


def write_manifest(root: Path, description: str) -> dict[str, Any]:
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    doc = {
        "bundle": root.name,
        "description": description,
        "source_revision": revision,
        "files": {
            p.relative_to(root).as_posix(): {"sha256": sha256(p), "size_bytes": p.stat().st_size}
            for p in _files(root)
        },
    }
    (root / MANIFEST).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return doc


def verify_manifest(root: Path) -> int:
    manifest = root / MANIFEST
    if not manifest.is_file():
        raise ArtifactError(f"Missing {manifest}")
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    files_meta = doc.get("files")
    if not isinstance(files_meta, Mapping) or not files_meta:
        raise ArtifactError(f"{manifest}: 'files' must be a non-empty object")
    expected: dict[str, Mapping[str, Any]] = {}
    for rel, meta in files_meta.items():
        clean = validate_relative_posix_path(rel, field="bundle-manifest.files").as_posix()
        if not isinstance(meta, Mapping):
            raise ArtifactError(f"{manifest}: metadata for {clean!r} must be an object")
        digest = meta.get("sha256")
        size = meta.get("size_bytes")
        if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
            raise ArtifactError(f"{manifest}: invalid sha256 for {clean!r}")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ArtifactError(f"{manifest}: invalid size_bytes for {clean!r}")
        expected[clean] = meta

    present = {p.relative_to(root).as_posix() for p in _files(root)}
    if present != set(expected):
        raise ArtifactError(
            f"file set differs: extra {sorted(present - set(expected))}, "
            f"missing {sorted(set(expected) - present)}"
        )
    for rel, meta in expected.items():
        target = _safe_target(root, rel)
        actual_size = target.stat().st_size
        if actual_size != meta["size_bytes"]:
            raise ArtifactError(
                f"size mismatch for {rel}: expected {meta['size_bytes']}, got {actual_size}"
            )
        actual_sha = sha256(target)
        if actual_sha != meta["sha256"]:
            raise ArtifactError(
                f"checksum mismatch for {rel}: expected {meta['sha256']}, got {actual_sha}"
            )
    return len(expected)


def publish(
    root: Path,
    *,
    repo_id: str,
    repo_type: str,
    hub_dir: str,
    parent_commit: str | None = None,
    confirm: bool = False,
    api: Any = None,
) -> str | None:
    """Upload a verified bundle to an unused folder of a private Hub repo; return the commit."""
    repo_type = validate_repo_type(repo_type, source="--repo-type")
    hub_dir = validate_relative_posix_path(hub_dir, field="--hub-dir").as_posix()
    if parent_commit is not None and not _HEX40.fullmatch(parent_commit):
        raise ArtifactError(f"--parent-commit must be a 40-hex commit, got {parent_commit!r}")
    count = verify_manifest(root)
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    try:
        info = api.repo_info(repo_id, repo_type=repo_type)
    except Exception as exc:
        raise ArtifactError(f"Cannot access {repo_type} repo {repo_id}: {_sanitised(exc)}") from exc
    if info.private is not True:
        raise ArtifactError(f"Refusing to publish: {repo_type} repo {repo_id} is not private")
    head = info.sha
    if not isinstance(head, str) or not _HEX40.fullmatch(head):
        raise ArtifactError(f"Unexpected head revision for {repo_id}: {head!r}")
    if parent_commit is not None and parent_commit != head:
        raise ArtifactError(
            f"Remote head moved: expected parent {parent_commit}, found {head}. "
            "Inspect the new commits and confirm the destination is still unused."
        )
    existing = api.list_repo_files(repo_id, repo_type=repo_type, revision=head)
    clash = [f for f in existing if f == hub_dir or f.startswith(hub_dir + "/")]
    if clash:
        raise ArtifactError(f"Refusing to overwrite existing Hub folder {hub_dir} ({len(clash)} files)")
    if not confirm:
        print(f"dry run: would upload {count + 1} files to {repo_id}:{hub_dir} on parent {head}")
        return None
    try:
        result = api.upload_folder(
            repo_id=repo_id,
            repo_type=repo_type,
            folder_path=str(root),
            path_in_repo=hub_dir,
            parent_commit=head,
            commit_message=f"Archive {hub_dir}",
        )
    except Exception as exc:
        raise ArtifactError(f"Upload failed (nothing pinned): {_sanitised(exc)}") from exc
    commit = getattr(result, "oid", None)
    if not isinstance(commit, str) or not _HEX40.fullmatch(commit):
        raise ArtifactError(f"Upload returned no 40-hex commit: {commit!r}")
    return commit


def fetch(
    pointer: Path,
    into: Path | None,
    *,
    only: Sequence[str] | None = None,
    cache_dir: Path | None = None,
    download: Any = None,
) -> int:
    doc = json.loads(pointer.read_text(encoding="utf-8"))
    items = validate_pointer_doc(doc, source=str(pointer))
    repository = str(doc["repository"])
    repo_type = validate_repo_type(doc.get("repo_type"), source=str(pointer))
    if only:
        known = {item["path"] for item in items} | {item["hub_path"] for item in items}
        unknown = sorted(set(only) - known)
        if unknown:
            raise ArtifactError(f"{pointer}: --file not listed in pointer: {unknown}")
        items = [i for i in items if i["path"] in only or i["hub_path"] in only]
    base = into if into is not None else pointer.parent
    if download is None:
        from huggingface_hub import hf_hub_download as download

    pending: list[tuple[dict[str, Any], Path]] = []
    for item in items:
        target = _safe_target(base, item["path"])
        if target.exists():
            if not target.is_file():
                raise ArtifactError(f"Destination exists and is not a regular file: {target}")
            actual_size = target.stat().st_size
            actual_sha = sha256(target)
            if actual_size == item["size_bytes"] and actual_sha == item["sha256"]:
                continue
            raise ArtifactError(
                f"Refusing to overwrite conflicting local file {target}: "
                f"expected sha256={item['sha256']} ({item['size_bytes']} B), "
                f"found sha256={actual_sha} ({actual_size} B)"
            )
        pending.append((item, target))

    for item, target in pending:
        try:
            cached = Path(
                download(
                    repository,
                    item["hub_path"],
                    revision=item["revision"],
                    repo_type=repo_type,
                    cache_dir=str(cache_dir) if cache_dir is not None else None,
                )
            )
        except Exception as exc:
            raise ArtifactError(
                f"Download failed for {item['hub_path']}@{item['revision']}: {_sanitised(exc)}"
            ) from exc
        dl_size = cached.stat().st_size
        if dl_size != item["size_bytes"]:
            raise ArtifactError(
                f"size mismatch from Hub for {item['hub_path']}@{item['revision']}: "
                f"expected {item['size_bytes']}, got {dl_size}"
            )
        dl_sha = sha256(cached)
        if dl_sha != item["sha256"]:
            raise ArtifactError(
                f"checksum mismatch from Hub: {item['hub_path']}@{item['revision']} "
                f"(expected {item['sha256']}, got {dl_sha})"
            )
        _publish_no_clobber(cached, target)
    return len(items)


def _require_empty_dir(path: Path, label: str) -> None:
    if path.is_symlink() or (path.exists() and (not path.is_dir() or any(path.iterdir()))):
        raise ArtifactError(f"{label} must be a new or empty directory: {path}")


def restore_verify(
    pointer: Path,
    into: Path,
    cache_dir: Path,
    *,
    only: Sequence[str] | None = None,
    download: Any = None,
) -> int:
    """Restore into an empty directory from a fresh cache, so every byte comes from the Hub."""
    _require_empty_dir(into, "--into")
    _require_empty_dir(cache_dir, "--cache-dir")
    count = fetch(pointer, into, only=only, cache_dir=cache_dir, download=download)
    items = validate_pointer_doc(json.loads(pointer.read_text(encoding="utf-8")))
    for item in items:
        if only and item["path"] not in only and item["hub_path"] not in only:
            continue
        target = _safe_target(into, item["path"])
        if target.stat().st_size != item["size_bytes"] or sha256(target) != item["sha256"]:
            raise ArtifactError(f"Restored file failed verification: {target}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("directory", type=Path)
    m.add_argument("--description", required=True)
    v = sub.add_parser("verify")
    v.add_argument("directory", type=Path)
    p = sub.add_parser("publish")
    p.add_argument("directory", type=Path)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--repo-type", required=True, choices=REPO_TYPES)
    p.add_argument("--hub-dir", required=True)
    p.add_argument("--parent-commit")
    p.add_argument("--confirm", action="store_true", help="Actually upload (default: dry run)")
    f = sub.add_parser("fetch")
    f.add_argument("pointer", type=Path, nargs="+")
    f.add_argument("--into", type=Path)
    f.add_argument("--file", action="append", dest="files")
    f.add_argument("--cache-dir", type=Path)
    r = sub.add_parser("restore-verify")
    r.add_argument("pointer", type=Path)
    r.add_argument("--into", type=Path, required=True)
    r.add_argument("--cache-dir", type=Path, required=True)
    r.add_argument("--file", action="append", dest="files")
    args = parser.parse_args()
    try:
        if args.command == "manifest":
            print(len(write_manifest(args.directory, args.description)["files"]), "files listed")
        elif args.command == "verify":
            print(verify_manifest(args.directory), "files verified")
        elif args.command == "publish":
            commit = publish(
                args.directory,
                repo_id=args.repo_id,
                repo_type=args.repo_type,
                hub_dir=args.hub_dir,
                parent_commit=args.parent_commit,
                confirm=args.confirm,
            )
            if commit:
                print("published commit", commit)
        elif args.command == "fetch":
            for pointer in args.pointer:
                n = fetch(pointer, args.into, only=args.files, cache_dir=args.cache_dir)
                print(pointer, n, "files restored and verified")
        else:
            n = restore_verify(args.pointer, args.into, args.cache_dir, only=args.files)
            print(args.pointer, n, "files restored from a fresh cache and verified")
    except ArtifactError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
