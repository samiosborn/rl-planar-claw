# tests/test_hub_artifacts.py

import json
from types import SimpleNamespace

import pytest

from scripts.maintenance import hub_artifacts as ha

REV = "a" * 40
OTHER_REV = "b" * 40


# Build a bundle directory with a verified manifest
def make_bundle(tmp_path, monkeypatch):
    root = tmp_path / "bundle"
    (root / "sub").mkdir(parents=True)
    (root / "figure.png").write_bytes(b"\x89PNG fake figure")
    (root / "sub" / "provenance.json").write_text('{"k": 1}\n')
    monkeypatch.setattr(ha.subprocess, "check_output", lambda *a, **k: "c" * 40 + "\n")
    ha.write_manifest(root, "synthetic bundle")
    return root


# Build a pointer for files in a "remote" directory
def make_pointer(tmp_path, remote, repo_type="dataset", **extra):
    files = []
    for path in sorted(p for p in remote.rglob("*") if p.is_file()):
        rel = path.relative_to(remote).as_posix()
        files.append(
            {
                "path": rel,
                "hub_path": f"experimental/evidence/x_v1/{rel}",
                "revision": REV,
                "sha256": ha.sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    doc = {"schema": ha.POINTER_SCHEMA, "schema_version": 1, "repository": "me/repo", "files": files}
    if repo_type is not None:
        doc["repo_type"] = repo_type
    doc.update(extra)
    pointer = tmp_path / "pointers" / "artifacts.json"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(json.dumps(doc))
    return pointer, doc


# Fake hf_hub_download serving files from a local "remote" directory
def fake_download(remote, calls):
    def download(repo_id, hub_path, *, revision, repo_type, cache_dir):
        calls.append((repo_id, hub_path, revision, repo_type, cache_dir))
        return remote / hub_path.split("x_v1/", 1)[1]

    return download


class FakeApi:
    def __init__(self, private=True, sha=REV, files=(), fail_upload=False):
        self.private, self.sha, self.files, self.fail_upload = private, sha, list(files), fail_upload
        self.uploads = []

    def repo_info(self, repo_id, repo_type):
        self.info_type = repo_type
        return SimpleNamespace(private=self.private, sha=self.sha)

    def list_repo_files(self, repo_id, repo_type, revision):
        return self.files

    def upload_folder(self, **kwargs):
        if self.fail_upload:
            raise RuntimeError("boom token=hf_ABCDEFGHIJKLMNOP")
        self.uploads.append(kwargs)
        return SimpleNamespace(oid=OTHER_REV)


def test_manifest_records_sizes_and_checksums(tmp_path, monkeypatch):
    root = make_bundle(tmp_path, monkeypatch)
    doc = json.loads((root / ha.MANIFEST).read_text())
    assert doc["files"]["figure.png"]["size_bytes"] == len(b"\x89PNG fake figure")
    assert doc["files"]["sub/provenance.json"]["sha256"] == ha.sha256(root / "sub" / "provenance.json")
    assert ha.verify_manifest(root) == 2


@pytest.mark.parametrize("mutation", ["modify", "extra", "missing"])
def test_verify_detects_tampering(tmp_path, monkeypatch, mutation):
    root = make_bundle(tmp_path, monkeypatch)
    if mutation == "modify":
        (root / "figure.png").write_bytes(b"\x89PNG fake figurX")
    elif mutation == "extra":
        (root / "extra.txt").write_text("x")
    else:
        (root / "figure.png").unlink()
    with pytest.raises(ha.ArtifactError):
        ha.verify_manifest(root)


@pytest.mark.parametrize("bad", ["../x", "/abs", "a//b", "a/./b", "a\\b", ""])
def test_unsafe_paths_rejected(bad):
    with pytest.raises(ha.ArtifactError):
        ha.validate_relative_posix_path(bad)


def test_pointer_validation(tmp_path):
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "f.png").write_bytes(b"x")
    _, doc = make_pointer(tmp_path, remote)
    assert ha.validate_pointer_doc(doc)[0]["revision"] == REV
    for field, value in [("revision", "main"), ("revision", "A" * 40), ("sha256", "0" * 63), ("size_bytes", True)]:
        bad = json.loads(json.dumps(doc))
        bad["files"][0][field] = value
        with pytest.raises(ha.ArtifactError):
            ha.validate_pointer_doc(bad)
    dup = json.loads(json.dumps(doc))
    dup["files"].append(dup["files"][0])
    with pytest.raises(ha.ArtifactError, match="duplicate"):
        ha.validate_pointer_doc(dup)
    with pytest.raises(ha.ArtifactError, match="repo_type"):
        ha.validate_pointer_doc({**doc, "repo_type": "space"})


def test_legacy_pointer_defaults_to_model_and_explicit_type_is_passed(tmp_path):
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "f.png").write_bytes(b"data")
    for repo_type, expected in [(None, "model"), ("dataset", "dataset")]:
        pointer, _ = make_pointer(tmp_path, remote, repo_type=repo_type)
        calls = []
        out = tmp_path / f"out-{expected}"
        assert ha.fetch(pointer, out, download=fake_download(remote, calls)) == 1
        assert calls[0][3] == expected
        assert (out / "f.png").read_bytes() == b"data"


def test_fetch_refuses_conflicting_local_file_and_reuses_identical(tmp_path):
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "f.png").write_bytes(b"data")
    pointer, _ = make_pointer(tmp_path, remote)
    out = tmp_path / "out"
    out.mkdir()
    (out / "f.png").write_bytes(b"different")
    with pytest.raises(ha.ArtifactError, match="Refusing to overwrite"):
        ha.fetch(pointer, out, download=fake_download(remote, []))
    assert (out / "f.png").read_bytes() == b"different"
    (out / "f.png").write_bytes(b"data")
    calls = []
    ha.fetch(pointer, out, download=fake_download(remote, calls))
    assert calls == []


def test_fetch_rejects_checksum_mismatch_from_hub(tmp_path):
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "f.png").write_bytes(b"data")
    pointer, _ = make_pointer(tmp_path, remote)
    (remote / "f.png").write_bytes(b"datX")
    with pytest.raises(ha.ArtifactError, match="checksum mismatch"):
        ha.fetch(pointer, tmp_path / "out", download=fake_download(remote, []))
    assert not (tmp_path / "out" / "f.png").exists()


def test_restore_verify_single_file_and_fresh_cache(tmp_path):
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "a.png").write_bytes(b"a")
    (remote / "b.json").write_bytes(b"{}")
    pointer, _ = make_pointer(tmp_path, remote)
    calls = []
    cache = tmp_path / "cache"
    n = ha.restore_verify(pointer, tmp_path / "r", cache, only=["a.png"], download=fake_download(remote, calls))
    assert n == 1 and [c[1] for c in calls] == ["experimental/evidence/x_v1/a.png"]
    assert calls[0][4] == str(cache)
    assert not (tmp_path / "r" / "b.json").exists()
    with pytest.raises(ha.ArtifactError, match="not listed"):
        ha.fetch(pointer, tmp_path / "r2", only=["nope"], download=fake_download(remote, []))


def test_restore_verify_requires_empty_destination_and_cache(tmp_path):
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "a.png").write_bytes(b"a")
    pointer, _ = make_pointer(tmp_path, remote)
    warm = tmp_path / "warm"
    warm.mkdir()
    (warm / "something").write_text("x")
    with pytest.raises(ha.ArtifactError, match="--cache-dir"):
        ha.restore_verify(pointer, tmp_path / "r", warm, download=fake_download(remote, []))
    with pytest.raises(ha.ArtifactError, match="--into"):
        ha.restore_verify(pointer, warm, tmp_path / "c", download=fake_download(remote, []))


def test_publish_dry_run_then_confirm(tmp_path, monkeypatch):
    root = make_bundle(tmp_path, monkeypatch)
    api = FakeApi(files=[".gitattributes", "experimental/evidence/other_v1/x.png"])
    kw = {"repo_id": "me/repo", "repo_type": "dataset", "hub_dir": "experimental/evidence/x_v1", "api": api}
    assert ha.publish(root, **kw) is None and api.uploads == []
    assert ha.publish(root, parent_commit=REV, confirm=True, **kw) == OTHER_REV
    assert api.info_type == "dataset"
    assert api.uploads[0]["parent_commit"] == REV
    assert api.uploads[0]["repo_type"] == "dataset"


@pytest.mark.parametrize(
    "api, kwargs, match",
    [
        (FakeApi(private=False), {}, "not private"),
        (FakeApi(files=["experimental/evidence/x_v1/figure.png"]), {}, "existing Hub folder"),
        (FakeApi(), {"parent_commit": OTHER_REV}, "Remote head moved"),
        (FakeApi(fail_upload=True), {}, "Upload failed"),
    ],
)
def test_publish_refusals(tmp_path, monkeypatch, api, kwargs, match):
    root = make_bundle(tmp_path, monkeypatch)
    with pytest.raises(ha.ArtifactError, match=match) as info:
        ha.publish(
            root, repo_id="me/repo", repo_type="model", hub_dir="experimental/evidence/x_v1",
            confirm=True, api=api, **kwargs,
        )
    assert "hf_ABCDEFGHIJKLMNOP" not in str(info.value)
    assert api.uploads == []


def test_publish_reports_auth_errors_without_credentials(tmp_path, monkeypatch):
    root = make_bundle(tmp_path, monkeypatch)

    class Denied(FakeApi):
        def repo_info(self, repo_id, repo_type):
            err = RuntimeError("401 Unauthorized for token hf_SECRETSECRETSECRET")
            err.response = SimpleNamespace(status_code=401)
            raise err

    with pytest.raises(ha.ArtifactError, match="HTTP 401") as info:
        ha.publish(root, repo_id="me/repo", repo_type="model", hub_dir="e/x_v1", api=Denied())
    assert "SECRET" not in str(info.value)
