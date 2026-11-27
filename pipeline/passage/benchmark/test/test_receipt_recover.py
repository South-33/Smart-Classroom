import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from pipeline.passage.benchmark import receipt_recover
from pipeline.passage.benchmark.receipt_recover import locate


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_locate_exact_revision_after_edit_and_delete(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    git(tmp_path, "config", "core.autocrlf", "false")
    name = "probe.py"
    path = tmp_path / name
    original = b"one\n"
    path.write_bytes(original)
    git(tmp_path, "add", name)
    git(tmp_path, "commit", "-qm", "original")
    first = git(tmp_path, "rev-parse", "HEAD")
    assert locate(tmp_path, name, digest(original))["status"] == "worktree"
    path.write_bytes(b"two\n")
    git(tmp_path, "commit", "-qam", "edit")
    git(tmp_path, "rm", name)
    git(tmp_path, "commit", "-qm", "retire")
    result = locate(tmp_path, name, digest(original))
    assert result["status"] == "git"
    assert result["revision"] == first
    assert result["line_endings"] == "blob"
    assert not path.exists()
    crlf = locate(tmp_path, name, digest(b"one\r\n"))
    assert crlf["revision"] == first
    assert crlf["line_endings"] == "crlf"
    assert locate(tmp_path, name, digest(b"wrong"))["status"] == "not_found"
    assert locate(tmp_path, "absent.py", digest(original))["status"] == "not_found"


@pytest.mark.parametrize("name", ["../probe.py", "/probe.py", "C:/probe.py", "a\\b", "."])
def test_reject_nonrelative_paths(tmp_path, name):
    with pytest.raises(ValueError):
        locate(tmp_path, name, "a" * 64)


def test_reject_invalid_digest(tmp_path):
    with pytest.raises(ValueError):
        locate(tmp_path, "probe.py", "invalid")


def test_audit_flat_maps_reuses_exact_lookup_and_keeps_git_retired(tmp_path, monkeypatch):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "config", "user.email", "test@example.invalid")
    (tmp_path / "retired.py").write_bytes(b"original\n")
    git(tmp_path, "add", "retired.py")
    git(tmp_path, "commit", "-qm", "original")
    git(tmp_path, "rm", "retired.py")
    git(tmp_path, "commit", "-qm", "retire")
    (tmp_path / "data.json").write_bytes(b"{}")
    bindings = {"retired.py": digest(b"original\n"), "data.json": digest(b"{}")}
    paths = [tmp_path / n for n in ("a.json", "b.json")]
    for p in paths:
        p.write_text(json.dumps({"bindings": bindings}), encoding="utf8")
    calls = []
    def counted(root, path, sha):
        calls.append((path, sha))
        return locate(root, path, sha)
    monkeypatch.setattr(receipt_recover, "locate", counted)
    report = receipt_recover.audit_bindings(tmp_path, paths)
    assert report["valid"] and report["unique_lookups"] == len(calls) == 2
    assert report["binding_references"] == 4
    assert report["receipts"][0]["counts"] == {"worktree": 1, "git": 1, "not_found": 0}
    assert not (tmp_path / "retired.py").exists()
    (tmp_path / "data.json").write_bytes(b"changed")
    assert not receipt_recover.audit_bindings(tmp_path, paths)["valid"]


def test_audit_rejects_nested_or_inconsistent_maps(tmp_path):
    p = tmp_path / "receipt.json"
    p.write_text(json.dumps({"bindings": {"files": {"a": "a"*64}}}), encoding="utf8")
    with pytest.raises(ValueError, match="flat"):
        receipt_recover.audit_bindings(tmp_path, [p])
    p.write_text(json.dumps({"bindings": {"a": "a"*64}, "result_path": "a", "result_sha256": "b"*64}), encoding="utf8")
    with pytest.raises(ValueError, match="inconsistent"):
        receipt_recover.audit_bindings(tmp_path, [p])


def test_render_audit_detects_changed_pixels_not_bound_as_flat_files(tmp_path, monkeypatch):
    from pipeline.passage.benchmark import mask_observations
    folder = tmp_path / "render"
    folder.mkdir()
    manifest = dict(mask_semantics="visible_actor_one_hot_aov_threshold_without_amodal_fill",
                    images=[dict(role=role, source_frame=0, path=role+".png") for role in ("inside", "outside")],
                    actor_masks=[dict(role="inside", source_frame=0, path="mask.png")])
    m = folder / "render-manifest.json"
    m.write_bytes(json.dumps(manifest).encode())
    for name in ("inside.png", "outside.png", "mask.png"):
        (folder / name).write_bytes(name.encode())
    source = digest(m.read_bytes() + b"inside.pngmask.pngoutside.png")
    freeze = tmp_path / "freeze.json"
    freeze.write_bytes(json.dumps(dict(cases=[dict(folder="render", source_sha256=source)])).encode())
    bindings = {"freeze.json": digest(freeze.read_bytes()), "render/render-manifest.json": digest(m.read_bytes())}
    receipts = [tmp_path / name for name in ("a.json", "b.json")]
    for p in receipts:
        p.write_bytes(json.dumps(dict(freeze_path="freeze.json", freeze_sha256=bindings["freeze.json"], bindings=bindings)).encode())
    calls = []
    actual = mask_observations.source_rows
    def counted(folder, expected):
        calls.append(expected)
        return actual(folder, expected)
    monkeypatch.setattr(mask_observations, "source_rows", counted)
    report = receipt_recover.audit_render_sources(tmp_path, receipts)
    assert report["valid"] and report["render_sources_verified"]
    assert report["render_source_references"] == 2 and report["unique_render_source_checks"] == len(calls) == 1
    assert report["render_sources"][0]["rgb_frames"] == 2
    (folder / "mask.png").write_bytes(b"changed")
    assert receipt_recover.audit_bindings(tmp_path, receipts)["valid"]
    with pytest.raises(ValueError, match="source binding mismatch"):
        receipt_recover.audit_render_sources(tmp_path, receipts)
    (folder / "mask.png").write_bytes(b"mask.png")
    git(tmp_path, "init", "-q")
    freeze.write_bytes(json.dumps(dict(cases=[dict(folder="render", source_sha256=source)], extra=True)).encode())
    report = receipt_recover.audit_render_sources(tmp_path, receipts)
    assert not report["valid"] and not report["render_sources_verified"]
