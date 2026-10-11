from __future__ import annotations

from pathlib import Path
import pytest

import pipeline.production.runtime_provenance as runtime_provenance
from pipeline.production.runtime_provenance import (
    ArtifactSpec,
    build_runtime_provenance,
    build_source_manifest,
    compare_runtime_provenance,
)


def test_source_manifest_excludes_trials_and_tracks_runtime_changes(tmp_path: Path) -> None:
    package = tmp_path / "pipeline" / "production"
    package.mkdir(parents=True)
    source = package / "recognition.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    tracker = package / "person.yaml"
    tracker.write_text("tracker_type: tracktrack\n", encoding="utf-8")
    native = package / "native.cpp"
    native.write_text("int value() { return 1; }\n", encoding="utf-8")
    cuda = package / "kernel.cu"
    cuda.write_text("__global__ void kernel() {}\n", encoding="utf-8")
    output = package / "experiment" / "trial.py"
    output.parent.mkdir()
    output.write_text("one", encoding="utf-8")

    first = build_source_manifest(source_root=package, repo_root=tmp_path)
    output.write_text("two", encoding="utf-8")
    second = build_source_manifest(source_root=package, repo_root=tmp_path)
    assert second["digest_sha256"] == first["digest_sha256"]

    source.write_text("VALUE = 2\n", encoding="utf-8")
    third = build_source_manifest(source_root=package, repo_root=tmp_path)
    assert third["digest_sha256"] != first["digest_sha256"]

    native.write_text("int value() { return 2; }\n", encoding="utf-8")
    fourth = build_source_manifest(source_root=package, repo_root=tmp_path)
    assert fourth["digest_sha256"] != third["digest_sha256"]

    cuda.write_text("__global__ void kernel() { int x = 1; }\n", encoding="utf-8")
    fifth = build_source_manifest(source_root=package, repo_root=tmp_path)
    assert fifth["digest_sha256"] != fourth["digest_sha256"]


@pytest.mark.parametrize("unreadable", [False, True])
def test_source_manifest_prunes_runtime_data_before_descending(
    tmp_path: Path,
    monkeypatch,
    unreadable: bool,
) -> None:
    package = tmp_path / "pipeline" / "production"
    package.mkdir(parents=True)
    live = package / "live"
    live.mkdir()
    source = live / "runtime.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")

    def fake_walk(root, *, topdown, onerror):
        assert Path(root) == package
        assert topdown is True
        assert callable(onerror)
        dirnames = ["data", "live"]
        yield str(package), dirnames, []
        # Top-down os.walk uses the caller-mutated list to decide where it
        # descends next. If data remains here, provenance would still race
        # recorder retention inside the excluded runtime tree.
        assert dirnames == ["live"]
        yield str(live), [], ["runtime.py"]
        if unreadable:
            onerror(PermissionError(13, "unreadable runtime folder", str(live)))

    monkeypatch.setattr(runtime_provenance.os, "walk", fake_walk)
    manifest = build_source_manifest(source_root=package, repo_root=tmp_path)

    assert manifest["complete"] is not unreadable
    assert manifest["missing"] == (["pipeline/production/live"] if unreadable else [])
    assert [entry["path"] for entry in manifest["files"]] == [
        "pipeline/production/live/runtime.py"
    ]


def test_missing_required_artifact_is_explicit_and_incomplete(tmp_path: Path) -> None:
    package = tmp_path / "smartcampus"
    package.mkdir()
    (package / "runtime.py").write_text("pass\n", encoding="utf-8")

    provenance = build_runtime_provenance(
        source_root=package,
        repo_root=tmp_path,
        artifacts=[ArtifactSpec("detector_runtime", tmp_path / "missing.engine")],
    )

    assert provenance["complete"] is False
    assert provenance["artifacts"]["complete"] is False
    assert provenance["artifacts"]["missing_required"] == ["detector_runtime"]
    assert provenance["artifacts"]["files"][0]["status"] == "missing"


def test_provenance_equivalence_requires_complete_identical_bytes(tmp_path: Path) -> None:
    package = tmp_path / "smartcampus"
    package.mkdir()
    source = package / "runtime.py"
    source.write_text("VALUE = 1\n", encoding="utf-8")
    engine = tmp_path / "detector.engine"
    engine.write_bytes(b"engine-a")

    first = build_runtime_provenance(
        source_root=package,
        repo_root=tmp_path,
        artifacts=[ArtifactSpec("detector_runtime", engine)],
    )
    second = build_runtime_provenance(
        source_root=package,
        repo_root=tmp_path,
        artifacts=[ArtifactSpec("detector_runtime", engine)],
    )
    assert compare_runtime_provenance(first, second)["status"] == "equivalent"

    engine.write_bytes(b"engine-b")
    changed = build_runtime_provenance(
        source_root=package,
        repo_root=tmp_path,
        artifacts=[ArtifactSpec("detector_runtime", engine)],
    )
    comparison = compare_runtime_provenance(first, changed)
    assert comparison["status"] == "different"
    assert comparison["comparison_supported"] is False
    assert comparison["differences"] == ["artifacts"]

    declared = compare_runtime_provenance(
        first,
        changed,
        intentional_difference="candidate detector engine",
    )
    assert declared["status"] == "different_as_declared"
    assert declared["comparison_supported"] is True


def test_incomplete_provenance_refuses_equivalence_claim(tmp_path: Path) -> None:
    package = tmp_path / "smartcampus"
    package.mkdir()
    (package / "runtime.py").write_text("pass\n", encoding="utf-8")
    incomplete = build_runtime_provenance(
        source_root=package,
        repo_root=tmp_path,
        artifacts=[ArtifactSpec("required", None)],
    )

    comparison = compare_runtime_provenance(incomplete, incomplete)
    assert comparison["status"] == "unsupported"
    assert comparison["comparison_supported"] is False
