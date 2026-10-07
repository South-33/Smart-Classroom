from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from jetson.services.check_deployment_alignment import MANIFEST_KIND, verify_alignment


COMMIT = "a" * 40


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_manifest(tmp_path: Path, rows: list[dict], *, commit: str = COMMIT) -> Path:
    path = tmp_path / "source_manifest.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": MANIFEST_KIND,
                "source_commit": commit,
                "file_count": len(rows),
                "files": rows,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_alignment_verifies_exact_recorded_payload(tmp_path: Path) -> None:
    payload = tmp_path / "pipeline" / "runtime.py"
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"runtime-bytes")
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "path": "pipeline/runtime.py",
                "bytes": payload.stat().st_size,
                "sha256": _sha256(payload.read_bytes()),
            }
        ],
    )

    result = verify_alignment(manifest, root=tmp_path, expected_commit=COMMIT)

    assert result["passed"] is True
    assert result["files_verified"] == 1
    assert result["files_expected"] == 1


def test_alignment_fails_on_missing_or_mutated_payload(tmp_path: Path) -> None:
    first = tmp_path / "config.json"
    second = tmp_path / "pipeline" / "engine.py"
    second.parent.mkdir(parents=True)
    first.write_bytes(b"original-config")
    second.write_bytes(b"original-engine")
    manifest = _write_manifest(
        tmp_path,
        [
            {
                "path": "config.json",
                "bytes": first.stat().st_size,
                "sha256": _sha256(first.read_bytes()),
            },
            {
                "path": "pipeline/engine.py",
                "bytes": second.stat().st_size,
                "sha256": _sha256(second.read_bytes()),
            },
        ],
    )
    first.write_bytes(b"mutated-config!")
    second.unlink()

    result = verify_alignment(manifest, root=tmp_path, expected_commit=COMMIT)

    assert result["passed"] is False
    assert any("config.json" in issue for issue in result["issues"])
    assert any("missing deployed file: pipeline/engine.py" == issue for issue in result["issues"])


def test_alignment_fails_when_receipt_is_for_another_commit(tmp_path: Path) -> None:
    payload = tmp_path / "config.json"
    payload.write_bytes(b"{}")
    manifest = _write_manifest(
        tmp_path,
        [{"path": "config.json", "bytes": 2, "sha256": _sha256(b"{}") }],
    )

    result = verify_alignment(manifest, root=tmp_path, expected_commit="b" * 40)

    assert result["passed"] is False
    assert any("!= expected" in issue for issue in result["issues"])


def test_alignment_rejects_manifest_path_escape(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        [{"path": "../escape.py", "bytes": 0, "sha256": "0" * 64}],
    )

    with pytest.raises(ValueError, match="unsafe deployment payload path"):
        verify_alignment(manifest, root=tmp_path, expected_commit=COMMIT)
