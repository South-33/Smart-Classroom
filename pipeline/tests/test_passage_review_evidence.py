from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest


PROJECT_ROOT = Path(__file__).parents[2]
HELPER = (
    PROJECT_ROOT
    / "pipeline"
    / "validation"
    / "experiments"
    / "passage_research"
    / "pilot_review_evidence.ps1"
)
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


def _ps_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _run(script: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    if POWERSHELL is None:
        pytest.skip("PowerShell is required for review evidence tests")
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        cwd=PROJECT_ROOT,
        check=check,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_review_artifact_accepts_hash_bound_relative_path(tmp_path: Path) -> None:
    sheet = tmp_path / "review" / "sheet.jpg"
    sheet.parent.mkdir()
    sheet.write_bytes(b"candidate-blind-review-bytes")
    relative = sheet.relative_to(tmp_path).as_posix()
    script = f"""
. {_ps_quote(HELPER)}
Test-PilotReviewArtifact -RepoRoot {_ps_quote(tmp_path)} -Path {_ps_quote(relative)} -Sha256 '{_sha256(sheet)}' |
    ConvertTo-Json -Compress
"""
    status = json.loads(_run(script).stdout.strip())

    assert status["valid"] is True
    assert status["actual_sha256"] == _sha256(sheet)


def test_review_artifact_detects_tamper(tmp_path: Path) -> None:
    sheet = tmp_path / "sheet.jpg"
    sheet.write_bytes(b"original")
    expected = _sha256(sheet)
    sheet.write_bytes(b"tampered")
    script = f"""
. {_ps_quote(HELPER)}
Test-PilotReviewArtifact -RepoRoot {_ps_quote(tmp_path)} -Path {_ps_quote(sheet)} -Sha256 '{expected}' |
    ConvertTo-Json -Compress
"""
    status = json.loads(_run(script).stdout.strip())

    assert status["valid"] is False
    assert status["error"] == "review artifact SHA does not match its hash-bound index"


def test_review_artifact_missing_or_incomplete_fails_closed(tmp_path: Path) -> None:
    missing_script = f"""
. {_ps_quote(HELPER)}
Test-PilotReviewArtifact -RepoRoot {_ps_quote(tmp_path)} -Path 'missing.jpg' -Sha256 '{'a' * 64}' |
    ConvertTo-Json -Compress
"""
    missing = json.loads(_run(missing_script).stdout.strip())
    assert missing["valid"] is False
    assert missing["error"] == "review artifact is missing"

    incomplete_script = f"""
. {_ps_quote(HELPER)}
Test-PilotReviewArtifact -RepoRoot {_ps_quote(tmp_path)} -Path '' -Sha256 '' |
    ConvertTo-Json -Compress
"""
    incomplete = json.loads(_run(incomplete_script).stdout.strip())
    assert incomplete["valid"] is False
    assert incomplete["error"] == "review artifact reference is incomplete"


def test_review_artifact_must_stay_under_allowed_review_root(tmp_path: Path) -> None:
    allowed = tmp_path / "review"
    allowed.mkdir()
    outside = tmp_path / "candidate-output.json"
    outside.write_bytes(b"do-not-review")
    script = f"""
. {_ps_quote(HELPER)}
Test-PilotReviewArtifact `
    -RepoRoot {_ps_quote(tmp_path)} `
    -Path {_ps_quote(outside)} `
    -Sha256 '{_sha256(outside)}' `
    -AllowedRoot {_ps_quote(allowed)} | ConvertTo-Json -Compress
"""
    status = json.loads(_run(script).stdout.strip())

    assert status["valid"] is False
    assert status["error"] == "review artifact is outside the allowed review root"


def test_assert_review_artifact_stops_tampered_review(tmp_path: Path) -> None:
    sheet = tmp_path / "sheet.jpg"
    sheet.write_bytes(b"tampered")
    script = f"""
. {_ps_quote(HELPER)}
Assert-PilotReviewArtifact -RepoRoot {_ps_quote(tmp_path)} -Path {_ps_quote(sheet)} -Sha256 '{'b' * 64}' -Context 'scout sheet'
"""
    completed = _run(script, check=False)
    normalized_stderr = re.sub(r"\s+", " ", completed.stderr)

    assert completed.returncode != 0
    assert "scout sheet integrity failure" in normalized_stderr
    assert "Do not inspect or freeze truth" in normalized_stderr


def test_progress_unit_resolves_canonical_index_object_by_page_id() -> None:
    script = f"""
. {_ps_quote(HELPER)}
$index = @(
    [pscustomobject]@{{page_id='P1'; path='review/page1.jpg'; sha256='{'a' * 64}'; first_frame=0; last_frame=29}}
)
$progress = [pscustomobject]@{{page_id='P1'; path='review/page1.jpg'; sha256='{'a' * 64}'; first_frame=0}}
Resolve-PilotReviewProgressUnit -IndexReviewUnits $index -ProgressNextUnit $progress | ConvertTo-Json -Compress
"""
    resolved = json.loads(_run(script).stdout.strip())

    assert resolved["page_id"] == "P1"
    assert resolved["first_frame"] == 0
    assert resolved["last_frame"] == 29


def test_progress_unit_rejects_page_id_with_redirected_path() -> None:
    script = f"""
. {_ps_quote(HELPER)}
$index = @([pscustomobject]@{{page_id='P1'; path='review/page1.jpg'; sha256='{'a' * 64}'}})
$progress = [pscustomobject]@{{page_id='P1'; path='candidate-output.json'; sha256='{'a' * 64}'}}
Resolve-PilotReviewProgressUnit -IndexReviewUnits $index -ProgressNextUnit $progress
"""
    completed = _run(script, check=False)
    normalized_stderr = re.sub(r"\s+", " ", completed.stderr)

    assert completed.returncode != 0
    assert "conflicts with the hash-bound review index path" in normalized_stderr


def test_progress_unit_falls_back_to_path_and_sha_for_legacy_index() -> None:
    script = f"""
. {_ps_quote(HELPER)}
$index = @([pscustomobject]@{{path='review/page1.jpg'; sha256='{'a' * 64}'; first_frame=0}})
$progress = [pscustomobject]@{{page_id='P1'; path='review/page1.jpg'; sha256='{'a' * 64}'}}
Resolve-PilotReviewProgressUnit -IndexReviewUnits $index -ProgressNextUnit $progress | ConvertTo-Json -Compress
"""
    resolved = json.loads(_run(script).stdout.strip())

    assert resolved["page_id"] == "P1"
    assert resolved["first_frame"] == 0


def test_canonical_units_add_real_v1_identity_from_segment_and_order() -> None:
    script = f"""
. {_ps_quote(HELPER)}
$segments = @(
    [pscustomobject]@{{
        segment_id='R0001'
        pages=@(
            [pscustomobject]@{{path='review/page_001.jpg'; sha256='{'a' * 64}'; first_frame=0; last_frame=29}},
            [pscustomobject]@{{path='review/page_002.jpg'; sha256='{'b' * 64}'; first_frame=30; last_frame=59}}
        )
    }}
)
Get-PilotCanonicalReviewUnits -Segments $segments | ConvertTo-Json -Depth 5 -Compress
"""
    units = json.loads(_run(script).stdout.strip())

    assert units[0]["page_id"] == "R0001:page_001"
    assert units[0]["segment_id"] == "R0001"
    assert units[0]["page_number"] == 1
    assert units[1]["page_id"] == "R0001:page_002"
    assert units[1]["page_number"] == 2


def test_real_v1_progress_shape_resolves_by_segment_page_and_sha() -> None:
    script = f"""
. {_ps_quote(HELPER)}
$segments = @(
    [pscustomobject]@{{
        segment_id='R0001'
        pages=@(
            [pscustomobject]@{{path='review/page_001.jpg'; sha256='{'a' * 64}'; first_frame=0; last_frame=29}}
        )
    }}
)
$index = @(Get-PilotCanonicalReviewUnits -Segments $segments)
$progress = [pscustomobject]@{{
    page_id='R0001:page_001'
    segment_id='R0001'
    page_number=1
    first_frame=0
    last_frame=29
    sha256='{'a' * 64}'
}}
Resolve-PilotReviewProgressUnit -IndexReviewUnits $index -ProgressNextUnit $progress | ConvertTo-Json -Compress
"""
    resolved = json.loads(_run(script).stdout.strip())

    assert resolved["page_id"] == "R0001:page_001"
    assert resolved["path"] == "review/page_001.jpg"
    assert resolved["first_frame"] == 0
    assert resolved["last_frame"] == 29


def test_real_v1_progress_rejects_frame_bound_conflict() -> None:
    script = f"""
. {_ps_quote(HELPER)}
$segments = @(
    [pscustomobject]@{{
        segment_id='R0001'
        pages=@(
            [pscustomobject]@{{path='review/page_001.jpg'; sha256='{'a' * 64}'; first_frame=0; last_frame=29}}
        )
    }}
)
$index = @(Get-PilotCanonicalReviewUnits -Segments $segments)
$progress = [pscustomobject]@{{
    page_id='R0001:page_001'
    segment_id='R0001'
    page_number=1
    first_frame=999
    last_frame=29
    sha256='{'a' * 64}'
}}
Resolve-PilotReviewProgressUnit -IndexReviewUnits $index -ProgressNextUnit $progress
"""
    completed = _run(script, check=False)
    normalized_stderr = re.sub(r"\s+", " ", completed.stderr)

    assert completed.returncode != 0
    assert "conflicts with the hash-bound review index first_frame" in normalized_stderr


