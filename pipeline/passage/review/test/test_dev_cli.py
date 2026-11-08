"""Developer command discovery must work before a local environment exists."""

from pathlib import Path
import base64
import json
import os
import shutil
import subprocess
import sys

import pytest


POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")
pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is not installed")


@pytest.mark.parametrize("arguments", [[], ["--help"], ["help"], ["unknown-command"]])
def test_validation_discovery_needs_no_environment_and_starts_no_workload(tmp_path, arguments):
    checkout = tmp_path / "checkout with spaces"
    checkout.mkdir()
    script = checkout / "dev.ps1"
    shutil.copyfile(Path(__file__).resolve().parents[4] / "dev.ps1", script)
    result = subprocess.run(
        [POWERSHELL, "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(script), "validate", *arguments],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    output = result.stdout + result.stderr
    assert "Missing repo environment" not in output
    if arguments == ["unknown-command"]:
        assert result.returncode != 0
        assert "Unknown validation command" in output
        assert "validate --help" in output
    else:
        assert result.returncode == 0, output
        assert "passage" in output
        assert "replay" in output
        assert "No workload runs without an explicit command" in output
    assert not (checkout / ".venv").exists()
    assert not (checkout / "output").exists()


def _review_checkout(tmp_path: Path, stubs: str) -> Path:
    root = Path(__file__).resolve().parents[4]
    checkout = tmp_path / "checkout with spaces"
    deploy = checkout / "jetson" / "deploy"
    deploy.mkdir(parents=True)
    subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
    shutil.copyfile(root / "dev.ps1", checkout / "dev.ps1")
    source = (root / "jetson/deploy/jetson.ps1").read_text(encoding="utf-8-sig")
    (deploy / "jetson.ps1").write_text(source.replace("switch ($Action) {", stubs + "\nswitch ($Action) {"), encoding="utf-8")
    return checkout


def test_passage_job_reports_latest_committed_decision_after_file_times_change(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    receipts = checkout / "pipeline/passage/benchmark/receipts"
    receipts.mkdir(parents=True)
    older = receipts / "first-trial-result-20261106.json"
    newer = receipts / "second-trial-result-20261107.json"
    audit = receipts / "later-tooling-audit-20261108.json"
    for path, decision in ((older, "rejected"), (newer, "interrupted"), (audit, "accepted")):
        path.write_text(json.dumps({"decision": decision, "reason": path.stem}), encoding="utf-8")
        subprocess.run(["git", "add", str(path)], cwd=checkout, check=True)
        subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
             "-c", "commit.gpgsign=false", "commit", "-qm", path.stem],
            cwd=checkout, check=True,
        )
    os.utime(newer, (1_600_000_000, 1_600_000_000))
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"), "passage-job"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)["result"]
    assert receipt["path"].endswith(newer.name)
    assert receipt["decision"] == "interrupted" and receipt["reason"] == newer.stem


def test_review_catalog_returns_the_full_blind_day(tmp_path):
    checkout = _review_checkout(tmp_path, r'''
function Invoke-CurrentRemotePython {
    param([string]$Script, [string[]]$Arguments, [switch]$CaptureOutput)
    if (-not $CaptureOutput -or ($Arguments -join ' ') -ne 'catalog --root pipeline/recording/data --mode blind --date 2026-11-06 --full') {
        throw 'Expected the full blind catalog'
    }
    '{"sessions":[{"session_id":"20261106_151810_abcd1234","review_windows":[]}]}'
}
''')
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "jetson", "passage-review", "catalog", "--date", "2026-11-06"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["sessions"][0]["review_windows"] == []


def test_inline_review_save_preserves_watched_media_and_revision(tmp_path):
    checkout = _review_checkout(tmp_path, r'''
function Invoke-LocalPassageVideoCache {
    param([string[]]$Arguments)
    $payloadIndex = [Array]::IndexOf($Arguments, '--decisions-base64')
    Write-Host ('PAYLOAD=' + $Arguments[$payloadIndex + 1])
    throw 'STOP_BEFORE_STORAGE'
}
''')
    payload = {"media": "review.mp4", "reviewed_media": ["review.mp4", "review-2.mp4"],
               "replace": True, "decisions": [{"truth": "exit", "start_frame": 10, "end_frame": 20,
                   "tracks": [{"ref": "T1", "start_frame": 5, "end_frame": 12},
                              {"ref": "T2", "start_frame": 15, "end_frame": 25}], "notes": "person's return"}]}
    encoded = base64.b64encode(json.dumps(payload).encode()).decode()
    command = f"$json = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{encoded}')); "
    command += "& ./dev.ps1 jetson passage-review save --session 20260925_102213_7df76f77 --decisions-json $json"
    result = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", command],
                            cwd=checkout, capture_output=True, text=True, timeout=15)
    assert "STOP_BEFORE_STORAGE" in result.stderr
    line = next(line for line in result.stdout.splitlines() if line.startswith("PAYLOAD="))
    actual = json.loads(base64.b64decode(line.removeprefix("PAYLOAD=")))
    assert actual == {"sessions": [{**payload, "session_id": "20260925_102213_7df76f77"}]}
    assert not (checkout / "output").exists()


def test_review_pull_reuses_a_full_buffer_without_starting_downloads(tmp_path):
    root = Path(__file__).resolve().parents[4]
    python = str(Path(sys.executable)).replace("'", "''")
    tool = str(root / "pipeline/passage/review/package.py").replace("'", "''")
    checkout = _review_checkout(tmp_path, rf'''
function powershell {{ throw 'UNEXPECTED_DOWNLOAD' }}
function Invoke-HelperDirect {{ throw 'UNEXPECTED_SSH' }}
function Invoke-LocalPassageVideoCache {{
    param([string[]]$Arguments)
    & '{python}' '{tool}' @Arguments
}}
''')
    for number in (1, 2):
        session_id = f"20260925_10221{number}_abcd1234"
        package = checkout / "pipeline/passage/review/output/video_reviews" / session_id
        package.mkdir(parents=True)
        (package / "package.json").write_text(json.dumps({"session_id": session_id,
            "kind": "passage_video_native_review_package",
            "clips": [{"path": "review.mp4", "duration_seconds": 12, "source_start_frame": 5, "source_end_frame": 6}],
            "timing": {"source_clock": "source-clock.json"}, "review_contract": {}, "neighbor_sessions": []}))
        (package / "source-clock.json").write_text(json.dumps([
            {"frame": 5, "recorded_at": "2026-09-25T10:22:13.500+07:00"},
            {"frame": 6, "recorded_at": "2026-09-25T10:22:15.900+07:00"},
        ]))
    result = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command",
                             "& ./dev.ps1 jetson passage-review pull --date 2026-09-25 --count 2"],
                            cwd=checkout, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output["prepared_count"] == 0
    assert len(output["ready"]) == 2
    ready = output["ready"][0]
    assert ready["reviewed_media"] == ["review.mp4"]
    clip = ready["clips"][0]
    assert Path(clip["video"]).is_absolute()
    assert clip["bounds"] == {"start_frame": 5, "end_frame": 6}
    result = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command",
        f"& ./dev.ps1 jetson passage-review inspect --session {ready['session_id']}"],
        cwd=checkout, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ready

    # Listing review media does not need the internal normalization sidecar.
    (Path(ready["session_dir"]) / "source-clock.json").unlink()
    result = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command",
        f"& ./dev.ps1 jetson passage-review inspect --session {ready['session_id']}"],
        cwd=checkout, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["clips"][0]["bounds"] == {"start_frame": 5, "end_frame": 6}


@pytest.mark.parametrize("source_bytes,location", [(1024, "laptop"), (64 * 1024 * 1024, "device")])
def test_review_next_prepares_small_and_large_sources_as_one_packet(tmp_path, source_bytes, location):
    session_id = "20260925_102213_abcd1234"
    plan = json.dumps({"next_action": {"action": "review", "session": session_id,
        "selection_integrity": "candidate_blind_navigation", "source_bytes": source_bytes,
        "timing_integrity": True, "boundary_context_required": False, "neighbor_sessions": []}})
    checkout = _review_checkout(tmp_path, rf'''
function powershell {{ throw 'UNEXPECTED_CHILD_PROCESS' }}
function Invoke-CurrentPassageReviewPlanner {{ return '{plan}' }}
function Sync-JetsonReviewSource {{ return 'source' }}
function Invoke-LocalPassageVideoCache {{ $script:preparedLocation = 'laptop' }}
function Invoke-PassageVideoPrepare {{ $script:preparedLocation = 'device' }}
function Get-PassageReviewItem {{
    return [pscustomobject]@{{ session_id = '{session_id}'; prepared_location = $script:preparedLocation }}
}}
''')
    labels = checkout / "pipeline/passage/review/labels"
    labels.mkdir(parents=True)
    (labels / "passage_current_real_benchmark.json").write_text('{"sessions":[]}')
    package = checkout / "pipeline/passage/review/output/video_reviews" / session_id
    package.mkdir(parents=True)
    (package / "package.json").write_text('{"review_contract":{"boundary_context_required":true}}')
    result = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command",
        "& ./dev.ps1 jetson passage-review next --date 2026-09-25"],
        cwd=checkout, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    item = json.loads(result.stdout)
    assert item["session_id"] == session_id
    assert item["prepared_location"] == location
    assert item["done"] is False
