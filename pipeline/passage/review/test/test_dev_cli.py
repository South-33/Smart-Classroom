"""Developer command discovery must work before a local environment exists."""

from pathlib import Path
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

import pytest


POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")
pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is not installed")


def test_default_test_discovery_runs_nested_test_files_exactly_once(tmp_path):
    checkout = tmp_path / "checkout with spaces"
    checkout.mkdir()
    expected = ["pipeline/passage/test_parent.py", "pipeline/passage/test/test_child.py",
                "pipeline/passage/benchmark/test/test_nested.py", "classroom/test/test_room.py"]
    for name in expected + ["pipeline/passage/module.py"]:
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("pass\n")
    python = checkout / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    (checkout / ".venv/Lib/site-packages/xdist").mkdir(parents=True)
    subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
    source = (Path(__file__).resolve().parents[4] / "dev.ps1").read_text(encoding="utf-8-sig")
    stub = r'''
function Invoke-NativeChecked {
    param($Executable, [string[]]$Arguments, $FailureMessage)
    ConvertTo-Json -InputObject @($Arguments) -Compress | Add-Content -LiteralPath (Join-Path $repoRoot "calls.jsonl")
}
'''
    script = checkout / "dev.ps1"
    script.write_text(source.replace("Push-Location $repoRoot", stub + "\nPush-Location $repoRoot", 1), encoding="utf-8")
    result = subprocess.run(
        [POWERSHELL, "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(script), "test", "-q"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
        env={**os.environ, "PYTEST_XDIST_AUTO_NUM_WORKERS": "1"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    calls = [json.loads(line) for line in (checkout / "calls.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    tested = [name.replace("\\", "/") for args in calls if args[:2] == ["-m", "pytest"]
              for name in args[2:] if name != "-q"]
    assert sorted(tested) == sorted(expected)
    checked = [path for args in calls if args[:2] == ["-m", "pyflakes"] for path in args[2:]]
    assert sorted(checked) == sorted(expected + ["pipeline/passage/module.py"])


def test_clean_preserves_evidence_and_dependencies_while_removing_caches(tmp_path):
    checkout = tmp_path / "checkout with spaces"
    checkout.mkdir()
    script = checkout / "dev.ps1"
    shutil.copyfile(Path(__file__).resolve().parents[4] / "dev.ps1", script)
    preserved = [
        "output/passage/result.json", "jetson/output/device-result.json",
        "pipeline/passage/training/output/checkpoint.pt",
        "pipeline/passage/review/data/truth.json", "ui/dashboard/output/review.json",
        ".venv/package/__pycache__/dependency.pyc", "node_modules/lib/__pycache__/dependency.pyc",
    ]
    disposable = [
        "tmp/scratch.py", ".pytest_cache/state", "pipeline/passage/__pycache__/module.pyc",
        "ui/dashboard/dist/bundle.js", "ui/enrollment/dist/bundle.js",
        "ui/dashboard/desktop/target/artifact",
    ]
    for name in preserved + disposable:
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"original")
    result = subprocess.run(
        [POWERSHELL, "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(script), "clean"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert all((checkout / name).read_bytes() == b"original" for name in preserved)
    assert all(not (checkout / name).exists() for name in disposable)


def test_clean_refuses_a_linked_build_target(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    script = checkout / "dev.ps1"
    shutil.copyfile(Path(__file__).resolve().parents[4] / "dev.ps1", script)
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "keep.txt"
    marker.write_bytes(b"protected")
    link = checkout / "ui/dashboard/dist"
    link.parent.mkdir(parents=True)
    if os.name == "nt":
        def quoted(path):
            return "'" + str(path).replace("'", "''") + "'"
        created = subprocess.run(
            [POWERSHELL, "-NoProfile", "-NonInteractive", "-Command",
             f"New-Item -ItemType Junction -Path {quoted(link)} -Target {quoted(outside)} | Out-Null"],
            capture_output=True, text=True, timeout=15,
        )
        assert created.returncode == 0, created.stderr
    else:
        link.symlink_to(outside, target_is_directory=True)
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(script), "clean"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode != 0
    assert "Refusing to clean through a link" in result.stdout + result.stderr
    assert marker.read_bytes() == b"protected"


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
    rendered = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", output)
    rendered = " ".join(rendered.split())
    assert "Missing repo environment" not in rendered
    if arguments == ["unknown-command"]:
        assert result.returncode != 0
        assert "Unknown validation command" in rendered
        assert re.search(r"validate\s*(?:\|\s*)?--help", rendered)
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
    payload = json.loads(result.stdout)
    receipt = payload["result"]
    assert receipt["path"].endswith(newer.name)
    assert receipt["decision"] == "interrupted" and receipt["reason"] == newer.stem
    assert payload["experiment"]["canonical_action"] == "second-trial"
    assert payload["experiment"]["lifecycle"] == "finished"
    assert payload["disposition"] == "read_result"


def test_passage_job_without_action_prefers_newer_scientific_freeze(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    receipts = checkout / "pipeline/passage/benchmark/receipts"
    receipts.mkdir(parents=True)

    old_result = receipts / "old-demo-v1-result-20261115.json"
    old_result.write_text(json.dumps({"decision": "closed"}), encoding="utf-8")
    subprocess.run(["git", "add", str(old_result)], cwd=checkout, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", "commit", "-qm", "old result"],
        cwd=checkout, check=True,
    )

    helper = checkout / "pipeline/passage/experiment/new_demo/probe.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    import hashlib
    helper_sha = hashlib.sha256(helper.read_bytes()).hexdigest()
    freeze = receipts / "new-demo-v1-freeze-20261116.json"
    freeze.write_text(
        json.dumps({"status": "frozen_before_score", "bindings": {"helper_sha256": helper_sha}}),
        encoding="utf-8",
    )
    subprocess.run(["git", "add", str(helper), str(freeze)], cwd=checkout, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", "commit", "-qm", "new freeze"],
        cwd=checkout, check=True,
    )

    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"), "passage-job"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["result"] is None
    assert payload["experiment"]["canonical_action"] == "new-demo-v1"
    assert payload["experiment"]["lifecycle"] == "frozen_ready"
    assert payload["experiment"]["freeze"]["helper_binding_match"] is True
    assert payload["disposition"] == "ready_to_run"
    assert payload["recommended_next"] == "validate_frozen_binding_then_launch_one_attached_job"


def test_passage_job_without_action_detects_local_result_after_committed_freeze(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    receipts = checkout / "pipeline/passage/benchmark/receipts"
    receipts.mkdir(parents=True)
    helper = checkout / "pipeline/passage/experiment/demo_v3/probe.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("VALUE = 'v3'\n", encoding="utf-8")
    helper_sha = __import__("hashlib").sha256(helper.read_bytes()).hexdigest()
    freeze = receipts / "demo-v3-freeze-20261117.json"
    freeze.write_text(
        json.dumps({"status": "frozen_before_score", "bindings": {"helper_sha256": helper_sha}}),
        encoding="utf-8",
    )
    subprocess.run(["git", "add", str(helper), str(freeze)], cwd=checkout, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "-c", "commit.gpgsign=false", "commit", "-qm", "freeze demo v3"],
        cwd=checkout, check=True,
    )

    result_path = receipts / "demo-v3-result-20261117.json"
    result_path.write_text(
        json.dumps({"kind": "demo_v3_result", "decision": "close_demo_v3", "summary": {"tp": 9, "fp": 3}}),
        encoding="utf-8",
    )

    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"), "passage-job"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["experiment"]["canonical_action"] == "demo-v3"
    assert payload["experiment"]["lifecycle"] == "finished"
    assert payload["result"]["decision"] == "close_demo_v3"
    assert payload["result"]["summary"] == {"tp": 9, "fp": 3}
    assert payload["disposition"] == "read_result"
    assert payload["recommended_next"] == "read_result_before_launching_any_work"


def test_passage_job_requested_action_reports_follow_existing(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    lock = checkout / ".codex" / "passage-heavy-job.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"pid": os.getpid(), "action": "demo-v1"}), encoding="utf-8")
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "passage-job", "demo-v1"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["requested_action"] == "demo-v1"
    assert payload["disposition"] == "follow_existing"
    assert payload["recommended_next"] == "follow_existing_job_do_not_launch_duplicate"


@pytest.mark.skipif(os.name != "nt", reason="Windows CIM process tree telemetry")
def test_passage_job_reports_live_descendant_work(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    lock = checkout / ".codex" / "passage-heavy-job.lock"
    lock.parent.mkdir(parents=True)
    stop = tmp_path / "stop"
    grandchild = (
        f"import pathlib,time; stop=pathlib.Path({str(stop)!r}); end=time.monotonic()+20; "
        "exec('while not stop.exists() and time.monotonic()<end: time.sleep(0.05)')"
    )
    code = (f"import subprocess,sys; "
            f"p=subprocess.Popen([sys.executable,'-c',{grandchild!r}]); "
            "print(p.pid,flush=True); p.wait()")
    with subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) as owner:
        try:
            child_pid = int(owner.stdout.readline())
            lock.write_text(json.dumps({"pid": owner.pid, "action": "demo-v1"}), encoding="utf-8")
            result = subprocess.run(
                [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
                 "passage-job", "demo-v1"], cwd=checkout, capture_output=True, text=True, timeout=15,
            )
            assert result.returncode == 0, result.stderr
            payload = json.loads(result.stdout)
            job = payload["heavy_job"]
            tree = job["process_tree"]
            assert payload["disposition"] == "follow_existing"
            assert child_pid in tree["descendant_pids"]
            assert tree["live_working_set_mb"] >= job["working_set_mb"]
            assert tree["live_cpu_seconds"] >= job["cpu_seconds"]
            assert tree["elapsed_seconds"] >= 0
        finally:
            stop.write_text("1", encoding="utf-8")
            owner.wait(timeout=10)


def test_passage_job_maps_resumable_subaction_to_frozen_experiment(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    helper = checkout / "pipeline/passage/experiment/demo_v2/probe.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("VALUE = 'v2'\n", encoding="utf-8")
    helper_sha = __import__("hashlib").sha256(helper.read_bytes()).hexdigest()
    receipts = checkout / "pipeline/passage/benchmark/receipts"
    receipts.mkdir(parents=True)
    freeze = receipts / "demo-v2-freeze-20261117.json"
    freeze.write_text(
        json.dumps({"status": "frozen_before_score", "bindings": {"helper_sha256": helper_sha}}),
        encoding="utf-8",
    )
    subprocess.run(["git", "add", str(helper), str(freeze)], cwd=checkout, check=True)
    lock = checkout / ".codex" / "passage-heavy-job.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"pid": os.getpid(), "action": "demo-v2-narrow"}), encoding="utf-8")

    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"), "passage-job"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["experiment"]["canonical_action"] == "demo-v2"
    assert payload["experiment"]["helper"]["path"].endswith("demo_v2/probe.py")
    assert payload["experiment"]["freeze"]["helper_binding_match"] is True
    assert payload["experiment"]["lifecycle"] == "running"
    assert payload["disposition"] == "follow_existing"


def test_passage_job_requested_action_reports_blocked_by_other(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    lock = checkout / ".codex" / "passage-heavy-job.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"pid": os.getpid(), "action": "other-v1"}), encoding="utf-8")
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "passage-job", "demo-v1"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["disposition"] == "blocked_by_other"
    assert payload["heavy_job"]["action"] == "other-v1"


def test_passage_job_requested_action_prefers_existing_result(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    receipts = checkout / "pipeline/passage/benchmark/receipts"
    receipts.mkdir(parents=True)
    result_path = receipts / "demo-v1-result-20261116.json"
    result_path.write_text(json.dumps({"decision": "closed", "reason": "settled"}), encoding="utf-8")
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "passage-job", "demo-v1"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["disposition"] == "read_result"
    assert payload["result"]["decision"] == "closed"


def test_passage_job_surfaces_compact_scientific_result_without_large_detail(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    receipts = checkout / "pipeline/passage/benchmark/receipts"
    receipts.mkdir(parents=True)
    result_path = receipts / "demo-v1-result-20261116.json"
    result_path.write_text(json.dumps({
        "kind": "demo_result",
        "decision": "close_demo",
        "summary": {"tp": 29, "fp": 0, "by_family": {"wide": {"tp": 7}}},
        "checks": {"positive_tp": True, "negative_fp": True},
        "next_action": "change representation",
        "comparisons": [{"payload": "x" * 2000} for _ in range(100)],
    }), encoding="utf-8")
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "passage-job", "demo-v1"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    compact = payload["result"]
    assert compact["decision"] == "close_demo"
    assert compact["summary"]["tp"] == 29
    assert compact["checks"] == {"positive_tp": True, "negative_fp": True}
    assert compact["next_action"] == "change representation"
    assert compact["receipt_bytes"] > len(result.stdout)
    assert "comparisons" not in compact
    assert len(result.stdout) < 10_000


def test_passage_job_bounds_oversized_scientific_summary(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    receipts = checkout / "pipeline/passage/benchmark/receipts"
    receipts.mkdir(parents=True)
    result_path = receipts / "demo-v1-result-20261116.json"
    result_path.write_text(json.dumps({
        "decision": "closed",
        "summary": {"rows": [{"value": "x" * 1000} for _ in range(20)]},
        "checks": {"gate": True},
    }), encoding="utf-8")
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "passage-job", "demo-v1"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)["result"]["summary"]
    assert summary["omitted"] == "field_exceeds_compact_limit"
    assert summary["json_chars"] > 6000
    assert len(result.stdout) < 10_000


def test_passage_job_requested_action_reports_ready_when_idle(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "passage-job", "demo-v1"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["disposition"] == "ready_to_run"
    assert payload["recommended_next"] == "validate_frozen_binding_then_launch_one_attached_job"


def test_passage_job_canonicalizes_execution_suffix_to_existing_result(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    receipts = checkout / "pipeline/passage/benchmark/receipts"
    receipts.mkdir(parents=True)
    result_path = receipts / "demo-v1-result-20261116.json"
    result_path.write_text(json.dumps({"decision": "closed"}), encoding="utf-8")
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "passage-job", "demo-v1-prepare"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["disposition"] == "read_result"
    assert payload["experiment"]["canonical_action"] == "demo-v1"
    assert payload["experiment"]["lifecycle"] == "finished"


def test_passage_job_reports_frozen_helper_binding_and_drift(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    helper = checkout / "pipeline/passage/experiment/demo/probe.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    helper_sha = __import__("hashlib").sha256(helper.read_bytes()).hexdigest()
    receipts = checkout / "pipeline/passage/benchmark/receipts"
    receipts.mkdir(parents=True)
    freeze = receipts / "demo-v1-freeze-20261116.json"
    freeze.write_text(json.dumps({"bindings": {"helper_sha256": helper_sha}}), encoding="utf-8")
    subprocess.run(["git", "add", str(helper), str(freeze)], cwd=checkout, check=True)

    first = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "passage-job", "demo-v1"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert first.returncode == 0, first.stderr
    payload = json.loads(first.stdout)
    assert payload["experiment"]["lifecycle"] == "frozen_ready"
    assert payload["experiment"]["helper"]["tracked"] is True
    assert payload["experiment"]["freeze"]["tracked"] is True
    assert payload["experiment"]["freeze"]["helper_binding_match"] is True
    assert payload["disposition"] == "ready_to_run"

    helper.write_text("VALUE = 2\n", encoding="utf-8")
    second = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "passage-job", "demo-v1"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert second.returncode == 0, second.stderr
    payload = json.loads(second.stdout)
    assert payload["experiment"]["lifecycle"] == "frozen_helper_drift"
    assert payload["experiment"]["freeze"]["helper_binding_match"] is False
    assert payload["disposition"] == "binding_drift"


def test_passage_job_reports_untracked_draft_without_git_error(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    helper = checkout / "pipeline/passage/experiment/demo/probe.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "passage-job", "demo-v1"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["experiment"]["lifecycle"] == "draft_unfrozen"
    assert payload["experiment"]["helper"]["exists"] is True
    assert payload["experiment"]["helper"]["tracked"] is False
    assert payload["disposition"] == "freeze_before_run"
    assert payload["recommended_next"] == (
        "preflight_helper_imports_then_freeze_scientific_contract_before_scores_or_heavy_work"
    )


def test_passage_job_prefers_exact_versioned_helper_when_present(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    base_helper = checkout / "pipeline/passage/experiment/demo/probe.py"
    versioned_helper = checkout / "pipeline/passage/experiment/demo_v2/probe.py"
    base_helper.parent.mkdir(parents=True)
    versioned_helper.parent.mkdir(parents=True)
    base_helper.write_text("VALUE = 'base'\n", encoding="utf-8")
    versioned_helper.write_text("VALUE = 'v2'\n", encoding="utf-8")
    helper_sha = __import__("hashlib").sha256(versioned_helper.read_bytes()).hexdigest()
    receipts = checkout / "pipeline/passage/benchmark/receipts"
    receipts.mkdir(parents=True)
    freeze = receipts / "demo-v2-freeze-20261116.json"
    freeze.write_text(json.dumps({"bindings": {"helper_sha256": helper_sha}}), encoding="utf-8")
    subprocess.run(["git", "add", str(base_helper), str(versioned_helper), str(freeze)], cwd=checkout, check=True)

    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "passage-job", "demo-v2"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["experiment"]["helper"]["path"].endswith("demo_v2/probe.py")
    assert payload["experiment"]["freeze"]["helper_binding_match"] is True
    assert payload["experiment"]["lifecycle"] == "frozen_ready"


def test_passage_job_falls_back_to_unversioned_helper(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    helper = checkout / "pipeline/passage/experiment/demo/probe.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("VALUE = 'shared'\n", encoding="utf-8")
    helper_sha = __import__("hashlib").sha256(helper.read_bytes()).hexdigest()
    receipts = checkout / "pipeline/passage/benchmark/receipts"
    receipts.mkdir(parents=True)
    freeze = receipts / "demo-v2-freeze-20261116.json"
    freeze.write_text(json.dumps({"bindings": {"helper_sha256": helper_sha}}), encoding="utf-8")
    subprocess.run(["git", "add", str(helper), str(freeze)], cwd=checkout, check=True)

    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "passage-job", "demo-v2"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["experiment"]["helper"]["path"].endswith("demo/probe.py")
    assert payload["experiment"]["freeze"]["helper_binding_match"] is True


def test_passage_job_uses_explicit_frozen_paths_and_reports_local_completion(tmp_path):
    checkout = _review_checkout(tmp_path, "")
    helper = checkout / "pipeline/passage/experiment/shared/acquire.py"
    helper.parent.mkdir(parents=True)
    helper.write_text("VALUE = 1\n", encoding="utf-8")
    helper_sha = __import__("hashlib").sha256(helper.read_bytes()).hexdigest()
    result_path = helper.parent / "output/acquisition.json"
    receipts = checkout / "pipeline/passage/benchmark/receipts"
    receipts.mkdir(parents=True)
    freeze = receipts / "demo-v2-freeze-20261116.json"
    freeze.write_text(json.dumps({
        "helper_path": helper.relative_to(checkout).as_posix(),
        "result_path": result_path.relative_to(checkout).as_posix(),
        "bindings": {"helper_sha256": helper_sha},
    }), encoding="utf-8")
    subprocess.run(["git", "add", str(helper), str(freeze)], cwd=checkout, check=True)

    def status():
        result = subprocess.run(
            [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
             "passage-job", "demo-v2"],
            cwd=checkout, capture_output=True, text=True, timeout=15,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    ready = status()
    assert ready["disposition"] == "ready_to_run"
    assert ready["experiment"]["helper"]["path"] == helper.relative_to(checkout).as_posix()
    assert ready["experiment"]["freeze"]["helper_binding_match"] is True

    helper.unlink()
    drift = status()
    assert drift["disposition"] == "binding_drift"
    assert drift["experiment"]["freeze"]["helper_binding_match"] is False

    result_path.parent.mkdir()
    result_path.write_text(json.dumps({"decision": "source_acquired"}), encoding="utf-8")
    complete = status()
    assert complete["disposition"] == "read_result"
    assert complete["result"]["decision"] == "source_acquired"
    assert complete["result"]["path"] == result_path.relative_to(checkout).as_posix()


@pytest.mark.parametrize("quality", [False, True])
def test_review_catalog_returns_the_full_blind_day(tmp_path, quality):
    checkout = _review_checkout(tmp_path, r'''
function Invoke-CurrentRemotePython {
    param([string]$Script, [string[]]$Arguments, [switch]$CaptureOutput)
    if (-not $CaptureOutput -or ($Arguments -join ' ') -ne 'catalog --root pipeline/recording/data --mode blind --date 2026-11-06 --full$FLAG') {
        throw 'Expected the full blind catalog'
    }
    '{"sessions":[{"session_id":"20261106_151810_abcd1234","review_windows":[]}]}'
}
'''.replace('$FLAG', ' --quality' if quality else ''))
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "jetson", "passage-review", "catalog", "--date", "2026-11-06", *(["--quality"] if quality else [])],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["sessions"][0]["review_windows"] == []


def test_unconfirmed_review_uses_a_separate_read_only_diagnostic(tmp_path):
    checkout = _review_checkout(tmp_path, r'''
function Invoke-CurrentRemotePython {
    param([string]$Script, [string[]]$Arguments, [switch]$CaptureOutput)
    if (-not $CaptureOutput -or ($Arguments -join ' ') -ne 'unconfirmed --root pipeline/recording/data --date 2026-12-10') {
        throw 'Expected a date-limited aggregate with no claim or save arguments'
    }
    '{"clips_without_saved_confirmation":3}'
}
''')
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "jetson", "passage-review", "unconfirmed", "--date", "2026-12-10"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"clips_without_saved_confirmation": 3}


def test_source_status_routes_distinct_ids_without_review_work(tmp_path):
    checkout = _review_checkout(tmp_path, r'''
function Invoke-CurrentRemotePython {
    param([string]$Script, [string[]]$Arguments, [switch]$CaptureOutput)
    if ($Script -ne 'pipeline/passage/review/source_readiness.py' -or -not $CaptureOutput -or ($Arguments -join ' ') -ne '--root pipeline/recording/data --session 20261117_161612_d0cbde5b --session 20261117_163056_7740e81b') {
        throw 'Unexpected source status call'
    }
    '{"ready_count":1}'
}
''')
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "jetson", "passage-review", "source-status", "--session", "20261117_161612_d0cbde5b",
         "--session", "20261117_163056_7740e81b"],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"ready_count": 1}


@pytest.mark.parametrize("args", [
    ["--session", "../invalid"],
    ["--session", "20261117_161612_d0cbde5b", "--session", "20261117_161612_d0cbde5b"],
    ["--session"],
])
def test_source_status_rejects_invalid_ids_before_remote_call(tmp_path, args):
    checkout = _review_checkout(tmp_path, r'''
function Invoke-CurrentRemotePython {
    throw 'UNEXPECTED_REMOTE_CALL'
}
''')
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "jetson", "passage-review", "source-status", *args],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode != 0
    assert "UNEXPECTED_REMOTE_CALL" not in result.stdout + result.stderr


@pytest.mark.parametrize("corrupt", [False, True])
def test_source_geometry_checks_transport_and_keeps_pixels_in_review_cache(tmp_path, corrupt):
    sid = "20261117_161612_d0cbde5b"
    payload = b"synthetic geometry transport fixture"
    row = dict(session_id=sid, sampled=True,
               sheet_bytes=len(payload), sheet_sha256="0"*64 if corrupt else hashlib.sha256(payload).hexdigest(),
               sheet_base64=base64.b64encode(payload).decode("ascii"))
    remote = json.dumps(dict(kind="passage_geometry_samples", sessions=[row], sampled_count=1))
    checkout = _review_checkout(tmp_path, r'''
function Invoke-CurrentRemotePython {
    param([string]$Script, [string[]]$Arguments, [switch]$CaptureOutput)
    if ($Script -ne 'pipeline/passage/review/source_readiness.py' -or -not $CaptureOutput -or ($Arguments -join ' ') -ne '--root pipeline/recording/data --session 20261117_161612_d0cbde5b --geometry') {
        throw 'Unexpected geometry call'
    }
    'RESPONSE'
}
'''.replace("RESPONSE", remote))
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-File", str(checkout / "dev.ps1"),
         "jetson", "passage-review", "source-geometry", "--session", sid],
        cwd=checkout, capture_output=True, text=True, timeout=15,
    )
    root = checkout / "pipeline/passage/review/output/geometry-samples"
    assert row["sheet_base64"] not in result.stdout + result.stderr
    if corrupt:
        assert result.returncode != 0
        assert "Geometry sheet bytes differ" in result.stdout + result.stderr
        assert not list(root.rglob("*.jpg"))
        assert not list(root.rglob("samples.json"))
    else:
        assert result.returncode == 0, result.stderr
        actual = json.loads(result.stdout)
        sheet = Path(actual["sessions"][0]["sheet_path"])
        assert sheet.is_relative_to(root) and sheet.read_bytes() == payload
        assert "sheet_base64" not in actual["sessions"][0]
        assert json.loads((sheet.parent / "samples.json").read_bytes()) == actual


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


def test_heldout_save_checks_manifest_before_storage(tmp_path):
    checkout = _review_checkout(tmp_path, r'''
function Invoke-LocalPassageVideoCache { throw 'STOP_BEFORE_STORAGE' }
''')
    labels = checkout / "pipeline/passage/review/labels"
    labels.mkdir(parents=True)
    diagnostic = labels / "passage_current_real_benchmark.json"
    heldout = labels / "heldout.json"
    session_id = "20260925_102213_7df76f77"
    decisions = checkout / "decisions.json"
    decisions.write_text(json.dumps({"sessions": [{"session_id": session_id, "decisions": [{"truth": "no_crossing", "whole_clip": True}]}]}))
    heldout.write_text('{"sessions":[]}')
    diagnostic.write_text(json.dumps({"sessions": [{"session_id": session_id, "split": "diagnostic"}]}))

    def run(manifest):
        return subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command",
            f"& ./dev.ps1 jetson passage-review save --decisions decisions.json --heldout-manifest '{manifest.relative_to(checkout).as_posix()}'"],
            cwd=checkout, capture_output=True, text=True, timeout=15)

    result = run(heldout)
    assert "overlaps excluded diagnostic manifest" in result.stderr
    assert "STOP_BEFORE_STORAGE" not in result.stderr
    result = run(diagnostic)
    assert "separate file" in result.stderr
    diagnostic.write_text('{"sessions":[]}')
    result = run(heldout)
    assert "STOP_BEFORE_STORAGE" in result.stderr
    assert json.loads(heldout.read_text()) == {"sessions": []}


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
            "clips": [{"path": "review.mp4", "duration_seconds": 12, "source_start_frame": 5, "source_end_frame": 6,
                       "sha256": "a" * 64, "doorway_contacts": ["INTERNAL_METADATA"]}],
            "track_fragments": ["INTERNAL_METADATA"],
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
    assert clip["sha256"] == "a" * 64
    assert "INTERNAL_METADATA" not in json.dumps(output)
    result = subprocess.run([POWERSHELL, "-NoProfile", "-NonInteractive", "-Command",
        f"& ./dev.ps1 jetson passage-review inspect --session {ready['session_id']}"],
        cwd=checkout, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ready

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
