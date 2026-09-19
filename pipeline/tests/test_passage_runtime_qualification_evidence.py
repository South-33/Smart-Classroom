from __future__ import annotations

import hashlib
import json
from pathlib import Path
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
    / "pilot_runtime_evidence.ps1"
)
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


def _ps_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _run_powershell(script: str, *, check: bool = True) -> subprocess.CompletedProcess[str]:
    if POWERSHELL is None:
        pytest.skip("PowerShell is required for runtime qualification evidence tests")
    return subprocess.run(
        [
            POWERSHELL,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            script,
        ],
        cwd=PROJECT_ROOT,
        check=check,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def _receipt_status(
    *,
    tmp_path: Path,
    receipt: dict[str, object],
    expected_mode: str,
    expected_outcome: str = "pass",
    expected_stage: str = "",
) -> dict[str, object]:
    receipt_path = tmp_path / "receipt.json"
    plan_path = tmp_path / "plan.json"
    _write_json(receipt_path, receipt)
    _write_json(
        plan_path,
        {
            "qualification_id": "qualification-test",
            "parity_gate": {"probability_absolute_tolerance": 2e-5},
            "short_contention_gate": {
                "duration_seconds": 180,
                "interval_seconds": 2,
                "startup_grace_seconds": 20,
                "recording_stress_fps": 15,
                "expect_passage": "enabled",
                "require_all_runner_gates": True,
            },
            "sustained_gate": {
                "duration_hours": 18,
                "interval_seconds": 10,
                "startup_grace_seconds": 20,
                "recording_stress_fps": 0,
                "expect_passage": "enabled",
                "require_all_runner_gates": True,
            },
        },
    )
    script = f"""
. {_ps_quote(HELPER)}
$plan = Get-Content -LiteralPath {_ps_quote(plan_path)} -Raw -Encoding UTF8 | ConvertFrom-Json
$status = Get-PilotRuntimeReceiptStatus `
    -Path {_ps_quote(receipt_path)} `
    -ExpectedMode {_ps_quote(expected_mode)} `
    -ExpectedOutcome {_ps_quote(expected_outcome)} `
    -ExpectedStage {_ps_quote(expected_stage)} `
    -RepoRoot {_ps_quote(tmp_path)} `
    -QualificationPlan $plan `
    -QualificationPlanSha 'plan-sha' `
    -CandidateId 'candidate-test' `
    -ModelSha '{'a' * 64}'
$status | ConvertTo-Json -Depth 8 -Compress
"""
    completed = _run_powershell(script)
    return json.loads(completed.stdout.strip())


def _parity_receipt(
    tmp_path: Path,
    *,
    passed: bool,
    mismatch_count: int,
) -> dict[str, object]:
    references: dict[str, dict[str, object]] = {}
    for name, payload in {
        "laptop": {"probe": "laptop"},
        "jetson": {"probe": "jetson"},
        "comparison": {"passed": passed, "mismatch_count": mismatch_count},
    }.items():
        path = tmp_path / "evidence" / f"{name}.json"
        _write_json(path, payload)
        references[name] = {
            "path": str(path.relative_to(tmp_path)).replace("\\", "/"),
            "sha256": _sha256(path),
        }
    references["comparison"]["mismatch_count"] = mismatch_count
    return {
        "schema_version": 1,
        "mode": (
            "passage-runtime-parity-pass" if passed else "passage-runtime-parity-fail"
        ),
        "qualification_id": "qualification-test",
        "qualification_plan_sha256": "plan-sha",
        "candidate_id": "candidate-test",
        "model_sha256": "a" * 64,
        "probability_tolerance": 2e-5,
        "laptop_probe": references["laptop"],
        "jetson_probe": references["jetson"],
        "comparison": references["comparison"],
        "passed": passed,
    }


def test_immutable_runtime_receipt_refuses_rewrite(tmp_path: Path) -> None:
    receipt = tmp_path / "receipt.json"
    first = f"""
. {_ps_quote(HELPER)}
Write-PilotRuntimeImmutableJson -Path {_ps_quote(receipt)} -Payload ([pscustomobject]@{{value=1}})
"""
    _run_powershell(first)

    second = f"""
. {_ps_quote(HELPER)}
Write-PilotRuntimeImmutableJson -Path {_ps_quote(receipt)} -Payload ([pscustomobject]@{{value=2}})
"""
    completed = _run_powershell(second, check=False)

    assert completed.returncode != 0
    assert "Refusing to rewrite frozen runtime qualification receipt" in completed.stderr
    assert json.loads(receipt.read_text(encoding="utf-8"))["value"] == 1


def test_parity_pass_receipt_detects_evidence_tamper(tmp_path: Path) -> None:
    receipt = _parity_receipt(tmp_path, passed=True, mismatch_count=0)
    clean = _receipt_status(
        tmp_path=tmp_path,
        receipt=receipt,
        expected_mode="passage-runtime-parity-pass",
    )
    assert clean["complete"] is True
    assert clean["valid"] is True

    comparison = tmp_path / "evidence" / "comparison.json"
    _write_json(comparison, {"passed": False, "mismatch_count": 1})
    tampered = _receipt_status(
        tmp_path=tmp_path,
        receipt=receipt,
        expected_mode="passage-runtime-parity-pass",
    )
    assert tampered["valid"] is False
    assert "evidence SHA does not match receipt" in tampered["errors"]


def test_measured_parity_failure_receipt_is_valid_terminal_evidence(tmp_path: Path) -> None:
    receipt = _parity_receipt(tmp_path, passed=False, mismatch_count=1)
    status = _receipt_status(
        tmp_path=tmp_path,
        receipt=receipt,
        expected_mode="passage-runtime-parity-fail",
        expected_outcome="fail",
    )

    assert status["complete"] is True
    assert status["valid"] is True
    assert status["errors"] == []


def test_measured_soak_failure_requires_failed_runner_gate(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence" / "short.json"
    _write_json(
        evidence,
        {
            "passed": False,
            "duration_seconds": 180.1,
            "startup_grace_seconds": 20,
            "optional_features": {"passage_expectation": "enabled"},
            "extra_recording_stress": {"target_fps": 15},
            "gates": {"status_healthy": False, "cadence_healthy": True},
        },
    )
    receipt = {
        "schema_version": 1,
        "mode": "passage-runtime-soak-fail",
        "qualification_id": "qualification-test",
        "qualification_plan_sha256": "plan-sha",
        "candidate_id": "candidate-test",
        "model_sha256": "a" * 64,
        "stage": "short",
        "stage_contract": {
            "duration_seconds": 180,
            "interval_seconds": 2,
            "startup_grace_seconds": 20,
            "recording_stress_fps": 15,
            "expect_passage": "enabled",
            "require_all_runner_gates": True,
        },
        "evidence": {
            "path": str(evidence.relative_to(tmp_path)).replace("\\", "/"),
            "sha256": _sha256(evidence),
        },
        "passed": False,
    }
    status = _receipt_status(
        tmp_path=tmp_path,
        receipt=receipt,
        expected_mode="passage-runtime-soak-fail",
        expected_outcome="fail",
        expected_stage="short",
    )

    assert status["valid"] is True


def test_malformed_receipt_is_reported_invalid_instead_of_crashing(tmp_path: Path) -> None:
    receipt = tmp_path / "receipt.json"
    plan = tmp_path / "plan.json"
    receipt.write_text("{not-json", encoding="utf-8")
    _write_json(
        plan,
        {
            "qualification_id": "qualification-test",
            "parity_gate": {"probability_absolute_tolerance": 2e-5},
            "short_contention_gate": {},
            "sustained_gate": {},
        },
    )
    script = f"""
. {_ps_quote(HELPER)}
$plan = Get-Content -LiteralPath {_ps_quote(plan)} -Raw -Encoding UTF8 | ConvertFrom-Json
Get-PilotRuntimeReceiptStatus `
    -Path {_ps_quote(receipt)} `
    -ExpectedMode 'passage-runtime-parity-pass' `
    -RepoRoot {_ps_quote(tmp_path)} `
    -QualificationPlan $plan `
    -QualificationPlanSha 'plan-sha' `
    -CandidateId 'candidate-test' `
    -ModelSha '{'a' * 64}' | ConvertTo-Json -Depth 8 -Compress
"""
    status = json.loads(_run_powershell(script).stdout.strip())

    assert status["complete"] is True
    assert status["valid"] is False
    assert status["errors"][0].startswith("receipt JSON is invalid:")


def test_incomplete_evidence_reference_is_invalid_instead_of_crashing(
    tmp_path: Path,
) -> None:
    receipt = _parity_receipt(tmp_path, passed=True, mismatch_count=0)
    receipt.pop("jetson_probe")

    status = _receipt_status(
        tmp_path=tmp_path,
        receipt=receipt,
        expected_mode="passage-runtime-parity-pass",
    )

    assert status["valid"] is False
    assert "evidence reference is incomplete" in status["errors"]


def test_soak_evidence_without_runner_gates_is_invalid(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence" / "short.json"
    _write_json(
        evidence,
        {
            "passed": True,
            "duration_seconds": 180.1,
            "startup_grace_seconds": 20,
            "optional_features": {"passage_expectation": "enabled"},
            "extra_recording_stress": {"target_fps": 15},
        },
    )
    receipt = {
        "schema_version": 1,
        "mode": "passage-runtime-soak-pass",
        "qualification_id": "qualification-test",
        "qualification_plan_sha256": "plan-sha",
        "candidate_id": "candidate-test",
        "model_sha256": "a" * 64,
        "stage": "short",
        "stage_contract": {
            "duration_seconds": 180,
            "interval_seconds": 2,
            "startup_grace_seconds": 20,
            "recording_stress_fps": 15,
            "expect_passage": "enabled",
            "require_all_runner_gates": True,
        },
        "evidence": {
            "path": str(evidence.relative_to(tmp_path)).replace("\\", "/"),
            "sha256": _sha256(evidence),
        },
        "passed": True,
    }

    status = _receipt_status(
        tmp_path=tmp_path,
        receipt=receipt,
        expected_mode="passage-runtime-soak-pass",
        expected_stage="short",
    )

    assert status["valid"] is False
    assert "underlying soak evidence has no runner gates" in status["errors"]


def test_soak_receipt_rejects_stage_contract_drift(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence" / "short.json"
    _write_json(
        evidence,
        {
            "passed": True,
            "duration_seconds": 180.1,
            "startup_grace_seconds": 20,
            "optional_features": {"passage_expectation": "enabled"},
            "extra_recording_stress": {"target_fps": 15},
            "gates": {"status_healthy": True},
        },
    )
    receipt = {
        "schema_version": 1,
        "mode": "passage-runtime-soak-pass",
        "qualification_id": "qualification-test",
        "qualification_plan_sha256": "plan-sha",
        "candidate_id": "candidate-test",
        "model_sha256": "a" * 64,
        "stage": "short",
        "stage_contract": {
            "duration_seconds": 180,
            "interval_seconds": 5,
            "startup_grace_seconds": 20,
            "recording_stress_fps": 15,
            "expect_passage": "enabled",
            "require_all_runner_gates": True,
        },
        "evidence": {
            "path": str(evidence.relative_to(tmp_path)).replace("\\", "/"),
            "sha256": _sha256(evidence),
        },
        "passed": True,
    }

    status = _receipt_status(
        tmp_path=tmp_path,
        receipt=receipt,
        expected_mode="passage-runtime-soak-pass",
        expected_stage="short",
    )

    assert status["valid"] is False
    assert (
        "soak receipt stage contract interval_seconds differs from frozen plan"
        in status["errors"]
    )


@pytest.mark.parametrize(
    ("duration_seconds", "recording_stress_fps", "expected_error"),
    [
        (170.0, 15.0, "underlying soak duration is shorter than the frozen stage duration"),
        (180.1, 12.0, "underlying soak recording stress differs from frozen stage"),
    ],
)
def test_soak_receipt_cross_checks_runner_evidence_against_frozen_stage(
    tmp_path: Path,
    duration_seconds: float,
    recording_stress_fps: float,
    expected_error: str,
) -> None:
    evidence = tmp_path / "evidence" / "short.json"
    _write_json(
        evidence,
        {
            "passed": True,
            "duration_seconds": duration_seconds,
            "startup_grace_seconds": 20,
            "optional_features": {"passage_expectation": "enabled"},
            "extra_recording_stress": {"target_fps": recording_stress_fps},
            "gates": {"status_healthy": True},
        },
    )
    receipt = {
        "schema_version": 1,
        "mode": "passage-runtime-soak-pass",
        "qualification_id": "qualification-test",
        "qualification_plan_sha256": "plan-sha",
        "candidate_id": "candidate-test",
        "model_sha256": "a" * 64,
        "stage": "short",
        "stage_contract": {
            "duration_seconds": 180,
            "interval_seconds": 2,
            "startup_grace_seconds": 20,
            "recording_stress_fps": 15,
            "expect_passage": "enabled",
            "require_all_runner_gates": True,
        },
        "evidence": {
            "path": str(evidence.relative_to(tmp_path)).replace("\\", "/"),
            "sha256": _sha256(evidence),
        },
        "passed": True,
    }

    status = _receipt_status(
        tmp_path=tmp_path,
        receipt=receipt,
        expected_mode="passage-runtime-soak-pass",
        expected_stage="short",
    )

    assert status["valid"] is False
    assert expected_error in status["errors"]


def test_pass_and_fail_receipts_are_an_integrity_conflict() -> None:
    script = f"""
. {_ps_quote(HELPER)}
$pass = [pscustomobject]@{{complete=$true; valid=$true}}
$fail = [pscustomobject]@{{complete=$true; valid=$true}}
Get-PilotRuntimeStageOutcome -Name 'parity' -PassStatus $pass -FailureStatus $fail |
    ConvertTo-Json -Depth 5 -Compress
"""
    outcome = json.loads(_run_powershell(script).stdout.strip())

    assert outcome["passed"] is True
    assert outcome["terminal_failure"] is True
    assert outcome["evidence_integrity_healthy"] is False
    assert "parity has both pass and fail receipts" in outcome["evidence_integrity_errors"]
