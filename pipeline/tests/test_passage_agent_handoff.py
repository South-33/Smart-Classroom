from __future__ import annotations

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
    / "pilot_agent_handoff.ps1"
)
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")


def _ps_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _run(script: str) -> subprocess.CompletedProcess[str]:
    if POWERSHELL is None:
        pytest.skip("PowerShell is required for agent handoff tests")
    return subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("work_item", "kind", "owner"),
    [
        (
            {
                "work_type": "selected_positive_candidate",
                "session_id": "S1",
                "item_id": "C1",
                "review_sheet_path": "sheet.jpg",
                "review_sheet_sha256": "a" * 64,
                "confirmation_command": "freeze-positive",
                "instruction": "inspect",
            },
            "inspect_hash_bound_image",
            "active_coding_agent",
        ),
        (
            {
                "work_type": "exhaustive_prepare",
                "session_id": "S1",
                "item_id": "prepare",
                "command": "prepare-review",
                "instruction": "prepare",
            },
            "run_command",
            "active_coding_agent",
        ),
        (
            {
                "work_type": "operator_positive_confirmation_ready",
                "session_id": "S1",
                "confirmation_command": "freeze-positive",
                "instruction": "confirm",
            },
            "human_confirmation",
            "human_operator",
        ),
    ],
)
def test_next_step_has_explicit_safe_owner(
    work_item: dict[str, str], kind: str, owner: str
) -> None:
    payload = json.dumps(work_item, separators=(",", ":"))
    script = f"""
. {_ps_quote(HELPER)}
$item = {_ps_quote(payload)} | ConvertFrom-Json
Get-PilotAgentNextStep -WorkItem $item | ConvertTo-Json -Depth 5 -Compress
"""
    step = json.loads(_run(script).stdout.strip())

    assert step["kind"] == kind
    assert step["owner"] == owner


def test_audit_resume_step_uses_end_boundary_and_normalizes_subseconds() -> None:
    script = f"""
. {_ps_quote(HELPER)}
$schedule = [pscustomobject]@{{projected_end_local='2026-09-21T08:09:35.123456+07:00'}}
Get-PilotAuditResumeStep -ScheduleProjection $schedule | ConvertTo-Json -Compress
"""
    step = json.loads(_run(script).stdout.strip())

    assert step["kind"] == "wait_until_audit_closes"
    assert step["owner"] == "active_coding_agent"
    assert step["resume_after_local"] == "2026-09-21T08:09:35+07:00"
    assert step["command"] == ".\\dev.ps1 validate pilot-passage cycle -Compact"


def test_audit_resume_step_fails_closed_without_end_boundary() -> None:
    script = f"""
. {_ps_quote(HELPER)}
$schedule = [pscustomobject]@{{projected_end_local=$null}}
$step = Get-PilotAuditResumeStep -ScheduleProjection $schedule
if ($null -eq $step) {{ '{{"is_null":true}}' }} else {{ '{{"is_null":false}}' }}
"""
    result = json.loads(_run(script).stdout.strip())

    assert result["is_null"] is True
