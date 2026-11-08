"""The operator status must not mistake the latest tooling audit for a model."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[5]
POWERSHELL = shutil.which("powershell.exe") or shutil.which("powershell")


@pytest.mark.skipif(POWERSHELL is None, reason="Windows PowerShell is required for dev.ps1")
def test_default_passage_status_finds_latest_committed_model_result():
    output = subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "dev.ps1", "passage-job"],
        cwd=ROOT, capture_output=True, text=True, check=True, timeout=30,
    )
    status = json.loads(output.stdout)
    current = status["result"]
    assert re.search(r"-result-\d{8}\.json$", current["path"])
    assert current["decision"]
    assert "validation_pass" in current
    assert "independent_pass" in current
    assert "independent_baseline" in current
    assert "independent_candidate" in current
    assert current["path"] != "pipeline/passage/benchmark/receipts/passage-evidence-coverage-harness-20261108.json"


@pytest.mark.skipif(POWERSHELL is None, reason="Windows PowerShell is required for dev.ps1")
def test_named_historical_result_reports_the_actual_failed_gate():
    output = subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "dev.ps1", "passage-job", "helpful-echo-guard-v2"],
        cwd=ROOT, capture_output=True, text=True, check=True, timeout=30,
    )
    status = json.loads(output.stdout)
    result = status["result"]
    assert result["decision"] == "reject_helpful_echo_guard_on_independent"
    assert result["validation_pass"] is True
    assert result["independent_pass"] is False
    assert result["independent_baseline"] == {"tp": 301, "fp": 35, "fn": 20, "duplicates": 29}
    assert result["independent_candidate"] == {"tp": 297, "fp": 14, "fn": 24, "duplicates": 10}


@pytest.mark.skipif(POWERSHELL is None, reason="Windows PowerShell is required for dev.ps1")
def test_neural_mediation_failure_shows_real_validation_count_delta():
    output = subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "dev.ps1", "passage-job", "source-preserving-neural-mediation-v1"],
        cwd=ROOT, capture_output=True, text=True, check=True, timeout=30,
    )
    status = json.loads(output.stdout)["result"]
    assert status["decision"] == "reject_mediation_before_independent"
    assert status["validation_pass"] is False
    assert status["independent_generated"] is False
    assert status["validation_baseline"] == {"tp": 521, "fp": 35, "fn": 40, "duplicates": 28}
    assert status["validation_candidate"] == {"tp": 519, "fp": 26, "fn": 42, "duplicates": 19}
