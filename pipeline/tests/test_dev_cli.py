"""Developer command discovery must work before a local environment exists."""

from pathlib import Path
import shutil
import subprocess

import pytest


POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")
pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="PowerShell is not installed")


@pytest.mark.parametrize("arguments", [[], ["--help"], ["help"], ["unknown-command"]])
def test_validation_discovery_needs_no_environment_and_starts_no_workload(tmp_path, arguments):
    checkout = tmp_path / "checkout with spaces"
    checkout.mkdir()
    script = checkout / "dev.ps1"
    shutil.copyfile(Path(__file__).resolve().parents[2] / "dev.ps1", script)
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
        assert "profile" in output
        assert "No workload runs without an explicit command" in output
    assert not (checkout / ".venv").exists()
    assert not (checkout / "output").exists()
