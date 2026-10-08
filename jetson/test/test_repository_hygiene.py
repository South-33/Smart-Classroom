from pathlib import Path
import subprocess
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def test_machine_state_is_not_tracked() -> None:
    if not (PROJECT_ROOT / ".git").exists():
        pytest.skip("repository tracking check requires a Git checkout")
    tracked = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8").split("\0")
    assert not any(path.startswith(".codex/") for path in tracked)
