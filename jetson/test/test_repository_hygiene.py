from pathlib import Path
import subprocess
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def test_runtime_and_private_workspaces_are_not_tracked() -> None:
    if not (PROJECT_ROOT / ".git").exists():
        pytest.skip("repository tracking check requires a Git checkout")
    tracked = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
    ).stdout.decode("utf-8").split("\0")
    forbidden_prefixes = (
        ".codex/",
        "data/scenes/classroom_doorway_lidar/",
        "data/evaluation/liveness/",
        "output/",
        "tmp/",
    )

    leaked = [path for path in tracked if path.startswith(forbidden_prefixes)
              or any(part in {"node_modules", "dist"} for part in Path(path).parts)]
    assert leaked == []
