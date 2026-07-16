from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "AGENTS.md",
    PROJECT_ROOT / "camera.md",
    *sorted((PROJECT_ROOT / "docs").glob("*.md")),
]
LOCAL_LINK = re.compile(r"\[[^\]]+\]\((?!https?://|mailto:|#)([^)#]+)(?:#[^)]+)?\)")


def test_documentation_local_links_resolve() -> None:
    missing: list[str] = []
    for document in DOCUMENTS:
        for target in LOCAL_LINK.findall(document.read_text(encoding="utf-8-sig")):
            resolved = (document.parent / target).resolve()
            if not resolved.exists():
                missing.append(f"{document.relative_to(PROJECT_ROOT)} -> {target}")

    assert missing == []


def test_project_agent_memory_has_the_required_identity() -> None:
    first_line = (PROJECT_ROOT / "AGENTS.md").read_text(encoding="utf-8-sig").splitlines()[0]
    assert first_line == "This is the project's AGENTS.md"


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
        "Classroom + Doorway + Hall Lidar scan/",
        "Liveness test/",
        "models/",
        "output/",
        "tmp/",
        "web/node_modules/",
        "web/dist/",
        "student-app/node_modules/",
    )

    leaked = [path for path in tracked if path.startswith(forbidden_prefixes)]
    assert leaked == []
