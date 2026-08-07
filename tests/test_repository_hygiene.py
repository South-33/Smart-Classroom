from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "AGENTS.md",
    PROJECT_ROOT / "jetson" / "jetson.md",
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
        "data/scenes/classroom_doorway_lidar/",
        "data/evaluation/liveness/",
        "output/",
        "tmp/",
        "web/node_modules/",
        "web/dist/",
    )

    leaked = [path for path in tracked if path.startswith(forbidden_prefixes)]
    assert leaked == []


def test_operator_and_kiosk_do_not_import_the_ai_runtime() -> None:
    client_files = (
        PROJECT_ROOT / "pipeline" / "src" / "smartcampus" / "edge" / "operator.py",
        PROJECT_ROOT / "desktop" / "operator.py",
        PROJECT_ROOT / "desktop" / "kiosk.py",
    )
    forbidden = ("torch", "onnxruntime", "ultralytics", "SmartCampusRuntime")
    violations = [
        f"{path.relative_to(PROJECT_ROOT)} imports {token}"
        for path in client_files
        for token in forbidden
        if re.search(rf"^\s*(?:from|import)\s+{re.escape(token)}\b", path.read_text(encoding="utf-8"), re.MULTILINE)
    ]
    assert violations == []


def test_tracked_repository_uses_domain_first_top_level_layout() -> None:
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    forbidden_prefixes = ("src/", "tools/", "models/", "configs/")
    leaked = [path for path in tracked if path.startswith(forbidden_prefixes)]
    assert leaked == []


def test_only_root_agents_file_is_tracked() -> None:
    tracked_agents = subprocess.run(
        ["git", "ls-files", "*AGENTS.md"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert tracked_agents == ["AGENTS.md"]


def test_documentation_set_stays_intentionally_small() -> None:
    tracked_markdown = subprocess.run(
        ["git", "ls-files", "*.md"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert sorted(tracked_markdown) == sorted(
        [
            "AGENTS.md",
            "README.md",
            "docs/cameras.md",
            "docs/engineering.md",
            "jetson/jetson.md",
        ]
    )
