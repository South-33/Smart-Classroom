from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "AGENTS.md",
    PROJECT_ROOT / "jetson" / "jetson.md",
    PROJECT_ROOT / "pipeline/pipeline.md",
    PROJECT_ROOT / "pipeline/passage/passage.md",
    PROJECT_ROOT / "pipeline/src/smartcampus/cameras/cameras.md",
    PROJECT_ROOT / "classroom/classroom.md",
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




def test_dashboard_transport_and_terminal_ui_do_not_import_the_ai_runtime() -> None:
    ui_files = (
        PROJECT_ROOT / "ui" / "dashboard" / "terminal" / "app.py",
        PROJECT_ROOT / "ui" / "dashboard" / "terminal" / "view.py",
        PROJECT_ROOT / "ui" / "dashboard" / "client" / "client.py",
    )
    forbidden = ("torch", "onnxruntime", "ultralytics", "SmartCampusRuntime")
    violations = [
        f"{path.relative_to(PROJECT_ROOT)} imports {token}"
        for path in ui_files
        for token in forbidden
        if re.search(rf"^\s*(?:from|import)\s+{re.escape(token)}\b", path.read_text(encoding="utf-8"), re.MULTILINE)
    ]
    assert violations == []





def test_powershell_parameter_aliases_do_not_repeat_parameter_names() -> None:
    violations: list[str] = []
    alias_pattern = re.compile(r'^\s*\[Alias\((?P<args>.*)\)\]\s*$')
    parameter_pattern = re.compile(r'\]\s*\$(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?:=|,|\)|$)')

    tracked_scripts = subprocess.run(
        ["git", "ls-files", "*.ps1"], cwd=PROJECT_ROOT,
        check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    for relative in tracked_scripts:
        path = PROJECT_ROOT / relative
        pending_aliases: list[str] = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            alias_match = alias_pattern.match(line)
            if alias_match:
                pending_aliases.extend(re.findall(r'["\']([^"\']+)["\']', alias_match.group("args")))
                continue
            parameter_match = parameter_pattern.search(line)
            if parameter_match:
                parameter = parameter_match.group("name")
                for alias in pending_aliases:
                    if alias.casefold() == parameter.casefold():
                        violations.append(
                            f"{path.relative_to(PROJECT_ROOT)}: alias {alias!r} duplicates parameter {parameter!r}"
                        )
                pending_aliases = []
            elif line.strip() and not line.lstrip().startswith("["):
                pending_aliases = []

    assert violations == []
