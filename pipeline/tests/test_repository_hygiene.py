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


def test_ui_tree_uses_desktop_terminal_and_remote_names() -> None:
    retired = (
        PROJECT_ROOT / "ui" / "desktop" / "operator.py",
        PROJECT_ROOT / "ui" / "desktop" / "kiosk.py",
        PROJECT_ROOT / "ui" / "desktop" / "kiosk_layout.py",
        PROJECT_ROOT / "ui" / "desktop" / "kiosk_view.py",
        PROJECT_ROOT / "ui" / "terminal" / "remote.ps1",
    )
    assert [path.relative_to(PROJECT_ROOT) for path in retired if path.exists()] == []
    assert (PROJECT_ROOT / "ui" / "desktop" / "launch.ps1").is_file()
    assert (PROJECT_ROOT / "ui" / "terminal" / "app.py").is_file()
    assert (PROJECT_ROOT / "ui" / "remote" / "client.py").is_file()


def test_retired_ui_product_names_do_not_return_to_active_front_doors() -> None:
    dev = (PROJECT_ROOT / "dev.ps1").read_text(encoding="utf-8-sig")
    installer = (PROJECT_ROOT / "jetson" / "deploy" / "install_services.sh").read_text(
        encoding="utf-8"
    )

    assert '"client" {' not in dev
    assert '"client",' not in dev
    for retired in (
        "SMARTCAMPUS_KIOSK_",
        "smartcampus-kiosk.service",
        "smartcampus-operator.service",
        "smartcampus-operator-display.service",
        "smartcampus-desktop.service",
        "smartcampus-desktop-ui.service",
        "smartcampus-desktop-display.service",
        "jetson-screen-vnc.service",
        "jetson-screen-novnc.service",
        "jetson-clipboard.service",
    ):
        assert retired not in installer


def test_desktop_and_terminal_ui_do_not_import_the_ai_runtime() -> None:
    ui_files = (
        PROJECT_ROOT / "ui" / "terminal" / "app.py",
        PROJECT_ROOT / "ui" / "terminal" / "view.py",
        PROJECT_ROOT / "ui" / "remote" / "client.py",
    )
    forbidden = ("torch", "onnxruntime", "ultralytics", "SmartCampusRuntime")
    violations = [
        f"{path.relative_to(PROJECT_ROOT)} imports {token}"
        for path in ui_files
        for token in forbidden
        if re.search(rf"^\s*(?:from|import)\s+{re.escape(token)}\b", path.read_text(encoding="utf-8"), re.MULTILINE)
    ]
    assert violations == []


def test_retired_top_level_buckets_are_gone() -> None:
    retired = ("bench", "client", "config", "models", "src", "tests", "validation")
    leaked = [name for name in retired if (PROJECT_ROOT / name).exists()]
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
            # Temporary canonical execution plan while the perception/passage
            # refactor is active. Remove it here when the plan is consolidated.
            "PERCEPTION_REFACTOR_PLAN.md",
            "README.md",
            "classroom-automation/classroom-automation.md",
            "docs/cameras.md",
            "docs/engineering.md",
            "jetson/jetson.md",
            "docs/passage.md",
        ]
    )


def test_powershell_parameter_aliases_do_not_repeat_parameter_names() -> None:
    violations: list[str] = []
    alias_pattern = re.compile(r'^\s*\[Alias\((?P<args>.*)\)\]\s*$')
    parameter_pattern = re.compile(r'\]\s*\$(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?:=|,|\)|$)')

    for path in sorted(PROJECT_ROOT.rglob("*.ps1")):
        if any(part in {"node_modules", ".venv", "target", "dist"} for part in path.parts):
            continue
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
