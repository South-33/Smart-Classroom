"""One-shot read-only preflight for a Passage experiment helper.

This command combines the checks normally run separately before a scientific
freeze or score: committed helper seal, helper import wiring, optional
frozen-byte binding, focused pyflakes, focused pytest, and the current Passage
heavy-job lock. It never freezes, scores, trains, renders, or launches a
workload. ``--allow-uncommitted`` is drafting-only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

from pipeline.passage.benchmark.freeze_guard import (
    verify_freeze_helper,
    verify_helper_preflight,
)


ROOT = Path(__file__).resolve().parents[3]
LOCK = ROOT / ".codex/passage-heavy-job.lock"


def _run(argv: Sequence[str]) -> dict[str, Any]:
    completed = subprocess.run(
        list(argv),
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return {
        "argv": list(argv),
        "exit_code": int(completed.returncode),
        "output": completed.stdout.rstrip(),
        "valid": completed.returncode == 0,
    }


def _python_files(paths: Sequence[Path]) -> list[Path]:
    output: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        path = raw.expanduser().resolve()
        candidates = [path] if path.is_file() else sorted(path.rglob("*.py")) if path.is_dir() else []
        for candidate in candidates:
            if candidate.suffix != ".py" or candidate in seen:
                continue
            seen.add(candidate)
            output.append(candidate)
    return output


def _process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _lock_status() -> dict[str, Any]:
    if not LOCK.is_file():
        return {"path": str(LOCK), "present": False, "alive": False, "valid": True}
    try:
        payload = json.loads(LOCK.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "path": str(LOCK),
            "present": True,
            "alive": None,
            "valid": False,
            "error": str(exc),
        }
    pid = payload.get("pid")
    alive = _process_alive(int(pid)) if isinstance(pid, int) else False
    return {
        "path": str(LOCK),
        "present": True,
        "action": payload.get("action"),
        "pid": pid,
        "alive": alive,
        "valid": not alive,
    }


def preflight(
    *,
    helper: Path,
    tests: Sequence[Path],
    receipt: Path | None = None,
    require_committed: bool = True,
) -> dict[str, Any]:
    helper = helper.expanduser().resolve()
    test_paths = [path.expanduser().resolve() for path in tests]
    print("preflight: heavy-job lock", flush=True)
    lock = _lock_status()
    if not lock["valid"]:
        checks = {
            "helper_wiring_or_binding": False,
            "focused_pyflakes": False,
            "focused_pytest": False,
            "no_live_passage_job": False,
        }
        return {
            "kind": "passage_experiment_preflight",
            "helper": str(helper),
            "receipt": str(receipt.expanduser().resolve()) if receipt is not None else None,
            "tests": [str(path) for path in test_paths],
            "checks": checks,
            "guard": None,
            "lint": None,
            "pytest": None,
            "heavy_job": lock,
            "valid": False,
            "recommended_next": "follow_live_passage_job_before_preflight_or_launch",
        }

    print("preflight: helper wiring/binding", flush=True)
    guard = (
        verify_freeze_helper(receipt, helper, require_committed=require_committed)
        if receipt is not None
        else verify_helper_preflight(helper, require_committed=require_committed)
    )
    lint_files = _python_files([helper, *test_paths])
    print(f"preflight: pyflakes ({len(lint_files)} files)", flush=True)
    lint = _run([sys.executable, "-m", "pyflakes", *map(str, lint_files)]) if lint_files else {
        "argv": [],
        "exit_code": 2,
        "output": "no Python files found for focused lint",
        "valid": False,
    }
    print(f"preflight: pytest ({len(test_paths)} targets)", flush=True)
    pytest = _run([sys.executable, "-m", "pytest", *map(str, test_paths), "-q"]) if test_paths else {
        "argv": [],
        "exit_code": 0,
        "output": "no focused tests requested",
        "valid": True,
    }
    checks = {
        "helper_wiring_or_binding": bool(guard["valid"]),
        "focused_pyflakes": bool(lint["valid"]),
        "focused_pytest": bool(pytest["valid"]),
        "no_live_passage_job": bool(lock["valid"]),
    }
    valid = all(checks.values())
    return {
        "kind": "passage_experiment_preflight",
        "helper": str(helper),
        "receipt": str(receipt.expanduser().resolve()) if receipt is not None else None,
        "tests": [str(path) for path in test_paths],
        "checks": checks,
        "guard": guard,
        "lint": lint,
        "pytest": pytest,
        "heavy_job": lock,
        "valid": valid,
        "recommended_next": (
            "safe_to_freeze_or_run_according_to_passage_job_state"
            if valid
            else "fix_preflight_failures_before_freeze_or_run"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--test", dest="tests", type=Path, action="append", default=[])
    parser.add_argument("--receipt", type=Path)
    parser.add_argument(
        "--allow-uncommitted",
        action="store_true",
        help="drafting-only escape hatch; normal scientific preflight requires helper bytes committed in HEAD",
    )
    args = parser.parse_args()
    result = preflight(
        helper=args.helper,
        tests=args.tests,
        receipt=args.receipt,
        require_committed=not bool(args.allow_uncommitted),
    )
    print(json.dumps(result, sort_keys=True))
    if not result["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
