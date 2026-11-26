"""Seal and verify the common Passage file-bound experiment contract.

Scientific scope, method, gate and interpretation remain author decisions.
This tool does not score, select models, infer dependencies or publish commits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Sequence

from pipeline.passage.benchmark.experiment_preflight import preflight
from pipeline.passage.benchmark.scientific_run import run_scientific_command
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[3]


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _relative(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _path(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError(f"expected canonical repo-relative path: {name!r}")
    path = root / name
    if _relative(root, path) != name:
        raise ValueError(f"expected canonical repo-relative path: {name!r}")
    return path


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _file_hashes(root: Path, files: dict, *, draft: bool = False) -> dict[str, str]:
    if not isinstance(files, dict) or not files:
        raise ValueError("bindings.files must name at least one explicit input")
    result = {}
    for name, expected in files.items():
        if not _digest(expected) and not (draft and expected is None):
            raise ValueError(f"invalid expected SHA256: {name}")
        actual = sha256_file(_path(root, name))
        if expected is not None and actual != expected:
            raise ValueError(f"bound input changed: {name}")
        result[name] = actual
    return result


def _check_inputs(root: Path, payload: dict) -> None:
    bindings = payload["bindings"]
    helper = _path(root, payload["helper_path"])
    if not _digest(bindings["helper_sha256"]) or sha256_file(helper) != bindings["helper_sha256"]:
        raise ValueError("bound helper changed")
    _file_hashes(root, bindings["files"])


def _write_new(path: Path, payload: dict) -> None:
    raw = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(raw)


def seal(root: Path, draft_path: Path, freeze_path: Path, tests: Sequence[Path]) -> dict:
    """Validate and write a new freeze; never replace a prior freeze or result."""
    root = root.resolve()
    draft_path = draft_path.resolve()
    freeze_path = freeze_path.resolve()
    _relative(root, draft_path)
    freeze_name = _relative(root, freeze_path)
    if freeze_path.exists():
        raise FileExistsError(f"freeze already exists: {freeze_path}")
    draft = _read(draft_path)
    for key in ("kind", "date", "scope", "target", "method", "gate", "limits"):
        if not draft.get(key):
            raise ValueError(f"missing scientific contract field: {key}")
    if "revision" in draft or "helper_sha256" in draft["bindings"]:
        raise ValueError("draft must not supply generated revision/helper digest")
    if set(draft["bindings"]) != {"files"}:
        raise ValueError("draft bindings must contain only files")
    helper = _path(root, draft["helper_path"])
    result = _path(root, draft["result_path"])
    if result.exists():
        raise FileExistsError(f"result already exists: {result}")
    if not tests:
        raise ValueError("at least one focused test file is required")
    files = dict(draft["bindings"]["files"])
    for test in tests:
        name = _relative(root, test)
        if not test.is_file() or test.suffix != ".py":
            raise ValueError(f"expected a focused Python test file: {test}")
        files.setdefault(name, None)
    if freeze_name == draft["result_path"] or {freeze_name, draft["result_path"]} & (
        set(files) | {draft["helper_path"], _relative(root, draft_path)}
    ):
        raise ValueError("freeze/result paths collide with inputs")
    # Bind expected prior-source bytes before spending time on tests.
    bindings = dict(helper_sha256=sha256_file(helper), files=_file_hashes(root, files, draft=True))
    check = preflight(helper=helper, tests=tests)
    if not check["valid"]:
        raise ValueError("preflight failed; freeze not written: " + json.dumps(check, sort_keys=True))
    revision = check["guard"]["committed_helper"]["head"]
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != head:
        raise ValueError("HEAD changed during preflight")
    payload = dict(draft, revision=revision, bindings=bindings)
    _check_inputs(root, payload)
    if result.exists():
        raise FileExistsError(f"result appeared during preflight: {result}")
    _write_new(freeze_path, payload)
    return dict(kind="passage_experiment_seal", valid=True, freeze_path=freeze_name,
                freeze_sha256=sha256_file(freeze_path), result_path=draft["result_path"],
                helper_revision=revision, helper_sha256=bindings["helper_sha256"],
                bound_files=len(bindings["files"]), preflight=check)


def verify(root: Path, freeze_path: Path, *, expected_sha256: str | None = None) -> dict:
    """Verify the exact freeze, full file bindings and raw scientific result."""
    root = root.resolve()
    freeze_path = freeze_path.resolve()
    freeze_name = _relative(root, freeze_path)
    freeze_sha = sha256_file(freeze_path)
    if expected_sha256 is not None and freeze_sha != expected_sha256:
        raise ValueError("freeze digest differs from expected")
    frozen = _read(freeze_path)
    _check_inputs(root, frozen)
    result = _path(root, frozen["result_path"])
    result_sha = sha256_file(result)
    raw = _read(result)
    if raw.get("freeze_sha256") != freeze_sha:
        raise ValueError("result freeze digest differs")
    if raw.get("bindings") != frozen["bindings"]:
        raise ValueError("result bindings differ")
    if not isinstance(raw.get("decision"), str) or not raw["decision"]:
        raise ValueError("result has no decision")
    if sha256_file(freeze_path) != freeze_sha or sha256_file(result) != result_sha:
        raise ValueError("freeze/result changed during verification")
    return dict(kind="passage_experiment_verification", valid=True,
                freeze_path=freeze_name, freeze_sha256=freeze_sha,
                result_path=frozen["result_path"], result_sha256=result_sha,
                helper_revision=frozen["revision"], helper_sha256=frozen["bindings"]["helper_sha256"],
                scope=frozen["scope"], raw_decision=raw["decision"],
                bound_files=len(frozen["bindings"]["files"]), summary=raw.get("summary"))


def run_or_verify(root: Path, freeze_path: Path, *, expected_sha256: str) -> dict:
    """Run a standard sealed module once, or strictly verify its existing result.

    Derive the command and paths from the receipt, not repeated CLI arguments.
    A partial or invalid result is an error, never permission to overwrite it.
    """
    root = root.resolve()
    freeze_path = freeze_path.resolve()
    freeze_name = _relative(root, freeze_path)
    if not _digest(expected_sha256) or sha256_file(freeze_path) != expected_sha256:
        raise ValueError("freeze digest differs from expected")
    frozen = _read(freeze_path)
    helper = _path(root, frozen["helper_path"])
    result = _path(root, frozen["result_path"])
    if not result.exists():
        parts = Path(frozen["helper_path"]).with_suffix("").parts
        if helper.suffix != ".py" or not all(p.isidentifier() for p in parts):
            raise ValueError("expected a standard Python module helper")
        _check_inputs(root, frozen)
        if sha256_file(freeze_path) != expected_sha256:
            raise ValueError("freeze changed before launch")
        run_scientific_command(
            root=root, action=freeze_path.stem.split("-freeze-")[0],
            helper=helper, receipt=freeze_path, result=result,
            command=[sys.executable, "-m", ".".join(parts), "--freeze", freeze_name],
        )
        disposition = "ran"
    else:
        disposition = "verified_existing"
    verified = verify(root, freeze_path, expected_sha256=expected_sha256)
    # Preserve compact terminal output even for large per-family summaries.
    verified.pop("summary")
    return dict(verified, disposition=disposition)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    make = actions.add_parser("seal", help="preflight and write a new LF freeze from a draft")
    make.add_argument("--draft", type=Path, required=True)
    make.add_argument("--freeze", type=Path, required=True)
    make.add_argument("--test", type=Path, action="append", required=True)
    check = actions.add_parser("verify", help="verify a completed strict file-bound result")
    check.add_argument("--freeze", type=Path, required=True)
    check.add_argument("--freeze-sha256")
    run = actions.add_parser("run", help="run a sealed --freeze module or verify its existing result")
    run.add_argument("--freeze", type=Path, required=True)
    run.add_argument("--freeze-sha256", required=True)
    args = parser.parse_args()
    if args.action == "seal":
        result = seal(ROOT, args.draft, args.freeze, args.test)
    elif args.action == "run":
        result = run_or_verify(ROOT, args.freeze, expected_sha256=args.freeze_sha256)
    else:
        result = verify(ROOT, args.freeze, expected_sha256=args.freeze_sha256)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
