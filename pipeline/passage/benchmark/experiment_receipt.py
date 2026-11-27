"""Seal and verify the common Passage file-bound experiment contract.

Scientific scope, method, gate and interpretation remain author decisions.
This tool does not score, select models, infer dependencies or publish commits.
"""
from __future__ import annotations

import argparse
import hashlib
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


def _verify(root: Path, freeze_path: Path, *, expected_sha256: str | None = None,
            legacy: bool = False) -> dict:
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
                helper_revision=frozen.get("revision") if legacy else frozen["revision"],
                helper_sha256=frozen["bindings"]["helper_sha256"],
                scope=frozen["scope"], raw_decision=raw["decision"],
                bound_files=len(frozen["bindings"]["files"]), summary=raw.get("summary"))


def verify(root: Path, freeze_path: Path, *, expected_sha256: str | None = None) -> dict:
    return _verify(root, freeze_path, expected_sha256=expected_sha256)


_RECEIPT_FIELDS = (
    "freeze_path", "freeze_sha256", "result_path", "result_sha256",
    "helper_revision", "helper_sha256", "scope", "raw_decision", "bound_files",
)


def _case_files(root: Path, raw: dict, case_path: str | None) -> dict[str, str]:
    """Verify explicit cases[].<path field>/sha256 references, not inferred files."""
    if case_path is None:
        return {}
    cases = raw.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("case path requires a nonempty result cases list")
    files = {}
    for case in cases:
        name, digest = case[case_path], case["sha256"]
        if name in files and files[name] != digest:
            raise ValueError(f"conflicting case digest: {name}")
        files[name] = digest
    return _file_hashes(root, files)


def _checked_result(root: Path, verified: dict) -> dict:
    raw_path = _path(root, verified["result_path"])
    raw = _read(raw_path)
    if sha256_file(raw_path) != verified["result_sha256"]:
        raise ValueError("result changed after verification")
    return raw


def _parent_files(root: Path, parent_path: Path, *, case_path: str | None,
                  legacy: bool = False) -> dict:
    parent_name = _relative(root, parent_path)
    parent_sha = sha256_file(parent_path)
    parent = _read(parent_path)
    freeze = _path(root, parent["freeze_path"])
    if not _digest(parent["freeze_sha256"]):
        raise ValueError("parent must bind an exact freeze digest")
    verified = _verify(root, freeze, expected_sha256=parent["freeze_sha256"], legacy=legacy)
    frozen = _read(freeze)
    # Legacy receipts predate the standardized header. Require the original
    # freeze/result/helper digests and scope; never fabricate missing metadata.
    optional = {"helper_revision", "raw_decision", "bound_files"} if legacy else set()
    for key in _RECEIPT_FIELDS:
        if key in optional and key not in parent:
            continue
        if legacy and key == "helper_revision" and verified[key] is None:
            revision = parent[key]
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError("invalid historical helper revision")
            blob = subprocess.check_output(
                ["git", "-C", str(root), "show", f"{revision}:{frozen['helper_path']}"])
            if hashlib.sha256(blob).hexdigest() != verified["helper_sha256"]:
                raise ValueError("historical helper revision differs")
            continue
        if parent.get(key) != verified[key]:
            raise ValueError(f"parent receipt differs: {key}")
    if legacy:
        verification = parent.get("verification")
        if isinstance(verification, dict) and "bound_files" in verification:
            if verification["bound_files"] != verified["bound_files"]:
                raise ValueError("parent receipt differs: verification.bound_files")
    raw = _checked_result(root, verified)
    files = dict(frozen["bindings"]["files"])
    sources = {
        parent_name: parent_sha,
        verified["freeze_path"]: verified["freeze_sha256"],
        verified["result_path"]: verified["result_sha256"],
        frozen["helper_path"]: verified["helper_sha256"],
    }
    case_files = _case_files(root, raw, case_path)
    for name, digest in [*sources.items(), *case_files.items()]:
        if name in files and digest != files[name]:
            raise ValueError(f"cannot change inherited binding: {name}")
        files[name] = digest
    return files


def derive(root: Path, parent_path: Path | Sequence[Path], draft_path: Path, output_path: Path,
           *, case_path: str | None = None, legacy_parents: Sequence[Path] = ()) -> dict:
    """Merge verified completed parents and explicit additions without refreshing hashes."""
    root = root.resolve()
    parents = [parent_path] if isinstance(parent_path, Path) else list(parent_path)
    selected = [(p, False) for p in parents] + [(p, True) for p in legacy_parents]
    if not selected:
        raise ValueError("at least one parent receipt is required")
    names = [_relative(root, p) for p, _ in selected]
    if len(set(names)) != len(names):
        raise ValueError("duplicate parent receipt")
    files = {}
    for p, legacy in selected:
        for name, digest in _parent_files(root, p, case_path=case_path, legacy=legacy).items():
            if name in files and files[name] != digest:
                raise ValueError(f"conflicting parent binding: {name}")
            files[name] = digest
    draft = _read(draft_path)
    additions = draft.get("bindings", {"files": {}})
    if set(additions) != {"files"} or not isinstance(additions["files"], dict):
        raise ValueError("draft bindings must contain only files")
    for name, digest in additions["files"].items():
        if name in files and digest not in (None, files[name]):
            raise ValueError(f"cannot change inherited binding: {name}")
        if name not in files:
            files[name] = digest
    # Check all final bytes, including explicit additions, before writing.
    files = _file_hashes(root, files, draft=True)
    output_name = _relative(root, output_path)
    if output_name in files:
        raise ValueError("derived draft collides with input")
    _write_new(output_path, dict(draft, bindings={"files": files}))
    result = dict(kind="passage_experiment_derivation", valid=True, draft_path=output_name,
                  bound_files=len(files), parents=[
                      dict(path=name, sha256=files[name], legacy=legacy)
                      for name, (_, legacy) in zip(names, selected, strict=True)])
    if len(names) == 1:
        result.update(parent_path=names[0], parent_sha256=files[names[0]])
    return result


def record(root: Path, freeze_path: Path, expected_sha256: str, draft_path: Path,
           output_path: Path, *, copy_fields: Sequence[str] = (),
           case_path: str | None = None) -> dict:
    """Write a verified decision receipt; the author supplies interpretation."""
    root = root.resolve()
    verified = verify(root, freeze_path, expected_sha256=expected_sha256)
    raw = _checked_result(root, verified)
    case_files = _case_files(root, raw, case_path)
    draft = _read(draft_path)
    for key in ("kind", "date", "decision", "reason", "next_action"):
        if not isinstance(draft.get(key), str) or not draft[key]:
            raise ValueError(f"missing decision contract field: {key}")
    header = {key: verified[key] for key in _RECEIPT_FIELDS}
    if set(draft) & set(header):
        raise ValueError("decision draft must not supply verified receipt fields")
    payload = dict(draft, **header)
    for key in copy_fields:
        if key in payload or key in ("bindings", "freeze_sha256", "limits"):
            raise ValueError(f"cannot copy reserved or duplicate result field: {key}")
        payload[key] = raw[key]
    # Limits always describe the frozen experiment, not a later interpretation.
    limits = _read(freeze_path).get("limits")
    if "limits" in draft and draft["limits"] != limits:
        raise ValueError("decision limits differ from freeze")
    payload["limits"] = limits
    if sha256_file(freeze_path) != verified["freeze_sha256"] or sha256_file(
        _path(root, verified["result_path"])
    ) != verified["result_sha256"]:
        raise ValueError("freeze/result changed during recording")
    name = _relative(root, output_path)
    _write_new(output_path, payload)
    return dict(kind="passage_experiment_record", valid=True, receipt_path=name,
                receipt_sha256=sha256_file(output_path), verified_cases=len(case_files),
                **header)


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
    child = actions.add_parser("derive", help="derive a draft from unchanged verified parent receipts")
    child.add_argument("--parent", type=Path, action="append", default=[])
    child.add_argument("--legacy-parent", type=Path, action="append", default=[],
                       help="explicit historical receipt with exact hashes but missing standardized header fields")
    child.add_argument("--draft", type=Path, required=True)
    child.add_argument("--output", type=Path, required=True)
    child.add_argument("--case-path", help="explicit cases[].path field paired with sha256")
    close = actions.add_parser("record", help="verify a result and write an authored decision receipt")
    close.add_argument("--freeze", type=Path, required=True)
    close.add_argument("--freeze-sha256", required=True)
    close.add_argument("--draft", type=Path, required=True)
    close.add_argument("--output", type=Path, required=True)
    close.add_argument("--copy", action="append", default=[], dest="copy_fields")
    close.add_argument("--case-path", help="explicit cases[].path field paired with sha256")
    args = parser.parse_args()
    if args.action == "seal":
        result = seal(ROOT, args.draft, args.freeze, args.test)
    elif args.action == "run":
        result = run_or_verify(ROOT, args.freeze, expected_sha256=args.freeze_sha256)
    elif args.action == "derive":
        result = derive(ROOT, args.parent, args.draft, args.output, case_path=args.case_path,
                        legacy_parents=args.legacy_parent)
    elif args.action == "record":
        result = record(ROOT, args.freeze, args.freeze_sha256, args.draft, args.output,
                        copy_fields=args.copy_fields, case_path=args.case_path)
    else:
        result = verify(ROOT, args.freeze, expected_sha256=args.freeze_sha256)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
