"""Fail-closed integrity checks for frozen passage research plans.

Frozen plans are evidence, so a typo in a recorded digest must never be fixed by
silently rewriting the plan.  A correction is a separate hash-bound receipt
that may replace exactly one ``frozen_implementation.<name>.sha256`` value.
Candidate code, paths, semantics, and any other frozen digest remain immutable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_object(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _correction_target(
    *,
    plan: Mapping[str, Any],
    plan_path: Path,
    correction_path: Path,
) -> tuple[str, str]:
    correction = _load_object(correction_path)
    if str(correction.get("mode") or "") != "frozen_plan_sha256_correction":
        raise RuntimeError("unsupported frozen-plan correction mode")

    original = correction.get("original_plan")
    if not isinstance(original, Mapping):
        raise RuntimeError("correction does not bind an original plan")
    expected_plan_sha = str(original.get("sha256") or "").lower()
    actual_plan_sha = file_sha256(plan_path)
    if expected_plan_sha != actual_plan_sha:
        raise RuntimeError(
            f"correction binds a different plan: expected {expected_plan_sha}, got {actual_plan_sha}"
        )

    invariants = correction.get("invariants")
    if not isinstance(invariants, Mapping):
        raise RuntimeError("correction has no invariant declaration")
    if bool(invariants.get("candidate_semantics_changed")):
        raise RuntimeError("a digest correction cannot change candidate semantics")
    if bool(invariants.get("candidate_source_changed_after_plan_freeze")):
        raise RuntimeError("a digest correction cannot authorize changed candidate source")
    if bool(invariants.get("candidate_output_opened_before_correction")):
        raise RuntimeError("a digest correction is invalid after candidate output was opened")
    if not bool(invariants.get("original_plan_left_unchanged")):
        raise RuntimeError("the original frozen plan must remain unchanged")

    item = correction.get("correction")
    if not isinstance(item, Mapping):
        raise RuntimeError("correction receipt has no correction entry")
    json_path = str(item.get("json_path") or "")
    prefix = "frozen_implementation."
    suffix = ".sha256"
    if not json_path.startswith(prefix) or not json_path.endswith(suffix):
        raise RuntimeError("correction may target only a frozen implementation SHA field")
    key = json_path[len(prefix) : -len(suffix)]
    if not key or "." in key:
        raise RuntimeError("correction must target exactly one frozen implementation entry")

    frozen = plan.get("frozen_implementation")
    if not isinstance(frozen, Mapping) or not isinstance(frozen.get(key), Mapping):
        raise RuntimeError(f"correction target does not exist in frozen plan: {key}")
    spec = frozen[key]
    recorded = str(spec.get("sha256") or "").lower()
    corrected_from = str(item.get("recorded_sha256") or "").lower()
    corrected_to = str(item.get("corrected_sha256") or "").lower()
    if recorded != corrected_from:
        raise RuntimeError("correction does not match the digest recorded in the original plan")
    if not corrected_to or corrected_to == recorded:
        raise RuntimeError("correction must supply a different non-empty SHA256")
    if str(item.get("path") or "") != str(spec.get("path") or ""):
        raise RuntimeError("correction may not change the frozen implementation path")
    return key, corrected_to


def verify_frozen_implementation(
    *,
    plan_path: Path,
    repo_root: Path,
    correction_path: Path | None = None,
) -> dict[str, Any]:
    """Verify all frozen implementation files, allowing one explicit SHA correction."""

    plan = _load_object(plan_path)
    frozen = plan.get("frozen_implementation")
    if not isinstance(frozen, Mapping) or not frozen:
        raise RuntimeError("plan has no frozen implementation boundary")

    correction_key: str | None = None
    correction_sha: str | None = None
    if correction_path is not None:
        correction_key, correction_sha = _correction_target(
            plan=plan,
            plan_path=plan_path,
            correction_path=correction_path,
        )

    checks: list[dict[str, Any]] = []
    for key, raw_spec in frozen.items():
        if not isinstance(raw_spec, Mapping):
            raise RuntimeError(f"invalid frozen implementation entry: {key}")
        relative = str(raw_spec.get("path") or "")
        expected = str(raw_spec.get("sha256") or "").lower()
        if not relative or not expected:
            raise RuntimeError(f"frozen implementation entry lacks path/SHA: {key}")
        if key == correction_key:
            expected = str(correction_sha)
        path = Path(relative)
        if not path.is_absolute():
            path = repo_root / path
        if not path.is_file():
            raise RuntimeError(f"frozen implementation file is missing: {path}")
        actual = file_sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"frozen implementation SHA changed for {key}: expected {expected}, got {actual}: {path}"
            )
        checks.append(
            {
                "key": str(key),
                "path": relative,
                "sha256": actual,
                "corrected_digest": key == correction_key,
            }
        )

    return {
        "schema_version": 1,
        "mode": "frozen_plan_integrity_verification",
        "plan": {"path": str(plan_path), "sha256": file_sha256(plan_path)},
        "correction": (
            None
            if correction_path is None
            else {"path": str(correction_path), "sha256": file_sha256(correction_path)}
        ),
        "verified": True,
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--correction", type=Path)
    args = parser.parse_args()
    result = verify_frozen_implementation(
        plan_path=args.plan,
        repo_root=args.repo_root,
        correction_path=args.correction,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
