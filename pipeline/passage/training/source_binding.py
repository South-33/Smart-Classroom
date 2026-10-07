"""Stable source bindings for Passage validation artifacts.

Validation reports are only comparable when both their data/model inputs and
the runtime source that produced them are identical. Keep one source-manifest
implementation shared by installed replay and synthetic runtime matrices.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[3]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_binding(path: Path | None) -> dict[str, str] | None:
    """Bind one optional artifact to the exact bytes used by a run."""

    if path is None:
        return None
    target = path.expanduser().resolve()
    return {"path": str(path), "sha256": sha256_file(target)}


def artifact_bindings(**paths: Path | None) -> dict[str, dict[str, str] | None]:
    """Bind a named set of optional model/data artifacts."""

    return {name: artifact_binding(path) for name, path in paths.items()}


def require_stable_artifact_bindings(
    expected: Mapping[str, Mapping[str, str] | None],
) -> None:
    """Fail rather than stamp a report whose bound artifacts changed mid-run."""

    for name, binding in expected.items():
        if binding is None:
            continue
        target = Path(binding["path"]).expanduser().resolve()
        if not target.is_file() or sha256_file(target) != binding["sha256"]:
            raise RuntimeError(
                "Passage validation artifact changed while validation was running; "
                f"discarding mixed-artifact result: {name}"
            )


def source_bindings(
    root: Path = ROOT,
    *,
    scored_runtime_only: bool = False,
) -> dict[str, str]:
    """Hash source that can change the requested Passage validation behavior."""

    smartcampus = root / "pipeline/production"
    if scored_runtime_only:
        roots = (root / "pipeline/passage", smartcampus / "tracking", smartcampus / "detection")
        paths = {
            path
            for source_root in roots
            if source_root.exists()
            for path in source_root.rglob("*")
            if path.is_file()
            and path.suffix in {".py", ".yaml", ".yml"}
            and not set(path.relative_to(source_root).parts) & {"test", "tests", "experiment", "output", "tmp", "data", "__pycache__"}
        }
        shared_types = smartcampus / "types.py"
        if shared_types.is_file():
            paths.add(shared_types)
    else:
        paths = {
            path
            for source_root in (smartcampus, root / "pipeline/passage")
            for path in source_root.rglob("*")
            if path.is_file()
            and path.suffix in {".py", ".yaml", ".yml"}
            and not set(path.relative_to(source_root).parts) & {"test", "tests", "experiment", "output", "tmp", "data", "__pycache__"}
        }
        paths.update(root / name for name in ("pipeline/production/config.json", "dev.ps1"))
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(paths | {
            path for path in (root / "pipeline/passage/training/scenes").glob("*/scene.json")
            if path.is_file()
        })
    }


def require_stable_source_binding(
    expected: Mapping[str, str],
    *,
    root: Path = ROOT,
    scored_runtime_only: bool = False,
) -> None:
    """Fail rather than stamp a mixed-source validation report."""

    actual = source_bindings(root, scored_runtime_only=scored_runtime_only)
    if dict(expected) != actual:
        expected_keys = set(expected)
        actual_keys = set(actual)
        added = sorted(actual_keys - expected_keys)
        removed = sorted(expected_keys - actual_keys)
        changed = sorted(
            key
            for key in expected_keys & actual_keys
            if expected[key] != actual[key]
        )
        details: list[str] = []
        if changed:
            details.append("changed=" + ", ".join(changed[:8]))
        if added:
            details.append("added=" + ", ".join(added[:8]))
        if removed:
            details.append("removed=" + ", ".join(removed[:8]))
        raise RuntimeError(
            "Passage runtime source changed while validation was running; "
            "discarding the mixed-source result and requiring a clean rerun"
            + (": " + "; ".join(details) if details else "")
        )


def binding_sidecar_path(report_path: Path) -> Path:
    return report_path.with_suffix(report_path.suffix + ".binding.json")


def load_bound_report(
    report_path: Path,
    binding: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Load a cached JSON report only when its exact binding still matches."""

    sidecar = binding_sidecar_path(report_path)
    if not report_path.exists() or not sidecar.exists():
        return None
    try:
        stored = json.loads(sidecar.read_text(encoding="utf-8"))
        if stored != binding:
            return None
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def write_binding_sidecar(report_path: Path, binding: Mapping[str, Any]) -> None:
    path = binding_sidecar_path(report_path)
    path.write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8")
