"""Stable source bindings for Passage validation artifacts.

Validation reports are only comparable when both their data/model inputs and
the runtime source that produced them are identical. Keep one source-manifest
implementation shared by installed replay and synthetic runtime matrices.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Mapping


ROOT = Path(__file__).resolve().parents[3]
_EXCLUDED_SOURCE_PARTS = {"test", "tests", "experiment", "output", "tmp", "data", "__pycache__"}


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


def _source_paths(roots: tuple[Path, ...]) -> set[Path]:
    paths: set[Path] = set()
    for root in roots:
        for directory, subdirs, files in os.walk(root, followlinks=False):
            # Prune generated data before walking it, not after stat'ing each file.
            subdirs[:] = [name for name in subdirs if name not in _EXCLUDED_SOURCE_PARTS]
            for name in files:
                path = Path(directory) / name
                if path.suffix in {".py", ".yaml", ".yml"} and path.is_file():
                    paths.add(path)
    return paths


def source_bindings(
    root: Path = ROOT,
    *,
    scored_runtime_only: bool = False,
) -> dict[str, str]:
    """Hash source that can change the requested Passage validation behavior."""

    smartcampus = root / "pipeline"
    if scored_runtime_only:
        roots = (root / "pipeline/passage", smartcampus / "tracking", smartcampus / "detection")
        paths = _source_paths(roots)
        shared_types = smartcampus / "runtime/types.py"
        if shared_types.is_file():
            paths.add(shared_types)
    else:
        paths = _source_paths((smartcampus,))
        paths.update(root / name for name in ("pipeline/runtime/config.json", "dev.ps1"))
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


def synthetic_cache_binding(parameters: Mapping, inputs: Mapping[str, Path | None] | None = None) -> dict:
    """Bind synthetic cache contents to their recipe, files and effective source."""
    return dict(parameters=dict(parameters), inputs=artifact_bindings(**(inputs or {})),
                sources=source_bindings(scored_runtime_only=True))


def require_cache_binding(cached: Mapping, expected: Mapping) -> None:
    """Preserve legacy evidence; require a new cache for changed or unbound inputs."""
    if not isinstance(cached, Mapping) or cached.get("binding") != expected:
        raise ValueError("Synthetic cache inputs changed or are unbound; use a new cache/output path")
