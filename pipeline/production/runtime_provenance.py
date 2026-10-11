from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable


PROVENANCE_SCHEMA_VERSION = 1
SOURCE_SUFFIXES = frozenset({".py", ".cpp", ".cu", ".yaml", ".yml"})
EXCLUDED_SOURCE_DIRS = frozenset(
    {"__pycache__", "output", "data", "experiment", "test", "tests"}
)


@dataclass(frozen=True, slots=True)
class ArtifactSpec:
    name: str
    path: str | Path | None
    required: bool = True


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _canonical_digest(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _display_path(path: Path, *, repo_root: Path | None) -> str:
    resolved = path.expanduser().resolve()
    if repo_root is not None:
        try:
            return resolved.relative_to(repo_root.expanduser().resolve()).as_posix()
        except ValueError:
            pass
    return resolved.as_posix()


def build_source_manifest(
    *,
    source_root: Path,
    repo_root: Path | None = None,
    extra_files: Iterable[Path] = (),
) -> dict[str, object]:
    root = source_root.expanduser().resolve()
    candidates: dict[str, Path] = {}
    unreadable: list[str] = []
    if root.is_dir():
        # Prune volatile runtime trees before descending into them. Recorder
        # retention can delete recording/data directories while provenance is
        # captured; walking excluded directories first made that cleanup race
        # able to abort an otherwise valid capacity run.
        for directory, dirnames, filenames in os.walk(
            root,
            topdown=True,
            onerror=lambda error: unreadable.append(
                _display_path(Path(error.filename or root), repo_root=repo_root)
            ),
        ):
            dirnames[:] = [
                name for name in dirnames if name not in EXCLUDED_SOURCE_DIRS
            ]
            parent = Path(directory)
            for filename in filenames:
                path = parent / filename
                if path.suffix.lower() not in SOURCE_SUFFIXES:
                    continue
                candidates[_display_path(path, repo_root=repo_root)] = path
    for path in extra_files:
        resolved = path.expanduser().resolve()
        candidates[_display_path(resolved, repo_root=repo_root)] = resolved

    files: list[dict[str, object]] = []
    for display_path, path in sorted(candidates.items()):
        digest = _sha256(path)
        files.append(
            {
                "path": display_path,
                "bytes": _file_size(path),
                "sha256": digest,
                "status": "ok" if digest is not None else "missing",
            }
        )

    missing = unreadable + [str(entry["path"]) for entry in files if entry["status"] != "ok"]
    digest_payload = [
        {
            "path": entry["path"],
            "bytes": entry["bytes"],
            "sha256": entry["sha256"],
            "status": entry["status"],
        }
        for entry in files
    ]
    return {
        "root": _display_path(root, repo_root=repo_root),
        "file_count": len(files),
        "complete": root.is_dir() and not missing and bool(files),
        "missing": missing,
        "digest_sha256": _canonical_digest(digest_payload),
        "files": files,
    }


def build_artifact_manifest(
    specs: Iterable[ArtifactSpec],
    *,
    repo_root: Path | None = None,
) -> dict[str, object]:
    files: list[dict[str, object]] = []
    for spec in sorted(specs, key=lambda item: item.name):
        if spec.path is None:
            files.append(
                {
                    "name": spec.name,
                    "path": None,
                    "required": bool(spec.required),
                    "bytes": None,
                    "sha256": None,
                    "status": "missing" if spec.required else "not_configured",
                }
            )
            continue
        path = Path(spec.path).expanduser().resolve()
        digest = _sha256(path)
        files.append(
            {
                "name": spec.name,
                "path": _display_path(path, repo_root=repo_root),
                "required": bool(spec.required),
                "bytes": _file_size(path),
                "sha256": digest,
                "status": "ok" if digest is not None else "missing",
            }
        )

    missing_required = [
        str(entry["name"])
        for entry in files
        if entry["required"] is True and entry["status"] != "ok"
    ]
    digest_payload = [
        {
            "name": entry["name"],
            "required": entry["required"],
            "bytes": entry["bytes"],
            "sha256": entry["sha256"],
            "status": entry["status"],
        }
        for entry in files
    ]
    return {
        "file_count": len(files),
        "complete": not missing_required,
        "missing_required": missing_required,
        "digest_sha256": _canonical_digest(digest_payload),
        "files": files,
    }


def build_runtime_provenance(
    *,
    source_root: Path,
    artifacts: Iterable[ArtifactSpec],
    repo_root: Path | None = None,
    extra_source_files: Iterable[Path] = (),
) -> dict[str, object]:
    source = build_source_manifest(
        source_root=source_root,
        repo_root=repo_root,
        extra_files=extra_source_files,
    )
    artifact_manifest = build_artifact_manifest(artifacts, repo_root=repo_root)
    complete = bool(source["complete"] and artifact_manifest["complete"])
    combined_payload = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "source_digest_sha256": source["digest_sha256"],
        "artifact_digest_sha256": artifact_manifest["digest_sha256"],
        "complete": complete,
    }
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "complete": complete,
        "combined_digest_sha256": _canonical_digest(combined_payload),
        "source": source,
        "artifacts": artifact_manifest,
    }


def compare_runtime_provenance(
    left: object,
    right: object,
    *,
    intentional_difference: str | None = None,
) -> dict[str, object]:
    if not isinstance(left, dict) or not isinstance(right, dict):
        return {
            "status": "unsupported",
            "equivalent": False,
            "comparison_supported": False,
            "reason": "runtime provenance is missing",
            "differences": ["runtime_provenance"],
        }
    if left.get("complete") is not True or right.get("complete") is not True:
        return {
            "status": "unsupported",
            "equivalent": False,
            "comparison_supported": False,
            "reason": "runtime provenance is incomplete",
            "differences": ["runtime_provenance_incomplete"],
        }

    left_digest = left.get("combined_digest_sha256")
    right_digest = right.get("combined_digest_sha256")
    if (
        isinstance(left_digest, str)
        and left_digest
        and left_digest == right_digest
    ):
        return {
            "status": "equivalent",
            "equivalent": True,
            "comparison_supported": True,
            "reason": None,
            "differences": [],
        }

    differences: list[str] = []
    for section in ("source", "artifacts"):
        left_section = left.get(section)
        right_section = right.get(section)
        left_section_digest = (
            left_section.get("digest_sha256") if isinstance(left_section, dict) else None
        )
        right_section_digest = (
            right_section.get("digest_sha256") if isinstance(right_section, dict) else None
        )
        if left_section_digest != right_section_digest:
            differences.append(section)

    if intentional_difference:
        return {
            "status": "different_as_declared",
            "equivalent": False,
            "comparison_supported": True,
            "reason": str(intentional_difference),
            "differences": differences or ["combined_digest_sha256"],
        }
    return {
        "status": "different",
        "equivalent": False,
        "comparison_supported": False,
        "reason": "runtime source or artifact bytes differ",
        "differences": differences or ["combined_digest_sha256"],
    }
