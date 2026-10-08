"""Verify the exact source payload recorded by the last full Jetson deploy.

The Jetson is a runtime target, not a byte-for-byte developer checkout. The
normal sync intentionally omits Windows tooling, tests, hosted UI trees, model
sources, and device-local state. Raw ``git status`` therefore cannot be the
deployment-alignment contract.

The full deploy records the exact files it actually sent, their sizes and
SHA-256 hashes, plus the source commit. This checker verifies those bytes in
place. Selective or ad-hoc syncs invalidate the receipt so a partial update can
never masquerade as a fully aligned production deployment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any, Mapping


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT_DIR / "jetson" / "deploy" / "output" / "source_manifest.json"
MANIFEST_KIND = "smartcampus_jetson_source_payload"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    value = result.stdout.strip()
    return value or None


def load_manifest(path: Path) -> Mapping[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, Mapping):
        raise ValueError("deployment source manifest must be an object")
    if int(payload.get("schema_version", 0)) != 1:
        raise ValueError("unsupported deployment source manifest schema")
    if str(payload.get("kind") or "") != MANIFEST_KIND:
        raise ValueError("unexpected deployment source manifest kind")
    return payload


def _safe_payload_path(root: Path, raw_path: object) -> tuple[str, Path]:
    relative_text = str(raw_path or "").replace("\\", "/").strip()
    relative = PurePosixPath(relative_text)
    if (
        not relative_text
        or relative.is_absolute()
        or ".." in relative.parts
        or relative_text.startswith("/")
    ):
        raise ValueError(f"unsafe deployment payload path: {relative_text!r}")
    resolved_root = root.resolve()
    resolved = (resolved_root / Path(*relative.parts)).resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ValueError(f"deployment payload path escapes project root: {relative_text!r}")
    return relative.as_posix(), resolved


def verify_alignment(
    manifest_path: Path = DEFAULT_MANIFEST,
    *,
    root: Path = ROOT_DIR,
    expected_commit: str | None = None,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    root = Path(root)
    payload = load_manifest(manifest_path)
    source_commit = str(payload.get("source_commit") or "").strip().lower()
    workspace_dirty = bool(payload.get("workspace_dirty", False))
    expected = None if expected_commit is None else str(expected_commit).strip().lower()
    issues: list[str] = []
    if len(source_commit) != 40 or any(ch not in "0123456789abcdef" for ch in source_commit):
        issues.append("manifest source_commit is not a full Git commit SHA")
    if expected and source_commit != expected:
        issues.append(f"manifest commit {source_commit or '<missing>'} != expected {expected}")

    raw_files = payload.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError("deployment source manifest has no payload files")

    seen: set[str] = set()
    verified = 0
    expected_bytes = 0
    for row in raw_files:
        if not isinstance(row, Mapping):
            raise ValueError("deployment source manifest file entry must be an object")
        relative, file_path = _safe_payload_path(root, row.get("path"))
        if relative in seen:
            raise ValueError(f"duplicate deployment payload path: {relative}")
        seen.add(relative)
        try:
            size = int(row.get("bytes", -1))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid byte count for deployment payload: {relative}") from exc
        expected_hash = str(row.get("sha256") or "").strip().lower()
        if size < 0 or len(expected_hash) != 64 or any(
            ch not in "0123456789abcdef" for ch in expected_hash
        ):
            raise ValueError(f"invalid deployment payload metadata: {relative}")
        expected_bytes += size
        if not file_path.is_file():
            issues.append(f"missing deployed file: {relative}")
            continue
        observed_size = file_path.stat().st_size
        if observed_size != size:
            issues.append(
                f"size mismatch: {relative} expected={size} observed={observed_size}"
            )
            continue
        observed_hash = _sha256(file_path)
        if observed_hash != expected_hash:
            issues.append(f"hash mismatch: {relative}")
            continue
        verified += 1

    recorded_count = payload.get("file_count")
    if recorded_count is not None and int(recorded_count) != len(raw_files):
        issues.append(
            f"manifest file_count={recorded_count} but contains {len(raw_files)} entries"
        )

    git_head = _git_value(root, "rev-parse", "HEAD")
    git_origin = _git_value(root, "rev-parse", "origin/main")
    return {
        "passed": not issues,
        "manifest": str(manifest_path),
        "source_commit": source_commit,
        "workspace_dirty": workspace_dirty,
        "expected_commit": expected,
        "files_expected": len(raw_files),
        "files_verified": verified,
        "bytes_expected": expected_bytes,
        "issues": issues,
        # Git metadata is deliberately diagnostic only. Normal production sync
        # omits platform-specific tracked files and does not need to copy .git.
        "git_metadata": {
            "head": git_head,
            "origin_main": git_origin,
            "authoritative": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--expected-commit")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    try:
        result = verify_alignment(
            args.manifest,
            expected_commit=args.expected_commit,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        if args.json:
            print(json.dumps({"passed": False, "error": str(exc)}, sort_keys=True))
        else:
            print(f"Deployment alignment: FAIL ({exc})")
        raise SystemExit(1) from exc

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        short = result["source_commit"][:12]
        source_state = "working-tree bytes" if result["workspace_dirty"] else "commit bytes"
        if result["passed"]:
            print(
                "Deployment alignment: PASS "
                f"({source_state}; commit {short}; "
                f"{result['files_verified']}/{result['files_expected']} files)"
            )
        else:
            print(
                "Deployment alignment: FAIL "
                f"({source_state}; commit {short}; "
                f"{result['files_verified']}/{result['files_expected']} files)"
            )
            for issue in result["issues"]:
                print(f"- {issue}")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
