"""Locate the exact historical bytes named by a research receipt, without restoring code."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

from pipeline.passage.training.source_binding import ROOT, sha256_file


def _git(root: Path, *args: str, missing_ok: bool = False) -> bytes | None:
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)
    if result.returncode:
        if missing_ok:
            return None
        raise RuntimeError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def locate(root: Path, path: str, digest: str) -> dict:
    """Return a verified worktree or Git locator; never execute or restore it."""
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("expected a lowercase SHA-256 digest")
    name = PurePosixPath(path)
    if name.is_absolute() or ".." in name.parts or "\\" in path or ":" in path or not name.parts:
        raise ValueError("expected a repository-relative POSIX path")
    path = name.as_posix()
    target = root / path
    if target.is_file() and sha256_file(target) == digest:
        return {"path": path, "sha256": digest, "status": "worktree"}
    history = _git(root, "log", "--all", "--full-history", "--format=%H", "--", path)
    inspected = 0
    for revision in dict.fromkeys(history.decode().splitlines()):
        data = _git(root, "show", f"{revision}:{path}", missing_ok=True)
        if data is None:
            continue
        inspected += 1
        if hashlib.sha256(data).hexdigest() == digest:
            return {"path": path, "sha256": digest, "status": "git", "revision": revision,
                    "line_endings": "blob", "versions_inspected": inspected}
        # Windows checkout can have CRLF while Git stores LF. Only an exact
        # receipt digest permits this reconstruction; never accept normalization alone.
        if b"\r\n" not in data and hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest() == digest:
            return {"path": path, "sha256": digest, "status": "git", "revision": revision,
                    "line_endings": "crlf", "versions_inspected": inspected}
    return {"path": path, "sha256": digest, "status": "not_found", "versions_inspected": inspected}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--artifact", nargs=2, action="append", required=True, metavar=("PATH", "BINDING"))
    args = parser.parse_args()
    bindings = json.loads(args.receipt.read_text(encoding="utf-8-sig"))["bindings"]
    results = [locate(ROOT, path, bindings[key]) for path, key in args.artifact]
    print(json.dumps(results, indent=2))
    if any(row["status"] == "not_found" for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
