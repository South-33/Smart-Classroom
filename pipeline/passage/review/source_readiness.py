"""Cheap, prediction-blind availability check before an independent review.

This is a point-in-time check, not a source hash, retention guarantee, or
truth qualification. The normal save still verifies original video bytes.
Uses only the standard library so the check can run on the recorder without
loading perception libraries or changing the deployed files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


SESSION = re.compile(r"\d{8}_\d{6}_[0-9a-fA-F]{8}")
VIDEO_NAMES = {
    "inside": ("camera_a.mp4", "cam_A.mp4"),
    "outside": ("camera_b.mp4", "cam_B.mp4"),
}


def present(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def sidecar(session: Path, name: object) -> bool:
    return (isinstance(name, str) and bool(name)
            and name not in {".", ".."} and "/" not in name and "\\" not in name
            and present(session / name))


def check(root: Path, session_id: str) -> dict:
    if not SESSION.fullmatch(session_id):
        raise ValueError("invalid recording session ID")
    session = root / session_id
    videos = {role: any(present(session / name) for name in names)
              for role, names in VIDEO_NAMES.items()}
    manifest = None
    try:
        if present(session / "manifest.json"):
            candidate = json.loads((session / "manifest.json").read_bytes())
            if isinstance(candidate, dict):
                manifest = candidate
    except (OSError, ValueError):
        pass
    timing = manifest.get("timing") if manifest is not None else None
    complete = manifest is not None and manifest.get("state") == "complete"
    samples = manifest is not None and sidecar(session, manifest.get("samples_file"))
    clock = isinstance(timing, dict) and sidecar(session, timing.get("index_file") or "timing.jsonl")
    extent = manifest.get("paired_samples") if manifest is not None else None
    valid_extent = type(extent) is int and extent > 0
    checks = dict(inside_video=videos["inside"], outside_video=videos["outside"],
                  manifest=manifest is not None, finalized=complete,
                  samples=samples, source_clock=clock, paired_extent=valid_extent)
    missing = [k for k, v in checks.items() if not v]
    return dict(session_id=session_id, ready=not missing, checks=checks,
                missing=missing)


def batch(root: Path, sessions: list[str]) -> dict:
    if not sessions or len(sessions) != len(set(sessions)):
        raise ValueError("supply distinct recording session IDs")
    if not root.is_dir():
        raise FileNotFoundError("recording archive root unavailable")
    rows = [check(root, session_id) for session_id in sessions]
    return dict(kind="passage_source_readiness", sessions=rows,
                ready_count=sum(row["ready"] for row in rows),
                limits="Point-in-time nonempty file and manifest checks only; normal save verifies source bytes and observations. No review, prediction, cadence, or truth qualification.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--session", action="append", required=True)
    args = parser.parse_args()
    print(json.dumps(batch(args.root, args.session), indent=2))


if __name__ == "__main__":
    main()
