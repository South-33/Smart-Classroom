"""Cheap, prediction-blind availability check before an independent review.

This is a point-in-time check, not a source hash, retention guarantee, or
truth qualification. The normal save still verifies original video bytes.
Uses only the standard library so the check can run on the recorder without
loading perception libraries or changing the deployed files.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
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


def geometry_sample(root: Path, row: dict) -> dict:
    """Read raw video frames only, never model observations or activity metadata."""
    import cv2

    sid = row["session_id"]
    if not row["ready"]:
        return dict(session_id=sid, sampled=False, missing=row["missing"])
    folder = root / sid
    manifest = (folder / "manifest.json").read_bytes()
    extent = json.loads(manifest)["paired_samples"]
    paths = [next(folder / name for name in VIDEO_NAMES[role] if present(folder / name))
             for role in ("outside", "inside")]

    def fingerprint(path):
        stat = path.stat()
        return dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)

    source = [fingerprint(path) for path in paths]
    frames = sorted({0, extent // 2, max(0, extent - 2)})
    if len(frames) != 3:
        raise ValueError("too few distinct geometry sample positions")
    captures = []
    try:
        for path in paths:
            capture = cv2.VideoCapture(str(path))
            captures.append(capture)
            if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != extent:
                raise ValueError("paired video extent differs from manifest")
        pairs = []
        for index in frames:
            images = []
            for capture in captures:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError("source frame seek failed")
                ok, image = capture.read()
                if not ok or capture.get(cv2.CAP_PROP_POS_FRAMES) != index + 1:
                    raise ValueError("exact source frame read failed")
                images.append(cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA))
            pair = cv2.copyMakeBorder(cv2.hconcat(images), 24, 0, 0, 0,
                                      cv2.BORDER_CONSTANT, value=(0, 0, 0))
            cv2.putText(pair, f"F{index}  outside / inside", (6, 17),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
            pairs.append(pair)
        ok, encoded = cv2.imencode(".jpg", cv2.vconcat(pairs), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("geometry sheet encode failed")
    finally:
        for capture in captures:
            capture.release()
    if source != [fingerprint(path) for path in paths] or manifest != (folder / "manifest.json").read_bytes():
        raise ValueError("source changed during sample extraction")
    data = encoded.tobytes()
    return dict(session_id=sid, sampled=True, source_frames=extent, sample_frames=frames,
                manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                source_stats=dict(zip(("outside", "inside"), source, strict=True)),
                sheet_sha256=hashlib.sha256(data).hexdigest(), sheet_bytes=len(data),
                sheet_base64=base64.b64encode(data).decode("ascii"))


def geometry_batch(root: Path, sessions: list[str]) -> dict:
    import cv2

    cv2.setNumThreads(1)
    ready = batch(root, sessions)
    rows = []
    for row in ready["sessions"]:
        try:
            rows.append(geometry_sample(root, row))
        except (OSError, ValueError, StopIteration, cv2.error) as exc:
            rows.append(dict(session_id=row["session_id"], sampled=False,
                             reason=type(exc).__name__, detail=str(exc)))
    return dict(kind="passage_geometry_samples", sessions=rows,
                sampled_count=sum(row["sampled"] for row in rows),
                limits="Three raw paired source-index samples only. Source stats are not video digests. No full-span truth, cadence or attendance qualification; inspect all usable intervals independently.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--session", action="append", required=True)
    parser.add_argument("--geometry", action="store_true")
    args = parser.parse_args()
    print(json.dumps((geometry_batch if args.geometry else batch)(args.root, args.session), indent=2))


if __name__ == "__main__":
    main()
