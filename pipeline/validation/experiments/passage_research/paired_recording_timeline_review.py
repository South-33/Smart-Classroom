from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


@dataclass(slots=True)
class Segment:
    session_id: str
    session_dir: Path
    group_id: str
    start_epoch: float
    end_epoch: float
    fps: float
    frame_count: int
    capture_a: cv2.VideoCapture
    capture_b: cv2.VideoCapture


def _epoch(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def _open(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open saved recording video: {path}")
    return capture


def _load_segment(session_dir: Path) -> Segment:
    manifest = json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))
    videos = manifest.get("videos") or {}
    capture_a = _open(session_dir / str(videos.get("A") or "camera_a.mp4"))
    capture_b = _open(session_dir / str(videos.get("B") or "camera_b.mp4"))
    fps_a = float(capture_a.get(cv2.CAP_PROP_FPS))
    fps_b = float(capture_b.get(cv2.CAP_PROP_FPS))
    count_a = int(capture_a.get(cv2.CAP_PROP_FRAME_COUNT))
    count_b = int(capture_b.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps_a <= 0 or abs(fps_a - fps_b) > 0.01 or count_a != count_b:
        capture_a.release()
        capture_b.release()
        raise RuntimeError(
            f"unaligned saved pair {session_dir.name}: A={count_a}@{fps_a}, B={count_b}@{fps_b}"
        )
    start = _epoch(str(manifest["started_at"]))
    duration = float(manifest.get("duration_seconds") or (count_a / fps_a))
    metadata = manifest.get("metadata") or {}
    return Segment(
        session_id=session_dir.name,
        session_dir=session_dir,
        group_id=str(metadata.get("event_group_id") or session_dir.name),
        start_epoch=start,
        end_epoch=start + max(duration, count_a / fps_a),
        fps=fps_a,
        frame_count=count_a,
        capture_a=capture_a,
        capture_b=capture_b,
    )


def _read_candidate_manifest(path: Path) -> dict[str, object] | None:
    """Read an unrelated archive manifest without letting one bad file abort review."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _read(capture: cv2.VideoCapture, frame_index: int) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = capture.read()
    if not ok or frame is None:
        raise RuntimeError(f"could not decode saved frame {frame_index}")
    return frame


def _choose_segment(segments: list[Segment], at_epoch: float) -> Segment | None:
    available = [segment for segment in segments if segment.start_epoch <= at_epoch <= segment.end_epoch]
    if not available:
        return None
    # Recorder rotations may overlap. Prefer the highest cadence, then the most
    # recently started segment. This exposes the most temporal detail without
    # consulting passage outcomes.
    return max(available, key=lambda segment: (segment.fps, segment.start_epoch))


def _tile(
    frame_a: np.ndarray | None,
    frame_b: np.ndarray | None,
    *,
    at_epoch: float,
    origin_epoch: float,
    session_id: str | None,
    tile_width: int = 320,
) -> np.ndarray:
    tile_height = 180
    if frame_a is None or frame_b is None:
        pair = np.zeros((tile_height, tile_width * 2, 3), dtype=np.uint8)
    else:
        a = cv2.resize(frame_a, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
        b = cv2.resize(frame_b, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
        pair = np.concatenate((a, b), axis=1)
    cv2.rectangle(pair, (0, 0), (pair.shape[1] - 1, 29), (0, 0, 0), -1)
    wall = datetime.fromtimestamp(at_epoch).astimezone().strftime("%H:%M:%S.%f")[:-3]
    label = (
        f"A inside | B outside | +{at_epoch - origin_epoch:05.1f}s | {wall} | "
        f"{session_id or 'coverage gap'}"
    )
    cv2.putText(
        pair,
        label,
        (6, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return pair


def build_timeline_review(
    root: Path,
    target_session_ids: list[str],
    output_dir: Path,
    *,
    related_session_ids: list[str] | None = None,
    before_seconds: float = 15.0,
    after_seconds: float = 15.0,
    focus_epoch: float | None = None,
    interval_seconds: float = 0.5,
    page_seconds: float = 20.0,
    columns: int = 4,
) -> list[Path]:
    if not target_session_ids:
        raise ValueError("at least one target session is required")
    targets = [_load_segment(root / session_id) for session_id in target_session_ids]
    group_ids = {segment.group_id for segment in targets}
    if len(group_ids) != 1:
        for target in targets:
            target.capture_a.release()
            target.capture_b.release()
        raise ValueError("target sessions must belong to one recorder event group")
    group_id = next(iter(group_ids))
    loaded_by_id = {segment.session_id: segment for segment in targets}
    try:
        if focus_epoch is None:
            start = min(segment.start_epoch for segment in targets) - before_seconds
            stop = max(segment.end_epoch for segment in targets) + after_seconds
        else:
            start = float(focus_epoch) - before_seconds
            stop = float(focus_epoch) + after_seconds
        if related_session_ids is not None:
            candidates = [root / session_id for session_id in related_session_ids]
        else:
            candidates = list(root.iterdir())
        for session_dir in candidates:
            if not session_dir.is_dir() or session_dir.name in loaded_by_id:
                continue
            manifest_path = session_dir / "manifest.json"
            if not manifest_path.is_file():
                continue
            manifest = _read_candidate_manifest(manifest_path)
            if manifest is None:
                continue
            metadata = manifest.get("metadata") or {}
            if str(metadata.get("event_group_id") or session_dir.name) != group_id:
                continue
            try:
                seg_start = _epoch(str(manifest["started_at"]))
                seg_stop = seg_start + float(manifest.get("duration_seconds") or 0.0)
            except (KeyError, TypeError, ValueError):
                continue
            if seg_stop < start or seg_start > stop:
                continue
            segment = _load_segment(session_dir)
            loaded_by_id[segment.session_id] = segment

        segments = list(loaded_by_id.values())
        output_dir.mkdir(parents=True, exist_ok=True)
        times = list(np.arange(start, stop + 1e-9, interval_seconds, dtype=np.float64))
        tiles: list[np.ndarray] = []
        for at_epoch in times:
            segment = _choose_segment(segments, float(at_epoch))
            if segment is None:
                tiles.append(
                    _tile(None, None, at_epoch=float(at_epoch), origin_epoch=start, session_id=None)
                )
                continue
            local_seconds = max(0.0, float(at_epoch) - segment.start_epoch)
            frame_index = min(
                segment.frame_count - 1,
                max(0, int(round(local_seconds * segment.fps))),
            )
            tiles.append(
                _tile(
                    _read(segment.capture_a, frame_index),
                    _read(segment.capture_b, frame_index),
                    at_epoch=float(at_epoch),
                    origin_epoch=start,
                    session_id=segment.session_id,
                )
            )

        per_page = max(columns, int(math.ceil(page_seconds / interval_seconds)))
        # Keep page boundaries on whole grid rows.
        per_page = int(math.ceil(per_page / columns) * columns)
        paths: list[Path] = []
        stem = "__".join(target_session_ids)
        for page_index, offset in enumerate(range(0, len(tiles), per_page), start=1):
            page_tiles = tiles[offset : offset + per_page]
            tile_h, tile_w = page_tiles[0].shape[:2]
            rows = math.ceil(len(page_tiles) / columns)
            sheet = np.zeros((rows * tile_h, columns * tile_w, 3), dtype=np.uint8)
            for index, tile in enumerate(page_tiles):
                row, column = divmod(index, columns)
                sheet[
                    row * tile_h : (row + 1) * tile_h,
                    column * tile_w : (column + 1) * tile_w,
                ] = tile
            path = output_dir / f"{stem}_timeline_{page_index:02d}.jpg"
            if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise RuntimeError(f"could not write timeline review sheet: {path}")
            paths.append(path)
        return paths
    finally:
        for segment in loaded_by_id.values():
            segment.capture_a.release()
            segment.capture_b.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean wall-clock stitched A/B review sheets.")
    parser.add_argument("root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--target-session", action="append", required=True)
    parser.add_argument(
        "--related-session",
        action="append",
        help="Known session in the same recorder event group. Supplying these avoids a full recording-root scan.",
    )
    parser.add_argument("--before-seconds", type=float, default=15.0)
    parser.add_argument("--after-seconds", type=float, default=15.0)
    parser.add_argument(
        "--focus-utc",
        help="Optional ISO-8601 wall-clock instant. When set, review only the before/after window around this instant.",
    )
    parser.add_argument("--interval-seconds", type=float, default=0.5)
    parser.add_argument("--page-seconds", type=float, default=20.0)
    parser.add_argument("--columns", type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    focus_epoch = None if not args.focus_utc else _epoch(args.focus_utc)
    paths = build_timeline_review(
        args.root,
        list(args.target_session),
        args.output_dir,
        related_session_ids=None if args.related_session is None else list(args.related_session),
        before_seconds=args.before_seconds,
        after_seconds=args.after_seconds,
        focus_epoch=focus_epoch,
        interval_seconds=args.interval_seconds,
        page_seconds=args.page_seconds,
        columns=args.columns,
    )
    print(json.dumps({"targets": args.target_session, "pages": [str(path) for path in paths]}, indent=2))


if __name__ == "__main__":
    main()
