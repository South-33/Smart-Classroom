"""Fast coarse-to-fine video investigation for coding agents.

This is intentionally small. It turns long recordings into temporal windows and
bounded synchronized storyboards so an agent can inspect only the useful moments.
Domain validation code decides whether model metadata is legal for a given task.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
if str(_PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_SRC))

from smartcampus.runtime.recording_sidecars import open_jsonl_text

VIDEO_NAMES = ("camera_a.mp4", "camera_b.mp4")
DEFAULT_SIGNALS = ("pose", "event", "id", "track")


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _samples_path(session: Path) -> Path:
    manifest_path = session / "manifest.json"
    if manifest_path.is_file():
        try:
            name = str(_json(manifest_path).get("samples_file") or "samples.jsonl").strip()
        except (OSError, ValueError, TypeError):
            name = "samples.jsonl"
        if name and Path(name).name == name:
            return session / name
    return session / "samples.jsonl"


def _probe(path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"could not open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if fps <= 0 or count <= 0:
        raise RuntimeError(f"invalid video metadata: {path}")
    return {
        "path": str(path.resolve()),
        "fps": round(fps, 6),
        "frame_count": count,
        "duration_seconds": round(count / fps, 6),
        "width": width,
        "height": height,
        "bytes": path.stat().st_size,
    }


def _session_videos(session: Path) -> list[tuple[str, Path]]:
    videos: list[tuple[str, Path]] = []
    aliases = (("A / INSIDE", "camera_a.mp4"), ("B / OUTSIDE", "camera_b.mp4"))
    for label, name in aliases:
        path = session / name
        if path.is_file():
            videos.append((label, path))
    if not videos:
        for path in sorted(session.glob("*.mp4")):
            videos.append((path.stem, path))
    if not videos:
        raise FileNotFoundError(f"no video files in {session}")
    return videos


def catalog(
    root: Path,
    *,
    mode: str = "discovery",
    interesting_only: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Fast many-recording inventory; discovery mode uses compact manifests only."""
    if mode not in {"discovery", "blind"}:
        raise ValueError("mode must be discovery or blind")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    root = root.resolve()
    sessions: list[dict[str, Any]] = []
    for session in sorted(path for path in root.iterdir() if path.is_dir()):
        manifest_path = session / "manifest.json"
        samples_path = _samples_path(session)
        summary: Mapping[str, Any] = {}
        duration = None
        if mode == "discovery" and manifest_path.is_file():
            try:
                manifest = _json(manifest_path)
                summary = manifest.get("review_summary") or {}
                duration = manifest.get("duration_seconds")
            except (OSError, ValueError, TypeError):
                summary = {}
        in_clip_events = [
            event for event in summary.get("passage_events", [])
            if isinstance(event, Mapping)
            and isinstance(event.get("at_seconds"), (int, float))
            and float(event["at_seconds"]) >= -2.0
            and (duration is None or float(event["at_seconds"]) <= float(duration) + 2.0)
        ]
        sessions.append({
            "session_id": session.name,
            "path": str(session),
            "has_manifest": manifest_path.is_file(),
            "has_samples": samples_path.is_file(),
            "has_people": bool(summary.get("has_people")),
            "peak_people": int(summary.get("peak_people") or 0),
            "known_labels": list(summary.get("known_labels") or []),
            "known_count": int(summary.get("known_count") or 0),
            "passage_event_count": len(in_clip_events),
            "first_person_at_seconds": summary.get("first_person_at_seconds"),
            "last_person_at_seconds": summary.get("last_person_at_seconds"),
        })
    sessions.sort(key=lambda row: (
        -int(row["passage_event_count"]),
        -int(bool(row["known_count"])),
        -int(bool(row["has_people"])),
        str(row["session_id"]),
    ))
    total_sessions = len(sessions)
    if interesting_only:
        if mode == "blind":
            raise ValueError("--interesting-only requires discovery metadata")
        sessions = [row for row in sessions if row["passage_event_count"] or row["known_count"] or row["has_people"]]
    if limit is not None:
        sessions = sessions[:limit]
    return {
        "schema_version": 1,
        "purpose": "fast recording catalog from compact metadata",
        "root": str(root),
        "mode": mode,
        "metadata_policy": "manifest_review_summary_opened" if mode == "discovery" else "candidate_output_metadata_not_opened",
        "summary": {
            "total_session_count": total_sessions,
            "returned_session_count": len(sessions),
            "session_count": len(sessions),
            "sessions_with_people": sum(bool(row["has_people"]) for row in sessions),
            "sessions_with_in_clip_passage_events": sum(bool(row["passage_event_count"]) for row in sessions),
        },
        "sessions": sessions,
    }


@dataclass(frozen=True)
class Cue:
    time_seconds: float
    reason: str
    priority: int
    detail: str = ""


def _accepted_labels(tracks: Sequence[Mapping[str, Any]]) -> set[str]:
    labels: set[str] = set()
    for track in tracks:
        for key in ("decision_label", "passage_identity", "appearance_identity"):
            value = track.get(key)
            if isinstance(value, str) and value.strip():
                labels.add(value.strip())
    return labels


def _track_ids(tracks: Sequence[Mapping[str, Any]]) -> set[int]:
    return {int(track["track_id"]) for track in tracks if isinstance(track.get("track_id"), int)}


def _pose_ids(tracks: Sequence[Mapping[str, Any]]) -> set[int]:
    return {int(track["track_id"]) for track in tracks if isinstance(track.get("track_id"), int) and track.get("pose_keypoints")}


def _sample_time(row: Mapping[str, Any], first_ns: int) -> float:
    ns = row.get("recorded_at_monotonic_ns")
    if not isinstance(ns, int):
        raise RuntimeError("samples.jsonl row missing recorded_at_monotonic_ns")
    return max(0.0, (ns - first_ns) / 1e9)


def plan_from_samples(
    samples_path: Path,
    *,
    signals: Sequence[str] = DEFAULT_SIGNALS,
    context_seconds: float = 2.0,
    merge_gap_seconds: float = 2.0,
    max_window_seconds: float = 12.0,
    max_windows: int = 8,
) -> dict[str, Any]:
    """Stream samples once and return high-value temporal windows.

    This is for development/discovery metadata. Do not use it on a blind holdout
    whose candidate/model output is required to remain unopened.
    """
    allowed = {"pose", "event", "id", "track"}
    wanted = set(signals)
    unknown = wanted - allowed
    if unknown:
        raise ValueError(f"unknown signals: {sorted(unknown)}")
    if min(context_seconds, merge_gap_seconds, max_window_seconds) <= 0 or max_windows <= 0:
        raise ValueError("invalid temporal planning parameters")

    cues: list[Cue] = []
    first_ns: int | None = None
    first_ms: float | None = None
    previous_tracks = {"A": set(), "B": set()}
    previous_pose = {"A": set(), "B": set()}
    previous_labels: set[str] = set()
    seen_event_revision: dict[str, int] = {}
    sample_count = 0
    last_time = 0.0

    with open_jsonl_text(samples_path) as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            ns = row.get("recorded_at_monotonic_ns")
            if not isinstance(ns, int):
                continue
            if first_ns is None:
                first_ns = ns
                first_ms = ns / 1e6
            t = _sample_time(row, first_ns)
            last_time = t
            sample_count += 1
            tracks_root = row.get("tracks") or {}
            all_tracks: list[Mapping[str, Any]] = []
            for side in ("A", "B"):
                side_tracks = ((tracks_root.get(side) or {}).get("tracks") or []) if isinstance(tracks_root, Mapping) else []
                side_tracks = [track for track in side_tracks if isinstance(track, Mapping)]
                all_tracks.extend(side_tracks)
                ids = _track_ids(side_tracks)
                pose = _pose_ids(side_tracks)
                if "pose" in wanted and pose != previous_pose[side]:
                    added, removed = pose - previous_pose[side], previous_pose[side] - pose
                    if added:
                        cues.append(Cue(t, f"pose:{side}:appeared", 90 if side == "A" else 75, f"tracks={sorted(added)}"))
                    if removed:
                        cues.append(Cue(t, f"pose:{side}:ended", 82 if side == "A" else 68, f"tracks={sorted(removed)}"))
                if "track" in wanted and ids != previous_tracks[side]:
                    added, removed = ids - previous_tracks[side], previous_tracks[side] - ids
                    if added or removed:
                        cues.append(Cue(t, f"track:{side}:change", 25, f"+{sorted(added)} -{sorted(removed)}"))
                previous_tracks[side] = ids
                previous_pose[side] = pose

            if "id" in wanted:
                labels = _accepted_labels(all_tracks)
                for label in sorted(labels - previous_labels):
                    cues.append(Cue(t, "identity:resolved", 60, label))
                previous_labels = labels

            if "event" in wanted and first_ms is not None:
                passage = tracks_root.get("passage") if isinstance(tracks_root, Mapping) else None
                if isinstance(passage, Mapping):
                    for event in passage.get("events") or []:
                        if not isinstance(event, Mapping):
                            continue
                        event_id = str(event.get("event_id") or "")
                        revision = int(event.get("revision") or 0)
                        timestamp_ms = event.get("timestamp_ms")
                        if not event_id or not isinstance(timestamp_ms, (int, float)):
                            continue
                        if revision <= seen_event_revision.get(event_id, -1):
                            continue
                        seen_event_revision[event_id] = revision
                        event_t = (float(timestamp_ms) - first_ms) / 1000.0
                        if -2.0 <= event_t <= last_time + 2.0:
                            status = str(event.get("status") or "unknown")
                            direction = str(event.get("direction") or "unknown")
                            cues.append(Cue(max(0.0, event_t), f"passage:{status}", 100, f"{direction} {event_id}"))

    if first_ns is None:
        raise RuntimeError(f"samples file is empty: {samples_path}")

    primary = [cue for cue in cues if cue.priority >= 50]
    chosen = primary if primary else cues
    chosen.sort(key=lambda cue: cue.time_seconds)
    groups: list[list[Cue]] = []
    for cue in chosen:
        if not groups or cue.time_seconds - groups[-1][-1].time_seconds > merge_gap_seconds:
            groups.append([cue])
        else:
            groups[-1].append(cue)

    windows: list[dict[str, Any]] = []
    for group in groups:
        start = max(0.0, min(cue.time_seconds for cue in group) - context_seconds)
        end = min(last_time, max(cue.time_seconds for cue in group) + context_seconds)
        if end - start > max_window_seconds:
            center = max(group, key=lambda cue: cue.priority).time_seconds
            half = max_window_seconds / 2.0
            start, end = max(0.0, center - half), min(last_time, center + half)
        windows.append({
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "center_seconds": round((start + end) / 2.0, 3),
            "priority": max(cue.priority for cue in group),
            "reasons": sorted({cue.reason for cue in group}),
            "details": [cue.detail for cue in group if cue.detail][:8],
            "cue_count": len(group),
        })
    windows.sort(key=lambda row: (-int(row["priority"]), float(row["start_seconds"])))
    windows = windows[:max_windows]
    windows.sort(key=lambda row: float(row["start_seconds"]))
    return {
        "schema_version": 1,
        "purpose": "metadata-first temporal investigation plan",
        "metadata_policy": "development_only_model_metadata_opened",
        "samples": str(samples_path.resolve()),
        "signals": list(signals),
        "summary": {"sample_count": sample_count, "cue_count": len(cues), "window_count": len(windows), "duration_seconds": round(last_time, 3)},
        "windows": windows,
    }


def _sample_frames_sequential(path: Path, times: Sequence[float], width: int) -> list[np.ndarray]:
    probe = _probe(path)
    fps = float(probe["fps"])
    count = int(probe["frame_count"])
    targets = [max(0, min(count - 1, int(round(t * fps)))) for t in times]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"could not open {path}")
    frames: list[np.ndarray] = []
    try:
        first = min(targets)
        last = max(targets)
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        target_pos = 0
        for frame_index in range(first, last + 1):
            if not cap.grab():
                raise RuntimeError(f"decode failed at frame {frame_index} in {path}")
            if target_pos >= len(targets) or targets[target_pos] != frame_index:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                raise RuntimeError(f"retrieve failed at frame {frame_index} in {path}")
            h, w = frame.shape[:2]
            out_h = max(90, int(round(h * width / w)))
            resized = cv2.resize(frame, (width, out_h), interpolation=cv2.INTER_AREA)
            while target_pos < len(targets) and targets[target_pos] == frame_index:
                frames.append(resized.copy())
                target_pos += 1
            if target_pos >= len(targets):
                break
    finally:
        cap.release()
    if len(frames) != len(times):
        raise RuntimeError(f"sample extraction ended early for {path}: {len(frames)}/{len(times)}")
    return frames


def storyboard(
    session: Path,
    output_dir: Path,
    *,
    start_seconds: float,
    end_seconds: float,
    sample_fps: float,
    tiles_per_page: int = 24,
    columns: int = 4,
    camera_width: int = 300,
) -> dict[str, Any]:
    """Render one synchronized window, seeking each video only once."""
    if start_seconds < 0 or end_seconds <= start_seconds or sample_fps <= 0:
        raise ValueError("invalid storyboard window/fps")
    videos = _session_videos(session)
    probes = [_probe(path) for _, path in videos]
    duration = min(float(row["duration_seconds"]) for row in probes)
    end_seconds = min(end_seconds, duration)
    if end_seconds <= start_seconds:
        raise ValueError("window is outside video duration")
    step = 1.0 / sample_fps
    times = np.arange(start_seconds, end_seconds + step * 0.2, step).tolist()
    camera_frames = [_sample_frames_sequential(path, times, camera_width) for _, path in videos]
    image_h = max(frame.shape[0] for frames in camera_frames for frame in frames)
    header_h = 28
    tile_w = camera_width * len(videos)
    tile_h = header_h + image_h
    tiles: list[np.ndarray] = []
    for index, seconds in enumerate(times):
        tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        cv2.putText(tile, f"t={seconds:.3f}s  {sample_fps:g}fps", (5, 19), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1, cv2.LINE_AA)
        for camera_index, ((label, _), frames) in enumerate(zip(videos, camera_frames, strict=True)):
            frame = frames[index]
            y = header_h + (image_h - frame.shape[0]) // 2
            x = camera_index * camera_width
            tile[y:y+frame.shape[0], x:x+camera_width] = frame
            cv2.rectangle(tile, (x, header_h), (min(tile_w-1, x+112), header_h+21), (0,0,0), -1)
            cv2.putText(tile, label, (x+4, header_h+16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255,255,255), 1, cv2.LINE_AA)
            if camera_index:
                cv2.line(tile, (x, header_h), (x, tile_h-1), (255,255,255), 2)
        tiles.append(tile)
    pages: list[dict[str, Any]] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for page_start in range(0, len(tiles), tiles_per_page):
        page_tiles = tiles[page_start:page_start+tiles_per_page]
        rows = math.ceil(len(page_tiles)/columns)
        sheet = np.zeros((rows*tile_h, columns*tile_w, 3), dtype=np.uint8)
        for local, tile in enumerate(page_tiles):
            r,c = divmod(local, columns)
            sheet[r*tile_h:(r+1)*tile_h, c*tile_w:(c+1)*tile_w] = tile
        page_no = len(pages)+1
        page_path = output_dir / f"page_{page_no:03d}.jpg"
        if not cv2.imwrite(str(page_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
            raise RuntimeError(f"could not write {page_path}")
        pages.append({"path": str(page_path.resolve()), "first_time_seconds": round(times[page_start],3), "last_time_seconds": round(times[min(len(times)-1,page_start+len(page_tiles)-1)],3), "sample_count": len(page_tiles)})
    payload = {
        "schema_version": 1,
        "purpose": "agent synchronized storyboard",
        "session": str(session.resolve()),
        "window": {"start_seconds": round(start_seconds,3), "end_seconds": round(end_seconds,3), "sample_fps": sample_fps},
        "videos": [{"label": label, **probe} for (label,_), probe in zip(videos, probes, strict=True)],
        "summary": {"sample_count": len(times), "page_count": len(pages)},
        "index_path": str((output_dir / "index.json").resolve()),
        "pages": pages,
    }
    _write(output_dir / "index.json", payload)
    return payload


def packet(
    session: Path,
    output_dir: Path,
    *,
    mode: str = "discovery",
    signals: Sequence[str] = DEFAULT_SIGNALS,
    overview_fps: float | None = None,
    overview_frames: int = 60,
    focus_fps: float = 5.0,
    max_windows: int = 8,
) -> dict[str, Any]:
    """Build an overview and focused storyboards; agent can zoom again with storyboard."""
    session = session.resolve()
    videos = _session_videos(session)
    duration = min(float(_probe(path)["duration_seconds"]) for _, path in videos)
    if mode not in {"discovery", "blind"}:
        raise ValueError("mode must be discovery or blind")
    if overview_frames <= 0:
        raise ValueError("overview_frames must be positive")
    effective_overview_fps = overview_fps if overview_fps is not None else min(1.0, overview_frames / max(duration, 1e-6))
    if effective_overview_fps <= 0:
        raise ValueError("overview_fps must be positive")
    plan = None
    if mode == "discovery":
        samples = _samples_path(session)
        if samples.is_file():
            plan = plan_from_samples(samples, signals=signals, max_windows=max_windows)
        else:
            plan = {"summary": {"window_count": 0}, "windows": [], "note": "samples.jsonl missing; overview only"}
    else:
        plan = {"summary": {"window_count": 0}, "windows": [], "note": "blind mode intentionally does not open model metadata"}

    overview = storyboard(session, output_dir / "overview", start_seconds=0.0, end_seconds=duration, sample_fps=effective_overview_fps)
    focus: list[dict[str, Any]] = []
    for index, window in enumerate(plan.get("windows") or [], 1):
        rendered = storyboard(session, output_dir / "focus" / f"W{index:03d}", start_seconds=float(window["start_seconds"]), end_seconds=float(window["end_seconds"]), sample_fps=focus_fps)
        focus.append({"window_id": f"W{index:03d}", **window, "storyboard": rendered})
    result = {
        "schema_version": 1,
        "purpose": "agentic coarse-to-fine local video packet",
        "mode": mode,
        "session": str(session),
        "strategy": {"overview_fps": round(effective_overview_fps, 6), "overview_frame_budget": overview_frames, "focus_fps": focus_fps, "max_focus_windows": max_windows, "signals": list(signals)},
        "plan": plan,
        "overview": overview,
        "focus_windows": focus,
        "index_path": str((output_dir / "index.json").resolve()),
        "next_action": "Inspect overview/focus pages. If a moment is ambiguous, rerun `storyboard` only on that range at 10-15 FPS.",
        "evidence_warning": "Metadata and coarse sampling are locators, not proof of event absence. Blind evaluation must obey its domain-specific metadata boundary.",
    }
    _write(output_dir / "index.json", result)
    return result



def _compact_cli_result(command: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """Keep agent stdout bounded; full packet/index data stays on disk."""
    if command == "catalog":
        sessions = list(result.get("sessions") or [])
        visible = sessions[:20]
        return {
            "summary": result.get("summary"),
            "sessions": visible,
            "stdout_truncated": len(sessions) > len(visible),
            "note": "Use --output to persist the complete catalog." if len(sessions) > len(visible) else None,
        }
    if command == "plan":
        return {
            "summary": result.get("summary"),
            "signals": result.get("signals"),
            "windows": result.get("windows"),
        }
    if command == "storyboard":
        return {
            "session": result.get("session"),
            "window": result.get("window"),
            "summary": result.get("summary"),
            "pages": result.get("pages"),
        }
    focus = []
    for window in result.get("focus_windows") or []:
        storyboard_result = window.get("storyboard") or {}
        focus.append({
            "window_id": window.get("window_id"),
            "start_seconds": window.get("start_seconds"),
            "end_seconds": window.get("end_seconds"),
            "priority": window.get("priority"),
            "reasons": window.get("reasons"),
            "pages": storyboard_result.get("pages") or [],
        })
    overview = result.get("overview") or {}
    return {
        "session": result.get("session"),
        "mode": result.get("mode"),
        "strategy": result.get("strategy"),
        "plan_summary": (result.get("plan") or {}).get("summary"),
        "overview_pages": overview.get("pages") or [],
        "focus_windows": focus,
        "index_path": result.get("index_path"),
        "next_action": result.get("next_action"),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Fast coarse-to-fine video investigation for agents")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("catalog", help="rank many recording sessions using compact metadata")
    p.add_argument("--root", type=Path, required=True); p.add_argument("--mode", choices=("discovery","blind"), default="discovery"); p.add_argument("--interesting-only", action="store_true"); p.add_argument("--top", type=int); p.add_argument("--output", type=Path)
    p = sub.add_parser("plan", help="stream one samples.jsonl and find high-value temporal windows")
    p.add_argument("--session", type=Path, required=True); p.add_argument("--signals", default="pose,event,id,track"); p.add_argument("--max-windows", type=int, default=8); p.add_argument("--output", type=Path)
    p = sub.add_parser("storyboard", help="inspect one time window at an explicit FPS")
    p.add_argument("--session", type=Path, required=True); p.add_argument("--start", type=float, required=True); p.add_argument("--end", type=float, required=True); p.add_argument("--fps", type=float, required=True); p.add_argument("--output-dir", type=Path, required=True)
    p = sub.add_parser("packet", help="build a cheap overview plus metadata-focused storyboards")
    p.add_argument("--session", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True); p.add_argument("--mode", choices=("discovery","blind"), default="discovery"); p.add_argument("--signals", default="pose,event,id,track"); p.add_argument("--overview-fps", type=float); p.add_argument("--overview-frames", type=int, default=60); p.add_argument("--focus-fps", type=float, default=5.0); p.add_argument("--max-windows", type=int, default=8)
    args = parser.parse_args()
    if args.command == "catalog":
        result = catalog(args.root, mode=args.mode, interesting_only=args.interesting_only, limit=args.top)
        if args.output: _write(args.output, result)
    elif args.command == "plan":
        result = plan_from_samples(_samples_path(args.session), signals=[v.strip() for v in args.signals.split(",") if v.strip()], max_windows=args.max_windows)
        if args.output: _write(args.output, result)
    elif args.command == "storyboard":
        result = storyboard(args.session, args.output_dir, start_seconds=args.start, end_seconds=args.end, sample_fps=args.fps)
    else:
        result = packet(args.session, args.output_dir, mode=args.mode, signals=[v.strip() for v in args.signals.split(",") if v.strip()], overview_fps=args.overview_fps, overview_frames=args.overview_frames, focus_fps=args.focus_fps, max_windows=args.max_windows)
    print(json.dumps(_compact_cli_result(args.command, result), indent=2))


if __name__ == "__main__":
    main()
