"""Fast coarse-to-fine video investigation for coding agents.

The harness has one job: turn recordings into a small number of synchronized,
model-readable visual pages without hiding the evidence boundary. Development
mode may use saved model metadata. Blind mode never opens model output and uses
pixels only to find where visual attention is worth spending. Domain validation
code still decides whether sampled review can support a claim; a coarse packet is
never proof that an event is absent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
import shutil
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
REVIEW_VERSION = 4


def _json(path: Path) -> dict[str, Any]:
    # Windows PowerShell may preserve/write a UTF-8 BOM when an agent updates a
    # review file. Treat that as normal UTF-8 rather than making reviewed truth
    # promotion depend on the editor used to freeze the findings.
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_fingerprint(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _packet_source_fingerprints(session: Path, *, mode: str) -> list[dict[str, Any]]:
    paths = [path for _, path in _session_videos(session)]
    if mode == "discovery":
        manifest = session / "manifest.json"
        samples = _samples_path(session)
        if manifest.is_file():
            paths.append(manifest)
        if samples.is_file() and samples not in paths:
            paths.append(samples)
    return [_file_fingerprint(path) for path in paths]


def _packet_page_rows(packet: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    overview = packet.get("overview") or {}
    rows.extend(row for row in overview.get("pages") or [] if isinstance(row, Mapping))
    for window in packet.get("focus_windows") or []:
        if not isinstance(window, Mapping):
            continue
        story = window.get("storyboard") or {}
        rows.extend(row for row in story.get("pages") or [] if isinstance(row, Mapping))
    return rows


def _packet_cache_valid(
    packet: Mapping[str, Any],
    *,
    request: Mapping[str, Any],
    source_fingerprints: Sequence[Mapping[str, Any]],
) -> bool:
    if packet.get("purpose") != "agentic coarse-to-fine local video packet":
        return False
    if packet.get("review_version") != REVIEW_VERSION:
        return False
    if packet.get("request") != dict(request):
        return False
    if packet.get("source_fingerprints") != list(source_fingerprints):
        return False
    pages = _packet_page_rows(packet)
    if not pages:
        return False
    for page in pages:
        path = Path(str(page.get("path") or ""))
        expected = str(page.get("sha256") or "").lower()
        if not path.is_file() or not expected or _sha256(path) != expected:
            return False
    return True


def _reset_stale_packet_output(output_dir: Path, existing: Mapping[str, Any] | None) -> None:
    """Remove only files owned by this harness before rebuilding a stale packet."""

    if not output_dir.exists():
        return
    if existing is None:
        owned_names = {"index.json", "review.json", "overview", "focus"}
        collisions = sorted(path.name for path in output_dir.iterdir() if path.name in owned_names)
        if collisions:
            raise RuntimeError(
                "agent packet output is missing a reusable index but contains harness-owned "
                f"paths {collisions}: {output_dir}"
            )
        return
    if existing.get("purpose") != "agentic coarse-to-fine local video packet":
        raise RuntimeError(
            f"refusing to replace output not owned by the agent video harness: {output_dir}"
        )
    for name in ("overview", "focus"):
        path = output_dir / name
        if path.exists():
            if path.is_symlink() or path.resolve().parent != output_dir.resolve():
                raise RuntimeError(f"refusing to remove redirected packet directory: {path}")
            shutil.rmtree(path)
    index_path = output_dir / "index.json"
    if index_path.exists():
        index_path.unlink()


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


def _session_videos(session: Path, camera: str = "both") -> list[tuple[str, Path]]:
    if camera not in {"both", "inside", "outside"}:
        raise ValueError("camera must be inside, outside, or both")
    videos: list[tuple[str, Path]] = []
    aliases = (
        ("A / INSIDE", ("camera_a.mp4", "cam_A.mp4")),
        ("B / OUTSIDE", ("camera_b.mp4", "cam_B.mp4")),
    )
    for label, names in aliases:
        if camera != "both" and camera.upper() not in label:
            continue
        for name in names:
            path = session / name
            if path.is_file():
                videos.append((label, path))
                break
    if not videos and camera == "both":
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
    date: str | None = None,
) -> dict[str, Any]:
    """Fast many-recording inventory; discovery mode uses compact manifests only."""
    if mode not in {"discovery", "blind"}:
        raise ValueError("mode must be discovery or blind")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    root = root.resolve()
    date_key = None
    if date is not None:
        date_key = date.replace("-", "").strip()
        if len(date_key) != 8 or not date_key.isdigit():
            raise ValueError("date must be YYYY-MM-DD")
    sessions: list[dict[str, Any]] = []
    for session in sorted(path for path in root.iterdir() if path.is_dir()):
        if date_key is not None and not session.name.startswith(date_key):
            continue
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
            "duration_seconds": None if duration is None else float(duration),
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
        "date": date,
        "summary": {
            "total_session_count": total_sessions,
            "returned_session_count": len(sessions),
            "session_count": len(sessions),
            "sessions_with_people": sum(bool(row["has_people"]) for row in sessions),
            "sessions_with_in_clip_passage_events": sum(bool(row["passage_event_count"]) for row in sessions),
            "total_duration_seconds": round(sum(float(row.get("duration_seconds") or 0.0) for row in sessions), 3),
            "people_session_duration_seconds": round(sum(float(row.get("duration_seconds") or 0.0) for row in sessions if row["has_people"]), 3),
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
    media_fps: float | None = None,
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
    source_times: list[float] = []
    media_times: list[float] = []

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
            source_t = _sample_time(row, first_ns)
            t = float(row.get("sample_index", sample_count)) / media_fps if media_fps else source_t
            source_times.append(source_t)
            media_times.append(t)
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
                        if -2.0 <= event_t <= source_t + 2.0:
                            if media_fps:
                                event_t = float(np.interp(event_t, source_times, media_times))
                            status = str(event.get("status") or "unknown")
                            direction = str(event.get("direction") or "unknown")
                            cues.append(Cue(max(0.0, event_t), f"passage:{status}", 100, f"{direction} {event_id}"))

    if first_ns is None:
        raise RuntimeError(f"samples file is empty: {samples_path}")

    # Tracks with missing pose are still useful evidence, even when another
    # part of the clip has pose/events. Ranking below spends the window budget.
    chosen = cues
    chosen.sort(key=lambda cue: cue.time_seconds)
    groups: list[list[Cue]] = []
    for cue in chosen:
        if (not groups or cue.time_seconds - groups[-1][-1].time_seconds > merge_gap_seconds
                or cue.time_seconds - groups[-1][0].time_seconds > max_window_seconds - 2 * context_seconds):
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


def _localized_motion(previous: np.ndarray | None, current: np.ndarray) -> float:
    """Score local visual change without letting the static background dominate."""

    if previous is None:
        return 0.0
    if previous.shape != current.shape:
        raise RuntimeError("motion frames changed shape")
    gray_previous = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    gray_current = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    difference = gray_current.astype(np.float32) - gray_previous.astype(np.float32)
    # Exposure pumping is not body motion. Remove the common brightness shift
    # before asking whether local structure changed enough to spend more images.
    delta = np.abs(difference - np.median(difference)).reshape(-1)
    count = max(1, int(round(delta.size * 0.05)))
    top = np.partition(delta, delta.size - count)[-count:]
    return float(top.mean() / 255.0)


def plan_from_pixels(
    session: Path,
    *,
    sample_fps: float = 2.0,
    activity_threshold: float = 0.035,
    context_seconds: float = 2.0,
    merge_gap_seconds: float = 2.0,
    max_window_seconds: float = 12.0,
    max_windows: int = 8,
    analysis_width: int = 224,
    camera: str = "both",
) -> dict[str, Any]:
    """Find candidate-blind activity windows from synchronized camera pixels.

    This is a locator for agent attention. It deliberately does not establish
    event absence and does not open manifest/sample/model metadata.
    """

    if sample_fps <= 0.0 or activity_threshold < 0.0:
        raise ValueError("sample_fps must be positive and activity_threshold non-negative")
    if min(context_seconds, merge_gap_seconds, max_window_seconds) <= 0.0 or max_windows <= 0:
        raise ValueError("invalid pixel planning parameters")
    if analysis_width < 96:
        raise ValueError("analysis_width is too small")

    session = session.resolve()
    videos = _session_videos(session, camera)
    probes = [_probe(path) for _, path in videos]
    duration = min(float(row["duration_seconds"]) for row in probes)
    if duration <= 0.0:
        raise RuntimeError(f"session has no usable duration: {session}")
    step = 1.0 / sample_fps
    times = np.arange(0.0, duration + step * 0.2, step).tolist()
    sampled = [_sample_frames_sequential(path, times, analysis_width) for _, path in videos]

    previous: list[np.ndarray | None] = [None] * len(videos)
    traces: list[dict[str, Any]] = []
    active_times: list[tuple[float, float]] = []
    for index, seconds in enumerate(times):
        scores: list[float] = []
        for camera_index, frames in enumerate(sampled):
            score = _localized_motion(previous[camera_index], frames[index])
            previous[camera_index] = frames[index]
            scores.append(score)
        score = max(scores) if scores else 0.0
        traces.append({
            "time_seconds": round(float(seconds), 3),
            "score": round(score, 6),
            "camera_scores": [round(value, 6) for value in scores],
        })
        if score >= activity_threshold:
            active_times.append((float(seconds), score))

    groups: list[list[tuple[float, float]]] = []
    for row in active_times:
        if not groups or row[0] - groups[-1][-1][0] > merge_gap_seconds:
            groups.append([row])
        else:
            groups[-1].append(row)

    windows: list[dict[str, Any]] = []
    for group in groups:
        start = max(0.0, group[0][0] - context_seconds)
        end = min(duration, group[-1][0] + context_seconds)
        peak_time, peak_score = max(group, key=lambda item: item[1])
        if end - start > max_window_seconds:
            half = max_window_seconds / 2.0
            start = max(0.0, peak_time - half)
            end = min(duration, peak_time + half)
        windows.append({
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "center_seconds": round(peak_time, 3),
            "priority": int(round(min(1.0, peak_score) * 1000.0)),
            "reasons": ["pixel_activity"],
            "peak_activity_score": round(peak_score, 6),
            "sample_count": len(group),
        })
    windows.sort(key=lambda row: (-float(row["peak_activity_score"]), float(row["start_seconds"])))
    windows = windows[:max_windows]
    windows.sort(key=lambda row: float(row["start_seconds"]))
    return {
        "schema_version": 1,
        "purpose": "candidate-blind pixel-activity temporal investigation plan",
        "metadata_policy": "candidate_output_metadata_not_opened",
        "session": str(session),
        "parameters": {
            "sample_fps": sample_fps,
            "activity_threshold": activity_threshold,
            "analysis_width": analysis_width,
            "context_seconds": context_seconds,
            "merge_gap_seconds": merge_gap_seconds,
            "max_window_seconds": max_window_seconds,
            "max_windows": max_windows,
        },
        "summary": {
            "duration_seconds": round(duration, 3),
            "sample_count": len(times),
            "active_sample_count": len(active_times),
            "window_count": len(windows),
        },
        "windows": windows,
        "trace": traces,
        "evidence_warning": "Pixel activity is a navigation cue only. Quiet samples do not prove event absence.",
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
    sample_times: Sequence[float] | None = None,
    tiles_per_page: int = 12,
    columns: int = 2,
    camera_width: int = 420,
    include_metadata: bool = False,
    camera: str = "both",
) -> dict[str, Any]:
    """Render one synchronized window, seeking each video only once."""
    if start_seconds < 0 or end_seconds <= start_seconds or sample_fps <= 0:
        raise ValueError("invalid storyboard window/fps")
    if tiles_per_page <= 0 or columns <= 0 or camera_width < 120:
        raise ValueError("invalid storyboard layout")
    videos = _session_videos(session, camera)
    probes = [_probe(path) for _, path in videos]
    duration = min(float(row["duration_seconds"]) for row in probes)
    end_seconds = min(end_seconds, duration)
    if end_seconds <= start_seconds:
        raise ValueError("window is outside video duration")
    if sample_times is None:
        step = 1.0 / sample_fps
        times = np.arange(start_seconds, end_seconds + step * 0.2, step).tolist()
        sampling_mode = "fixed_fps"
    else:
        times = sorted({
            round(float(value), 6)
            for value in sample_times
            if math.isfinite(float(value)) and start_seconds <= float(value) <= end_seconds
        })
        if not times:
            raise ValueError("sample_times contains no values inside the storyboard window")
        sampling_mode = "explicit_times"
    # Never spend visual tokens showing the same decoded frame pair repeatedly.
    unique_times: list[float] = []
    frame_refs: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, ...]] = set()
    for seconds in times:
        pair = tuple(min(int(probe["frame_count"]) - 1, max(0, round(seconds * float(probe["fps"]))))
                     for probe in probes)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        unique_times.append(seconds)
        frame_refs.append({"requested_seconds": seconds, "cameras": {
            label[0]: {"frame_index": index, "media_seconds": round(index / float(probe["fps"]), 6)}
            for (label, _), probe, index in zip(videos, probes, pair, strict=True)
        }})
    times = unique_times
    camera_frames = [_sample_frames_sequential(path, times, camera_width) for _, path in videos]
    evidence_path = None
    if include_metadata:
        evidence_path = _frame_evidence(session, output_dir, frame_refs)
    image_h = max(frame.shape[0] for frames in camera_frames for frame in frames)
    header_h = 28
    tile_w = camera_width * len(videos)
    tile_h = header_h + image_h
    tiles: list[np.ndarray] = []
    for index, seconds in enumerate(times):
        tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        cadence_label = f"{sample_fps:g}fps" if sampling_mode == "fixed_fps" else "adaptive"
        indices = "/".join(str(row["frame_index"]) for row in frame_refs[index]["cameras"].values())
        cv2.putText(tile, f"t={seconds:.3f}s frames={indices} {cadence_label}", (5, 19), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1, cv2.LINE_AA)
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
        page_times = times[page_start:page_start + len(page_tiles)]
        pages.append({
            "path": str(page_path.resolve()),
            "sha256": _sha256(page_path),
            "first_time_seconds": round(page_times[0], 3),
            "last_time_seconds": round(page_times[-1], 3),
            "sample_count": len(page_tiles),
            "sample_times_seconds": [round(value, 6) for value in page_times],
            "frames": frame_refs[page_start:page_start + len(page_tiles)],
        })
    payload = {
        "schema_version": 1,
        "purpose": "agent synchronized storyboard",
        "session": str(session.resolve()),
        "window": {
            "start_seconds": round(start_seconds,3),
            "end_seconds": round(end_seconds,3),
            "sample_fps": sample_fps,
            "sampling_mode": sampling_mode,
        },
        "videos": [{"label": label, **probe} for (label,_), probe in zip(videos, probes, strict=True)],
        "summary": {"sample_count": len(times), "page_count": len(pages)},
        "index_path": str((output_dir / "index.json").resolve()),
        "pages": pages,
        "evidence_path": evidence_path,
        "timing_note": "Media time aligns saved frame pairs, not necessarily source camera clocks. Inspect evidence timestamps/skew; older independently recorded videos may need explicit alignment.",
    }
    _write(output_dir / "index.json", payload)
    return payload


def _frame_evidence(session: Path, output_dir: Path, frame_refs: Sequence[Mapping[str, Any]]) -> str | None:
    """Expose exact sampled-frame numeric evidence without copying identity fields."""
    samples = _samples_path(session)
    if not samples.is_file():
        return None
    wanted = {int(row["frame_index"]) for ref in frame_refs for row in ref["cameras"].values()}
    selected = []
    fields = ("track_id", "bbox", "confidence", "timestamp_ms", "pose_keypoints", "pose_confidence", "pose_timestamp_ms")
    with open_jsonl_text(samples) as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("sample_index") not in wanted:
                continue
            tracks = row.get("tracks") or {}
            selected.append({
                "sample_index": row["sample_index"],
                "recorded_at_monotonic_ns": row.get("recorded_at_monotonic_ns"),
                "capture_skew_ms": row.get("capture_skew_ms"),
                "cameras": {side: {
                    "source": row.get(side),
                    "tracks": [{key: track[key] for key in fields if key in track}
                               for track in (tracks.get(side) or {}).get("tracks", [])],
                } for side in sorted({side for ref in frame_refs for side in ref["cameras"]})},
            })
            if len(selected) == len(wanted):
                break
    path = output_dir / "evidence.json"
    _write(path, {"purpose": "exact sampled-frame discovery evidence, not labels", "samples": selected})
    return str(path.resolve())


def _review_draft(output_dir: Path, session: Path, fingerprints: Sequence[Mapping[str, Any]]) -> str:
    path = output_dir / "review.json"
    if path.exists():
        prior = _json(path)
        if prior.get("source_fingerprints") != list(fingerprints) or prior.get("session") != str(session.resolve()):
            raise ValueError("review.json belongs to different source bytes; use another output directory")
        return str(path.resolve())
    _write(path, {
        "schema_version": 1, "session": str(session.resolve()), "source_fingerprints": list(fingerprints),
        "purpose": "agent-authored reviewed findings; empty means unreviewed, never zero crossings",
        "reviewed_intervals": [], "findings": [],
        "finding_template": {"case_id": "replace-me", "status": "unreviewed",
                             "start_seconds": None, "end_seconds": None, "camera_role": "both",
                             "truth": None, "direction": None, "failure_type": None,
                             "notes": "record visible evidence and remaining ambiguity"},
        "instructions": "Review images and zoom ambiguous spans. Add findings with status reviewed only after visual inspection; truth is crossing or no_crossing. Crossing findings must set direction to entry or exit before Passage truth promotion. Times are media seconds. Use passage reconstruct --review this-file --finding case_id for failure reconstruction, or video promote-passage --review this-file to freeze reviewed Passage truth. Sparse review never proves absence across unseen intervals.",
    })
    return str(path.resolve())


def _review_interval_covers(
    intervals: Sequence[Mapping[str, Any]],
    *,
    start_seconds: float,
    end_seconds: float,
) -> bool:
    return any(
        float(row.get("start_seconds", math.inf)) <= start_seconds
        and float(row.get("end_seconds", -math.inf)) >= end_seconds
        for row in intervals
    )


def promote_passage_review(review_path: Path, output_path: Path) -> dict[str, Any]:
    """Freeze reviewed video-harness findings into source-bound Passage truth.

    The review remains the authority for labels. This helper only validates the
    already-reviewed intervals, binds them to the exact paired video bytes, and
    converts the small common schema into Passage's installed-evaluation schema.
    It never infers direction or expands sparse review into whole-session truth.
    """

    review = _json(review_path)
    session_raw = str(review.get("session") or "").strip()
    if not session_raw:
        raise ValueError("review.json is missing session")
    session = Path(session_raw).expanduser().resolve()
    if not session.is_dir():
        raise FileNotFoundError(f"review session is missing: {session}")

    expected_fingerprints = review.get("source_fingerprints")
    if not isinstance(expected_fingerprints, list) or not expected_fingerprints:
        raise ValueError("review.json is missing source_fingerprints")
    actual_fingerprints = _packet_source_fingerprints(session, mode="blind")
    if expected_fingerprints != actual_fingerprints:
        raise ValueError("review source bytes changed; rebuild/review before Passage promotion")

    videos = _session_videos(session)
    by_role = {
        ("inside" if "INSIDE" in label else "outside"): path
        for label, path in videos
    }
    if set(by_role) != {"inside", "outside"}:
        raise ValueError("Passage promotion requires one inside and one outside video")
    probes = {role: _probe(path) for role, path in by_role.items()}
    if probes["inside"]["frame_count"] != probes["outside"]["frame_count"]:
        raise ValueError("Passage promotion requires paired videos with equal frame count")
    if abs(float(probes["inside"]["fps"]) - float(probes["outside"]["fps"])) > 1e-6:
        raise ValueError("Passage promotion requires paired videos with equal FPS")

    reviewed_intervals = review.get("reviewed_intervals") or []
    if not isinstance(reviewed_intervals, list):
        raise ValueError("reviewed_intervals must be a list")
    findings = review.get("findings") or []
    if not isinstance(findings, list):
        raise ValueError("findings must be a list")
    reviewed = [row for row in findings if isinstance(row, Mapping) and row.get("status") == "reviewed"]
    if not reviewed:
        raise ValueError("Passage promotion requires at least one status=reviewed finding")

    event_ids: set[str] = set()
    events: list[dict[str, Any]] = []
    hard_negatives: list[dict[str, Any]] = []
    for row in reviewed:
        case_id = str(row.get("case_id") or "").strip()
        if not case_id:
            raise ValueError("reviewed finding is missing case_id")
        if case_id in event_ids:
            raise ValueError(f"duplicate reviewed case_id: {case_id}")
        event_ids.add(case_id)
        if str(row.get("camera_role") or "both") != "both":
            raise ValueError(
                f"Passage promotion requires both-camera review: case_id={case_id}"
            )
        start = float(row.get("start_seconds"))
        end = float(row.get("end_seconds"))
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError(f"invalid reviewed interval: case_id={case_id}")
        if not _review_interval_covers(reviewed_intervals, start_seconds=start, end_seconds=end):
            raise ValueError(
                f"reviewed finding is not covered by reviewed_intervals: case_id={case_id}"
            )
        truth = str(row.get("truth") or "")
        notes = str(row.get("notes") or "").strip()
        if truth == "no_crossing":
            hard_negatives.append(
                {
                    "start_seconds": start,
                    "end_seconds": end,
                    "description": notes or case_id,
                }
            )
            continue
        if truth != "crossing":
            raise ValueError(f"unknown reviewed truth for {case_id}: {truth!r}")
        direction = str(row.get("direction") or "")
        if direction not in {"entry", "exit"}:
            raise ValueError(
                f"crossing finding requires explicit direction entry|exit: case_id={case_id}"
            )
        events.append(
            {
                "event_id": case_id,
                "direction": direction,
                "start_seconds": start,
                "end_seconds": end,
                **({"description": notes} if notes else {}),
            }
        )

    truth = {
        "schema_version": 1,
        "session_id": session.name,
        "timebase": {
            "mode": "paired_media_time",
            "master_camera": "inside",
            "master_file": by_role["inside"].name,
            "note": "Paired recorder media. Truth is limited to explicitly reviewed findings promoted from video review.",
        },
        "review": {
            "kind": "video_agent_review",
            "source_review": str(review_path.resolve()),
            "limits": "Only promoted reviewed findings are certified. Unreviewed spans are not claimed event-free.",
        },
        "source_videos": {
            role: {
                "frames": int(probes[role]["frame_count"]),
                "fps": float(probes[role]["fps"]),
                "sha256": _sha256(by_role[role]),
            }
            for role in ("inside", "outside")
        },
        "events": events,
        "hard_negative_intervals": hard_negatives,
    }
    if output_path.exists():
        existing = _json(output_path)
        if existing != truth:
            raise FileExistsError(
                f"refusing to overwrite different Passage ground truth: {output_path}"
            )
        return truth
    _write(output_path, truth)
    return truth


def adaptive_sample_times(
    start_seconds: float,
    end_seconds: float,
    *,
    center_seconds: float | None = None,
    frame_budget: int = 16,
    focus_seconds: float = 2.0,
) -> list[float]:
    """Choose a bounded coarse-to-fine set of timestamps for visual review.

    The outer samples preserve temporal context while most of the budget is spent
    around the candidate center. This is a navigation aid only and never proves
    event absence.
    """
    if not all(math.isfinite(v) for v in (start_seconds, end_seconds, focus_seconds)) or start_seconds < 0 or end_seconds <= start_seconds:
        raise ValueError("invalid adaptive window")
    if frame_budget < 6 or frame_budget > 64:
        raise ValueError("frame_budget must be between 6 and 64")
    if focus_seconds <= 0:
        raise ValueError("focus_seconds must be positive")
    center = (start_seconds + end_seconds) / 2.0 if center_seconds is None else float(center_seconds)
    if not math.isfinite(center):
        raise ValueError("center_seconds must be finite")
    center = min(end_seconds, max(start_seconds, center))
    duration = end_seconds - start_seconds
    half_focus = min(focus_seconds / 2.0, duration / 2.0)
    focus_start = max(start_seconds, center - half_focus)
    focus_end = min(end_seconds, center + half_focus)

    context_count = max(4, min(8, frame_budget // 3))
    focus_count = frame_budget - context_count
    context = np.linspace(start_seconds, end_seconds, context_count).tolist()
    focus = np.linspace(focus_start, focus_end, max(2, focus_count)).tolist()
    values = sorted({round(float(value), 6) for value in [*context, *focus, center]})
    if len(values) > frame_budget:
        anchors = {values[0], values[-1], round(center, 6)}
        ranked = sorted(set(values) - anchors, key=lambda value: (abs(value - center), value))
        values = sorted(anchors | set(ranked[:frame_budget - len(anchors)]))
    return values


def zoom(
    session: Path,
    output_dir: Path,
    *,
    start_seconds: float,
    end_seconds: float,
    center_seconds: float | None = None,
    frame_budget: int = 16,
    focus_seconds: float = 2.0,
    columns: int = 2,
    camera_width: int = 420,
    include_metadata: bool = False,
    fps_ceiling: float = 5.0,
    sample_fps: float | None = None,
    camera: str = "both",
) -> dict[str, Any]:
    """Start sparse, refine changing intervals, and leave unused image budget unused."""
    videos = _session_videos(session, camera)
    probes = [_probe(path) for _, path in videos]
    end_seconds = min(end_seconds, min(float(probe["duration_seconds"]) for probe in probes))
    ceiling = min(fps_ceiling, min(float(probe["fps"]) for probe in probes))
    if (not all(math.isfinite(v) for v in (start_seconds, end_seconds, ceiling, focus_seconds))
            or start_seconds < 0 or end_seconds <= start_seconds or ceiling <= 0 or focus_seconds <= 0):
        raise ValueError("invalid inspection interval or cadence")
    if not 2 <= frame_budget <= 64:
        raise ValueError("frame_budget must be between 2 and 64")
    duration = end_seconds - start_seconds
    if sample_fps is not None:
        if not math.isfinite(sample_fps) or sample_fps <= 0:
            raise ValueError("--fps must be finite and positive")
        rate = min(sample_fps, min(float(probe["fps"]) for probe in probes))
        if math.ceil(duration * rate) + 1 > frame_budget:
            times = np.linspace(start_seconds, end_seconds, frame_budget).tolist()
        else:
            times = np.arange(start_seconds, end_seconds, 1.0 / rate).tolist() + [end_seconds]
        sampling = {"method": "explicit_fps_bounded_by_frames", "requested_fps": sample_fps}
    else:
        # A 1 FPS probe is sufficient to allocate attention, not to establish
        # absence. It costs decoding time but no image tokens in the agent.
        coarse = np.linspace(start_seconds, end_seconds,
                             min(frame_budget, max(2, math.ceil(duration) + 1))).tolist()
        frames = [_sample_frames_sequential(path, coarse, 160) for _, path in videos]
        scores = [max(_localized_motion(camera[i - 1], camera[i]) for camera in frames)
                  for i in range(1, len(coarse))]
        times, sampling = _motion_sample_times(coarse, scores, frame_budget=frame_budget,
                                              fps_ceiling=ceiling, center_seconds=center_seconds,
                                              focus_seconds=focus_seconds)
    rendered = storyboard(
        session,
        output_dir,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        sample_fps=1.0,
        sample_times=times,
        tiles_per_page=min(12, frame_budget),
        columns=columns,
        camera_width=camera_width,
        include_metadata=include_metadata,
        camera=camera,
    )
    rendered["adaptive_sampling"] = {
        "center_seconds": round((start_seconds + end_seconds) / 2.0 if center_seconds is None else center_seconds, 6),
        "frame_budget": frame_budget,
        "focus_seconds": focus_seconds,
        "sample_times": times,
        **sampling,
    }
    _write(output_dir / "index.json", rendered)
    return rendered


def _motion_sample_times(
    coarse: Sequence[float], scores: Sequence[float], *, frame_budget: int,
    fps_ceiling: float, center_seconds: float | None = None, focus_seconds: float = 2.0,
) -> tuple[list[float], dict[str, Any]]:
    """Spend images where pixels change, keeping endpoints of quiet context.

    The 0.035 probe scale is the existing review activity locator, not a Passage
    decision threshold. Reliability/absence claims still require separate review.
    """
    if len(scores) != len(coarse) - 1 or len(coarse) < 2:
        raise ValueError("motion scores must align with probe intervals")
    selected = {round(coarse[0], 6), round(coarse[-1], 6)}
    candidates: dict[float, float] = {}
    intervals = []
    for start, end, score in zip(coarse[:-1], coarse[1:], scores, strict=True):
        rate = min(fps_ceiling, 1.0 + int(score / 0.035)) if score >= 0.035 else 0.0
        intervals.append({"start_seconds": start, "end_seconds": end,
                          "change_score": round(score, 6), "target_fps": rate})
        if not rate:
            continue
        count = max(2, int((end - start) * rate) + 1)
        for value in np.linspace(start, end, count):
            time = round(float(value), 6)
            near_center = center_seconds is not None and abs(time - center_seconds) <= focus_seconds / 2
            # Preserve the movement's extent before its intermediate detail.
            weight = score + (1.0 if time in {round(start, 6), round(end, 6)} else 0.0)
            candidates[time] = max(candidates.get(time, 0), weight + (0.1 if near_center else 0))
    ranked = sorted(set(candidates) - selected, key=lambda value: (-candidates[value], value))
    selected.update(ranked[:max(0, frame_budget - len(selected))])
    return sorted(selected), {
        "method": "1fps_probe_then_motion_refinement", "fps_ceiling": fps_ceiling,
        "probe_intervals": intervals,
        "quiet_intervals": sum(row["target_fps"] == 0 for row in intervals),
        "note": "Unused budget stays unused. Quiet spans are summarized by context endpoints, not certified empty. Use --fps to override for an ambiguous event.",
    }


def _inspection_ranges(
    session: Path, segments: Sequence[Mapping[str, Any]], *, camera: str,
    sample_fps: float | None, frame_budget: int,
) -> list[dict[str, Any]]:
    """Small review recipe: one range, camera, cadence, and image limit per row."""
    if not isinstance(segments, list) or not 1 <= len(segments) <= 16:
        raise ValueError("--segments must be a JSON list of 1 to 16 ranges")
    result = []
    for row in segments:
        if not isinstance(row, Mapping) or set(row) - {"seconds", "frame_range", "camera", "fps", "max_frames"}:
            raise ValueError("range fields are seconds or frame_range, camera, fps, max_frames")
        if ("seconds" in row) == ("frame_range" in row):
            raise ValueError("each range needs exactly one of seconds or frame_range")
        selected_camera = row.get("camera", camera)
        reference = _probe(_session_videos(session, selected_camera)[0][1])
        values = row.get("seconds", row.get("frame_range"))
        if not isinstance(values, list) or len(values) != 2:
            raise ValueError("range must contain [start, end]")
        start, end = map(float, values)
        if not math.isfinite(start) or not math.isfinite(end) or end < start:
            raise ValueError("range must be finite and ordered")
        if "frame_range" in row:
            if start != int(start) or end != int(end) or start < 1 or end > reference["frame_count"]:
                raise ValueError("frame_range is 1-based inclusive within the selected video (inside reference for both)")
            start = (start - 1) / reference["fps"]
            end = max((end - 1) / reference["fps"], start + 1e-6)
        elif start < 0 or end <= start:
            raise ValueError("seconds must be non-negative with end after start")
        budget = row.get("max_frames", frame_budget)
        if not isinstance(budget, int) or not 2 <= budget <= 64:
            raise ValueError("max_frames must be an integer within 2..64")
        fps = row.get("fps", sample_fps)
        if fps is not None and (not isinstance(fps, (float, int)) or not math.isfinite(fps) or fps <= 0):
            raise ValueError("fps must be positive or null for automatic sparse review")
        result.append({"start_seconds": start, "end_seconds": end, "camera": selected_camera,
                       "sample_fps": fps, "frame_budget": budget})
    return result


def packet(
    session: Path,
    output_dir: Path,
    *,
    mode: str = "discovery",
    signals: Sequence[str] = DEFAULT_SIGNALS,
    overview_fps: float | None = None,
    overview_frames: int = 24,
    focus_fps: float = 5.0,
    max_windows: int = 8,
    blind_activity_fps: float = 2.0,
    blind_activity_threshold: float = 0.035,
    max_focus_frames: int = 24,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    center_seconds: float | None = None,
    frame_budget: int = 16,
    focus_seconds: float = 2.0,
    sample_fps: float | None = None,
    camera: str = "both",
    segments: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build one bounded coarse-to-fine packet for an agent.

    Discovery mode uses model metadata when available. Blind mode stays on raw
    pixels and uses a low-rate activity scan only to decide where to render more
    frames. Sampling is navigation, never negative truth.
    """
    session = session.resolve()
    output_dir = output_dir.resolve()
    videos = _session_videos(session, camera)
    duration = min(float(_probe(path)["duration_seconds"]) for _, path in videos)
    if mode not in {"discovery", "blind"}:
        raise ValueError("mode must be discovery or blind")
    if overview_frames <= 0:
        raise ValueError("overview_frames must be positive")
    if not 2 <= max_focus_frames <= 64:
        raise ValueError("max_focus_frames must be between 2 and 64")
    if (start_seconds is None) != (end_seconds is None):
        raise ValueError("supply both --start and --end for focused inspection")
    if sample_fps is not None and start_seconds is None and segments is None:
        raise ValueError("--fps requires --start/--end or --segments")
    if segments is not None and start_seconds is not None:
        raise ValueError("choose --segments or --start/--end")
    ranges = _inspection_ranges(session, segments, camera=camera, sample_fps=sample_fps,
                                frame_budget=frame_budget) if segments is not None else []
    if start_seconds is not None:
        ranges = [{"start_seconds": start_seconds, "end_seconds": end_seconds,
                   "camera": camera, "sample_fps": sample_fps, "frame_budget": frame_budget}]
    request = {
        "mode": mode,
        "signals": list(signals),
        "overview_fps": overview_fps,
        "overview_frames": overview_frames,
        "focus_fps": focus_fps,
        "max_windows": max_windows,
        "blind_activity_fps": blind_activity_fps,
        "blind_activity_threshold": blind_activity_threshold,
        "max_focus_frames": max_focus_frames,
        "start_seconds": start_seconds, "end_seconds": end_seconds,
        "center_seconds": center_seconds, "frame_budget": frame_budget, "focus_seconds": focus_seconds,
        "sample_fps": sample_fps,
        "camera": camera, "segments": segments,
    }
    source_fingerprints = _packet_source_fingerprints(session, mode=mode)
    index_path = output_dir / "index.json"
    existing: Mapping[str, Any] | None = None
    if (output_dir / "review.json").exists():
        _review_draft(output_dir, session, source_fingerprints)
    if index_path.is_file():
        existing = _json(index_path)
        if _packet_cache_valid(
            existing,
            request=request,
            source_fingerprints=source_fingerprints,
        ):
            return {**existing, "review_path": _review_draft(output_dir, session, source_fingerprints), "reused": True}
    _reset_stale_packet_output(output_dir, existing)
    if ranges:
        focus = []
        for index, settings in enumerate(ranges, 1):
            window_id = f"W{index:03d}"
            rendered = zoom(session, output_dir / "focus" / window_id,
                            center_seconds=center_seconds, focus_seconds=focus_seconds,
                            include_metadata=mode == "discovery", fps_ceiling=focus_fps, **settings)
            focus.append({"window_id": window_id, **settings, "reasons": ["requested_interval"], "storyboard": rendered})
        result = {
            "schema_version": 1, "review_version": REVIEW_VERSION,
            "purpose": "agentic coarse-to-fine local video packet", "mode": mode,
            "session": str(session), "request": request, "source_fingerprints": source_fingerprints,
            "overview": {}, "focus_windows": focus,
            "review_path": _review_draft(output_dir, session, source_fingerprints),
            "index_path": str(index_path), "reused": False,
            "next_action": "Inspect pages and evidence_path. Narrow --start/--end and use --fps 5 (or 7/10) with enough --frames only if ambiguous; record findings in review_path.",
        }
        _write(index_path, result)
        return result
    effective_overview_fps = overview_fps if overview_fps is not None else min(
        1.0,
        max(1, overview_frames - 1) / max(duration, 1e-6),
    )
    if effective_overview_fps <= 0:
        raise ValueError("overview_fps must be positive")
    source_fps = min(float(_probe(path)["fps"]) for _, path in videos)
    plan = None
    if mode == "discovery":
        samples = _samples_path(session)
        if samples.is_file():
            plan = plan_from_samples(samples, signals=signals, max_windows=max_windows, media_fps=source_fps)
        else:
            plan = plan_from_pixels(
                session,
                sample_fps=blind_activity_fps,
                activity_threshold=blind_activity_threshold,
                max_windows=max_windows,
                camera=camera,
            )
            plan["note"] = "samples.jsonl missing; used candidate-blind pixel activity"
    else:
        plan = plan_from_pixels(
            session,
            sample_fps=blind_activity_fps,
            activity_threshold=blind_activity_threshold,
            max_windows=max_windows,
            camera=camera,
        )
        plan["note"] = "blind mode intentionally did not open manifest/sample/model metadata"

    overview_times = None
    if overview_fps is None:
        overview_times = np.linspace(0.0, duration, overview_frames).tolist()
    overview = storyboard(
        session,
        output_dir / "overview",
        start_seconds=0.0,
        end_seconds=duration,
        sample_fps=effective_overview_fps,
        sample_times=overview_times,
        include_metadata=mode == "discovery",
        camera=camera,
    )
    focus: list[dict[str, Any]] = []
    for index, window in enumerate(plan.get("windows") or [], 1):
        rendered = zoom(
            session,
            output_dir / "focus" / f"W{index:03d}",
            start_seconds=float(window["start_seconds"]),
            end_seconds=float(window["end_seconds"]),
            frame_budget=max_focus_frames,
            fps_ceiling=focus_fps,
            include_metadata=mode == "discovery",
            camera=camera,
        )
        focus.append({
            "window_id": f"W{index:03d}",
            **window,
            "effective_focus_fps": (rendered["summary"]["sample_count"] - 1) /
                                   (float(window["end_seconds"]) - float(window["start_seconds"])),
            "storyboard": rendered,
        })
    result = {
        "schema_version": 1,
        "review_version": REVIEW_VERSION,
        "purpose": "agentic coarse-to-fine local video packet",
        "mode": mode,
        "session": str(session),
        "request": request,
        "source_fingerprints": source_fingerprints,
        "strategy": {
            "overview_fps": round(effective_overview_fps, 6),
            "overview_frame_budget": overview_frames,
            "focus_fps_ceiling": focus_fps,
            "max_focus_frames_per_window": max_focus_frames,
            "max_focus_windows": max_windows,
            "blind_activity_fps": blind_activity_fps,
            "blind_activity_threshold": blind_activity_threshold,
            "metadata_signals_requested": list(signals) if mode == "discovery" else [],
            "metadata_opened": str(plan.get("metadata_policy") or "") != "candidate_output_metadata_not_opened",
        },
        "plan": plan,
        "overview": overview,
        "focus_windows": focus,
        "index_path": str(index_path),
        "review_path": _review_draft(output_dir, session, source_fingerprints),
        "next_action": "Inspect overview/focus pages and evidence_path. Reuse inspect --start/--end for ambiguous spans; record findings in review_path.",
        "evidence_warning": "Metadata and coarse sampling are locators, not proof of event absence. Blind evaluation must obey its domain-specific metadata boundary.",
        "reused": False,
    }
    _write(index_path, result)
    return result



def _compact_cli_result(command: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """Keep agent stdout bounded; full packet/index data stays on disk."""
    def pages(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [{key: row[key] for key in ("path", "first_time_seconds", "last_time_seconds", "sample_count")
                 if key in row} for row in rows]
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
    if command == "promote-passage":
        return dict(result)
    if command in {"storyboard", "zoom"}:
        return {
            "session": result.get("session"),
            "window": result.get("window"),
            "summary": result.get("summary"),
            "adaptive_sampling": result.get("adaptive_sampling"),
            "pages": pages(result.get("pages") or []),
            "index_path": result.get("index_path"),
        }
    focus = []
    for window in result.get("focus_windows") or []:
        storyboard_result = window.get("storyboard") or {}
        focus.append({
            "window_id": window.get("window_id"),
            "camera": window.get("camera", (result.get("request") or {}).get("camera", "both")),
            "start_seconds": window.get("start_seconds"),
            "end_seconds": window.get("end_seconds"),
            "priority": window.get("priority"),
            "reasons": window.get("reasons"),
            "pages": pages(storyboard_result.get("pages") or []),
            "evidence_path": storyboard_result.get("evidence_path"),
            "sampling": {key: value for key, value in (storyboard_result.get("adaptive_sampling") or {}).items()
                         if key in {"method", "fps_ceiling", "quiet_intervals", "note", "requested_fps"}},
        })
    overview = result.get("overview") or {}
    return {
        "session": result.get("session"),
        "mode": result.get("mode"),
        "reused": bool(result.get("reused")),
        "strategy": result.get("strategy"),
        "plan_summary": (result.get("plan") or {}).get("summary"),
        "overview_pages": pages(overview.get("pages") or []),
        "focus_windows": focus,
        "index_path": result.get("index_path"),
        "review_path": result.get("review_path"),
        "next_action": result.get("next_action"),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Fast coarse-to-fine video investigation for agents")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("catalog", help="rank many recording sessions using compact metadata")
    p.add_argument("--root", type=Path, required=True); p.add_argument("--mode", choices=("discovery","blind"), default="discovery"); p.add_argument("--interesting-only", action="store_true"); p.add_argument("--date", help="limit to one recording day, YYYY-MM-DD"); p.add_argument("--top", type=int); p.add_argument("--output", type=Path)
    p = sub.add_parser("plan", help="stream one samples.jsonl and find high-value temporal windows")
    p.add_argument("--session", type=Path, required=True); p.add_argument("--signals", default="pose,event,id,track"); p.add_argument("--max-windows", type=int, default=8); p.add_argument("--output", type=Path)
    p = sub.add_parser("storyboard", help="inspect one time window at an explicit FPS")
    p.add_argument("--session", type=Path, required=True); p.add_argument("--start", type=float, required=True); p.add_argument("--end", type=float, required=True); p.add_argument("--fps", type=float, required=True); p.add_argument("--output-dir", type=Path, required=True); p.add_argument("--camera-width", type=int, default=300); p.add_argument("--tiles-per-page", type=int, default=24); p.add_argument("--columns", type=int, default=4)
    p = sub.add_parser("zoom", help="render a bounded adaptive contact sheet around one candidate")
    p.add_argument("--session", type=Path, required=True); p.add_argument("--start", type=float, required=True); p.add_argument("--end", type=float, required=True); p.add_argument("--center", type=float); p.add_argument("--frames", type=int, default=16); p.add_argument("--focus-seconds", type=float, default=2.0); p.add_argument("--camera-width", type=int, default=420); p.add_argument("--columns", type=int, default=4); p.add_argument("--output-dir", type=Path, required=True)
    p = sub.add_parser("promote-passage", help="freeze reviewed findings as source-bound Passage ground truth")
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    for name, help_text in (
        ("inspect", "build the normal bounded coarse-to-fine agent review packet"),
        ("packet", "compatibility alias for inspect"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--session", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, help="defaults to output/passage/reviews/<session-id>")
        p.add_argument("--mode", choices=("discovery", "blind"), default="discovery")
        p.add_argument("--signals", default="pose,event,id,track")
        p.add_argument("--overview-fps", type=float)
        p.add_argument("--overview-frames", type=int, default=24)
        p.add_argument("--focus-fps", type=float, default=5.0, help="automatic refinement ceiling; quiet spans use fewer images")
        p.add_argument("--max-focus-frames", type=int, default=24)
        p.add_argument("--max-windows", type=int, default=8)
        p.add_argument("--blind-activity-fps", type=float, default=2.0)
        p.add_argument("--blind-activity-threshold", type=float, default=0.035)
        p.add_argument("--start", type=float, help="focus on a known interval without scanning the whole clip")
        p.add_argument("--end", type=float)
        p.add_argument("--center", type=float)
        p.add_argument("--frames", type=int, default=16, help="maximum focused images (2..64), not a quota")
        p.add_argument("--focus-seconds", type=float, default=2.0)
        p.add_argument("--fps", type=float, help="explicit cadence override for --start/--end, still bounded by --frames")
        p.add_argument("--camera", choices=("inside", "outside", "both"), default="both")
        p.add_argument("--segments", type=Path, help='JSON list: {"seconds":[12,18],"camera":"outside","fps":2,"max_frames":16}, or {"frame_range":[1,15]}; frames are 1-based inclusive')
    args = parser.parse_args()
    if args.command == "catalog":
        result = catalog(args.root, mode=args.mode, interesting_only=args.interesting_only, limit=args.top, date=args.date)
        if args.output: _write(args.output, result)
    elif args.command == "plan":
        result = plan_from_samples(_samples_path(args.session), signals=[v.strip() for v in args.signals.split(",") if v.strip()], max_windows=args.max_windows)
        if args.output: _write(args.output, result)
    elif args.command == "storyboard":
        result = storyboard(
            args.session,
            args.output_dir,
            start_seconds=args.start,
            end_seconds=args.end,
            sample_fps=args.fps,
            camera_width=args.camera_width,
            tiles_per_page=args.tiles_per_page,
            columns=args.columns,
        )
    elif args.command == "zoom":
        result = zoom(
            args.session,
            args.output_dir,
            start_seconds=args.start,
            end_seconds=args.end,
            center_seconds=args.center,
            frame_budget=args.frames,
            focus_seconds=args.focus_seconds,
            camera_width=args.camera_width,
            columns=args.columns,
        )
    elif args.command == "promote-passage":
        result = promote_passage_review(args.review, args.output)
    else:
        output_dir = args.output_dir or (_REPO_ROOT / "output" / "passage" / "reviews" / args.session.name)
        result = packet(
            args.session,
            output_dir,
            mode=args.mode,
            signals=[v.strip() for v in args.signals.split(",") if v.strip()],
            overview_fps=args.overview_fps,
            overview_frames=args.overview_frames,
            focus_fps=args.focus_fps,
            max_windows=args.max_windows,
            blind_activity_fps=args.blind_activity_fps,
            blind_activity_threshold=args.blind_activity_threshold,
            max_focus_frames=args.max_focus_frames,
            start_seconds=args.start, end_seconds=args.end, center_seconds=args.center,
            frame_budget=args.frames, focus_seconds=args.focus_seconds,
            sample_fps=args.fps,
            camera=args.camera,
            segments=json.loads(args.segments.read_text(encoding="utf-8")) if args.segments else None,
        )
    print(json.dumps(_compact_cli_result(args.command, result), indent=2))


if __name__ == "__main__":
    main()
