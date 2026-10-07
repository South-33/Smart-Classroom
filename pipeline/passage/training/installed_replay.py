from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2

from pipeline.production.config import load_production_config
from pipeline.production.detection.prepare import prepare_detector_frame_for_shape
from pipeline.production.config import DEFAULT_TOPDOWN_POSE_INPUT
from pipeline.production.backends import create_person_tracker
from pipeline.production.types import PersonTrack
from pipeline.production.recording.publish import tracker_lifecycle_snapshot
from pipeline.passage.training.runtime_tape import (
    LifecycleWindow,
    lifecycle_windows,
    recorded_runtime_tape,
)
from pipeline.passage.training.source_binding import sha256_file

CAMERA_ROLES = {"A": "inside", "B": "outside"}
_PASSAGE_ROOT = Path(__file__).resolve().parents[1]
_REPLAY_OUTPUT_ROOT = _PASSAGE_ROOT / "review" / "output" / "replays"
REPLAY_DETECTOR_SHAPE = (
    DEFAULT_TOPDOWN_POSE_INPUT[1],
    DEFAULT_TOPDOWN_POSE_INPUT[0],
)


def _recording_session_media(session_dir: Path) -> tuple[Path, Path, str]:
    """Resolve paired recorder media and session id from one pulled recording."""

    root = session_dir.expanduser().resolve()
    manifest_path = root / "manifest.json"
    session_id = root.name
    inside_name = "camera_a.mp4"
    outside_name = "camera_b.mp4"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, Mapping):
            raise ValueError(f"recording manifest must be an object: {manifest_path}")
        session_id = str(payload.get("session_id") or root.name).strip()
        videos = payload.get("videos")
        if isinstance(videos, Mapping):
            inside_name = str(videos.get("A") or inside_name).strip()
            outside_name = str(videos.get("B") or outside_name).strip()
    inside = root / inside_name
    outside = root / outside_name
    missing = [str(path) for path in (inside, outside) if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"recording session is missing video files: {missing}")
    return inside, outside, session_id


def _video_metadata(path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"could not open replay video: {path}")
    try:
        return {
            "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()


def _verify_source(
    path: Path,
    *,
    truth: Mapping[str, Any],
    role: str,
) -> dict[str, Any]:
    expected = truth["source_videos"][role]
    metadata = _video_metadata(path)
    digest = sha256_file(path)
    if digest != str(expected["sha256"]):
        raise ValueError(
            f"{role} replay video hash mismatch: expected {expected['sha256']}, got {digest}"
        )
    if metadata["frames"] != int(expected["frames"]):
        raise ValueError(
            f"{role} replay frame-count mismatch: expected {expected['frames']}, "
            f"got {metadata['frames']}"
        )
    if not math.isclose(metadata["fps"], float(expected["fps"]), rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            f"{role} replay FPS mismatch: expected {expected['fps']}, got {metadata['fps']}"
        )
    return metadata | {"sha256": digest, "path": str(path)}


def _source_only_contract(
    *,
    inside_video: Path,
    outside_video: Path,
    session_id: str,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Bind unlabeled paired recordings for development replay without inventing truth.

    Source-only discovery is intentionally strict: it requires an exact paired
    frame-index clock. Human events/negatives remain absent until separately
    reviewed and finalized.
    """
    resolved_session_id = str(session_id).strip()
    if not resolved_session_id:
        raise ValueError("source-only replay requires a non-empty session_id")
    inside = _video_metadata(inside_video) | {"sha256": sha256_file(inside_video), "path": str(inside_video)}
    outside = _video_metadata(outside_video) | {"sha256": sha256_file(outside_video), "path": str(outside_video)}
    if (
        int(inside["frames"]) != int(outside["frames"])
        or not math.isclose(float(inside["fps"]), float(outside["fps"]), rel_tol=0.0, abs_tol=1e-6)
    ):
        raise RuntimeError(
            "source-only installed replay requires equal A/B frame count and FPS; "
            "provide reviewed ground truth with an explicit timebase for non-paired legacy media"
        )
    contract = {
        "schema_version": 1,
        "session_id": resolved_session_id,
        "source_only_discovery": True,
        "source_videos": {
            "inside": {key: inside[key] for key in ("sha256", "frames", "fps", "width", "height")},
            "outside": {key: outside[key] for key in ("sha256", "frames", "fps", "width", "height")},
        },
        "timebase": {
            "mode": "shared_frame_index",
            "note": "Derived only from equal paired recorder frame count/FPS; no human event truth is asserted.",
        },
        "events": [],
        "hard_negative_intervals": [],
    }
    return contract, {"inside": inside, "outside": outside}


def _pose_payload(track: PersonTrack) -> list[list[float]] | None:
    points = track.pose_keypoints
    if points is None:
        return None
    return [[float(point[0]), float(point[1]), float(point[2])] for point in points]


def _track_payload(track: PersonTrack, *, frame_index: int, timestamp_ms: float) -> dict[str, Any]:
    return {
        "track_id": int(track.track_id),
        "frame_index": int(frame_index),
        "timestamp_ms": float(timestamp_ms),
        "bbox": [int(value) for value in track.bbox],
        "confidence": float(track.confidence),
        "track_association": {
            "stage": track.association_stage,
            "cost": track.association_cost,
            "margin": track.association_margin,
            "reciprocal": track.association_reciprocal,
        },
        "pose_keypoints": _pose_payload(track),
    }


def _camera_sample(
    *,
    slot_id: str,
    camera_role: str,
    frame_index: int,
    timestamp_ms: float,
    frame_size: tuple[int, int],
    tracks: Sequence[PersonTrack],
    tracker_state: Mapping[str, Any],
    run_id: str,
) -> dict[str, Any]:
    captured_at_ns = int(round(timestamp_ms * 1_000_000.0))
    return {
        "sample_index": int(frame_index),
        "recorded_at_monotonic_ns": captured_at_ns,
        slot_id: {
            "frame_index": int(frame_index),
            "captured_at_ns": captured_at_ns,
            "engine_run_id": run_id,
            "tracker_lifecycle": dict(tracker_state),
        },
        "tracks": {
            slot_id: {
                "frame_index": int(frame_index),
                "frame_size": [int(frame_size[0]), int(frame_size[1])],
                "tracks": [
                    _track_payload(track, frame_index=frame_index, timestamp_ms=timestamp_ms)
                    for track in tracks
                ],
            }
        },
    }


def _master_seconds_to_role_seconds(
    seconds: float,
    *,
    role: str,
    truth: Mapping[str, Any],
) -> float:
    if role == "inside":
        return float(seconds)
    inside = truth["source_videos"]["inside"]
    outside = truth["source_videos"]["outside"]
    timebase = truth.get("timebase")
    mode = (
        str(timebase.get("mode"))
        if isinstance(timebase, Mapping) and timebase.get("mode") is not None
        else "legacy_normalized_position"
    )
    master_index = int(round(float(seconds) * float(inside["fps"])))
    master_index = max(0, min(int(inside["frames"]) - 1, master_index))
    if mode == "paired_media_time":
        return float(seconds)
    if mode in {"shared_frame_index", "paired_media_time"}:
        outside_index = max(0, min(int(outside["frames"]) - 1, master_index))
        return outside_index / float(outside["fps"])
    if mode != "legacy_normalized_position":
        raise ValueError(f"unsupported installed Passage timebase mode: {mode!r}")
    outside_index = int(
        round(
            master_index
            / max(1, int(inside["frames"]) - 1)
            * max(0, int(outside["frames"]) - 1)
        )
    )
    return outside_index / float(outside["fps"])


def _role_seconds_to_master_seconds(
    seconds: float,
    *,
    role: str,
    truth: Mapping[str, Any],
) -> float:
    """Invert the offline installed-camera truth alignment onto the inside clock.

    This is exact for the shared-frame-index contract and the integer mapping
    used by ``_master_seconds_to_role_seconds`` up to the unavoidable rounding
    of the legacy normalized-position receipt. It is an offline review aid only
    for legacy material and does not create a validated capture-time clock.
    """
    if role == "inside":
        return float(seconds)
    inside = truth["source_videos"]["inside"]
    outside = truth["source_videos"]["outside"]
    timebase = truth.get("timebase")
    mode = (
        str(timebase.get("mode"))
        if isinstance(timebase, Mapping) and timebase.get("mode") is not None
        else "legacy_normalized_position"
    )
    outside_index = int(round(float(seconds) * float(outside["fps"])))
    outside_index = max(0, min(int(outside["frames"]) - 1, outside_index))
    if mode == "paired_media_time":
        return float(seconds)
    if mode in {"shared_frame_index", "paired_media_time"}:
        master_index = max(0, min(int(inside["frames"]) - 1, outside_index))
        return master_index / float(inside["fps"])
    if mode != "legacy_normalized_position":
        raise ValueError(f"unsupported installed Passage timebase mode: {mode!r}")
    master_index = int(
        round(
            outside_index
            / max(1, int(outside["frames"]) - 1)
            * max(0, int(inside["frames"]) - 1)
        )
    )
    return master_index / float(inside["fps"])


def _timing_report(truth: Mapping[str, Any]) -> dict[str, Any]:
    timebase = truth.get("timebase")
    raw = dict(timebase) if isinstance(timebase, Mapping) else {}
    mode = str(raw.get("mode") or "legacy_normalized_position")
    if mode == "paired_media_time":
        inside = truth["source_videos"]["inside"]
        outside = truth["source_videos"]["outside"]
        usable = (
            int(inside["frames"]) == int(outside["frames"])
            and math.isclose(
                float(inside["fps"]),
                float(outside["fps"]),
                rel_tol=0.0,
                abs_tol=1e-6,
            )
        )
        return {
            "mode": mode,
            "source": "paired recorder media time",
            "cross_camera_timing_usable": usable,
            "cross_camera_settlement_performed": False,
            "reason": (
                "A/B media were reviewed on one paired media timeline with equal frame "
                "count and FPS"
                if usable
                else "paired-media-time truth requires equal A/B frame count and FPS"
            ),
            "note": raw.get("note"),
        }
    if mode in {"shared_frame_index", "paired_media_time"}:
        inside = truth["source_videos"]["inside"]
        outside = truth["source_videos"]["outside"]
        usable = (
            int(inside["frames"]) == int(outside["frames"])
            and math.isclose(
                float(inside["fps"]),
                float(outside["fps"]),
                rel_tol=0.0,
                abs_tol=1e-6,
            )
        )
        return {
            "mode": mode,
            "source": (
                "paired recorder media timeline"
                if mode == "paired_media_time"
                else "paired recorder frame index"
            ),
            "cross_camera_timing_usable": usable,
            "cross_camera_settlement_performed": False,
            "reason": (
                "A/B files have equal frame count and FPS from one paired recorder session; "
                + (
                    "reviewed media seconds share one offline replay timeline"
                    if mode == "paired_media_time"
                    else "frame index is a shared offline replay clock"
                )
                if usable
                else f"{mode} truth requires equal A/B frame count and FPS"
            ),
            "note": raw.get("note"),
        }
    if mode == "legacy_normalized_position":
        return {
            "mode": mode,
            "source": "legacy fixed-FPS camera timelines",
            "cross_camera_timing_usable": False,
            "cross_camera_settlement_performed": False,
            "reason": (
                "legacy A/B files do not share preserved capture timestamps; human truth "
                "supplies only offline normalized-frame alignment"
            ),
            "note": raw.get("note"),
        }
    raise ValueError(f"unsupported installed Passage timebase mode: {mode!r}")


def _event_interval_for_role(
    event: Mapping[str, Any],
    *,
    role: str,
    truth: Mapping[str, Any],
) -> tuple[float, float]:
    return (
        _master_seconds_to_role_seconds(float(event["start_seconds"]), role=role, truth=truth),
        _master_seconds_to_role_seconds(float(event["end_seconds"]), role=role, truth=truth),
    )


def _window_summary(window: LifecycleWindow) -> dict[str, Any]:
    return {
        "slot_id": window.slot_id,
        "camera_role": window.camera_role,
        "local_track_id": window.local_track_id,
        "boundary": window.boundary,
        "evidence_timestamp_ms": round(float(window.evidence_timestamp_ms), 6),
        "decision_timestamp_ms": round(float(window.decision_timestamp_ms), 6),
        "evidence_frame_index": int(window.evidence_frame_index),
        "decision_frame_index": int(window.decision_frame_index),
        "sequence_steps": len(window.features),
    }


def _distance_to_interval(value: float, start: float, end: float) -> float:
    if value < start:
        return start - value
    if value > end:
        return value - end
    return 0.0


def _event_lifecycle_diagnostics(
    truth: Mapping[str, Any],
    windows_by_role: Mapping[str, Sequence[LifecycleWindow]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event in truth.get("events", []):
        direction = str(event["direction"])
        source_role = "outside" if direction == "entry" else "inside"
        destination_role = "inside" if direction == "entry" else "outside"
        endpoints = []
        for role, boundary, endpoint in (
            (source_role, "end", "source"),
            (destination_role, "start", "destination"),
        ):
            start_s, end_s = _event_interval_for_role(event, role=role, truth=truth)
            candidates = [
                window
                for window in windows_by_role.get(role, ())
                if window.boundary == boundary
            ]
            nearest = min(
                candidates,
                key=lambda item: (
                    _distance_to_interval(item.evidence_timestamp_ms / 1000.0, start_s, end_s),
                    abs(item.evidence_timestamp_ms / 1000.0 - (start_s + end_s) / 2.0),
                ),
                default=None,
            )
            endpoint_row: dict[str, Any] = {
                "endpoint": endpoint,
                "camera_role": role,
                "boundary": boundary,
                "truth_interval_seconds": [round(start_s, 6), round(end_s, 6)],
                "candidate_windows": len(candidates),
                "nearest": None,
            }
            if nearest is not None:
                evidence_s = nearest.evidence_timestamp_ms / 1000.0
                distance_s = _distance_to_interval(evidence_s, start_s, end_s)
                summary = _window_summary(nearest)
                summary["evidence_distance_to_truth_interval_seconds"] = round(distance_s, 6)
                summary["retirement_confirmation_delay_seconds"] = (
                    round((nearest.decision_timestamp_ms - nearest.evidence_timestamp_ms) / 1000.0, 6)
                    if boundary == "end"
                    else None
                )
                endpoint_row["nearest"] = summary
            endpoints.append(endpoint_row)
        rows.append(
            {
                "event_id": str(event["event_id"]),
                "direction": direction,
                "master_truth_interval_seconds": [
                    float(event["start_seconds"]),
                    float(event["end_seconds"]),
                ],
                "endpoints": endpoints,
            }
        )
    return rows


def _negative_interval_counts(
    truth: Mapping[str, Any],
    windows_by_role: Mapping[str, Sequence[LifecycleWindow]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for interval in truth.get("hard_negative_intervals", []):
        counts: dict[str, dict[str, int]] = {}
        for role in ("inside", "outside"):
            start_s, end_s = (
                _master_seconds_to_role_seconds(
                    float(interval[key]), role=role, truth=truth
                )
                for key in ("start_seconds", "end_seconds")
            )
            counts[role] = {
                boundary: sum(
                    1
                    for window in windows_by_role.get(role, ())
                    if window.boundary == boundary
                    and start_s <= window.evidence_timestamp_ms / 1000.0 <= end_s
                )
                for boundary in ("start", "end")
            }
        rows.append(
            {
                "master_interval_seconds": [
                    float(interval["start_seconds"]),
                    float(interval["end_seconds"]),
                ],
                "description": str(interval.get("description", "")),
                "lifecycle_opportunities": counts,
            }
        )
    return rows


def replay_installed_session(
    *,
    config_path: Path,
    inside_video: Path,
    outside_video: Path,
    ground_truth_path: Path | None,
    output_dir: Path,
    source_only_session_id: str | None = None,
) -> dict[str, Any]:
    if ground_truth_path is not None:
        if source_only_session_id is not None:
            raise ValueError("choose ground_truth_path or source_only_session_id, not both")
        truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
        sources = {
            "inside": _verify_source(inside_video, truth=truth, role="inside"),
            "outside": _verify_source(outside_video, truth=truth, role="outside"),
        }
        evidence_mode = "reviewed_ground_truth_bound"
    else:
        if source_only_session_id is None:
            raise ValueError("replay requires ground_truth_path or source_only_session_id")
        truth, sources = _source_only_contract(
            inside_video=inside_video,
            outside_video=outside_video,
            session_id=source_only_session_id,
        )
        evidence_mode = "source_only_discovery"
    production = load_production_config(config_path)
    app = production.app
    tracker = create_person_tracker(
        app,
        frame_rates=[sources["inside"]["fps"], sources["outside"]["fps"]],
    )
    captures = {
        "A": cv2.VideoCapture(str(inside_video)),
        "B": cv2.VideoCapture(str(outside_video)),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_paths = {
        "A": output_dir / "camera_A.samples.jsonl.gz",
        "B": output_dir / "camera_B.samples.jsonl.gz",
    }
    partial_trace_paths = {
        slot_id: path.with_name(path.name + ".partial")
        for slot_id, path in trace_paths.items()
    }
    for path in partial_trace_paths.values():
        path.unlink(missing_ok=True)
    trace_handles = {
        slot_id: gzip.open(partial_trace_paths[slot_id], "wt", encoding="utf-8")
        for slot_id in trace_paths
    }
    frame_indices = {"A": 0, "B": 0}
    run_ids = {"A": "installed-replay-A", "B": "installed-replay-B"}
    try:
        while True:
            frames: list[Any] = []
            stream_indices: list[int] = []
            slots: list[str] = []
            for slot_id, stream_index in (("A", 0), ("B", 1)):
                ok, frame = captures[slot_id].read()
                if ok and frame is not None:
                    frames.append(frame)
                    stream_indices.append(stream_index)
                    slots.append(slot_id)
            if not frames:
                break
            detector_frames = [
                prepare_detector_frame_for_shape(frame, REPLAY_DETECTOR_SHAPE)
                for frame in frames
            ]
            tracked = tracker.track_frames(
                frames,
                stream_indices,
                detector_frames=detector_frames,
            )
            for slot_id, stream_index, frame, result in zip(
                slots, stream_indices, frames, tracked, strict=True
            ):
                tracks = result.person_tracks
                frame_index = frame_indices[slot_id]
                role = CAMERA_ROLES[slot_id]
                fps = float(sources[role]["fps"])
                timestamp_ms = frame_index * 1000.0 / fps
                sample = _camera_sample(
                    slot_id=slot_id,
                    camera_role=role,
                    frame_index=frame_index,
                    timestamp_ms=timestamp_ms,
                    frame_size=(int(frame.shape[1]), int(frame.shape[0])),
                    tracks=tracks,
                    tracker_state=tracker_lifecycle_snapshot(tracker.trackers[stream_index]),
                    run_id=run_ids[slot_id],
                )
                trace_handles[slot_id].write(json.dumps(sample, separators=(",", ":")) + "\n")
                frame_indices[slot_id] += 1
    finally:
        for handle in trace_handles.values():
            handle.close()
        for capture in captures.values():
            capture.release()
        close = getattr(tracker, "close", None)
        if callable(close):
            close()

    expected_counts = {"A": sources["inside"]["frames"], "B": sources["outside"]["frames"]}
    if frame_indices != expected_counts:
        raise RuntimeError(
            f"replay decoded unexpected frame counts: expected {expected_counts}, got {frame_indices}"
        )
    for slot_id, path in trace_paths.items():
        partial_trace_paths[slot_id].replace(path)

    windows_by_role: dict[str, tuple[LifecycleWindow, ...]] = {}
    camera_reports: dict[str, Any] = {}
    for slot_id, role in CAMERA_ROLES.items():
        with gzip.open(trace_paths[slot_id], "rt", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        tape = recorded_runtime_tape(rows, camera_roles={slot_id: role})
        windows, counters = lifecycle_windows(
            tape,
            sample_hz=10.0,
            history_seconds=5.0,
            start_observe_seconds=1.0,
            min_sequence_steps=2,
        )
        windows_by_role[role] = windows
        camera_reports[slot_id] = {
            "camera_role": role,
            "source_frames": frame_indices[slot_id],
            "observations": len(tape.observations),
            "unique_local_tracks": len(
                {(row["slot_id"], row["local_track_id"]) for row in tape.observations}
            ),
            "terminal_boundary_kinds": {
                kind: sum(boundary.kind == kind for boundary in tape.boundaries)
                for kind in ("retired", "censored")
            },
            "lifecycle_window_boundaries": {
                boundary: sum(window.boundary == boundary for window in windows)
                for boundary in ("start", "end")
            },
            "counters": counters,
            "trace_file": trace_paths[slot_id].name,
        }
        del rows, tape

    report = {
        "schema_version": 1,
        "purpose": "Passage installed-camera production-person-stack lifecycle replay",
        "evidence_mode": evidence_mode,
        "human_truth_available": ground_truth_path is not None,
        "privacy": "camera-local tracker IDs only; no face, name, embedding, actor truth, or cross-camera identity enters replay state",
        "session_id": str(truth["session_id"]),
        "timing": _timing_report(truth),
        "production_stack": {
            "detector_runtime": getattr(tracker, "detector_runtime", None),
            "detector_runtime_artifact": getattr(tracker, "detector_runtime_artifact", None),
            "tracker_type": getattr(tracker, "tracker_type", None),
            "pose_backend": app.model.topdown_pose_backend,
        },
        "sources": sources,
        "cameras": camera_reports,
        "event_lifecycle_diagnostics": _event_lifecycle_diagnostics(truth, windows_by_role),
        "hard_negative_lifecycle_opportunities": _negative_interval_counts(truth, windows_by_role),
        "limits": [
            "This replays exact hash-bound installed-camera pixels through the current production person stack; it does not reproduce historical live tracker state.",
            (
                "The paired files have a validated shared offline replay clock; this replay preserves it for downstream anonymous settlement scoring."
                if _timing_report(truth).get("cross_camera_timing_usable")
                else "The source pair lacks a validated shared replay clock, so downstream anonymous settlement must not claim timing parity."
            ),
            "Human event windows are used only after camera-local runtime tapes and lifecycle windows are built; they never repair or select runtime tracks.",
            "Clip terminal tracks remain censored unless TrackTrack retires them before the final source frame.",
            (
                "Source-only discovery asserts no crossing or noncrossing labels; separately reviewed truth is required before scoring."
                if ground_truth_path is None
                else "The supplied reviewed truth remains the only source of crossing/noncrossing labels."
            ),
        ],
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.passage.training.installed_replay",
        description=(
            "Replay hash-bound installed-camera video through the production person stack "
            "and preserve anonymous TrackTrack lifecycle evidence."
        ),
    )
    parser.add_argument("--config", type=Path, default=Path("pipeline/production/config.json"))
    parser.add_argument(
        "--session",
        type=Path,
        help="pulled recorder session directory; infers camera videos and session id",
    )
    parser.add_argument("--inside-video", type=Path)
    parser.add_argument("--outside-video", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ground-truth", type=Path)
    source.add_argument(
        "--source-only-session-id",
        help="development-only replay of equal-frame paired media without asserting human truth",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="trace directory; with --session defaults under pipeline/passage/review/output/replays",
    )
    args = parser.parse_args(argv)
    if args.session is not None:
        if args.inside_video is not None or args.outside_video is not None:
            parser.error("--session cannot be combined with --inside-video/--outside-video")
        inside_video, outside_video, session_id = _recording_session_media(args.session)
        source_only_session_id = args.source_only_session_id or (
            None if args.ground_truth is not None else session_id
        )
        output = args.output or _REPLAY_OUTPUT_ROOT / session_id
    else:
        if args.inside_video is None or args.outside_video is None:
            parser.error("use --session or provide both --inside-video and --outside-video")
        if args.ground_truth is None and args.source_only_session_id is None:
            parser.error("raw video paths require --ground-truth or --source-only-session-id")
        inside_video = args.inside_video
        outside_video = args.outside_video
        source_only_session_id = args.source_only_session_id
        if args.output is None:
            parser.error("--output is required when replaying explicit video paths")
        output = args.output
    report = replay_installed_session(
        config_path=args.config,
        inside_video=inside_video,
        outside_video=outside_video,
        ground_truth_path=args.ground_truth,
        output_dir=output,
        source_only_session_id=source_only_session_id,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
