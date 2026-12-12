"""Bounded installed-recording evidence for Passage development.

This reads exact-frame recorder sidecars only. It reports runtime-visible geometry,
timing, tracker association, and pose-confidence residuals, then proves that the
same identity-free RuntimeTape/lifecycle path accepts the recording. It never
exports recognition identity or treats clip disappearance as tracker death. New
sidecars can additionally confirm sampled production TrackTrack retirement state.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.recording.sidecars import camera_evidence_unavailable, loads_person_sample, open_jsonl_text
from pipeline.recording.timing import sample_capture_ns

from pipeline.passage.training.runtime_tape import lifecycle_windows, recorded_runtime_tape


CAMERA_ROLES = {"A": "inside", "B": "outside"}


def _quantiles(values: Sequence[float]) -> dict[str, float | None]:
    finite = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not finite:
        return {name: None for name in ("min", "p05", "p50", "p95", "p99", "max")}

    def at(fraction: float) -> float:
        if len(finite) == 1:
            return finite[0]
        position = fraction * (len(finite) - 1)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return finite[lower]
        weight = position - lower
        return finite[lower] * (1.0 - weight) + finite[upper] * weight

    return {
        "min": round(finite[0], 6),
        "p05": round(at(0.05), 6),
        "p50": round(at(0.50), 6),
        "p95": round(at(0.95), 6),
        "p99": round(at(0.99), 6),
        "max": round(finite[-1], 6),
    }


def _samples_path(session: Path) -> Path:
    manifest_path = session / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        name = str(manifest.get("samples_file") or "samples.jsonl").strip()
        if name and Path(name).name == name:
            candidate = session / name
            if candidate.is_file():
                return candidate
    for name in ("samples.jsonl", "samples.jsonl.gz"):
        candidate = session / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"recording samples sidecar missing: {session}")


def _read_samples(session: Path) -> tuple[Path, list[dict[str, Any]]]:
    path = _samples_path(session)
    rows: list[dict[str, Any]] = []
    with open_jsonl_text(path) as handle:
        for line in handle:
            if line.strip():
                value = loads_person_sample(line)
                if isinstance(value, dict):
                    rows.append(value)
    if not rows:
        raise RuntimeError(f"recording samples sidecar is empty: {path}")
    return path, rows


def _bbox_iou(left: Sequence[float], right: Sequence[float]) -> float:
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, float(left[2]) - float(left[0])) * max(0.0, float(left[3]) - float(left[1]))
    right_area = max(0.0, float(right[2]) - float(right[0])) * max(0.0, float(right[3]) - float(right[1]))
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _camera_report(samples: Sequence[Mapping[str, Any]], slot_id: str) -> dict[str, Any]:
    role = CAMERA_ROLES[slot_id]
    confidences: list[float] = []
    bbox_heights: list[float] = []
    bbox_widths: list[float] = []
    bottoms: list[float] = []
    edge_clearances: dict[str, list[float]] = {
        "left": [],
        "top": [],
        "right": [],
        "bottom": [],
    }
    observation_age_ms: list[float] = []
    association_costs: list[float] = []
    pose_confidences: list[float] = []
    confident_pose_span_iou: list[float] = []
    track_timestamps: dict[int, list[float]] = defaultdict(list)
    track_boxes: dict[int, list[tuple[int, float, tuple[float, float, float, float]]]] = defaultdict(list)
    stages: Counter[str] = Counter()
    frame_sizes: Counter[tuple[int, int]] = Counter()
    unique_tracks: set[int] = set()
    clipped = Counter()
    association_ambiguous = 0
    track_rows = 0
    track_rows_with_pose = 0
    joints_total = 0
    joints_at_025 = 0
    joints_at_050 = 0
    confident_joints_outside = 0
    recording_available = 0
    recording_status_rows = 0
    unavailable = 0
    detector_signal_usable = 0
    detector_signal_rows = 0
    max_simultaneous = 0
    tracker_lifecycle_rows = 0

    for sample in samples:
        camera_root = sample.get(slot_id)
        if isinstance(camera_root, Mapping):
            if isinstance(camera_root.get("recording_available"), bool):
                recording_status_rows += 1
                recording_available += int(camera_root["recording_available"])
            signal = camera_root.get("detector_signal")
            if isinstance(signal, Mapping) and isinstance(signal.get("usable"), bool):
                detector_signal_rows += 1
                detector_signal_usable += int(signal.get("usable") is True)
            captured_at_ns = camera_root.get("captured_at_ns")
        else:
            captured_at_ns = None

        if camera_evidence_unavailable(sample, slot_id):
            unavailable += 1
            continue
        if isinstance(camera_root, Mapping) and isinstance(camera_root.get("tracker_lifecycle"), Mapping):
            tracker_lifecycle_rows += 1
        tracks_root = sample.get("tracks")
        stream = tracks_root.get(slot_id) if isinstance(tracks_root, Mapping) else None
        if not isinstance(stream, Mapping):
            continue
        frame_size = stream.get("frame_size")
        if not isinstance(frame_size, Sequence) or len(frame_size) != 2:
            continue
        width, height = int(frame_size[0]), int(frame_size[1])
        if width <= 0 or height <= 0:
            continue
        frame_sizes[(width, height)] += 1
        tracks = stream.get("tracks")
        tracks = tracks if isinstance(tracks, Sequence) else ()
        max_simultaneous = max(max_simultaneous, len(tracks))

        for track in tracks:
            if not isinstance(track, Mapping):
                continue
            track_id = track.get("track_id")
            bbox = track.get("bbox")
            confidence = track.get("confidence")
            timestamp_ms = track.get("timestamp_ms")
            if not isinstance(track_id, int) or not isinstance(bbox, Sequence) or len(bbox) != 4:
                continue
            if not isinstance(confidence, (int, float)) or not isinstance(timestamp_ms, (int, float)):
                continue
            x1, y1, x2, y2 = (float(value) for value in bbox)
            track_rows += 1
            unique_tracks.add(track_id)
            confidences.append(float(confidence))
            bbox_widths.append(max(0.0, x2 - x1) / width)
            bbox_heights.append(max(0.0, y2 - y1) / height)
            bottoms.append(y2 / height)
            edge_clearances["left"].append(max(0.0, x1) / width)
            edge_clearances["top"].append(max(0.0, y1) / height)
            edge_clearances["right"].append(max(0.0, width - x2) / width)
            edge_clearances["bottom"].append(max(0.0, height - y2) / height)
            track_timestamps[track_id].append(float(timestamp_ms))
            sample_index = sample.get("sample_index")
            if isinstance(sample_index, int):
                track_boxes[track_id].append(
                    (sample_index, float(timestamp_ms), (x1, y1, x2, y2))
                )
            clipped["left"] += int(x1 <= 1.0)
            clipped["top"] += int(y1 <= 1.0)
            clipped["right"] += int(x2 >= width - 1.0)
            clipped["bottom"] += int(y2 >= height - 1.0)
            if isinstance(captured_at_ns, int):
                observation_age_ms.append(float(captured_at_ns) / 1_000_000.0 - float(timestamp_ms))

            association = track.get("track_association")
            if isinstance(association, Mapping):
                stage = association.get("stage")
                stages[str(stage) if stage is not None else "none"] += 1
                cost = association.get("cost")
                if isinstance(cost, (int, float)):
                    association_costs.append(float(cost))
                association_ambiguous += int(association.get("ambiguous") is True)

            pose = track.get("pose_keypoints")
            if not isinstance(pose, Sequence) or isinstance(pose, (str, bytes)):
                continue
            valid_points: list[tuple[float, float, float]] = []
            for point in pose[:17]:
                if not isinstance(point, Sequence) or isinstance(point, (str, bytes)) or len(point) < 3:
                    continue
                px, py, pc = float(point[0]), float(point[1]), float(point[2])
                if not all(math.isfinite(value) for value in (px, py, pc)):
                    continue
                pc = min(1.0, max(0.0, pc))
                valid_points.append((px, py, pc))
                pose_confidences.append(pc)
                joints_total += 1
                if pc >= 0.25:
                    joints_at_025 += 1
                    confident_joints_outside += int(px < x1 or px > x2 or py < y1 or py > y2)
                if pc >= 0.50:
                    joints_at_050 += 1
            confident = [(px, py) for px, py, pc in valid_points if pc >= 0.25]
            if confident:
                track_rows_with_pose += 1
                xs = [point[0] for point in confident]
                ys = [point[1] for point in confident]
                confident_pose_span_iou.append(
                    _bbox_iou((min(xs), min(ys), max(xs), max(ys)), (x1, y1, x2, y2))
                )

    gaps: list[float] = []
    for timestamps in track_timestamps.values():
        distinct = sorted(set(timestamps))
        gaps.extend(right - left for left, right in zip(distinct, distinct[1:]) if right > left)

    adjacent_box_iou: list[float] = []
    adjacent_abs_log_area_ratio: list[float] = []
    adjacent_abs_log_height_ratio: list[float] = []
    for rows in track_boxes.values():
        ordered = sorted(rows, key=lambda row: (row[0], row[1]))
        for left, right in zip(ordered, ordered[1:]):
            if right[0] != left[0] + 1:
                continue
            left_box = left[2]
            right_box = right[2]
            left_width = max(1.0, left_box[2] - left_box[0])
            left_height = max(1.0, left_box[3] - left_box[1])
            right_width = max(1.0, right_box[2] - right_box[0])
            right_height = max(1.0, right_box[3] - right_box[1])
            adjacent_box_iou.append(_bbox_iou(left_box, right_box))
            adjacent_abs_log_area_ratio.append(
                abs(math.log((right_width * right_height) / (left_width * left_height)))
            )
            adjacent_abs_log_height_ratio.append(abs(math.log(right_height / left_height)))

    denominator = max(1, track_rows)
    return {
        "slot_id": slot_id,
        "camera_role": role,
        "frame_sizes": [
            {"width": width, "height": height, "samples": count}
            for (width, height), count in sorted(frame_sizes.items())
        ],
        "sample_rows": len(samples),
        "evidence_unavailable_samples": unavailable,
        "recording_status_samples": recording_status_rows,
        "recording_available_fraction": (
            round(recording_available / recording_status_rows, 6) if recording_status_rows else None
        ),
        "detector_signal_usable_fraction": (
            round(detector_signal_usable / detector_signal_rows, 6) if detector_signal_rows else None
        ),
        "track_rows": track_rows,
        "unique_local_tracks": len(unique_tracks),
        "max_simultaneous_tracks": max_simultaneous,
        "tracker_lifecycle_sample_fraction": round(
            tracker_lifecycle_rows / len(samples), 6
        ),
        "detection_confidence": _quantiles(confidences),
        "bbox_height_fraction": _quantiles(bbox_heights),
        "bbox_width_fraction": _quantiles(bbox_widths),
        "bbox_bottom_fraction": _quantiles(bottoms),
        "edge_clip_fraction": {
            edge: round(count / denominator, 6) for edge, count in sorted(clipped.items())
        },
        "edge_clearance_fraction": {
            edge: _quantiles(values) for edge, values in sorted(edge_clearances.items())
        },
        "track_observation_age_ms": _quantiles(observation_age_ms),
        "distinct_track_update_gap_ms": _quantiles(gaps),
        "adjacent_track_bbox_pairs": len(adjacent_box_iou),
        "adjacent_track_bbox_iou": _quantiles(adjacent_box_iou),
        "adjacent_track_abs_log_area_ratio": _quantiles(adjacent_abs_log_area_ratio),
        "adjacent_track_abs_log_height_ratio": _quantiles(adjacent_abs_log_height_ratio),
        "association_stage_counts": dict(sorted(stages.items())),
        "association_cost": _quantiles(association_costs),
        "association_ambiguous_fraction": round(association_ambiguous / denominator, 6),
        "pose_track_row_fraction": round(track_rows_with_pose / denominator, 6),
        "pose_joint_confidence": _quantiles(pose_confidences),
        "pose_joint_fraction_at_least_0_25": round(joints_at_025 / max(1, joints_total), 6),
        "pose_joint_fraction_at_least_0_50": round(joints_at_050 / max(1, joints_total), 6),
        "confident_pose_joint_outside_track_fraction": round(
            confident_joints_outside / max(1, joints_at_025), 6
        ),
        "confident_pose_span_iou_with_track_bbox": _quantiles(confident_pose_span_iou),
    }


def inspect_session(session: Path) -> dict[str, Any]:
    session = Path(session).resolve()
    samples_path, samples = _read_samples(session)
    capture_skews = [
        float(row["capture_skew_ms"])
        for row in samples
        if isinstance(row.get("capture_skew_ms"), (int, float))
    ]
    sample_times_ns = [
        int(row["recorded_at_monotonic_ns"])
        for row in samples
        if isinstance(row.get("recorded_at_monotonic_ns"), int)
    ]
    source_times_ns = [sample_capture_ns(row, legacy_fallback=False) for row in samples]
    has_capture = any(value is not None for value in source_times_ns)
    duration_clock = source_times_ns if has_capture else sample_times_ns

    def gaps(values):
        return _quantiles([
            (right - left) / 1_000_000.0 for left, right in zip(values, values[1:])
            if left is not None and right is not None and right > left
        ])

    tape = recorded_runtime_tape(samples, camera_roles=CAMERA_ROLES)
    windows, counters = lifecycle_windows(
        tape,
        sample_hz=10.0,
        history_seconds=5.0,
        start_observe_seconds=1.0,
        min_sequence_steps=2,
    )
    return {
        "session_id": session.name,
        "samples_file": samples_path.name,
        "sample_rows": len(samples),
        "duration_seconds": (
            round((duration_clock[-1] - duration_clock[0]) / 1e9, 6)
            if duration_clock and duration_clock[0] is not None and duration_clock[-1] is not None
            else None
        ),
        "duration_basis": "pair_capture" if has_capture else "recorder_legacy",
        "pair_source_gap_ms": gaps(source_times_ns),
        "recorder_sample_gap_ms": gaps(sample_times_ns),
        "capture_skew_ms": _quantiles(capture_skews),
        "cameras": {
            slot_id: _camera_report(samples, slot_id) for slot_id in CAMERA_ROLES
        },
        "runtime_tape": {
            "observations": len(tape.observations),
            "terminal_boundaries": len(tape.boundaries),
            "terminal_boundary_kinds": dict(Counter(boundary.kind for boundary in tape.boundaries)),
            "lifecycle_windows": len(windows),
            "lifecycle_window_boundaries": dict(Counter(window.boundary for window in windows)),
            "counters": counters,
        },
    }


def inspect_sessions(sessions: Sequence[Path]) -> dict[str, Any]:
    rows = [inspect_session(session) for session in sessions]
    return {
        "schema_version": 4,
        "purpose": "Passage bounded installed-camera development evidence",
        "privacy": "identity fields are neither read into Passage runtime tape nor exported in this report",
        "session_count": len(rows),
        "sessions": rows,
        "limits": [
            "sidecars preserve post-TrackTrack tracks, not raw detector candidates; duplicate/merge rates are not identifiable",
            "pose sidecars preserve production-associated keypoints but no external pose ground truth; coordinate error rates are not identifiable",
            "missing availability flags are unknown; explicit outages are not negative tracker evidence",
            "older sidecars without tracker_lifecycle snapshots cannot confirm retirement and remain censored",
            "recorded retirement time is the first sampled post-retirement confirmation; the exact TrackTrack retirement tick is bounded by recorder cadence",
            "camera optical-axis pitch is not measured by these sidecars",
        ],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage evidence",
        description="Summarize bounded installed-recording evidence without identity or model scoring.",
    )
    parser.add_argument("--session", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = inspect_sessions(args.session)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
