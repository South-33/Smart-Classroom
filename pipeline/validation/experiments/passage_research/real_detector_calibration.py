"""Calibrate passage-observation stress from saved real detector/tracker traces.

Research-only.  The tracker trace is used only to identify which raw YOLO
detection belongs to a persistent local person track.  Tracker boxes are not
treated as box ground truth.  Reported temporal box statistics are measured
between raw detections that support the same tracker track on successive
frames, and detector dropout is inferred when a tracker remains present but no
raw detection overlaps it sufficiently.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence


FRAME_WIDTH = 1920.0
FRAME_HEIGHT = 1080.0
HEIGHT_BANDS = (
    "lt_0.20",
    "0.20_to_0.30",
    "0.30_to_0.35",
    "0.35_to_0.40",
    "0.40_to_0.45",
    "ge_0.45",
)


def _height_band(height_fraction: float) -> str:
    if height_fraction < 0.20:
        return "lt_0.20"
    if height_fraction < 0.30:
        return "0.20_to_0.30"
    if height_fraction < 0.35:
        return "0.30_to_0.35"
    if height_fraction < 0.40:
        return "0.35_to_0.40"
    if height_fraction < 0.45:
        return "0.40_to_0.45"
    return "ge_0.45"


def _iou(left: Sequence[float], right: Sequence[float]) -> float:
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0.0:
        return 0.0
    left_area = max(0.0, float(left[2]) - float(left[0])) * max(
        0.0, float(left[3]) - float(left[1])
    )
    right_area = max(0.0, float(right[2]) - float(right[0])) * max(
        0.0, float(right[3]) - float(right[1])
    )
    return intersection / max(1e-9, left_area + right_area - intersection)


def _quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * min(1.0, max(0.0, q))
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _summary(values: Sequence[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": None if not values else sum(values) / len(values),
        "p05": _quantile(values, 0.05),
        "p10": _quantile(values, 0.10),
        "p50": _quantile(values, 0.50),
        "p90": _quantile(values, 0.90),
        "p95": _quantile(values, 0.95),
        "p99": _quantile(values, 0.99),
        "max": None if not values else max(values),
    }


def _box_observables(box: Sequence[float]) -> dict[str, float | bool]:
    x1, y1, x2, y2 = (float(value) for value in box[:4])
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    return {
        "center_x": ((x1 + x2) * 0.5) / FRAME_WIDTH,
        "center_y": ((y1 + y2) * 0.5) / FRAME_HEIGHT,
        "width_fraction": width / FRAME_WIDTH,
        "height_fraction": height / FRAME_HEIGHT,
        "edge_clipped": x1 <= 2.0 or y1 <= 2.0 or x2 >= FRAME_WIDTH - 2.0 or y2 >= FRAME_HEIGHT - 2.0,
    }


def _load_trace(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _match_detection(
    track_box: Sequence[float], detections: Sequence[Sequence[float]], minimum_iou: float
) -> tuple[int | None, float]:
    if not detections:
        return None, 0.0
    scores = [_iou(track_box, row) for row in detections]
    best_index = max(range(len(scores)), key=scores.__getitem__)
    best = float(scores[best_index])
    return (best_index, best) if best >= minimum_iou else (None, best)


def _assign_detections_to_tracks(
    track_boxes: Sequence[Sequence[float]],
    detections: Sequence[Sequence[float]],
    minimum_iou: float,
) -> dict[int, int]:
    """Return a one-to-one greedy IoU assignment, track index -> detection index."""

    candidates: list[tuple[float, int, int]] = []
    for track_index, track_box in enumerate(track_boxes):
        for detection_index, row in enumerate(detections):
            score = _iou(track_box, row)
            if score >= minimum_iou:
                candidates.append((score, track_index, detection_index))
    assignments: dict[int, int] = {}
    used_detections: set[int] = set()
    for _score, track_index, detection_index in sorted(candidates, reverse=True):
        if track_index in assignments or detection_index in used_detections:
            continue
        assignments[track_index] = detection_index
        used_detections.add(detection_index)
    return assignments


def _burst_lengths(supported: Sequence[bool]) -> list[int]:
    bursts: list[int] = []
    current = 0
    for value in supported:
        if value:
            if current:
                bursts.append(current)
                current = 0
        else:
            current += 1
    if current:
        bursts.append(current)
    return bursts


def _low_confidence_bursts(
    records: Sequence[dict[str, Any]],
    *,
    high_confidence_threshold: float = 0.30,
) -> list[int]:
    bursts: list[int] = []
    current = 0
    previous_frame: int | None = None
    for item in records:
        frame_index = int(item["frame_index"])
        if previous_frame is not None and frame_index != previous_frame + 1:
            if current:
                bursts.append(current)
                current = 0
        is_low = bool(item.get("supported")) and float(
            item.get("confidence", high_confidence_threshold)
        ) < high_confidence_threshold
        if is_low:
            current += 1
        elif current:
            bursts.append(current)
            current = 0
        previous_frame = frame_index
    if current:
        bursts.append(current)
    return bursts


def analyze_session4(
    *,
    detection_paths: dict[str, Path],
    trace_path: Path,
    minimum_iou: float = 0.35,
    low_confidence_threshold: float = 0.05,
    high_confidence_threshold: float = 0.30,
) -> dict[str, Any]:
    trace = _load_trace(trace_path)
    detections_by_slot: dict[str, dict[str, Any]] = {
        slot: json.loads(path.read_text(encoding="utf-8"))
        for slot, path in detection_paths.items()
    }

    results: dict[str, Any] = {}
    for slot, detector_payload in detections_by_slot.items():
        per_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
        matched_detection_confidences: list[float] = []
        matched_height_fractions: list[float] = []
        matched_width_fractions: list[float] = []
        best_iou_when_unsupported: list[float] = []
        temporal_center_step: list[float] = []
        temporal_log_width_step: list[float] = []
        temporal_log_height_step: list[float] = []
        temporal_confidence_step: list[float] = []
        temporal_center_second_difference: list[float] = []
        temporal_log_width_second_difference: list[float] = []
        temporal_log_height_second_difference: list[float] = []
        edge_supported = Counter()
        edge_confidence: dict[str, list[float]] = defaultdict(list)
        unmatched_detection_confidence: list[float] = []
        unmatched_detection_frames = 0
        unmatched_overlap_with_matched_detection: list[float] = []
        unmatched_overlap_with_track: list[float] = []
        unmatched_categories = Counter()
        total_raw_detections = 0
        scale_bins = {
            "small_lt_0.20": Counter(),
            "medium_0.20_0.45": Counter(),
            "large_ge_0.45": Counter(),
        }
        confidence_by_scale: dict[str, list[float]] = defaultdict(list)
        confidence_by_height_band: dict[str, list[float]] = defaultdict(list)

        for pair in trace:
            frame_payload = pair.get(slot) or {}
            frame_index = frame_payload.get("frame_index")
            if frame_index is None:
                continue
            raw = detector_payload["frames"].get(str(frame_index), [])
            total_raw_detections += len(raw)
            tracks = frame_payload.get("tracks", [])
            track_boxes = [track["bbox"] for track in tracks]
            assignments = _assign_detections_to_tracks(track_boxes, raw, minimum_iou)
            matched_detection_indices = set(assignments.values())
            matched_rows = [raw[index] for index in sorted(matched_detection_indices)]
            frame_unmatched = 0
            for row_index, row in enumerate(raw):
                if row_index not in matched_detection_indices:
                    unmatched_detection_confidence.append(float(row[4]))
                    detector_overlap = max((_iou(row, other) for other in matched_rows), default=0.0)
                    track_overlap = max((_iou(row, box) for box in track_boxes), default=0.0)
                    unmatched_overlap_with_matched_detection.append(detector_overlap)
                    unmatched_overlap_with_track.append(track_overlap)
                    if detector_overlap >= 0.30:
                        unmatched_categories["strong_duplicate_overlap_ge_0.30"] += 1
                    elif detector_overlap >= 0.05:
                        unmatched_categories["partial_overlap_0.05_to_0.30"] += 1
                    else:
                        unmatched_categories["isolated_overlap_lt_0.05"] += 1
                    if float(row[4]) >= high_confidence_threshold:
                        unmatched_categories["high_confidence_ge_0.30"] += 1
                    frame_unmatched += 1
            if frame_unmatched:
                unmatched_detection_frames += 1
            for track_index, track in enumerate(tracks):
                track_id = int(track["track_id"])
                match_index = assignments.get(track_index)
                best_iou = max((_iou(track["bbox"], row) for row in raw), default=0.0)
                if match_index is None:
                    per_track[track_id].append(
                        {
                            "frame_index": frame_index,
                            "supported": False,
                            "best_iou": best_iou,
                        }
                    )
                    best_iou_when_unsupported.append(best_iou)
                    continue

                row = raw[match_index]
                observables = _box_observables(row)
                confidence = float(row[4])
                record = {
                    "frame_index": frame_index,
                    "supported": True,
                    "confidence": confidence,
                    "box": [float(value) for value in row[:4]],
                    **observables,
                }
                per_track[track_id].append(record)
                matched_detection_confidences.append(confidence)
                matched_height_fractions.append(float(observables["height_fraction"]))
                matched_width_fractions.append(float(observables["width_fraction"]))
                edge_supported["edge" if observables["edge_clipped"] else "interior"] += 1
                edge_confidence["edge" if observables["edge_clipped"] else "interior"].append(confidence)
                h = float(observables["height_fraction"])
                if h < 0.20:
                    scale_key = "small_lt_0.20"
                elif h < 0.45:
                    scale_key = "medium_0.20_0.45"
                else:
                    scale_key = "large_ge_0.45"
                scale_bins[scale_key]["supported"] += 1
                confidence_by_scale[scale_key].append(confidence)
                confidence_by_height_band[_height_band(h)].append(confidence)

        track_summaries: dict[str, Any] = {}
        all_bursts: list[int] = []
        all_low_confidence_bursts: list[int] = []
        for track_id, records in sorted(per_track.items()):
            records.sort(key=lambda item: item["frame_index"])
            supported = [bool(item["supported"]) for item in records]
            bursts = _burst_lengths(supported)
            low_confidence_bursts = _low_confidence_bursts(
                records,
                high_confidence_threshold=high_confidence_threshold,
            )
            all_bursts.extend(bursts)
            all_low_confidence_bursts.extend(low_confidence_bursts)
            previous: dict[str, Any] | None = None
            previous_previous: dict[str, Any] | None = None
            for item in records:
                if not item["supported"]:
                    previous_previous = None
                    previous = None
                    continue
                if previous is not None and int(item["frame_index"]) == int(previous["frame_index"]) + 1:
                    dx = float(item["center_x"]) - float(previous["center_x"])
                    dy = float(item["center_y"]) - float(previous["center_y"])
                    temporal_center_step.append(math.hypot(dx, dy))
                    temporal_log_width_step.append(
                        abs(math.log(float(item["width_fraction"]) / float(previous["width_fraction"])))
                    )
                    temporal_log_height_step.append(
                        abs(math.log(float(item["height_fraction"]) / float(previous["height_fraction"])))
                    )
                    temporal_confidence_step.append(abs(float(item["confidence"]) - float(previous["confidence"])))
                    if (
                        previous_previous is not None
                        and int(previous["frame_index"]) == int(previous_previous["frame_index"]) + 1
                    ):
                        ax = (
                            float(item["center_x"])
                            - 2.0 * float(previous["center_x"])
                            + float(previous_previous["center_x"])
                        )
                        ay = (
                            float(item["center_y"])
                            - 2.0 * float(previous["center_y"])
                            + float(previous_previous["center_y"])
                        )
                        temporal_center_second_difference.append(math.hypot(ax, ay))
                        current_log_width = math.log(float(item["width_fraction"]))
                        previous_log_width = math.log(float(previous["width_fraction"]))
                        previous_previous_log_width = math.log(float(previous_previous["width_fraction"]))
                        temporal_log_width_second_difference.append(
                            abs(current_log_width - 2.0 * previous_log_width + previous_previous_log_width)
                        )
                        current_log_height = math.log(float(item["height_fraction"]))
                        previous_log_height = math.log(float(previous["height_fraction"]))
                        previous_previous_log_height = math.log(float(previous_previous["height_fraction"]))
                        temporal_log_height_second_difference.append(
                            abs(current_log_height - 2.0 * previous_log_height + previous_previous_log_height)
                        )
                previous_previous = previous
                previous = item

            supported_count = sum(supported)
            track_summaries[str(track_id)] = {
                "frames": len(records),
                "supported_frames": supported_count,
                "support_rate": supported_count / max(1, len(records)),
                "missing_bursts": bursts,
                "maximum_missing_burst_frames": max(bursts, default=0),
                "low_confidence_bursts": low_confidence_bursts,
                "maximum_low_confidence_burst_frames": max(low_confidence_bursts, default=0),
            }

        # Scale and edge dropout cannot be estimated from unsupported raw
        # detections because there is no detector box by definition.  We report
        # support-side distributions only and keep that limitation explicit.
        results[slot] = {
            "source": {
                "detections": str(detection_paths[slot]),
                "detector_confidence_floor": detector_payload.get("confidence"),
                "detector_max_side": detector_payload.get("detector_max_side"),
                "fps": detector_payload.get("native_fps"),
                "model": detector_payload.get("model"),
            },
            "tracker_frames_with_person": sum(len(value) for value in per_track.values()),
            "supported_tracker_frames": sum(
                sum(1 for item in records if item["supported"]) for records in per_track.values()
            ),
            "support_rate": (
                sum(sum(1 for item in records if item["supported"]) for records in per_track.values())
                / max(1, sum(len(value) for value in per_track.values()))
            ),
            "confidence": _summary(matched_detection_confidences),
            "confidence_tiers": {
                "below_low_0.05": sum(value < low_confidence_threshold for value in matched_detection_confidences),
                "low_0.05_to_0.30": sum(
                    low_confidence_threshold <= value < high_confidence_threshold
                    for value in matched_detection_confidences
                ),
                "high_ge_0.30": sum(value >= high_confidence_threshold for value in matched_detection_confidences),
            },
            "height_fraction": _summary(matched_height_fractions),
            "width_fraction": _summary(matched_width_fractions),
            "supported_edge_counts": dict(edge_supported),
            "confidence_by_edge": {
                key: _summary(edge_confidence[key]) for key in ("edge", "interior")
            },
            "supported_scale_counts": {key: dict(value) for key, value in scale_bins.items()},
            "confidence_by_scale": {
                key: {
                    **_summary(confidence_by_scale[key]),
                    "low_0.05_to_0.30": sum(
                        0.05 <= value < 0.30 for value in confidence_by_scale[key]
                    ),
                    "high_ge_0.30": sum(value >= 0.30 for value in confidence_by_scale[key]),
                }
                for key in scale_bins
            },
            "confidence_by_height_band": {
                key: {
                    **_summary(confidence_by_height_band[key]),
                    "low_0.05_to_0.30": sum(
                        0.05 <= value < 0.30 for value in confidence_by_height_band[key]
                    ),
                    "high_ge_0.30": sum(
                        value >= 0.30 for value in confidence_by_height_band[key]
                    ),
                }
                for key in HEIGHT_BANDS
            },
            "unmatched_detector_rows": {
                "total_raw_detections": total_raw_detections,
                "unmatched_rows": len(unmatched_detection_confidence),
                "frames_with_unmatched_row": unmatched_detection_frames,
                "confidence": _summary(unmatched_detection_confidence),
                "overlap_with_matched_detection": _summary(unmatched_overlap_with_matched_detection),
                "overlap_with_tracker_box": _summary(unmatched_overlap_with_track),
                "categories": dict(unmatched_categories),
            },
            "unsupported_best_iou": _summary(best_iou_when_unsupported),
            "missing_burst_frames": _summary([float(value) for value in all_bursts]),
            "low_confidence_burst_frames": _summary(
                [float(value) for value in all_low_confidence_bursts]
            ),
            "temporal_change_per_frame": {
                "center_distance_frame_fraction": _summary(temporal_center_step),
                "absolute_log_width_ratio": _summary(temporal_log_width_step),
                "absolute_log_height_ratio": _summary(temporal_log_height_step),
                "absolute_confidence_change": _summary(temporal_confidence_step),
            },
            "temporal_second_difference": {
                "center_frame_fraction": _summary(temporal_center_second_difference),
                "absolute_log_width": _summary(temporal_log_width_second_difference),
                "absolute_log_height": _summary(temporal_log_height_second_difference),
            },
            "tracks": track_summaries,
        }

    return {
        "schema_version": 1,
        "method": (
            "Raw YOLO detections are associated to saved persistent tracker tracks by frame-local IoU. "
            "Tracker boxes identify the local subject only; they are not treated as box truth. "
            "Dropout means the tracker persisted while no raw detector row overlapped the track above the declared IoU."
        ),
        "minimum_detection_to_track_iou": minimum_iou,
        "limitations": [
            "Session4 contains limited people and camera conditions; this calibrates a development stress envelope, not certification.",
            "Scale/edge conditioning is observable only on supported detector frames; no box exists on dropout frames.",
            "Tracker persistence can occasionally bridge identity errors, so per-track dropout is not physical-person ground truth.",
        ],
        "slots": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera-a", type=Path, required=True)
    parser.add_argument("--camera-b", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minimum-iou", type=float, default=0.35)
    args = parser.parse_args()
    report = analyze_session4(
        detection_paths={"A": args.camera_a, "B": args.camera_b},
        trace_path=args.trace,
        minimum_iou=args.minimum_iou,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({slot: payload for slot, payload in report["slots"].items()}, indent=2))


if __name__ == "__main__":
    main()
