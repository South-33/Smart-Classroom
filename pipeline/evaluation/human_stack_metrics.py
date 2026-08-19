"""Shared metrics for SmartCampus human-stack experiments.

This module intentionally does not run inference.  It consumes normalized
predictions or the canonical replay JSONL emitted by ``replay.py`` so model
experiments cannot quietly fork the production execution path.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
import math
import re
import statistics
from typing import Any


# Buckets are defined in original-frame pixels.  Keep the exact requested
# boundaries stable so results remain comparable across future experiments.
PERSON_HEIGHT_BUCKETS: tuple[tuple[str, float, float], ...] = (
    (">400", 400.0, math.inf),
    ("250-400", 250.0, 400.0),
    ("150-250", 150.0, 250.0),
    ("100-150", 100.0, 150.0),
    ("75-100", 75.0, 100.0),
    ("50-75", 50.0, 75.0),
    ("30-50", 30.0, 50.0),
    ("<30", 0.0, 30.0),
)

COCO_NOSE = 0
COCO_LEFT_EYE = 1
COCO_RIGHT_EYE = 2


def summarize_numbers(
    values: Iterable[float],
    *,
    digits: int = 3,
    include_max: bool = True,
) -> dict[str, float | int | None]:
    """Return the standard human-stack count/mean/p50/p95 timing summary."""

    samples = [float(value) for value in values]
    summary: dict[str, float | int | None] = {
        "count": len(samples),
        "mean": None,
        "p50": None,
        "p95": None,
    }
    if include_max:
        summary["max"] = None
    if not samples:
        return summary
    ordered = sorted(samples)
    summary.update(
        mean=round(statistics.fmean(samples), digits),
        p50=round(ordered[round((len(ordered) - 1) * 0.50)], digits),
        p95=round(ordered[round((len(ordered) - 1) * 0.95)], digits),
    )
    if include_max:
        summary["max"] = round(max(samples), digits)
    return summary


def face_scores_usable(scores: Iterable[float], *, min_confidence: float = 0.45) -> bool:
    """Whether nose/left-eye/right-eye scores clear the face-keypoint floor."""

    values = [float(value) for value in scores]
    return len(values) >= 3 and all(value >= min_confidence for value in values[:3])


@dataclass(frozen=True, slots=True)
class ComputeGate:
    """A hard deployment gate applied before quality ranking."""

    max_pair_p95_ms: float = 33.5
    max_process_rss_mib: float = 4300.0
    max_gpu_temp_c: float = 68.0
    max_board_power_w: float = 25.0
    max_oc3_increase: int = 0


def person_height_bucket(height_px: float) -> str:
    """Return the stable original-frame height bucket for a person box."""

    height = max(0.0, float(height_px))
    for label, lower, upper in PERSON_HEIGHT_BUCKETS:
        if lower <= height < upper:
            return label
    # ``math.inf`` makes this unreachable, but retaining a deterministic
    # fallback avoids silently losing malformed values in future adapters.
    return ">400"


def bbox_height(bbox: object) -> float | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        y1 = float(bbox[1])
        y2 = float(bbox[3])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(y1) or not math.isfinite(y2):
        return None
    return max(0.0, y2 - y1)


def _keypoint_confidence(keypoints: object, index: int) -> float | None:
    if not isinstance(keypoints, (list, tuple)) or index >= len(keypoints):
        return None
    point = keypoints[index]
    if not isinstance(point, (list, tuple)) or len(point) < 3:
        return None
    try:
        confidence = float(point[2])
    except (TypeError, ValueError):
        return None
    return confidence if math.isfinite(confidence) else None


def eyes_nose_usable(keypoints: object, *, min_confidence: float = 0.45) -> bool:
    """Whether the three landmarks required by the production face path exist."""

    return all(
        (confidence := _keypoint_confidence(keypoints, index)) is not None
        and confidence >= min_confidence
        for index in (COCO_NOSE, COCO_LEFT_EYE, COCO_RIGHT_EYE)
    )


def _keypoint_xy(keypoints: object, index: int) -> tuple[float, float] | None:
    if not isinstance(keypoints, (list, tuple)) or index >= len(keypoints):
        return None
    point = keypoints[index]
    if not isinstance(point, (list, tuple)) or len(point) < 2:
        return None
    try:
        x, y = float(point[0]), float(point[1])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return x, y


def production_pose_face_gate(
    keypoints: object,
    bbox: object,
    *,
    min_confidence: float = 0.45,
    min_eye_span_ratio: float = 0.025,
    max_nose_offset_ratio: float | None = 0.58,
    min_face_size: float = 50.0,
) -> tuple[bool, str | None]:
    """Apply the deployed pose-face confidence/frontal geometry pre-gate.

    This mirrors the cheap rejection checks in
    ``smartcampus.backends.pose_face_crop.pose_face_detection`` before image
    alignment/crop construction. It intentionally does not claim that a
    surviving candidate will pass downstream face-quality or identity checks.
    """

    if not eyes_nose_usable(keypoints, min_confidence=min_confidence):
        return False, "keypoint_confidence"
    nose = _keypoint_xy(keypoints, COCO_NOSE)
    left_eye = _keypoint_xy(keypoints, COCO_LEFT_EYE)
    right_eye = _keypoint_xy(keypoints, COCO_RIGHT_EYE)
    if nose is None or left_eye is None or right_eye is None:
        return False, "keypoint_geometry"
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return False, "bbox_geometry"
    try:
        track_width = max(1.0, float(bbox[2]) - float(bbox[0]))
    except (TypeError, ValueError):
        return False, "bbox_geometry"
    eye_span = math.hypot(left_eye[0] - right_eye[0], left_eye[1] - right_eye[1])
    minimum_eye_span = max(float(min_face_size) * 0.4, track_width * float(min_eye_span_ratio))
    if eye_span < minimum_eye_span:
        return False, "eye_span"
    if max_nose_offset_ratio is not None:
        eye_mid_x = (left_eye[0] + right_eye[0]) * 0.5
        nose_offset_ratio = abs(nose[0] - eye_mid_x) / max(eye_span, 1e-6)
        if nose_offset_ratio > float(max_nose_offset_ratio):
            return False, "nose_offset"
    return True, None


def visible_keypoint_count(keypoints: object, *, min_confidence: float = 0.35) -> int:
    if not isinstance(keypoints, (list, tuple)):
        return 0
    return sum(
        (confidence := _keypoint_confidence(keypoints, index)) is not None
        and confidence >= min_confidence
        for index in range(len(keypoints))
    )


def summarize_replay_tracks(
    records: Iterable[dict[str, Any]],
    *,
    face_min_confidence: float = 0.45,
    visible_min_confidence: float = 0.35,
) -> dict[str, object]:
    """Summarize pose usability from canonical replay pair records.

    These are observation metrics, not ground-truth recall.  Ground-truth
    recall is computed separately on annotated public/domain datasets.
    """

    height_counts: Counter[str] = Counter()
    height_pose_counts: Counter[str] = Counter()
    height_face_usable_counts: Counter[str] = Counter()
    height_production_face_usable_counts: Counter[str] = Counter()
    production_face_reasons: Counter[str] = Counter()
    stream_track_ids: dict[int, set[int]] = {}
    visible_counts: list[int] = []
    observations = 0
    pose_observations = 0
    face_usable_observations = 0
    production_face_usable_observations = 0
    timed_pairs = 0

    for record in records:
        if record.get("record_type") != "pair" or record.get("phase") != "timed":
            continue
        timed_pairs += 1
        streams = record.get("streams")
        if not isinstance(streams, list):
            continue
        for stream_index, stream in enumerate(streams):
            if not isinstance(stream, dict):
                continue
            tracks = stream.get("tracks")
            if not isinstance(tracks, list):
                continue
            ids = stream_track_ids.setdefault(stream_index, set())
            for track in tracks:
                if not isinstance(track, dict):
                    continue
                observations += 1
                track_id = track.get("track_id")
                if isinstance(track_id, int):
                    ids.add(track_id)
                height = bbox_height(track.get("bbox"))
                if height is None:
                    continue
                bucket = person_height_bucket(height)
                height_counts[bucket] += 1
                keypoints = track.get("pose_keypoints")
                if not isinstance(keypoints, list):
                    continue
                pose_observations += 1
                height_pose_counts[bucket] += 1
                visible_counts.append(
                    visible_keypoint_count(keypoints, min_confidence=visible_min_confidence)
                )
                if eyes_nose_usable(keypoints, min_confidence=face_min_confidence):
                    face_usable_observations += 1
                    height_face_usable_counts[bucket] += 1
                production_usable, production_reason = production_pose_face_gate(
                    keypoints,
                    track.get("bbox"),
                    min_confidence=face_min_confidence,
                )
                if production_usable:
                    production_face_usable_observations += 1
                    height_production_face_usable_counts[bucket] += 1
                elif production_reason is not None:
                    production_face_reasons[production_reason] += 1

    ordered_labels = [bucket[0] for bucket in PERSON_HEIGHT_BUCKETS]

    def ratio(numerator: int, denominator: int) -> float | None:
        return None if denominator <= 0 else round(numerator / denominator, 6)

    by_height = {
        label: {
            "track_observations": height_counts[label],
            "pose_observations": height_pose_counts[label],
            "pose_observation_ratio": ratio(height_pose_counts[label], height_counts[label]),
            "eyes_nose_usable": height_face_usable_counts[label],
            "eyes_nose_usable_ratio": ratio(
                height_face_usable_counts[label], height_pose_counts[label]
            ),
            "production_face_gate_usable": height_production_face_usable_counts[label],
            "production_face_gate_usable_ratio": ratio(
                height_production_face_usable_counts[label], height_pose_counts[label]
            ),
        }
        for label in ordered_labels
    }
    return {
        "timed_pairs": timed_pairs,
        "track_observations": observations,
        "pose_observations": pose_observations,
        "pose_observation_ratio": ratio(pose_observations, observations),
        "eyes_nose_usable": face_usable_observations,
        "eyes_nose_usable_ratio": ratio(face_usable_observations, pose_observations),
        "production_face_gate_usable": production_face_usable_observations,
        "production_face_gate_usable_ratio": ratio(
            production_face_usable_observations, pose_observations
        ),
        "production_face_gate_rejections": dict(sorted(production_face_reasons.items())),
        "visible_keypoints_mean": (
            None if not visible_counts else round(statistics.fmean(visible_counts), 3)
        ),
        "unique_track_ids_by_stream": {
            str(stream_index): len(track_ids)
            for stream_index, track_ids in sorted(stream_track_ids.items())
        },
        "by_person_height_px": by_height,
        "ground_truth": False,
    }


_TEGRAPOWER = re.compile(r"\bVDD_IN\s+(\d+)mW(?:/(\d+)mW)?")
_TEGRAGPU_TEMP = re.compile(r"\bgpu@([0-9.]+)C")


def summarize_tegrastats(lines: Iterable[object]) -> dict[str, object]:
    """Extract board input power and GPU temperature from raw tegrastats lines."""

    powers_w: list[float] = []
    gpu_temps_c: list[float] = []
    for item in lines:
        if isinstance(item, dict):
            line = item.get("line")
        else:
            line = item
        if not isinstance(line, str):
            continue
        if match := _TEGRAPOWER.search(line):
            powers_w.append(int(match.group(1)) / 1000.0)
        if match := _TEGRAGPU_TEMP.search(line):
            gpu_temps_c.append(float(match.group(1)))

    def summary(values: list[float]) -> dict[str, float | int | None]:
        if not values:
            return {"count": 0, "mean": None, "p95": None, "max": None}
        ordered = sorted(values)
        p95_index = round((len(ordered) - 1) * 0.95)
        return {
            "count": len(values),
            "mean": round(statistics.fmean(values), 3),
            "p95": round(ordered[p95_index], 3),
            "max": round(max(values), 3),
        }

    return {
        "board_input_power_w": summary(powers_w),
        "gpu_temp_c": summary(gpu_temps_c),
    }


def evaluate_compute_gate(
    *,
    pair_p95_ms: float | None,
    process_rss_mib: float | None,
    gpu_temp_c: float | None,
    board_power_w: float | None,
    oc3_increase: int | None,
    gate: ComputeGate = ComputeGate(),
) -> dict[str, object]:
    """Fail closed on missing deployment evidence and hard resource violations."""

    checks = {
        "pair_p95_ms": (pair_p95_ms, gate.max_pair_p95_ms),
        "process_rss_mib": (process_rss_mib, gate.max_process_rss_mib),
        "gpu_temp_c": (gpu_temp_c, gate.max_gpu_temp_c),
        "board_power_w": (board_power_w, gate.max_board_power_w),
        "oc3_increase": (
            None if oc3_increase is None else float(oc3_increase),
            float(gate.max_oc3_increase),
        ),
    }
    detail = {
        name: {
            "value": value,
            "maximum": maximum,
            "passed": value is not None and value <= maximum,
        }
        for name, (value, maximum) in checks.items()
    }
    return {
        "passed": all(item["passed"] for item in detail.values()),
        "checks": detail,
    }
