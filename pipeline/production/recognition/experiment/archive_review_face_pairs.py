"""Relative AdaFace research on agent-reviewed retained recording fragments.

This experiment intentionally reuses the current production pose alignment and
AdaFace checkpoint on downscaled retained recorder media. Recorder pixels are
not the native live-recognition pixels, so the resulting similarities are
useful only for relative algorithm research and capture-coverage measurement;
they must never become production thresholds.

Passage ``frozen_truth.json`` provides the only identity relation used here:
track fragments inside one promoted event are certified as the same person.
No automatic face-recognition labels are read, and different events are not
assumed to be different people.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pipeline.production.config import PRODUCTION_CONFIG_PATH, check_production_config
from pipeline.production.recognition.adaface_embedder import AdaFaceEmbedder
from pipeline.production.recognition.pose_face_crop import PoseFaceCalibration, pose_face_detection
from pipeline.production.types import PersonTrack


def conservative_bidirectional_score(left: np.ndarray, right: np.ndarray) -> float:
    """Median per-sample best match in both directions, then take the weaker side."""
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("fragment embeddings must be two matrices with one shared dimension")
    if not len(left) or not len(right):
        raise ValueError("both fragments need at least one embedding")
    similarities = left @ right.T
    forward = float(np.median(np.max(similarities, axis=1)))
    reverse = float(np.median(np.max(similarities, axis=0)))
    return min(forward, reverse)


def _unit_rows(vectors: list[np.ndarray]) -> np.ndarray:
    matrix = np.stack([np.asarray(vector, dtype=np.float32).reshape(-1) for vector in vectors])
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 0.0) or not np.isfinite(matrix).all():
        raise ValueError("embeddings must be finite and nonzero")
    return matrix / norms


def _quantiles(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {
        "n": len(values),
        "min": round(float(min(values)), 4),
        "median": round(float(np.median(values)), 4),
        "max": round(float(max(values)), 4),
    }


def _coverage_summary(
    event_rows: list[dict[str, Any]],
    *,
    minimum_embeddings_per_fragment: int,
) -> dict[str, Any]:
    fragments = [
        fragment
        for event in event_rows
        for fragment in (event.get("fragments") or [])
        if isinstance(fragment, dict)
    ]
    rejection_counts: Counter[str] = Counter()
    usable_histogram: Counter[str] = Counter()
    for fragment in fragments:
        usable = int(fragment.get("usable") or 0)
        bucket = str(usable) if usable < minimum_embeddings_per_fragment else f">={minimum_embeddings_per_fragment}"
        usable_histogram[bucket] += 1
        for reason, count in (fragment.get("rejections") or {}).items():
            rejection_counts[str(reason)] += int(count)

    event_coverage: dict[str, int] = {}
    for threshold in range(1, minimum_embeddings_per_fragment + 1):
        event_coverage[f"all_fragments_at_least_{threshold}"] = sum(
            bool(event.get("fragments"))
            and all(int(fragment.get("usable") or 0) >= threshold for fragment in event["fragments"])
            for event in event_rows
        )

    return {
        "fragments_total": len(fragments),
        "fragments_with_any_embedding": sum(int(fragment.get("usable") or 0) > 0 for fragment in fragments),
        "fragments_meeting_minimum": sum(
            int(fragment.get("usable") or 0) >= minimum_embeddings_per_fragment
            for fragment in fragments
        ),
        "fragment_usable_embedding_histogram": dict(sorted(usable_histogram.items())),
        "event_coverage": event_coverage,
        "rejections": dict(sorted(rejection_counts.items(), key=lambda item: (-item[1], item[0]))),
    }


def _head_confidence(track: dict[str, Any] | None) -> float:
    if not track:
        return -1.0
    points = track.get("pose_keypoints")
    if not isinstance(points, (list, tuple)) or len(points) < 3:
        return -1.0
    try:
        values = [float(points[index][2]) for index in (0, 1, 2)]
    except (IndexError, TypeError, ValueError):
        return -1.0
    return min(values) if np.isfinite(values).all() else -1.0


def _best_fragment_samples(
    rows: dict[int, dict[str, Any]],
    *,
    slot: str,
    track_id: int,
    start: int,
    end: int,
    limit: int,
) -> list[int]:
    """Pick temporally diverse rows with the strongest existing head pose."""
    candidates = [
        index
        for index in sorted(rows)
        if start <= index <= end and _track(rows[index], slot, track_id) is not None
    ]
    if not candidates or limit < 1:
        return []
    if len(candidates) <= limit:
        return candidates

    # Divide the observed track span into bounded temporal bins and choose the
    # strongest head-pose row in each bin.  This avoids both adjacent-frame
    # duplication and the coverage loss from blindly sampling low-pose moments.
    positions = np.linspace(0, len(candidates), limit + 1, dtype=int)
    chosen: list[int] = []
    for bin_index in range(limit):
        first = int(positions[bin_index])
        last = int(positions[bin_index + 1])
        bucket = candidates[first:last]
        if not bucket:
            continue
        chosen.append(max(
            bucket,
            key=lambda sample_index: (
                _head_confidence(_track(rows[sample_index], slot, track_id)),
                -abs(sample_index - int(np.median(bucket))),
            ),
        ))
    return sorted(set(chosen))


def _load_rows(path: Path) -> dict[int, dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: dict[int, dict[str, Any]] = {}
    with opener(path, "rt", encoding="utf-8") as stream:
        for order, line in enumerate(stream):
            if not line.strip():
                continue
            sample = json.loads(line)
            rows[int(sample.get("sample_index", order))] = sample
    return rows


def _track(sample: dict[str, Any], slot: str, track_id: int) -> dict[str, Any] | None:
    for item in sample.get("tracks", {}).get(slot, {}).get("tracks") or []:
        if item.get("track_id") == track_id:
            return item
    return None


def _camera_slot(role: str) -> str | None:
    role = role.strip().casefold()
    if role == "inside":
        return "A"
    if role == "outside":
        return "B"
    return None


def _calibration(production) -> PoseFaceCalibration:
    policy = production.recognition
    kwargs = dict(
        min_keypoint_confidence=policy.pose_min_keypoint_confidence,
        min_eye_span_ratio=policy.pose_min_eye_span_ratio,
        max_nose_offset_ratio=policy.pose_max_nose_offset_ratio,
        max_calibration_disagreement_ratio=policy.pose_max_calibration_disagreement_ratio,
    )
    return (
        PoseFaceCalibration.from_json(policy.pose_calibration_path, **kwargs)
        if policy.pose_calibration_path is not None
        else PoseFaceCalibration(**kwargs)
    )


def _fragment_embeddings(
    *,
    recording_dir: Path,
    manifest: dict[str, Any],
    rows: dict[int, dict[str, Any]],
    fragment: dict[str, Any],
    embedder: AdaFaceEmbedder,
    face_config,
    calibration: PoseFaceCalibration,
    sample_limit: int,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    slot = _camera_slot(str(fragment.get("camera") or ""))
    track_id = fragment.get("track_id")
    start = fragment.get("start_frame")
    end = fragment.get("end_frame")
    if slot is None or not isinstance(track_id, int) or not isinstance(start, int) or not isinstance(end, int):
        return None, {"usable": 0, "rejections": {"invalid_fragment": 1}}
    video_name = (manifest.get("videos") or {}).get(slot)
    if not video_name:
        return None, {"usable": 0, "rejections": {"video_missing": 1}}
    capture = cv2.VideoCapture(str(recording_dir / str(video_name)))
    if not capture.isOpened():
        return None, {"usable": 0, "rejections": {"video_open_failed": 1}}

    detections = []
    metadata = []
    rejections: Counter[str] = Counter()
    try:
        for sample_index in _best_fragment_samples(
            rows,
            slot=slot,
            track_id=track_id,
            start=start,
            end=end,
            limit=sample_limit,
        ):
            sample = rows.get(sample_index)
            if sample is None:
                rejections["sample_missing"] += 1
                continue
            track = _track(sample, slot, track_id)
            if track is None or not track.get("pose_keypoints") or not track.get("bbox"):
                rejections["track_or_pose_missing"] += 1
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, sample_index)
            ok, frame = capture.read()
            if not ok:
                rejections["video_decode_failed"] += 1
                continue
            source_size = (sample.get(slot) or {}).get("source_frame_size") or [1920, 1080]
            source_width, source_height = int(source_size[0]), int(source_size[1])
            if frame.shape[1] != source_width or frame.shape[0] != source_height:
                frame = cv2.resize(
                    frame,
                    (source_width, source_height),
                    interpolation=cv2.INTER_LINEAR,
                )
            person = PersonTrack(
                track_id=track_id,
                bbox=tuple(int(round(value)) for value in track["bbox"]),
                confidence=float(track.get("confidence") or 0.0),
                pose_keypoints=tuple(
                    tuple(float(value) for value in point)
                    for point in track["pose_keypoints"]
                ),
                pose_direction=track.get("pose_direction"),
            )
            detection, rejection = pose_face_detection(
                frame,
                person,
                face_config,
                calibration,
                estimate_pose=False,
                full_diagnostics=True,
            )
            if detection is None:
                rejections[str(rejection or "face_detection_failed")] += 1
                continue
            detections.append(detection)
            metadata.append({
                "sample_index": sample_index,
                "face_side_px": min(
                    detection.bbox[2] - detection.bbox[0],
                    detection.bbox[3] - detection.bbox[1],
                ),
                "blur": detection.blur_score,
                "brightness": detection.brightness_score,
            })
    finally:
        capture.release()

    if not detections:
        return None, {"usable": 0, "rejections": dict(sorted(rejections.items()))}
    observations = embedder.embed_detections_batch(detections)
    vectors = _unit_rows([observation.embedding for observation in observations])
    norms = [float(observation.embedding_norm or 0.0) for observation in observations]
    return vectors, {
        "usable": len(vectors),
        "samples": [item["sample_index"] for item in metadata],
        "face_side_px": _quantiles([float(item["face_side_px"]) for item in metadata]),
        "blur": _quantiles([float(item["blur"]) for item in metadata]),
        "brightness": _quantiles([float(item["brightness"]) for item in metadata]),
        "embedding_norm": _quantiles(norms),
        "rejections": dict(sorted(rejections.items())),
    }


def reviewed_same_person_scores(
    recording_root: Path,
    review_root: Path,
    *,
    config_path: Path = PRODUCTION_CONFIG_PATH,
    max_events: int | None = None,
    samples_per_fragment: int = 9,
    minimum_embeddings_per_fragment: int = 3,
) -> dict[str, Any]:
    """Replay available agent-reviewed same-person crossings from retained video."""
    if minimum_embeddings_per_fragment < 1:
        raise ValueError("minimum_embeddings_per_fragment must be positive")
    production = check_production_config(config_path)
    embedder = AdaFaceEmbedder(
        model_path=production.app.model.adaface_model_path,
        face_config=production.app.face,
    )
    calibration = _calibration(production)
    event_rows: list[dict[str, Any]] = []
    missing_recordings = 0
    reviewed_events = 0

    for truth_path in sorted(Path(review_root).glob("*/frozen_truth.json")):
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        session_id = str(truth.get("session_id") or truth_path.parent.name)
        recording_dir = Path(recording_root) / session_id
        manifest_path = recording_dir / "manifest.json"
        sidecar = next(iter(sorted(recording_dir.glob("samples.jsonl*"))), None)
        if not manifest_path.is_file() or sidecar is None:
            missing_recordings += len(truth.get("events") or [])
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = _load_rows(sidecar)
        for event in truth.get("events") or []:
            details = event.get("details") or {}
            if details.get("track_membership") != "same_person":
                continue
            fragments = details.get("track_fragments") or []
            if len(fragments) < 2:
                continue
            reviewed_events += 1
            if max_events is not None and len(event_rows) >= max_events:
                break
            embeddings: list[np.ndarray] = []
            fragment_reports: list[dict[str, Any]] = []
            fragments_meeting_minimum = 0
            for fragment in fragments:
                vectors, report = _fragment_embeddings(
                    recording_dir=recording_dir,
                    manifest=manifest,
                    rows=rows,
                    fragment=fragment,
                    embedder=embedder,
                    face_config=production.app.face,
                    calibration=calibration,
                    sample_limit=samples_per_fragment,
                )
                fragment_reports.append({
                    "camera": str(fragment.get("camera") or "unknown"),
                    "track_id": fragment.get("track_id"),
                    "meets_minimum": bool(
                        vectors is not None
                        and len(vectors) >= minimum_embeddings_per_fragment
                    ),
                    **report,
                })
                if vectors is not None and len(vectors) >= minimum_embeddings_per_fragment:
                    embeddings.append(vectors)
                    fragments_meeting_minimum += 1
            pair_scores: list[float] = []
            if fragments_meeting_minimum == len(fragments):
                for left_index in range(len(embeddings)):
                    for right_index in range(left_index + 1, len(embeddings)):
                        pair_scores.append(
                            conservative_bidirectional_score(
                                embeddings[left_index],
                                embeddings[right_index],
                            )
                        )
            event_rows.append({
                "session": session_id,
                "event_id": event.get("event_id"),
                "direction": event.get("direction"),
                "fragments": fragment_reports,
                "all_fragments_usable": fragments_meeting_minimum == len(fragments),
                "conservative_same_person_score": (
                    None if not pair_scores else round(float(min(pair_scores)), 4)
                ),
            })
        if max_events is not None and len(event_rows) >= max_events:
            break

    usable_scores = [
        float(row["conservative_same_person_score"])
        for row in event_rows
        if row["conservative_same_person_score"] is not None
    ]
    coverage = _coverage_summary(
        event_rows,
        minimum_embeddings_per_fragment=minimum_embeddings_per_fragment,
    )
    return {
        "reviewed_events_considered": reviewed_events,
        "events_replayed": len(event_rows),
        "events_with_all_fragments_usable": len(usable_scores),
        "events_missing_recording_files": missing_recordings,
        "same_person_score": _quantiles(usable_scores),
        "coverage": coverage,
        "events": event_rows,
        "backend": embedder.backend_id,
        "samples_per_fragment": samples_per_fragment,
        "minimum_embeddings_per_fragment": minimum_embeddings_per_fragment,
        "evidence_kind": "downscaled_retained_video_relative_research_only",
        "caution": (
            "Recorder video is downscaled retained review media rather than native live face input. "
            "These same-person scores can compare offline aggregation strategies and capture coverage, "
            "but must not calibrate production identity thresholds. Different events are not treated as negatives."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording_root", type=Path)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PRODUCTION_CONFIG_PATH)
    parser.add_argument("--max-events", type=int)
    parser.add_argument("--samples-per-fragment", type=int, default=9)
    parser.add_argument("--minimum-embeddings-per-fragment", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(
        reviewed_same_person_scores(
            args.recording_root,
            args.reviews,
            config_path=args.config,
            max_events=args.max_events,
            samples_per_fragment=args.samples_per_fragment,
            minimum_embeddings_per_fragment=args.minimum_embeddings_per_fragment,
        ),
        indent=2,
        sort_keys=True,
    ))


if __name__ == "__main__":
    main()
