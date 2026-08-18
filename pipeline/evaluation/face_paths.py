"""Compare SCRFD and pose-derived face crops without tracking state.

This is an offline Jetson benchmark.  Each sampled video frame is passed to
the YOLO pose model exactly once.  The resulting person detections and pose
keypoints are then reused to build one SCRFD candidate batch and one
calibrated pose-crop candidate batch.  Both batches are embedded and matched
against the same enrollment store, including candidates that the production
quality gate would normally defer.  Production behavior is not changed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.backends.adaface_embedder import AdaFaceEmbedder  # noqa: E402
from smartcampus.backends.pose_face_crop import (  # noqa: E402
    PoseFaceCalibration,
    _track_crop,
    pose_face_detection,
)
from smartcampus.backends.ultralytics_tracker import (  # noqa: E402
    detector_imgsz_for_shape,
    warmup_tensorrt_detector,
)
from smartcampus.config import load_config  # noqa: E402
from smartcampus.face_quality import FaceQualityGate  # noqa: E402
from smartcampus.identity import EnrollmentRegistry, EnrollmentStore  # noqa: E402
from smartcampus.types import MatchResult, PersonTrack  # noqa: E402
from smartcampus.utils import cosine_similarity  # noqa: E402


def _assert_engine_stopped() -> None:
    """Prevent a second CUDA/model owner from exhausting Jetson memory."""
    if not Path("/run/systemd/system").exists():
        return
    try:
        result = subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", "smartcampus-engine.service"],
            check=False,
            timeout=3.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return
    if result.returncode == 0:
        raise RuntimeError(
            "smartcampus-engine.service is active. Stop it before running this "
            "offline benchmark so two CUDA/model owners do not compete for Jetson memory."
        )


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile / 100.0)
    return float(ordered[max(0, min(len(ordered) - 1, index))])


def _summary(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "p50": _percentile(values, 50.0),
        "p95": _percentile(values, 95.0),
        "mean": statistics.fmean(values) if values else None,
    }


def _json_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _bbox_from_detection(detection: object, offset: tuple[int, int]) -> tuple[int, int, int, int]:
    ox, oy = offset
    bbox = detection.bbox
    return (
        int(bbox[0] + ox),
        int(bbox[1] + oy),
        int(bbox[2] + ox),
        int(bbox[3] + oy),
    )


def _landmarks_from_detection(detection: object, offset: tuple[int, int]) -> list[list[float]]:
    ox, oy = offset
    landmarks = np.asarray(detection.landmarks, dtype=np.float32).copy()
    landmarks += np.asarray([ox, oy], dtype=np.float32)
    return landmarks.round(4).tolist()


def _pose_keypoints_for_result(result: object) -> np.ndarray | None:
    keypoints = getattr(result, "keypoints", None)
    data = getattr(keypoints, "data", None)
    if data is None:
        return None
    try:
        return np.asarray(data.detach().cpu().numpy(), dtype=np.float32)
    except AttributeError:
        return np.asarray(data, dtype=np.float32)


@dataclass(slots=True)
class DetectorPerson:
    """One frame-local person with its original YOLO result row index."""

    yolo_detection_index: int
    track: PersonTrack


def _person_tracks(result: object) -> list[DetectorPerson]:
    """Convert one YOLO result to independent per-frame person detections."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    box_data = getattr(boxes, "data", None)
    if box_data is not None:
        try:
            box_data = box_data.detach().cpu().numpy()
        except AttributeError:
            box_data = np.asarray(box_data)
        rows = np.asarray(box_data, dtype=np.float32)
    else:
        try:
            rows = np.asarray(boxes.cpu().numpy(), dtype=np.float32)
        except AttributeError:
            rows = np.asarray(boxes, dtype=np.float32)
    pose_data = _pose_keypoints_for_result(result)
    if pose_data is not None and len(pose_data) != len(rows):
        raise RuntimeError(
            "YOLO pose result has mismatched box/keypoint counts: "
            f"{len(rows)} boxes versus {len(pose_data)} keypoint rows"
        )
    tracks: list[DetectorPerson] = []
    for detection_index, row in enumerate(rows):
        if row.shape[0] < 6 or int(round(float(row[5]))) != 0:
            continue
        bbox = tuple(int(round(float(value))) for value in row[:4])
        pose_keypoints = None
        if pose_data is not None and detection_index < len(pose_data):
            points = np.asarray(pose_data[detection_index], dtype=np.float32)
            if points.ndim == 2 and points.shape[1] >= 2:
                pose_keypoints = tuple(
                    (
                        float(point[0]),
                        float(point[1]),
                        float(point[2]) if len(point) >= 3 else 1.0,
                    )
                    for point in points
                )
        tracks.append(
            DetectorPerson(
                yolo_detection_index=detection_index,
                track=PersonTrack(
                    # This is a frame-local detection index, not a persistent track ID.
                    track_id=detection_index + 1,
                    bbox=bbox,
                    confidence=float(row[4]),
                    class_id=0,
                    class_name="person",
                    pose_keypoints=pose_keypoints,
                ),
            )
        )
    return tracks


def _match_record(
    match: MatchResult,
    *,
    embedding: np.ndarray,
    matcher: object,
    target_label: str | None,
    backend_id: str,
    identity_margin_supported: bool,
) -> dict[str, object]:
    target_score = None
    if target_label is not None:
        for label, embeddings in getattr(matcher, "identities", ()):
            if label == target_label and embeddings:
                target_score = max(
                    cosine_similarity(embedding, enrolled)
                    for enrolled in embeddings
                )
                break
    registry_accepted_as_target = bool(
        target_label is not None
        and match.status == "accepted"
        and match.accepted_label == target_label
    )
    registry_accepted_as_non_target_label = bool(
        target_label is not None
        and match.status == "accepted"
        and match.accepted_label != target_label
    )
    return {
        "best_label": match.best_label,
        "best_score": _json_float(match.best_score),
        "second_label": match.second_label if identity_margin_supported else None,
        "second_score": _json_float(match.second_score) if identity_margin_supported else None,
        "score_margin": _json_float(match.score_margin) if identity_margin_supported else None,
        "registry_target_score": _json_float(target_score),
        "accepted_label": match.accepted_label,
        "accepted": match.status == "accepted",
        "registry_accepted_as_target": registry_accepted_as_target,
        "registry_accepted_as_non_target_label": registry_accepted_as_non_target_label,
        "is_known": bool(match.is_known),
        "status": match.status,
        "embedding_backend": backend_id,
    }


@dataclass(slots=True)
class Candidate:
    path: str
    detection: object | None
    offset: tuple[int, int]
    rejection: str | None
    record: dict[str, object]


def _attach_batch_matches(
    *,
    candidates: list[Candidate],
    detections: list[object],
    observations: list[object],
    matcher: object,
    match_threshold: float,
    target_label: str | None,
    backend_id: str,
    identity_margin_supported: bool,
) -> None:
    valid_candidates = [candidate for candidate in candidates if candidate.detection is not None]
    if len(valid_candidates) != len(detections):
        raise RuntimeError(
            "Face candidate/detection cardinality mismatch: "
            f"{len(valid_candidates)} candidates versus {len(detections)} detections"
        )
    if len(observations) != len(detections):
        raise RuntimeError(
            "AdaFace embedding cardinality mismatch: "
            f"{len(observations)} observations versus {len(detections)} detections"
        )
    for candidate, observation in zip(valid_candidates, observations, strict=True):
        match = matcher.match(
            observation.embedding,
            match_threshold,
            backend_id,
        )
        candidate.record["match"] = _match_record(
            match,
            embedding=observation.embedding,
            matcher=matcher,
            target_label=target_label,
            backend_id=backend_id,
            identity_margin_supported=identity_margin_supported,
        )


def _new_path_stats() -> dict[str, object]:
    return {
        "person_detections": 0,
        "face_found": 0,
        "face_missing": 0,
        "quality_pass": 0,
        "quality_reject": 0,
        "embedded": 0,
        "attribution_ambiguous": 0,
        "attribution_face_center_outside_source_bbox": 0,
        "attribution_face_center_inside_multiple_person_boxes": 0,
        "accepted": 0,
        "registry_accepted_as_target": 0,
        "high_quality_registry_accepted_as_target": 0,
        "registry_accepted_as_non_target_label": 0,
        "registry_accepted_as_target_attribution_ambiguous": 0,
        "high_quality_registry_accepted_as_target_attribution_ambiguous": 0,
        "accepted_but_quality_rejected": 0,
        "rejection_reasons": Counter(),
        "accepted_labels": Counter(),
        "best_scores": [],
        "accepted_scores": [],
        "registry_target_scores": [],
        "accepted_registry_target_scores": [],
        "quality_scores": [],
        "face_detection_confidences": [],
        "batch_sizes": [],
        "detect_ms": [],
        "embed_ms": [],
    }


def _finalize_path_stats(stats: dict[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    distribution_fields = {
        "best_scores",
        "accepted_scores",
        "registry_target_scores",
        "accepted_registry_target_scores",
        "quality_scores",
        "face_detection_confidences",
        "batch_sizes",
        "detect_ms",
        "embed_ms",
    }
    for key, value in stats.items():
        if key in distribution_fields:
            result[key] = _summary([float(item) for item in value])
        elif isinstance(value, Counter):
            result[key] = dict(sorted(value.items()))
        else:
            result[key] = value

    # Headline metric for the actual recognition question: a candidate only
    # counts when the production quality gate would permit it *and* the active
    # matcher accepts the configured target identity. Detector-only face yield
    # is useful diagnostics, but it must not be mistaken for recognition value.
    usable = int(result.get("high_quality_registry_accepted_as_target", 0))
    people = int(result.get("person_detections", 0))
    found = int(result.get("face_found", 0))
    result["identity_usable"] = usable
    result["identity_usable_per_person_detection"] = (
        round(usable / people, 6) if people else None
    )
    result["identity_usable_given_face_found"] = (
        round(usable / found, 6) if found else None
    )
    return result


def _identity_usable_disagrees(
    *,
    scrfd_quality_pass: bool,
    scrfd_target_accepted: bool,
    pose_quality_pass: bool,
    pose_target_accepted: bool,
) -> bool:
    """Select examples where the two paths change usable identity evidence."""
    return (scrfd_quality_pass and scrfd_target_accepted) != (
        pose_quality_pass and pose_target_accepted
    )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare SCRFD and pose crops on every YOLO pose detection without tracking."
    )
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--target-label", help="Expected enrolled identity, for example Phanith.")
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=0.0,
        help="Frames per second to evaluate; 0 evaluates every native video frame.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum evaluated frames per video; 0 evaluates the complete video.",
    )
    parser.add_argument("--pose-min-confidence", type=float, default=0.45)
    parser.add_argument("--pose-min-eye-span-ratio", type=float, default=0.025)
    parser.add_argument("--pose-max-nose-offset-ratio", type=float, default=None)
    parser.add_argument("--pose-max-calibration-disagreement-ratio", type=float, default=None)
    parser.add_argument("--calibration-json", type=Path)
    parser.add_argument(
        "--calibration-stream-indices",
        nargs="*",
        type=int,
        help="Optional one stream index per video, preserving camera-specific calibration.",
    )
    parser.add_argument(
        "--save-disagreements",
        type=Path,
        help="Optional directory for bounded side-by-side crops when path outcomes differ.",
    )
    parser.add_argument("--max-example-crops", type=int, default=256)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "detector_face_path_benchmark.json",
    )
    return parser.parse_args()


def _read_frame(
    capture: cv2.VideoCapture,
    sample_every: int,
    next_native_frame: int,
) -> tuple[bool, np.ndarray | None, int, int]:
    frame_index = next_native_frame + max(0, sample_every - 1)
    for _ in range(max(0, sample_every - 1)):
        if not capture.grab():
            return False, None, frame_index, frame_index
    ok, frame = capture.read()
    return bool(ok), frame if ok else None, frame_index, frame_index + 1


def _quality_record(
    frame: np.ndarray,
    candidate: Candidate,
    quality_gate: FaceQualityGate,
) -> None:
    if candidate.detection is None:
        return
    bbox = _bbox_from_detection(candidate.detection, candidate.offset)
    landmarks = np.asarray(_landmarks_from_detection(candidate.detection, candidate.offset), dtype=np.float32)
    quality = quality_gate.evaluate(
        frame=frame,
        face_bbox=bbox,
        face_crop=candidate.detection.crop,
        landmarks=landmarks,
    )
    candidate.record.update(
        {
            "found": True,
            "bbox": list(bbox),
            "landmarks": landmarks.round(4).tolist(),
            "face_detection_confidence": _json_float(candidate.detection.confidence),
            "blur_score": _json_float(candidate.detection.blur_score),
            "brightness_score": _json_float(candidate.detection.brightness_score),
            "face_size": int(min(bbox[2] - bbox[0], bbox[3] - bbox[1])),
            "quality_score": _json_float(quality.quality_score),
            "quality_pass": bool(quality.usable_for_face_id),
            "quality_reasons": list(quality.reasons),
        }
    )


def _save_disagreement(
    directory: Path,
    *,
    frame: np.ndarray,
    video_index: int,
    frame_index: int,
    yolo_detection_index: int,
    scrfd: Candidate,
    pose: Candidate,
) -> None:
    """Save both source crops and the exact aligned AdaFace inputs."""

    directory.mkdir(parents=True, exist_ok=True)

    def tile(candidate: Candidate, attribute: str) -> np.ndarray:
        detection = candidate.detection
        image = None if detection is None else getattr(detection, attribute, None)
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return np.zeros((224, 224, 3), dtype=np.uint8)
        return cv2.resize(np.asarray(image), (224, 224), interpolation=cv2.INTER_AREA)

    raw_row = np.concatenate([tile(scrfd, "crop"), tile(pose, "crop")], axis=1)
    aligned_row = np.concatenate(
        [tile(scrfd, "aligned"), tile(pose, "aligned")],
        axis=1,
    )
    panel = np.concatenate([raw_row, aligned_row], axis=0)
    cv2.putText(panel, "SCRFD", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(panel, "POSE", (236, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(panel, "raw", (12, 218), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(panel, "AdaFace aligned", (12, 248), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    label = f"v{video_index:02d}_f{frame_index:08d}_p{yolo_detection_index:02d}"
    cv2.imwrite(str(directory / f"{label}_scrfd_pose.jpg"), panel)


def _predict_one(model: object, frame: np.ndarray, config: object) -> object:
    predict_kwargs: dict[str, Any] = {
        "conf": config.model.person_confidence,
        "classes": [0],
        "max_det": 50,
        "verbose": False,
    }
    if config.model.detector_iou is not None:
        predict_kwargs["iou"] = float(config.model.detector_iou)
    detector_imgsz = detector_imgsz_for_shape(frame.shape, config.model.detector_max_side)
    if detector_imgsz is not None:
        predict_kwargs["imgsz"] = detector_imgsz
    return model.predict([frame], **predict_kwargs)[0]


def _attribution_record(
    candidate: Candidate,
    source_person: DetectorPerson,
    persons: list[DetectorPerson],
) -> dict[str, object]:
    if candidate.detection is None:
        return {
            "available": False,
            "source_bbox_contains_face_center": None,
            "containing_yolo_detection_indices": [],
            "ambiguous": False,
            "heuristic": "face-center containment only; not proof of source-person attribution",
            "not_exhaustive": True,
        }
    bbox = _bbox_from_detection(candidate.detection, candidate.offset)
    center = (
        (float(bbox[0]) + float(bbox[2])) * 0.5,
        (float(bbox[1]) + float(bbox[3])) * 0.5,
    )
    containing_indices = [
        person.yolo_detection_index
        for person in persons
        if (
            float(person.track.bbox[0]) <= center[0] <= float(person.track.bbox[2])
            and float(person.track.bbox[1]) <= center[1] <= float(person.track.bbox[3])
        )
    ]
    source_bbox_contains = source_person.yolo_detection_index in containing_indices
    inside_multiple = len(containing_indices) > 1
    return {
        "available": True,
        "face_center": [round(center[0], 4), round(center[1], 4)],
        "source_bbox_contains_face_center": source_bbox_contains,
        "containing_yolo_detection_indices": containing_indices,
        "face_center_outside_source_bbox": not source_bbox_contains,
        "face_center_inside_multiple_person_boxes": inside_multiple,
        "ambiguous": bool(not source_bbox_contains or inside_multiple),
        "heuristic": "face-center containment only; not proof of source-person attribution",
        "not_exhaustive": True,
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    _assert_engine_stopped()
    if args.calibration_stream_indices is not None and len(args.calibration_stream_indices) != len(args.videos):
        raise ValueError(
            "--calibration-stream-indices must contain exactly one index per video"
        )
    calibration_stream_indices = (
        [int(value) for value in args.calibration_stream_indices]
        if args.calibration_stream_indices is not None
        else [None] * len(args.videos)
    )
    config = load_config(args.config)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Run: pip install -e .[prototype]") from exc

    yolo_model = YOLO(config.model.yolo_model, task="pose")
    warmup_tensorrt_detector(
        yolo_model,
        config.model.yolo_model,
        config.model.detector_max_side,
        batch_size=1,
    )
    embedder = AdaFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        model_path=config.model.adaface_model_path,
        face_config=config.face,
    )
    registry = EnrollmentRegistry.load(args.registry)
    store = registry.get_store(embedder.backend_id)
    if not store.labels():
        legacy_store = EnrollmentStore.load(args.registry)
        if legacy_store.embedding_backend == embedder.backend_id or legacy_store.embedding_backend is None:
            store = legacy_store
    if args.target_label is not None and not store.has_label(args.target_label):
        raise RuntimeError(
            f"Target identity '{args.target_label}' is not present in backend "
            f"'{embedder.backend_id}'. Available: {', '.join(store.labels()) or 'none'}"
        )
    matcher = store.snapshot()
    identity_margin_supported = len(store.labels()) > 1
    quality_gate = FaceQualityGate(config.face_quality)
    calibration = (
        PoseFaceCalibration.from_json(
            args.calibration_json,
            min_keypoint_confidence=float(args.pose_min_confidence),
            min_eye_span_ratio=float(args.pose_min_eye_span_ratio),
            max_nose_offset_ratio=args.pose_max_nose_offset_ratio,
            max_calibration_disagreement_ratio=args.pose_max_calibration_disagreement_ratio,
        )
        if args.calibration_json is not None
        else PoseFaceCalibration(
            min_keypoint_confidence=float(args.pose_min_confidence),
            min_eye_span_ratio=float(args.pose_min_eye_span_ratio),
            max_nose_offset_ratio=args.pose_max_nose_offset_ratio,
            max_calibration_disagreement_ratio=args.pose_max_calibration_disagreement_ratio,
        )
    )

    path_stats = {"scrfd": _new_path_stats(), "pose": _new_path_stats()}
    paired = Counter()
    rejection_reasons = {"scrfd": Counter(), "pose": Counter()}
    video_reports: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    example_count = 0
    total_yolo_calls = 0

    try:
        for video_index, video_path in enumerate(args.videos):
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise RuntimeError(f"Unable to open video: {video_path}")
            native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            sample_every = (
                1
                if args.sample_fps <= 0.0 or native_fps <= args.sample_fps
                else max(1, round(native_fps / args.sample_fps))
            )
            video_frames = 0
            video_person_detections = 0
            next_native_frame = 0
            video_started = time.perf_counter()
            try:
                while args.max_frames <= 0 or video_frames < args.max_frames:
                    ok, frame, frame_index, next_native_frame = _read_frame(
                        capture,
                        sample_every,
                        next_native_frame,
                    )
                    if not ok or frame is None:
                        break
                    video_frames += 1

                    yolo_started = time.perf_counter()
                    result = _predict_one(yolo_model, frame, config)
                    yolo_ms = (time.perf_counter() - yolo_started) * 1000.0
                    total_yolo_calls += 1
                    persons = _person_tracks(result)
                    video_person_detections += len(persons)
                    for path in ("scrfd", "pose"):
                        path_stats[path]["person_detections"] += len(persons)

                    scrfd_candidates: list[Candidate] = []
                    pose_candidates: list[Candidate] = []
                    for person in persons:
                        track = person.track
                        scrfd_started = time.perf_counter()
                        crop, offset, crop_rejection = _track_crop(frame, track, config.face)
                        if crop is None:
                            scrfd_detection = None
                            scrfd_rejection = crop_rejection
                        else:
                            scrfd_detection, scrfd_rejection = embedder.detect_best(crop)
                        scrfd_detect_ms = (time.perf_counter() - scrfd_started) * 1000.0
                        scrfd = Candidate(
                            path="scrfd",
                            detection=scrfd_detection,
                            offset=offset,
                            rejection=scrfd_rejection,
                            record={"found": False, "rejection": scrfd_rejection},
                        )
                        _quality_record(frame, scrfd, quality_gate)
                        scrfd.record["attribution"] = _attribution_record(scrfd, person, persons)

                        pose_started = time.perf_counter()
                        pose_detection, pose_rejection = pose_face_detection(
                            frame,
                            track,
                            config.face,
                            calibration.for_stream(calibration_stream_indices[video_index]),
                        )
                        pose_detect_ms = (time.perf_counter() - pose_started) * 1000.0
                        pose = Candidate(
                            path="pose",
                            detection=pose_detection,
                            offset=(0, 0),
                            rejection=pose_rejection,
                            record={"found": False, "rejection": pose_rejection},
                        )
                        _quality_record(frame, pose, quality_gate)
                        pose.record["attribution"] = _attribution_record(pose, person, persons)

                        scrfd.record["detect_ms"] = round(scrfd_detect_ms, 4)
                        pose.record["detect_ms"] = round(pose_detect_ms, 4)
                        scrfd_candidates.append(scrfd)
                        pose_candidates.append(pose)

                    scrfd_detections = [candidate.detection for candidate in scrfd_candidates if candidate.detection is not None]
                    pose_detections = [candidate.detection for candidate in pose_candidates if candidate.detection is not None]
                    embedder_batch_ms = {"scrfd": 0.0, "pose": 0.0}
                    observations: dict[str, list[object]] = {"scrfd": [], "pose": []}
                    for path, candidates, detections in (
                        ("scrfd", scrfd_candidates, scrfd_detections),
                        ("pose", pose_candidates, pose_detections),
                    ):
                        path_stats[path]["batch_sizes"].append(float(len(detections)))
                        if not detections:
                            continue
                        embed_started = time.perf_counter()
                        observations[path] = embedder.embed_detections_batch(detections)
                        embedder_batch_ms[path] = (time.perf_counter() - embed_started) * 1000.0
                        path_stats[path]["embed_ms"].append(embedder_batch_ms[path])
                        _attach_batch_matches(
                            candidates=candidates,
                            detections=detections,
                            observations=observations[path],
                            matcher=matcher,
                            match_threshold=config.face.match_threshold,
                            target_label=args.target_label,
                            backend_id=embedder.backend_id,
                            identity_margin_supported=identity_margin_supported,
                        )

                    for person_observation_index, (person, scrfd, pose) in enumerate(
                        zip(persons, scrfd_candidates, pose_candidates, strict=True)
                    ):
                        scrfd_match = scrfd.record.get("match") or {}
                        pose_match = pose.record.get("match") or {}
                        scrfd_target = bool(scrfd_match.get("registry_accepted_as_target"))
                        pose_target = bool(pose_match.get("registry_accepted_as_target"))
                        scrfd_found = scrfd.detection is not None
                        pose_found = pose.detection is not None
                        scrfd_quality_pass = bool(scrfd.record.get("quality_pass"))
                        pose_quality_pass = bool(pose.record.get("quality_pass"))
                        scrfd_target_hq = scrfd_target and scrfd_quality_pass
                        pose_target_hq = pose_target and pose_quality_pass

                        _record_path_stats(
                            path_stats["scrfd"],
                            rejection_reasons["scrfd"],
                            scrfd,
                            args.target_label,
                        )
                        _record_path_stats(
                            path_stats["pose"],
                            rejection_reasons["pose"],
                            pose,
                            args.target_label,
                        )

                        if scrfd_found and pose_found:
                            paired["both_found"] += 1
                        elif scrfd_found:
                            paired["scrfd_only"] += 1
                        elif pose_found:
                            paired["pose_only"] += 1
                        else:
                            paired["neither_found"] += 1
                        if scrfd_target and pose_target:
                            paired["registry_accepted_as_target_both"] += 1
                        elif scrfd_target:
                            paired["registry_accepted_as_target_scrfd_only"] += 1
                        elif pose_target:
                            paired["registry_accepted_as_target_pose_only"] += 1
                        else:
                            paired["registry_accepted_as_target_neither"] += 1
                        if scrfd_target_hq and pose_target_hq:
                            paired["high_quality_registry_accepted_as_target_both"] += 1
                        elif scrfd_target_hq:
                            paired["high_quality_registry_accepted_as_target_scrfd_only"] += 1
                        elif pose_target_hq:
                            paired["high_quality_registry_accepted_as_target_pose_only"] += 1
                        else:
                            paired["high_quality_registry_accepted_as_target_neither"] += 1
                        if scrfd_quality_pass and pose_quality_pass:
                            paired["quality_pass_both"] += 1
                        elif scrfd_quality_pass:
                            paired["quality_pass_scrfd_only"] += 1
                        elif pose_quality_pass:
                            paired["quality_pass_pose_only"] += 1
                        else:
                            paired["quality_pass_neither"] += 1
                        if scrfd_found and pose_found:
                            scrfd_score = scrfd_match.get("best_score")
                            pose_score = pose_match.get("best_score")
                            if scrfd_score is not None and pose_score is not None:
                                paired["higher_best_score_scrfd"] += int(scrfd_score > pose_score)
                                paired["higher_best_score_pose"] += int(pose_score > scrfd_score)
                                paired["equal_best_score"] += int(scrfd_score == pose_score)
                            scrfd_quality = scrfd.record.get("quality_score")
                            pose_quality = pose.record.get("quality_score")
                            if scrfd_quality is not None and pose_quality is not None:
                                paired["higher_quality_scrfd"] += int(scrfd_quality > pose_quality)
                                paired["higher_quality_pose"] += int(pose_quality > scrfd_quality)
                                paired["equal_quality"] += int(scrfd_quality == pose_quality)

                        identity_usable_differs = _identity_usable_disagrees(
                            scrfd_quality_pass=scrfd_quality_pass,
                            scrfd_target_accepted=scrfd_target,
                            pose_quality_pass=pose_quality_pass,
                            pose_target_accepted=pose_target,
                        )
                        if (
                            identity_usable_differs
                            and args.save_disagreements is not None
                            and example_count < args.max_example_crops
                        ):
                            _save_disagreement(
                                args.save_disagreements,
                                frame=frame,
                                video_index=video_index,
                                frame_index=frame_index,
                                yolo_detection_index=person.yolo_detection_index,
                                scrfd=scrfd,
                                pose=pose,
                            )
                            example_count += 1
                        records.append(
                            {
                                "video": str(video_path),
                                "video_index": video_index,
                                "frame_index": frame_index,
                                "timestamp_ms": round(
                                    frame_index * 1000.0 / native_fps,
                                    4,
                                )
                                if native_fps > 0.0
                                else None,
                                "yolo_ms": round(yolo_ms, 4),
                                "person_observation_index": person_observation_index,
                                "yolo_detection_index": person.yolo_detection_index,
                                "person_bbox": list(person.track.bbox),
                                "person_confidence": _json_float(person.track.confidence),
                                # Preserve detector-owned geometry so future
                                # confidence/frontal gate sweeps do not require
                                # another expensive YOLO/TensorRT pass.
                                "pose_keypoints": (
                                    None
                                    if person.track.pose_keypoints is None
                                    else [
                                        [_json_float(value) for value in point]
                                        for point in person.track.pose_keypoints
                                    ]
                                ),
                                "scrfd_batch_size": len(scrfd_detections),
                                "pose_batch_size": len(pose_detections),
                                "scrfd": scrfd.record,
                                "pose": pose.record,
                            }
                        )

            finally:
                capture.release()
            video_reports.append(
                {
                    "video": str(video_path),
                    "calibration_stream_index": calibration_stream_indices[video_index],
                    "native_fps": native_fps,
                    "sample_every": sample_every,
                    "frames_evaluated": video_frames,
                    "person_detections": video_person_detections,
                    "elapsed_seconds": round(time.perf_counter() - video_started, 3),
                }
            )
    finally:
        embedder.close()

    return {
        "schema_version": 2,
        "mode": "detector_only_paired_face_paths",
        "videos": [str(path) for path in args.videos],
        "config": str(args.config),
        "registry": str(args.registry),
        "embedding_backend": embedder.backend_id,
        "enrollment_labels": store.labels(),
        "enrollment_identity_count": len(store.labels()),
        "identity_margin_supported": len(store.labels()) > 1,
        "target_label": args.target_label,
        "match_threshold": config.face.match_threshold,
        "quality_gate": "AdaFace was embedded and matched even when quality_pass=false; quality is reported separately.",
        "frame_sampling": {
            "sample_fps": float(args.sample_fps),
            "max_frames_per_video": int(args.max_frames),
            "evaluates_every_native_frame": args.sample_fps <= 0.0,
        },
        "metric_semantics": {
            "registry_accepted_as_target": "The matcher accepted the configured target label; this is not independent ground-truth correctness.",
            "high_quality_registry_accepted_as_target": "Primary identity-usable metric: registry_accepted_as_target with quality_pass=true; this is not independent ground-truth coverage.",
            "identity_usable": "Alias of high_quality_registry_accepted_as_target, named to prevent detector face yield from being mistaken for recognition value.",
            "registry_target_score": "Similarity to the configured target enrollment templates; this is not a ground-truth score.",
            "registry_accepted_as_non_target_label": "The matcher accepted an enrolled label other than the configured target; this is not an independently labeled false accept.",
            "correct_acceptance": "Unavailable until target/other labels are supplied independently of the registry.",
        },
        "yolo": {
            "model": config.model.yolo_model,
            "task": "pose",
            "calls": total_yolo_calls,
            "warmup_call_excluded": True,
            "tracker": None,
            "temporal_memory": False,
        },
        "pose_calibration": {
            "min_keypoint_confidence": float(args.pose_min_confidence),
            "min_eye_span_ratio": float(args.pose_min_eye_span_ratio),
            "max_nose_offset_ratio": args.pose_max_nose_offset_ratio,
            "max_calibration_disagreement_ratio": args.pose_max_calibration_disagreement_ratio,
            "calibration_json": None if args.calibration_json is None else str(args.calibration_json),
        },
        "videos_summary": video_reports,
        "paths": {
            "scrfd": _finalize_path_stats(path_stats["scrfd"]),
            "pose": _finalize_path_stats(path_stats["pose"]),
        },
        "paired": dict(sorted(paired.items())),
        "pose_rejection_reasons": dict(sorted(rejection_reasons["pose"].items())),
        "scrfd_rejection_reasons": dict(sorted(rejection_reasons["scrfd"].items())),
        "disagreement_examples_saved": example_count,
        "records": records,
        "limitations": [
            "No temporal identity smoothing or track persistence is included by design.",
            "A registry_accepted_as_target result is an enrollment similarity outcome, not independent video ground truth.",
            "With one enrolled identity, second-identity scores and score margins are unsupported and remain null.",
            "SCRFD landmarks remain a comparison reference, not human landmark ground truth.",
            "SCRFD selection is performed inside the production person crop; overlapping YOLO boxes can still make source-person attribution ambiguous. Ambiguity is reported and stratified rather than silently removed.",
            "Attribution flags use face-center containment heuristics and are not exhaustive; an unflagged crop is not proven to belong to its source person.",
            "Running both paths in one process measures paired quality/identity outcomes, not standalone production throughput.",
        ],
    }


def _record_path_stats(
    stats: dict[str, object],
    rejection_reasons: Counter,
    candidate: Candidate,
    target_label: str | None,
) -> None:
    detect_ms = candidate.record.get("detect_ms")
    if detect_ms is not None:
        stats["detect_ms"].append(float(detect_ms))
    if candidate.detection is None:
        stats["face_missing"] += 1
        if candidate.rejection:
            rejection_reasons[candidate.rejection] += 1
            stats["rejection_reasons"][candidate.rejection] += 1
        return
    stats["face_found"] += 1
    stats["embedded"] += 1
    stats["quality_scores"].append(float(candidate.record["quality_score"]))
    stats["face_detection_confidences"].append(float(candidate.record["face_detection_confidence"]))
    attribution = candidate.record.get("attribution")
    attribution_ambiguous = bool(
        isinstance(attribution, dict) and attribution.get("ambiguous")
    )
    if attribution_ambiguous:
        stats["attribution_ambiguous"] += 1
        if attribution.get("face_center_outside_source_bbox"):
            stats["attribution_face_center_outside_source_bbox"] += 1
        if attribution.get("face_center_inside_multiple_person_boxes"):
            stats["attribution_face_center_inside_multiple_person_boxes"] += 1
    if candidate.record.get("quality_pass"):
        stats["quality_pass"] += 1
    else:
        stats["quality_reject"] += 1
    match = candidate.record.get("match")
    if not isinstance(match, dict):
        return
    best_score = match.get("best_score")
    if best_score is not None:
        stats["best_scores"].append(float(best_score))
    if match.get("accepted"):
        stats["accepted"] += 1
        stats["accepted_scores"].append(float(match["best_score"]))
        if match.get("accepted_label") is not None:
            stats["accepted_labels"][match["accepted_label"]] += 1
        if not candidate.record.get("quality_pass"):
            stats["accepted_but_quality_rejected"] += 1
    if target_label is not None:
        target_score = match.get("registry_target_score")
        if target_score is not None:
            stats["registry_target_scores"].append(float(target_score))
        if match.get("registry_accepted_as_target"):
            stats["registry_accepted_as_target"] += 1
            stats["accepted_registry_target_scores"].append(float(match["best_score"]))
            if candidate.record.get("quality_pass"):
                stats["high_quality_registry_accepted_as_target"] += 1
            if attribution_ambiguous:
                stats["registry_accepted_as_target_attribution_ambiguous"] += 1
                if candidate.record.get("quality_pass"):
                    stats["high_quality_registry_accepted_as_target_attribution_ambiguous"] += 1
        if match.get("registry_accepted_as_non_target_label"):
            stats["registry_accepted_as_non_target_label"] += 1


def main() -> None:
    args = _arguments()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
