from __future__ import annotations

from dataclasses import dataclass, field, fields
import hashlib
from pathlib import Path
import struct
from typing import Any

import cv2
import numpy as np

from pipeline.runtime.backends import create_face_embedder
from pipeline.runtime.config import AppConfig
from pipeline.recognition.enrollment_pose_targets import (
    BACKEND_VERTICAL_ROLL_MAX_DEG,
    BACKEND_VERTICAL_YAW_MAX_DEG,
    pitch_matches_backend_vertical_target,
    yaw_matches_full_profile_target,
)
from pipeline.recognition.identity import EnrollmentSample, EnrollmentStore
from pipeline.runtime.types import FaceObservation
from pipeline.runtime.utils import cosine_similarity, l2_normalize


LEGACY_CAPTURE_PLAN: tuple[tuple[str, int, str], ...] = (
    ("frontal", 1, "Look forward"),
    ("left_34", 1, "Turn partly left"),
    ("left", 1, "Turn farther left"),
    ("right_34", 1, "Turn partly right"),
    ("right", 1, "Turn farther right"),
    ("vertical", 1, "Lift your chin slightly"),
    ("down", 1, "Lower your chin slightly"),
)
# Previous three-pose phone sessions remain readable.
PREVIOUS_CAPTURE_PLAN: tuple[tuple[str, int, str], ...] = (
    ("frontal", 1, "Look forward"),
    ("left_34", 1, "Turn gently left"),
    ("right_34", 1, "Turn gently right"),
)
# Current phone: neutral frontal plus three visible up/left/right directions.
CAPTURE_PLAN: tuple[tuple[str, int, str], ...] = (
    ("frontal", 1, "Look forward"),
    ("vertical", 1, "Lift your chin slightly"),
    ("left_34", 1, "Turn gently left"),
    ("right_34", 1, "Turn gently right"),
)
TARGET_SAMPLE_COUNT = sum(target for _bucket, target, _instruction in CAPTURE_PLAN)
MAX_SAMPLES_PER_BUCKET = 5
MIN_SAMPLE_GAP_SECONDS = 0.35
DUPLICATE_SIMILARITY = 0.985
OUTLIER_SIMILARITY = 0.85
# Browser enrollment currently produces JPEG frames from a 1080p camera.  Keep
# this generous enough for the existing 16MP camera while bounding a decoded
# frame before OpenCV can allocate a decompressed pixel buffer.
MAX_ENROLLMENT_IMAGE_SIDE = 8192
MAX_ENROLLMENT_IMAGE_PIXELS = 20_000_000
# Enrollment is a background workload while the 60-FPS camera path remains
# authoritative. Submit up to the resident engine's B4 capacity; the shared
# GPU queue splits a request when only a smaller quantum fits the camera deadline.
ENROLLMENT_EMBED_BATCH_SIZE = 4


_JPEG_DIMENSION_MARKERS = {
    *range(0xC0, 0xC4),
    *range(0xC5, 0xC8),
    *range(0xC9, 0xCC),
    *range(0xCD, 0xD0),
}


def _read_image_dimensions(path: Path) -> tuple[int, int] | None:
    """Read common image dimensions without decoding the pixel buffer."""
    with path.open("rb") as stream:
        header = stream.read(32)
        if header.startswith(b"\x89PNG\r\n\x1a\n") and len(header) >= 24:
            return struct.unpack(">II", header[16:24])

        if not header.startswith(b"\xff\xd8"):
            return None

        stream.seek(2)
        while True:
            byte = stream.read(1)
            if not byte:
                return None
            if byte != b"\xff":
                continue
            marker = stream.read(1)
            while marker == b"\xff":
                marker = stream.read(1)
            if not marker:
                return None
            marker_value = marker[0]
            if marker_value in {0xD8, 0xD9}:
                continue
            length_bytes = stream.read(2)
            if len(length_bytes) != 2:
                return None
            segment_length = struct.unpack(">H", length_bytes)[0]
            if segment_length < 2:
                return None
            if marker_value in _JPEG_DIMENSION_MARKERS:
                dimensions = stream.read(5)
                if len(dimensions) != 5:
                    return None
                _precision, height, width = struct.unpack(">BHH", dimensions)
                return width, height
            stream.seek(segment_length - 2, 1)


def _validate_image_dimensions(path: Path) -> None:
    dimensions = _read_image_dimensions(path)
    if dimensions is None:
        return
    width, height = dimensions
    if (
        width <= 0
        or height <= 0
        or width > MAX_ENROLLMENT_IMAGE_SIDE
        or height > MAX_ENROLLMENT_IMAGE_SIDE
        or width * height > MAX_ENROLLMENT_IMAGE_PIXELS
    ):
        raise ValueError(
            "Enrollment frame dimensions exceed the safe decode limit "
            f"({MAX_ENROLLMENT_IMAGE_SIDE}px side, "
            f"{MAX_ENROLLMENT_IMAGE_PIXELS} pixels)"
        )


@dataclass(slots=True)
class VideoEnrollmentSample:
    embedding: np.ndarray
    bucket: str
    quality_score: float
    face_confidence: float
    blur_score: float
    brightness_score: float
    face_size: int
    frame_index: int
    timestamp_ms: float
    embedding_norm: float | None
    pose_bucket: str | None
    pose_yaw_deg: float | None
    pose_pitch_deg: float | None
    pose_roll_deg: float | None
    source_session_id: str | None = None
    source_object_key: str | None = None
    source_sha256: str | None = None
    source_media_manifest_hash: str | None = None
    # Transient frontal crop used for the profile avatar; never serialized or
    # copied into the persisted embedding registry.
    face_crop: np.ndarray | None = field(default=None, repr=False)


@dataclass(slots=True)
class VideoEnrollmentResult:
    status: str
    label: str
    embedding_backend: str
    accepted_samples: list[VideoEnrollmentSample] = field(default_factory=list)
    saved_embedding_count: int = 0
    template_embedding_count: int = 0
    target_count: int = TARGET_SAMPLE_COUNT
    frame_count: int = 0
    sampled_frame_count: int = 0
    duration_seconds: float = 0.0
    coverage: list[dict[str, Any]] = field(default_factory=list)
    rejection_counts: dict[str, int] = field(default_factory=dict)
    latest_rejection_reason: str | None = None
    quality_score: float | None = None

    @property
    def accepted_count(self) -> int:
        return len(self.accepted_samples)


def enroll_from_frame_files(
    *,
    frame_paths: list[str | Path],
    label: str,
    config: AppConfig,
    store: EnrollmentStore,
    challenge_timeline: list[dict[str, Any]] | None = None,
    trust_challenge_pose: bool = False,
    shared_embedder=None,
    frame_source_metadata: list[dict[str, Any]] | None = None,
) -> VideoEnrollmentResult:
    label = label.strip()
    if not label:
        raise ValueError("Enrollment label cannot be empty")
    if not frame_paths:
        raise ValueError("No enrollment frames were uploaded")
    if frame_source_metadata is not None and len(frame_source_metadata) != len(frame_paths):
        raise ValueError("Enrollment source metadata must align with frame files")

    # Choose only explicitly identified, supported contracts; preserve
    # in-progress three- and seven-view uploads during website deployment.
    challenge_buckets = {str(item.get("bucket") or "") for item in (challenge_timeline or [])}
    capture_plan = next((plan for plan in (CAPTURE_PLAN, PREVIOUS_CAPTURE_PLAN, LEGACY_CAPTURE_PLAN)
                         if len(frame_paths) == sum(target for _bucket, target, _instruction in plan)
                         and challenge_buckets == {bucket for bucket, _, _instruction in plan}), LEGACY_CAPTURE_PLAN)

    embedder = shared_embedder if shared_embedder is not None else create_face_embedder(config)
    duration_seconds = max(1.0, len(frame_paths) * MIN_SAMPLE_GAP_SECONDS)
    timeline = _normalized_timeline(challenge_timeline, duration_seconds, trust_pose_metadata=trust_challenge_pose,
                                    capture_plan=capture_plan)
    result = VideoEnrollmentResult(
        status="failed",
        label=label,
        embedding_backend=embedder.backend_id,
        target_count=sum(target for _bucket, target, _instruction in capture_plan),
        duration_seconds=float(duration_seconds),
        frame_count=len(frame_paths),
    )
    bucket_candidates: dict[str, list[VideoEnrollmentSample]] = {
        bucket: [] for bucket, _target, _instruction in capture_plan
    }
    last_accepted_at: dict[str, float] = {}

    if callable(getattr(embedder, "embed_detections_batch", None)):
        _evaluate_frame_files_batched(
            frame_paths=frame_paths,
            frame_source_metadata=frame_source_metadata,
            timeline=timeline,
            duration_seconds=duration_seconds,
            config=config,
            embedder=embedder,
            result=result,
            bucket_candidates=bucket_candidates,
            last_accepted_at=last_accepted_at,
        )
    else:
        _evaluate_frame_files_serial(
            frame_paths=frame_paths,
            frame_source_metadata=frame_source_metadata,
            timeline=timeline,
            duration_seconds=duration_seconds,
            config=config,
            embedder=embedder,
            result=result,
            bucket_candidates=bucket_candidates,
            last_accepted_at=last_accepted_at,
        )

    return _finalize_enrollment_result(result, bucket_candidates, store, capture_plan=capture_plan)


def _load_uploaded_frame(
    *,
    frame_path: str | Path,
    frame_index: int,
    frame_count: int,
    timeline: list[dict[str, Any]],
    duration_seconds: float,
    result: VideoEnrollmentResult,
) -> tuple[np.ndarray, float, dict[str, Any]] | None:
    _validate_image_dimensions(Path(frame_path))
    frame = cv2.imread(str(frame_path))
    if frame is None or frame.size == 0:
        _reject(result, "Unable to decode uploaded frame")
        return None
    decoded_height, decoded_width = frame.shape[:2]
    if (
        decoded_width > MAX_ENROLLMENT_IMAGE_SIDE
        or decoded_height > MAX_ENROLLMENT_IMAGE_SIDE
        or decoded_width * decoded_height > MAX_ENROLLMENT_IMAGE_PIXELS
    ):
        raise ValueError(
            "Enrollment frame dimensions exceed the safe decode limit "
            f"({MAX_ENROLLMENT_IMAGE_SIDE}px side, "
            f"{MAX_ENROLLMENT_IMAGE_PIXELS} pixels)"
        )
    timestamp_ms = (frame_index / max(frame_count - 1, 1)) * duration_seconds * 1000.0
    timeline_item = _timeline_item_for_timestamp(timestamp_ms, timeline, duration_seconds)
    if timeline_item is None:
        _reject(result, "Frame outside capture prompts")
        return None
    return frame, timestamp_ms, timeline_item


def _evaluate_frame_files_serial(
    *,
    frame_paths: list[str | Path],
    frame_source_metadata: list[dict[str, Any]] | None,
    timeline: list[dict[str, Any]],
    duration_seconds: float,
    config: AppConfig,
    embedder: Any,
    result: VideoEnrollmentResult,
    bucket_candidates: dict[str, list[VideoEnrollmentSample]],
    last_accepted_at: dict[str, float],
) -> None:
    for frame_index, frame_path in enumerate(frame_paths):
        loaded = _load_uploaded_frame(
            frame_path=frame_path,
            frame_index=frame_index,
            frame_count=len(frame_paths),
            timeline=timeline,
            duration_seconds=duration_seconds,
            result=result,
        )
        if loaded is None:
            continue
        frame, timestamp_ms, timeline_item = loaded
        bucket = str(timeline_item["bucket"])
        result.sampled_frame_count += 1
        if _bucket_is_full(bucket_candidates, bucket):
            continue
        if timestamp_ms - last_accepted_at.get(bucket, -999_999.0) < MIN_SAMPLE_GAP_SECONDS * 1000.0:
            _reject(result, "Sample arrived too soon after previous candidate")
            continue
        sample = _evaluate_frame(
            frame=frame,
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            target_bucket=bucket,
            config=config,
            embedder=embedder,
            result=result,
            trust_target_pose=bool(timeline_item.get("trusted_pose")),
            browser_guidance=timeline_item.get("guidance"),
            source_metadata=None if frame_source_metadata is None else frame_source_metadata[frame_index],
        )
        if sample is None:
            continue
        if _is_duplicate(sample, bucket_candidates):
            _reject(result, "Near-duplicate enrollment sample")
            continue
        bucket_candidates[bucket].append(sample)
        last_accepted_at[bucket] = timestamp_ms


def _evaluate_frame_files_batched(
    *,
    frame_paths: list[str | Path],
    frame_source_metadata: list[dict[str, Any]] | None,
    timeline: list[dict[str, Any]],
    duration_seconds: float,
    config: AppConfig,
    embedder: Any,
    result: VideoEnrollmentResult,
    bucket_candidates: dict[str, list[VideoEnrollmentSample]],
    last_accepted_at: dict[str, float],
) -> None:
    pending: list[dict[str, Any]] = []
    embed_batch_size = _enrollment_embed_batch_size(embedder)
    detection_pending: list[dict[str, Any]] = []
    detection_batch_size = _enrollment_detection_batch_size(embedder)

    def flush_pending() -> None:
        nonlocal pending
        if not pending:
            return
        observations = embedder.embed_detections_batch(
            [item["detection"] for item in pending]
        )
        if len(observations) != len(pending):
            raise RuntimeError("Enrollment batch embedding returned the wrong result count")
        for item, observation in zip(pending, observations, strict=True):
            bucket = item["bucket"]
            timestamp_ms = item["timestamp_ms"]
            if _bucket_is_full(bucket_candidates, bucket):
                continue
            if timestamp_ms - last_accepted_at.get(bucket, -999_999.0) < MIN_SAMPLE_GAP_SECONDS * 1000.0:
                _reject(result, "Sample arrived too soon after previous candidate")
                continue
            sample = _sample_from_observation(
                observation=observation,
                detection=item["detection"],
                frame_index=item["frame_index"],
                timestamp_ms=timestamp_ms,
                target_bucket=bucket,
                config=config,
                result=result,
                trust_target_pose=item["trust_target_pose"],
                source_metadata=item["source_metadata"],
            )
            if sample is None:
                continue
            if _is_duplicate(sample, bucket_candidates):
                _reject(result, "Near-duplicate enrollment sample")
                continue
            bucket_candidates[bucket].append(sample)
            last_accepted_at[bucket] = timestamp_ms
        pending = []

    def flush_detection_pending() -> None:
        nonlocal detection_pending
        if not detection_pending:
            return
        detector_batch = getattr(embedder, "detect_best_batch", None)
        if callable(detector_batch) and detection_batch_size > 1:
            detection_results = detector_batch(
                [item["frame"] for item in detection_pending]
            )
        else:
            detection_results = [
                embedder.detect_best(item["frame"])
                for item in detection_pending
            ]
        if len(detection_results) != len(detection_pending):
            raise RuntimeError("Enrollment batch detection returned the wrong result count")
        for item, detection_result in zip(
            detection_pending,
            detection_results,
            strict=True,
        ):
            detection, rejection = detection_result
            detection = _prepare_frame_detection_result(
                frame=item["frame"],
                target_bucket=item["bucket"],
                config=config,
                result=result,
                trust_target_pose=item["trust_target_pose"],
                browser_guidance=item["browser_guidance"],
                detection=detection,
                rejection=rejection,
            )
            if detection is None:
                continue
            pending.append({
                "detection": detection,
                "frame_index": item["frame_index"],
                "timestamp_ms": item["timestamp_ms"],
                "bucket": item["bucket"],
                "trust_target_pose": item["trust_target_pose"],
                "source_metadata": item["source_metadata"],
            })
            if len(pending) >= embed_batch_size:
                flush_pending()
        detection_pending = []

    for frame_index, frame_path in enumerate(frame_paths):
        loaded = _load_uploaded_frame(
            frame_path=frame_path,
            frame_index=frame_index,
            frame_count=len(frame_paths),
            timeline=timeline,
            duration_seconds=duration_seconds,
            result=result,
        )
        if loaded is None:
            continue
        frame, timestamp_ms, timeline_item = loaded
        bucket = str(timeline_item["bucket"])
        result.sampled_frame_count += 1
        if _bucket_is_full(bucket_candidates, bucket):
            continue
        trust_target_pose = bool(timeline_item.get("trusted_pose"))
        browser_guidance = timeline_item.get("guidance")
        detection_pending.append({
            "frame": frame,
            "frame_index": frame_index,
            "timestamp_ms": timestamp_ms,
            "bucket": bucket,
            "trust_target_pose": trust_target_pose,
            "browser_guidance": browser_guidance,
            "source_metadata": None if frame_source_metadata is None else frame_source_metadata[frame_index],
        })
        if len(detection_pending) >= detection_batch_size:
            flush_detection_pending()
    flush_detection_pending()
    flush_pending()


def _enrollment_embed_batch_size(embedder: Any) -> int:
    """One queued enrollment embed request must equal at most one TRT forward.

    The Jetson AdaFace engine is validated through B4.  Honor a smaller runtime
    override here rather than passing B4 to the owner and letting it perform
    multiple hidden forwards while the live camera scheduler cannot preempt.
    """
    backend_limit = getattr(embedder, "max_embedding_batch_size", None)
    if backend_limit is None:
        return ENROLLMENT_EMBED_BATCH_SIZE
    return max(1, min(ENROLLMENT_EMBED_BATCH_SIZE, int(backend_limit)))


def _enrollment_detection_batch_size(embedder: Any) -> int:
    backend_limit = getattr(embedder, "max_detection_batch_size", 1)
    return max(1, min(TARGET_SAMPLE_COUNT, int(backend_limit)))


def video_enrollment_result_payload(result: VideoEnrollmentResult, store: EnrollmentStore) -> dict[str, Any]:
    return {
        "ok": result.status == "completed",
        "status": result.status,
        "registered_label": result.label,
        "embedding_backend": result.embedding_backend,
        "accepted_count": result.accepted_count,
        "target_count": result.target_count,
        "saved_embedding_count": result.saved_embedding_count,
        "template_embedding_count": result.template_embedding_count,
        "quality_score": None if result.quality_score is None else round(float(result.quality_score), 3),
        "duration_seconds": round(float(result.duration_seconds), 2),
        "frame_count": int(result.frame_count),
        "sampled_frame_count": int(result.sampled_frame_count),
        "coverage": result.coverage,
        "rejection_counts": dict(sorted(result.rejection_counts.items())),
        "latest_rejection_reason": result.latest_rejection_reason,
        "samples": [_sample_payload(sample) for sample in result.accepted_samples],
        "identities": store.summaries(),
        "count": len(store.summaries()),
    }


def _normalized_timeline(
    challenge_timeline: list[dict[str, Any]] | None,
    duration_seconds: float,
    *,
    trust_pose_metadata: bool = False,
    capture_plan: tuple[tuple[str, int, str], ...] = LEGACY_CAPTURE_PLAN,
) -> list[dict[str, Any]]:
    if challenge_timeline:
        timeline: list[dict[str, Any]] = []
        for item in challenge_timeline:
            bucket = str(item.get("bucket") or "").strip()
            if bucket not in {entry[0] for entry in capture_plan}:
                continue
            start_ms = float(item.get("start_ms") or 0.0)
            end_ms = float(item.get("end_ms") or 0.0)
            if end_ms > start_ms:
                timeline.append(
                    {
                        "bucket": bucket,
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "trusted_pose": bool(trust_pose_metadata and item.get("trusted_pose")),
                        "guidance": item.get("guidance") if isinstance(item.get("guidance"), dict) else None,
                    }
                )
        if timeline:
            return sorted(timeline, key=lambda item: item["start_ms"])

    usable_duration_ms = max(duration_seconds * 1000.0, 10_000.0)
    total_weight = float(sum(target for _bucket, target, _instruction in capture_plan))
    cursor = 0.0
    generated: list[dict[str, Any]] = []
    for bucket, target, _instruction in capture_plan:
        window_ms = usable_duration_ms * (target / total_weight)
        generated.append({"bucket": bucket, "start_ms": cursor, "end_ms": cursor + window_ms})
        cursor += window_ms
    return generated


def _timeline_item_for_timestamp(
    timestamp_ms: float,
    timeline: list[dict[str, Any]],
    duration_seconds: float,
) -> dict[str, Any] | None:
    for item in timeline:
        if float(item["start_ms"]) <= timestamp_ms <= float(item["end_ms"]):
            return item
    if timeline and duration_seconds > 0 and timestamp_ms > timeline[-1]["end_ms"]:
        return timeline[-1]
    return None


def _evaluate_frame(
    *,
    frame: np.ndarray,
    frame_index: int,
    timestamp_ms: float,
    target_bucket: str,
    config: AppConfig,
    embedder: Any,
    result: VideoEnrollmentResult,
    trust_target_pose: bool = False,
    browser_guidance: dict[str, Any] | None = None,
    source_metadata: dict[str, Any] | None = None,
) -> VideoEnrollmentSample | None:
    det = _prepare_frame_detection(
        frame=frame,
        target_bucket=target_bucket,
        config=config,
        embedder=embedder,
        result=result,
        trust_target_pose=trust_target_pose,
        browser_guidance=browser_guidance,
    )
    if det is None:
        return None

    observation: FaceObservation = embedder.embed_detection(det)
    return _sample_from_observation(
        observation=observation,
        detection=det,
        frame_index=frame_index,
        timestamp_ms=timestamp_ms,
        target_bucket=target_bucket,
        config=config,
        result=result,
        trust_target_pose=trust_target_pose,
        source_metadata=source_metadata,
    )


def _prepare_frame_detection(
    *,
    frame: np.ndarray,
    target_bucket: str,
    config: AppConfig,
    embedder: Any,
    result: VideoEnrollmentResult,
    trust_target_pose: bool,
    browser_guidance: dict[str, Any] | None,
) -> Any | None:
    """Run the shared pose crop and quality gate before AdaFace embedding."""
    detection, rejection = embedder.detect_best(frame)
    return _prepare_frame_detection_result(
        frame=frame,
        target_bucket=target_bucket,
        config=config,
        result=result,
        trust_target_pose=trust_target_pose,
        browser_guidance=browser_guidance,
        detection=detection,
        rejection=rejection,
    )


def _prepare_frame_detection_result(
    *,
    frame: np.ndarray,
    target_bucket: str,
    config: AppConfig,
    result: VideoEnrollmentResult,
    trust_target_pose: bool,
    browser_guidance: dict[str, Any] | None,
    detection: Any | None,
    rejection: str | None,
) -> Any | None:
    if detection is None:
        _reject(result, rejection or "No usable face detected")
        return None

    if detection.pose is None:
        pose_ok = trust_target_pose
    elif trust_target_pose:
        pose_ok = _pose_plausible_for_target(detection.pose, target_bucket, browser_guidance)
    else:
        pose_ok = _pose_matches_target(detection.pose, target_bucket)
    if not pose_ok:
        _reject(result, _pose_rejection(detection.pose, target_bucket))
        return None

    return detection


def _sample_from_observation(
    *,
    observation: FaceObservation,
    detection: Any,
    frame_index: int,
    timestamp_ms: float,
    target_bucket: str,
    config: AppConfig,
    result: VideoEnrollmentResult,
    trust_target_pose: bool,
    source_metadata: dict[str, Any] | None,
) -> VideoEnrollmentSample | None:
    quality_score, face_size = _quality_score(config, observation)
    pose = observation.pose
    pose_bucket = None if pose is None else pose.bucket
    if trust_target_pose and (pose_bucket is None or pose_bucket == "unknown"):
        pose_bucket = target_bucket
    return VideoEnrollmentSample(
        embedding=np.asarray(observation.embedding, dtype=np.float32),
        bucket=target_bucket,
        quality_score=quality_score,
        face_confidence=float(observation.confidence),
        blur_score=float(observation.blur_score),
        brightness_score=float(observation.brightness_score),
        face_size=face_size,
        frame_index=int(frame_index),
        timestamp_ms=float(timestamp_ms),
        embedding_norm=observation.embedding_norm,
        pose_bucket=pose_bucket,
        pose_yaw_deg=None if pose is None else pose.yaw_deg,
        pose_pitch_deg=None if pose is None else pose.pitch_deg,
        pose_roll_deg=None if pose is None else pose.roll_deg,
        source_session_id=None if source_metadata is None else _optional_source_string(source_metadata.get("sessionId")),
        source_object_key=None if source_metadata is None else _optional_source_string(source_metadata.get("objectKey")),
        source_sha256=None if source_metadata is None else _optional_source_string(source_metadata.get("sha256")),
        source_media_manifest_hash=(
            None
            if source_metadata is None
            else _optional_source_string(source_metadata.get("sourceMediaManifestHash"))
        ),
        face_crop=(
            None
            if target_bucket != "frontal" or getattr(detection, "crop", None) is None
            else np.asarray(detection.crop, dtype=np.uint8).copy()
        ),
    )


def _pose_matches_target(pose: Any, target_bucket: str) -> bool:
    if pose is None or pose.bucket in {None, "unknown"}:
        return target_bucket == "frontal"
    if target_bucket == "left_34":
        return _yaw_in_range(pose, -30.0, -14.0)
    if target_bucket == "right_34":
        return _yaw_in_range(pose, 14.0, 30.0)
    if target_bucket in {"left", "right"}:
        yaw = getattr(pose, "yaw_deg", None)
        return (
            yaw is not None
            and yaw_matches_full_profile_target(float(yaw), target_bucket)
            and bool(pose.verified)
        )
    if target_bucket in {"vertical", "down"}:
        yaw = getattr(pose, "yaw_deg", None)
        pitch = getattr(pose, "pitch_deg", None)
        roll = getattr(pose, "roll_deg", None)
        return (
            yaw is not None
            and pitch is not None
            and roll is not None
            and abs(float(yaw)) <= BACKEND_VERTICAL_YAW_MAX_DEG
            and abs(float(roll)) <= BACKEND_VERTICAL_ROLL_MAX_DEG
            and pitch_matches_backend_vertical_target(float(pitch), target_bucket)
        )
    return pose.bucket == target_bucket and bool(pose.verified)


def _pose_plausible_for_target(
    pose: Any,
    target_bucket: str,
    browser_guidance: dict[str, Any] | None = None,
) -> bool:
    """Reject only clear browser-label contradictions on the Jetson.

    Independent measured head pose can provide a loose sanity check:
    phone height and face geometry can shift its neutral estimate.  Strict
    target matching remains mandatory for frames that did not earn browser
    trust.
    """
    if pose is None:
        return False
    yaw = getattr(pose, "yaw_deg", None)
    pitch = getattr(pose, "pitch_deg", None)
    if yaw is not None:
        yaw_value = float(yaw)
        if target_bucket in {"left", "left_34"} and yaw_value > 12.0:
            return False
        if target_bucket in {"right", "right_34"} and yaw_value < -12.0:
            return False
        if target_bucket == "frontal" and abs(yaw_value) > 38.0:
            return False
        if target_bucket in {"vertical", "down"} and abs(yaw_value) > 38.0:
            return False
    if pitch is not None:
        pitch_value = float(pitch)
        if target_bucket == "vertical" and pitch_value < -10.0:
            return False
        if target_bucket == "down" and pitch_value > 10.0:
            return False
        if target_bucket == "frontal" and abs(pitch_value) > 35.0:
            return False
        if target_bucket in {"left", "left_34", "right", "right_34"} and abs(pitch_value) > 34.0:
            return False
    return True


def _yaw_in_range(pose: Any, low: float, high: float) -> bool:
    yaw = getattr(pose, "yaw_deg", None)
    if yaw is None:
        return False
    return low <= float(yaw) <= high and bool(getattr(pose, "verified", False))


def _pose_rejection(pose: Any, target_bucket: str) -> str:
    if pose is None:
        return f"Pose unavailable for {target_bucket} prompt"
    reason = getattr(pose, "reason", None) or "Pose does not match prompt"
    return f"{reason} for {target_bucket} prompt"


def _quality_score(config: AppConfig, observation: FaceObservation) -> tuple[float, int]:
    x1, y1, x2, y2 = observation.bbox
    face_size = max(0, min(x2 - x1, y2 - y1))
    size_score = min(1.0, face_size / max(float(config.face.min_face_size * 2), 1.0))
    confidence_score = max(0.0, min(1.0, observation.confidence))
    blur_score = max(0.0, observation.blur_score) / (max(0.0, observation.blur_score) + 45.0)
    brightness_score = max(0.0, 1.0 - (abs(observation.brightness_score - 135.0) / 135.0))
    total = confidence_score * 0.30 + blur_score * 0.25 + size_score * 0.25 + brightness_score * 0.20
    return float(total), int(face_size)


def _is_duplicate(
    sample: VideoEnrollmentSample,
    bucket_candidates: dict[str, list[VideoEnrollmentSample]],
) -> bool:
    for candidates in bucket_candidates.values():
        for existing in candidates:
            if cosine_similarity(sample.embedding, existing.embedding) >= DUPLICATE_SIMILARITY:
                return True
    return False


def _bucket_is_full(bucket_candidates: dict[str, list[VideoEnrollmentSample]], bucket: str) -> bool:
    return len(bucket_candidates.get(bucket, [])) >= MAX_SAMPLES_PER_BUCKET


def _select_samples(
    bucket_candidates: dict[str, list[VideoEnrollmentSample]],
    capture_plan: tuple[tuple[str, int, str], ...] = LEGACY_CAPTURE_PLAN,
) -> list[VideoEnrollmentSample]:
    selected: list[VideoEnrollmentSample] = []
    for bucket, target, _instruction in capture_plan:
        candidates = sorted(bucket_candidates.get(bucket, []), key=lambda sample: sample.quality_score, reverse=True)
        selected.extend(candidates[:target])
    return selected


def _finalize_enrollment_result(
    result: VideoEnrollmentResult,
    bucket_candidates: dict[str, list[VideoEnrollmentSample]],
    store: EnrollmentStore,
    *,
    capture_plan: tuple[tuple[str, int, str], ...] = LEGACY_CAPTURE_PLAN,
) -> VideoEnrollmentResult:
    selected = _select_samples(bucket_candidates, capture_plan)
    result.accepted_samples = selected
    result.coverage = _coverage_payload(bucket_candidates, selected, capture_plan)
    if selected:
        result.quality_score = float(sum(sample.quality_score for sample in selected) / len(selected))

    if not _has_required_coverage(selected, capture_plan):
        result.status = "failed"
        if result.latest_rejection_reason is None:
            result.latest_rejection_reason = "Not enough accepted samples for every capture prompt"
        return result

    curated_samples, template_count = _build_curated_samples(selected, capture_plan)
    if not curated_samples:
        result.status = "failed"
        result.latest_rejection_reason = "Accepted samples were pruned as unusable outliers"
        return result

    # A guided enrollment is a complete replacement for this label.  Keeping
    # old vectors here would make a re-enrollment silently mix identities and
    # would also leave cloud provenance pointing at more than one source
    # session.
    store.replace_samples(result.label, curated_samples, result.embedding_backend)
    result.status = "completed"
    result.saved_embedding_count = len(curated_samples)
    result.template_embedding_count = template_count
    result.latest_rejection_reason = None
    return result


def _has_required_coverage(
    samples: list[VideoEnrollmentSample],
    capture_plan: tuple[tuple[str, int, str], ...] = LEGACY_CAPTURE_PLAN,
) -> bool:
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.bucket] = counts.get(sample.bucket, 0) + 1
    return all(counts.get(bucket, 0) >= target for bucket, target, _instruction in capture_plan)


def _build_curated_samples(
    samples: list[VideoEnrollmentSample],
    capture_plan: tuple[tuple[str, int, str], ...] = LEGACY_CAPTURE_PLAN,
) -> tuple[list[EnrollmentSample], int]:
    if not samples:
        return [], 0
    selected_samples = sorted(samples, key=lambda sample: sample.quality_score, reverse=True)
    if len(selected_samples) > 1:
        centroid = l2_normalize(np.mean(np.stack([sample.embedding for sample in selected_samples]), axis=0))
        pruned_samples = [
            sample
            for sample in selected_samples
            if cosine_similarity(sample.embedding, centroid) >= OUTLIER_SIMILARITY
        ]
        if (
            len(pruned_samples) >= max(4, len(selected_samples) - 1)
            and _has_required_coverage(pruned_samples, capture_plan)
        ):
            selected_samples = pruned_samples

    curated_samples = [
        _enrollment_sample_from_video_sample(sample, is_template=False)
        for sample in selected_samples
    ]
    if len(selected_samples) <= 1:
        return curated_samples, 0

    by_bucket: dict[str, list[VideoEnrollmentSample]] = {}
    for sample in selected_samples:
        by_bucket.setdefault(sample.bucket, []).append(sample)

    template_groups: list[tuple[str, list[VideoEnrollmentSample], bool]] = []
    if _has_required_coverage(selected_samples, capture_plan):
        template_groups = [
            (
                "template_center",
                by_bucket["frontal"] + by_bucket.get("vertical", []) + by_bucket.get("down", []),
                False,
            ),
            ("template_left", by_bucket["left_34"] + by_bucket.get("left", []), False),
            ("template_right", by_bucket["right_34"] + by_bucket.get("right", []), False),
            ("template_global", selected_samples, True),
        ]
    else:
        template_groups = [("template_global", selected_samples, True)]

    templates = [
        _derived_centroid_sample(group, bucket=template_bucket, quality_weighted=quality_weighted)
        for template_bucket, group, quality_weighted in template_groups
    ]
    return [*curated_samples, *templates], len(templates)


def _derived_centroid_sample(
    samples: list[VideoEnrollmentSample],
    *,
    bucket: str,
    quality_weighted: bool,
) -> EnrollmentSample:
    if not samples:
        raise ValueError("Derived enrollment template requires at least one source sample")
    embeddings = np.stack([sample.embedding for sample in samples])
    if quality_weighted:
        weights = np.asarray([max(sample.quality_score, 0.05) for sample in samples], dtype=np.float32)
        centroid = l2_normalize(np.average(embeddings, axis=0, weights=weights))
    else:
        centroid = l2_normalize(np.mean(embeddings, axis=0))
    source_session_ids = {sample.source_session_id for sample in samples if sample.source_session_id}
    source_manifest_hash = _aggregate_source_manifest_hash(
        sample.source_media_manifest_hash for sample in samples
    )
    return EnrollmentSample(
        embedding=np.asarray(centroid, dtype=np.float32),
        quality_score=float(np.mean([sample.quality_score for sample in samples])),
        usefulness=float(np.mean([sample.quality_score for sample in samples])),
        pose_bucket=bucket,
        bucket=bucket,
        is_template=True,
        source_session_id=next(iter(source_session_ids)) if len(source_session_ids) == 1 else None,
        source_media_manifest_hash=source_manifest_hash,
    )


def _enrollment_sample_from_video_sample(sample: VideoEnrollmentSample, *, is_template: bool) -> EnrollmentSample:
    return EnrollmentSample(
        embedding=np.asarray(sample.embedding, dtype=np.float32),
        quality_score=float(sample.quality_score),
        usefulness=float(sample.quality_score),
        embedding_norm=sample.embedding_norm,
        pose_bucket=sample.pose_bucket or sample.bucket,
        face_size=sample.face_size,
        frame_index=sample.frame_index,
        timestamp_ms=sample.timestamp_ms,
        source_track_id=None,
        bucket=sample.bucket,
        face_confidence=sample.face_confidence,
        blur_score=sample.blur_score,
        brightness_score=sample.brightness_score,
        is_template=is_template,
        source_session_id=sample.source_session_id,
        source_object_key=sample.source_object_key,
        source_sha256=sample.source_sha256,
        source_media_manifest_hash=sample.source_media_manifest_hash,
    )


def _optional_source_string(value: object) -> str | None:
    text = str(value or "").strip()
    return text or None


def _aggregate_source_manifest_hash(values: Any) -> str | None:
    hashes = sorted({value for value in values if value})
    if not hashes:
        return None
    if len(hashes) == 1:
        return hashes[0]
    return hashlib.sha256("\n".join(hashes).encode("ascii")).hexdigest()


def _coverage_payload(
    bucket_candidates: dict[str, list[VideoEnrollmentSample]],
    selected: list[VideoEnrollmentSample],
    capture_plan: tuple[tuple[str, int, str], ...] = LEGACY_CAPTURE_PLAN,
) -> list[dict[str, Any]]:
    selected_counts: dict[str, int] = {}
    for sample in selected:
        selected_counts[sample.bucket] = selected_counts.get(sample.bucket, 0) + 1
    payload: list[dict[str, Any]] = []
    for bucket, target, instruction in capture_plan:
        accepted = selected_counts.get(bucket, 0)
        candidates = bucket_candidates.get(bucket, [])
        payload.append(
            {
                "bucket": bucket,
                "accepted": accepted,
                "target": target,
                "candidate_count": len(candidates),
                "completed": accepted >= target,
                "instruction": instruction,
            }
        )
    return payload


def _reject(result: VideoEnrollmentResult, reason: str) -> None:
    result.latest_rejection_reason = reason
    result.rejection_counts[reason] = result.rejection_counts.get(reason, 0) + 1


def _sample_payload(sample: VideoEnrollmentSample) -> dict[str, Any]:
    # Avoid dataclasses.asdict here: it recursively copies the large NumPy
    # arrays before they are discarded.  The payload is diagnostics/metadata,
    # not an embedding transport, so a shallow field projection is sufficient.
    payload = {
        item.name: getattr(sample, item.name)
        for item in fields(sample)
        if item.name not in {"embedding", "face_crop"}
    }
    for key in ("quality_score", "face_confidence", "blur_score", "brightness_score", "timestamp_ms"):
        payload[key] = round(float(payload[key]), 3)
    for key in ("pose_yaw_deg", "pose_pitch_deg", "pose_roll_deg"):
        if payload[key] is not None:
            payload[key] = round(float(payload[key]), 4)
    return payload
