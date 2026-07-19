from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .backends.factory import create_face_embedder
from .config import AppConfig
from .face_quality import FaceQualityGate
from .identity import EnrollmentSample, EnrollmentStore
from .liveness import LivenessGate
from .types import FaceObservation
from .utils import cosine_similarity, l2_normalize


CAPTURE_PLAN: tuple[tuple[str, int, str], ...] = (
    ("frontal", 1, "Look forward"),
    ("left_34", 1, "Turn partly left"),
    ("left", 1, "Turn farther left"),
    ("right_34", 1, "Turn partly right"),
    ("right", 1, "Turn farther right"),
    ("vertical", 1, "Lift your chin slightly"),
    ("down", 1, "Lower your chin slightly"),
)
TARGET_SAMPLE_COUNT = sum(target for _bucket, target, _instruction in CAPTURE_PLAN)
MAX_SAMPLES_PER_BUCKET = 5
SAMPLE_FPS = 6.0
MIN_SAMPLE_GAP_SECONDS = 0.35
MIN_QUALITY_SCORE = 0.45
DUPLICATE_SIMILARITY = 0.985
OUTLIER_SIMILARITY = 0.85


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
    liveness_status: str
    liveness_score: float | None
    liveness_variance: float | None
    embedding_norm: float | None
    pose_bucket: str | None
    pose_yaw_deg: float | None
    pose_pitch_deg: float | None
    pose_roll_deg: float | None


@dataclass(slots=True)
class VideoEnrollmentResult:
    status: str
    label: str
    embedding_backend: str
    accepted_samples: list[VideoEnrollmentSample] = field(default_factory=list)
    saved_embedding_count: int = 0
    template_embedding_count: int = 0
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


def enroll_from_video(
    *,
    video_path: str | Path,
    label: str,
    config: AppConfig,
    store: EnrollmentStore,
    challenge_timeline: list[dict[str, Any]] | None = None,
) -> VideoEnrollmentResult:
    label = label.strip()
    if not label:
        raise ValueError("Enrollment label cannot be empty")

    embedder = create_face_embedder(config)
    liveness_gate = LivenessGate(config.liveness) if config.liveness.enabled else None
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("Unable to open uploaded enrollment video")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0 or not np.isfinite(fps):
        fps = 30.0
    frame_count_estimate = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_seconds = frame_count_estimate / fps if frame_count_estimate > 0 else 0.0
    timeline = _normalized_timeline(challenge_timeline, duration_seconds)

    result = VideoEnrollmentResult(
        status="failed",
        label=label,
        embedding_backend=embedder.backend_id,
        duration_seconds=float(duration_seconds),
    )
    bucket_candidates: dict[str, list[VideoEnrollmentSample]] = {
        bucket: [] for bucket, _target, _instruction in CAPTURE_PLAN
    }
    sample_every = max(1, int(round(fps / SAMPLE_FPS)))
    last_accepted_at: dict[str, float] = {}

    try:
        frame_index = -1
        while True:
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                break
            frame_index += 1
            result.frame_count = frame_index + 1
            if frame_index % sample_every != 0:
                continue

            timestamp_ms = (frame_index / fps) * 1000.0
            timeline_item = _timeline_item_for_timestamp(timestamp_ms, timeline, duration_seconds)
            if timeline_item is None:
                _reject(result, "Frame outside capture prompts")
                continue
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
                liveness_gate=liveness_gate,
                result=result,
                trust_target_pose=bool(timeline_item.get("trusted_pose")),
            )
            if sample is None:
                continue
            if _is_duplicate(sample, bucket_candidates):
                _reject(result, "Near-duplicate enrollment sample")
                continue
            bucket_candidates[bucket].append(sample)
            last_accepted_at[bucket] = timestamp_ms
    finally:
        capture.release()

    return _finalize_enrollment_result(result, bucket_candidates, store)


def enroll_from_frame_files(
    *,
    frame_paths: list[str | Path],
    label: str,
    config: AppConfig,
    store: EnrollmentStore,
    challenge_timeline: list[dict[str, Any]] | None = None,
    trust_challenge_pose: bool = False,
    shared_embedder=None,
) -> VideoEnrollmentResult:
    label = label.strip()
    if not label:
        raise ValueError("Enrollment label cannot be empty")
    if not frame_paths:
        raise ValueError("No enrollment frames were uploaded")

    embedder = shared_embedder if shared_embedder is not None else create_face_embedder(config)
    liveness_gate = LivenessGate(config.liveness) if config.liveness.enabled else None
    duration_seconds = max(1.0, len(frame_paths) * MIN_SAMPLE_GAP_SECONDS)
    timeline = _normalized_timeline(challenge_timeline, duration_seconds, trust_pose_metadata=trust_challenge_pose)
    result = VideoEnrollmentResult(
        status="failed",
        label=label,
        embedding_backend=embedder.backend_id,
        duration_seconds=float(duration_seconds),
        frame_count=len(frame_paths),
    )
    bucket_candidates: dict[str, list[VideoEnrollmentSample]] = {
        bucket: [] for bucket, _target, _instruction in CAPTURE_PLAN
    }
    last_accepted_at: dict[str, float] = {}

    for frame_index, frame_path in enumerate(frame_paths):
        frame = cv2.imread(str(frame_path))
        if frame is None or frame.size == 0:
            _reject(result, "Unable to decode uploaded frame")
            continue
        timestamp_ms = (frame_index / max(len(frame_paths) - 1, 1)) * duration_seconds * 1000.0
        timeline_item = _timeline_item_for_timestamp(timestamp_ms, timeline, duration_seconds)
        if timeline_item is None:
            _reject(result, "Frame outside capture prompts")
            continue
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
            liveness_gate=liveness_gate,
            result=result,
            trust_target_pose=bool(timeline_item.get("trusted_pose")),
        )
        if sample is None:
            continue
        if _is_duplicate(sample, bucket_candidates):
            _reject(result, "Near-duplicate enrollment sample")
            continue
        bucket_candidates[bucket].append(sample)
        last_accepted_at[bucket] = timestamp_ms

    return _finalize_enrollment_result(result, bucket_candidates, store)


def video_enrollment_result_payload(result: VideoEnrollmentResult, store: EnrollmentStore) -> dict[str, Any]:
    return {
        "ok": result.status == "completed",
        "status": result.status,
        "registered_label": result.label,
        "embedding_backend": result.embedding_backend,
        "accepted_count": result.accepted_count,
        "target_count": TARGET_SAMPLE_COUNT,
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


def enrollment_frame_preflight(
    *,
    frame: np.ndarray,
    config: AppConfig,
    embedder: Any,
    target_bucket: str = "frontal",
) -> dict[str, Any]:
    det, rejection = embedder.detect_best(frame)
    if det is None:
        return {
            "ok": False,
            "status": "bad",
            "prompt": _friendly_rejection(rejection or "No usable face detected"),
            "reason": rejection or "No usable face detected",
            "quality_score": None,
            "metrics": {},
        }

    quality_score, face_size = _detection_quality_score(config, det)
    pose_ok = _pose_matches_target(det.pose, target_bucket)
    prompt = "Looks good. Hold steady and start registration."
    ok = True
    if quality_score < MIN_QUALITY_SCORE:
        ok = False
        prompt = "Improve lighting and hold the phone steady."
    elif not pose_ok:
        ok = False
        prompt = _pose_rejection(det.pose, target_bucket)

    pose = det.pose
    return {
        "ok": ok,
        "status": "ready" if ok else "adjust",
        "prompt": prompt,
        "reason": None if ok else prompt,
        "quality_score": round(float(quality_score), 3),
        "metrics": {
            "face_confidence": round(float(det.confidence), 4),
            "blur_score": round(float(det.blur_score), 2),
            "brightness_score": round(float(det.brightness_score), 1),
            "face_size": int(face_size),
            "pose_bucket": None if pose is None else pose.bucket,
            "pose_verified": False if pose is None else bool(pose.verified),
            "pose_yaw_deg": None if pose is None or pose.yaw_deg is None else round(float(pose.yaw_deg), 2),
            "pose_pitch_deg": None if pose is None or pose.pitch_deg is None else round(float(pose.pitch_deg), 2),
            "pose_roll_deg": None if pose is None or pose.roll_deg is None else round(float(pose.roll_deg), 2),
        },
    }


def _normalized_timeline(
    challenge_timeline: list[dict[str, Any]] | None,
    duration_seconds: float,
    *,
    trust_pose_metadata: bool = False,
) -> list[dict[str, Any]]:
    if challenge_timeline:
        timeline: list[dict[str, Any]] = []
        for item in challenge_timeline:
            bucket = str(item.get("bucket") or "").strip()
            if bucket not in {entry[0] for entry in CAPTURE_PLAN}:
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
                    }
                )
        if timeline:
            return sorted(timeline, key=lambda item: item["start_ms"])

    usable_duration_ms = max(duration_seconds * 1000.0, 10_000.0)
    total_weight = float(sum(target for _bucket, target, _instruction in CAPTURE_PLAN))
    cursor = 0.0
    generated: list[dict[str, Any]] = []
    for bucket, target, _instruction in CAPTURE_PLAN:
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
    liveness_gate: LivenessGate | None,
    result: VideoEnrollmentResult,
    trust_target_pose: bool = False,
) -> VideoEnrollmentSample | None:
    det, rejection = embedder.detect_best(frame)
    if det is None:
        _reject(result, rejection or "No usable face detected")
        return None

    if not trust_target_pose and not _pose_matches_target(det.pose, target_bucket):
        _reject(result, _pose_rejection(det.pose, target_bucket))
        return None

    quality_gate = FaceQualityGate(config.face_quality)
    quality = quality_gate.evaluate(
        frame=frame,
        face_bbox=det.bbox,
        face_crop=det.crop,
        landmarks=getattr(det, "landmarks", None),
    )
    if not quality.usable_for_face_id and not _trusted_pose_quality_is_usable(quality.reasons, target_bucket, trust_target_pose):
        reason = ", ".join(quality.reasons) if quality.reasons else "low_quality_score"
        _reject(result, f"Face quality deferred: {reason}")
        return None

    pad_bbox = det.pad_bbox
    antispoof_score = None
    liveness_status = "disabled"
    liveness_variance = None
    if liveness_gate is not None:
        antispoof = liveness_gate.check_antispoof(frame, pad_bbox, track_id=1)
        antispoof_score = antispoof.antispoof_score
        liveness_status = antispoof.status
        if not antispoof.is_live:
            _reject(result, f"Liveness {antispoof.status}: {antispoof.reason or 'anti-spoof rejected frame'}")
            return None

    observation: FaceObservation = embedder.embed_detection(det)
    if liveness_gate is not None:
        variance = liveness_gate.check_variance(
            observation.embedding,
            track_id=1,
            antispoof_score=antispoof_score,
        )
        liveness_status = variance.status
        liveness_variance = variance.variance
        if not variance.is_live:
            _reject(result, f"Liveness {variance.status}: {variance.reason or 'variance gate rejected frame'}")
            return None

    quality_score, face_size = _quality_score(config, observation)
    if quality_score < MIN_QUALITY_SCORE:
        _reject(result, f"Quality score {quality_score:.2f} below enrollment floor")
        return None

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
        liveness_status=liveness_status,
        liveness_score=antispoof_score,
        liveness_variance=liveness_variance,
        embedding_norm=observation.embedding_norm,
        pose_bucket=pose_bucket,
        pose_yaw_deg=None if pose is None else pose.yaw_deg,
        pose_pitch_deg=None if pose is None else pose.pitch_deg,
        pose_roll_deg=None if pose is None else pose.roll_deg,
    )


def _pose_matches_target(pose: Any, target_bucket: str) -> bool:
    if pose is None or pose.bucket in {None, "unknown"}:
        return target_bucket == "frontal"
    if target_bucket == "left_34":
        return _yaw_in_range(pose, -30.0, -14.0)
    if target_bucket == "right_34":
        return _yaw_in_range(pose, 14.0, 30.0)
    if target_bucket == "left":
        return _yaw_in_range(pose, -58.0, -38.0)
    if target_bucket == "right":
        return _yaw_in_range(pose, 38.0, 58.0)
    if target_bucket == "vertical":
        pitch = getattr(pose, "pitch_deg", None)
        return pitch is not None and float(pitch) >= 12.0 and bool(pose.verified)
    if target_bucket == "down":
        pitch = getattr(pose, "pitch_deg", None)
        return pitch is not None and float(pitch) <= -12.0 and bool(pose.verified)
    return pose.bucket == target_bucket and bool(pose.verified)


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


def _trusted_pose_quality_is_usable(reasons: list[str], target_bucket: str, trust_target_pose: bool) -> bool:
    if not trust_target_pose:
        return False
    if target_bucket not in {"left_34", "left", "right_34", "right"}:
        return False
    return bool(reasons) and set(reasons) <= {"profile_or_cheek"}


def _quality_score(config: AppConfig, observation: FaceObservation) -> tuple[float, int]:
    x1, y1, x2, y2 = observation.bbox
    face_size = max(0, min(x2 - x1, y2 - y1))
    size_score = min(1.0, face_size / max(float(config.face.min_face_size * 2), 1.0))
    confidence_score = max(
        0.0,
        min(1.0, (observation.confidence - config.face.min_det_score) / max(1e-6, 1.0 - config.face.min_det_score)),
    )
    blur_score = max(
        0.0,
        min(1.0, (observation.blur_score - config.face.min_blur_score) / max(1.0, config.face.min_blur_score * 2.0)),
    )
    brightness_score = max(0.0, 1.0 - (abs(observation.brightness_score - 135.0) / 135.0))
    total = confidence_score * 0.30 + blur_score * 0.25 + size_score * 0.25 + brightness_score * 0.20
    return float(total), int(face_size)


def _detection_quality_score(config: AppConfig, det: Any) -> tuple[float, int]:
    x1, y1, x2, y2 = det.bbox
    face_size = max(0, min(x2 - x1, y2 - y1))
    size_score = min(1.0, face_size / max(float(config.face.min_face_size * 2), 1.0))
    confidence_score = max(
        0.0,
        min(1.0, (det.confidence - config.face.min_det_score) / max(1e-6, 1.0 - config.face.min_det_score)),
    )
    blur_score_value = max(
        0.0,
        min(1.0, (det.blur_score - config.face.min_blur_score) / max(1.0, config.face.min_blur_score * 2.0)),
    )
    brightness_score_value = max(0.0, 1.0 - (abs(det.brightness_score - 135.0) / 135.0))
    total = confidence_score * 0.30 + blur_score_value * 0.25 + size_score * 0.25 + brightness_score_value * 0.20
    return float(total), int(face_size)


def _friendly_rejection(reason: str) -> str:
    lowered = reason.lower()
    if "too dark" in lowered:
        return "Move toward brighter, even light."
    if "blurry" in lowered:
        return "Hold still. The face is too blurry."
    if "too small" in lowered:
        return "Move the phone a little closer."
    if "no face" in lowered:
        return "Center your face inside the circle."
    if "confidence" in lowered:
        return "Face the camera clearly."
    return reason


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


def _select_samples(bucket_candidates: dict[str, list[VideoEnrollmentSample]]) -> list[VideoEnrollmentSample]:
    selected: list[VideoEnrollmentSample] = []
    for bucket, target, _instruction in CAPTURE_PLAN:
        candidates = sorted(bucket_candidates.get(bucket, []), key=lambda sample: sample.quality_score, reverse=True)
        selected.extend(candidates[:target])
    return selected


def _finalize_enrollment_result(
    result: VideoEnrollmentResult,
    bucket_candidates: dict[str, list[VideoEnrollmentSample]],
    store: EnrollmentStore,
) -> VideoEnrollmentResult:
    selected = _select_samples(bucket_candidates)
    result.accepted_samples = selected
    result.coverage = _coverage_payload(bucket_candidates, selected)
    if selected:
        result.quality_score = float(sum(sample.quality_score for sample in selected) / len(selected))

    if not _has_required_coverage(selected):
        result.status = "failed"
        if result.latest_rejection_reason is None:
            result.latest_rejection_reason = "Not enough accepted samples for every capture prompt"
        return result

    curated_samples, template_count = _build_curated_samples(selected)
    if not curated_samples:
        result.status = "failed"
        result.latest_rejection_reason = "Accepted samples were pruned as unusable outliers"
        return result

    store.upsert_samples(result.label, curated_samples, result.embedding_backend)
    result.status = "completed"
    result.saved_embedding_count = len(curated_samples)
    result.template_embedding_count = template_count
    result.latest_rejection_reason = None
    return result


def _has_required_coverage(samples: list[VideoEnrollmentSample]) -> bool:
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.bucket] = counts.get(sample.bucket, 0) + 1
    return all(counts.get(bucket, 0) >= target for bucket, target, _instruction in CAPTURE_PLAN)


def _build_curated_samples(samples: list[VideoEnrollmentSample]) -> tuple[list[EnrollmentSample], int]:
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
        if len(pruned_samples) >= max(4, len(selected_samples) - 1):
            selected_samples = pruned_samples
    weights = np.asarray([max(sample.quality_score, 0.05) for sample in selected_samples], dtype=np.float32)
    curated_samples = [_enrollment_sample_from_video_sample(sample, is_template=False) for sample in selected_samples]
    template_count = 0
    if len(curated_samples) > 1:
        centroid = l2_normalize(np.average(np.stack([sample.embedding for sample in curated_samples]), axis=0, weights=weights))
        curated_samples.append(
            EnrollmentSample(
                embedding=np.asarray(centroid, dtype=np.float32),
                quality_score=float(np.mean([sample.quality_score or 0.0 for sample in curated_samples])),
                usefulness=float(np.mean([sample.usefulness or sample.quality_score or 0.0 for sample in curated_samples])),
                liveness_status="template",
                pose_bucket="template",
                bucket="template",
                is_template=True,
            )
        )
        template_count = 1
    return curated_samples, template_count


def _enrollment_sample_from_video_sample(sample: VideoEnrollmentSample, *, is_template: bool) -> EnrollmentSample:
    return EnrollmentSample(
        embedding=np.asarray(sample.embedding, dtype=np.float32),
        quality_score=float(sample.quality_score),
        usefulness=float(sample.quality_score),
        liveness_status=sample.liveness_status,
        liveness_score=sample.liveness_score,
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
    )


def _coverage_payload(
    bucket_candidates: dict[str, list[VideoEnrollmentSample]],
    selected: list[VideoEnrollmentSample],
) -> list[dict[str, Any]]:
    selected_counts: dict[str, int] = {}
    for sample in selected:
        selected_counts[sample.bucket] = selected_counts.get(sample.bucket, 0) + 1
    payload: list[dict[str, Any]] = []
    for bucket, target, instruction in CAPTURE_PLAN:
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
    payload = asdict(sample)
    payload.pop("embedding", None)
    for key in ("quality_score", "face_confidence", "blur_score", "brightness_score", "timestamp_ms"):
        payload[key] = round(float(payload[key]), 3)
    for key in ("liveness_score", "liveness_variance", "pose_yaw_deg", "pose_pitch_deg", "pose_roll_deg"):
        if payload[key] is not None:
            payload[key] = round(float(payload[key]), 4)
    return payload
