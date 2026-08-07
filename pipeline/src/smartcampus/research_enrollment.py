from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Iterable

import cv2
import numpy as np

from .config import AppConfig
from .enrollment_pose_targets import pitch_matches_vertical_target
from .enrollment_video import (
    ENROLLMENT_EMBED_BATCH_SIZE,
    MIN_QUALITY_SCORE,
    _pose_matches_target,
    _pose_plausible_for_target,
    _quality_score,
    _trusted_pose_quality_is_usable,
    _validate_image_dimensions,
)
from .face_quality import FaceQualityGate
from .utils import cosine_similarity, l2_normalize


RESEARCH_REPORT_VERSION = "research-enrollment-v1"
RESEARCH_DUPLICATE_SIMILARITY = 0.985
RESEARCH_OUTLIER_SIMILARITY = 0.72
RESEARCH_MAX_REPORT_FRAMES = 64
CANONICAL_BUCKETS = ("frontal", "left_34", "left", "right_34", "right", "vertical", "down")


@dataclass(slots=True)
class ResearchFrame:
    frame_id: str
    frame_index: int
    object_key: str
    source_sha256: str | None
    timestamp_ms: float
    bucket: str
    embedding: np.ndarray
    embedding_key: str
    quality_score: float
    face_confidence: float
    blur_score: float
    brightness_score: float
    face_size: int
    backend_pose_bucket: str | None
    backend_yaw: float | None
    backend_pitch: float | None
    backend_roll: float | None
    browser_yaw: float | None
    browser_pitch: float | None
    browser_roll: float | None
    browser_relative_yaw: float | None
    browser_relative_pitch: float | None
    browser_relative_roll: float | None
    browser_pose_trusted: bool
    duplicate_of: str | None = None
    outlier: bool = False


def _finite(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _browser_pose_metadata_trusted(bucket: str, guidance: dict[str, Any] | None) -> bool:
    if not isinstance(guidance, dict):
        return False
    if guidance.get("poseTrusted") is not True or guidance.get("captureEligible") is not True:
        return False
    if guidance.get("neutralCalibrated") is not True or guidance.get("guideOk") is not True:
        return False
    if int(round(_finite(guidance.get("faceCount")) or 0.0)) != 1:
        return False
    if str(guidance.get("poseBucket") or "").strip() != bucket:
        return False
    brightness = _finite(guidance.get("brightnessMean"))
    contrast = _finite(guidance.get("brightnessStd"))
    blur = _finite(guidance.get("blurScore"))
    stability = _finite(guidance.get("stability"))
    center = _finite(guidance.get("centerOffset"))
    scale = _finite(guidance.get("scale"))
    relative_yaw = _finite(guidance.get("relativeYaw"))
    relative_pitch = _finite(guidance.get("relativePitch"))
    relative_roll = _finite(guidance.get("relativeRoll"))
    if None in {brightness, contrast, blur, stability, center, scale, relative_yaw, relative_pitch, relative_roll}:
        return False
    assert brightness is not None and contrast is not None and blur is not None
    assert stability is not None and center is not None and scale is not None
    assert relative_yaw is not None and relative_pitch is not None and relative_roll is not None
    if not (65.0 <= brightness <= 215.0 and contrast >= 18.0 and blur >= 28.0):
        return False
    if stability > 0.012 or center > 0.22 or not (0.20 <= scale <= 0.68) or abs(relative_roll) > 20.0:
        return False
    if bucket == "frontal":
        return abs(relative_yaw) <= 14.0 and abs(relative_pitch) <= 16.0
    if bucket == "left_34":
        return -36.0 <= relative_yaw <= -12.0 and abs(relative_pitch) <= 22.0
    if bucket == "left":
        return relative_yaw <= -32.0 and abs(relative_pitch) <= 24.0
    if bucket == "right_34":
        return 12.0 <= relative_yaw <= 36.0 and abs(relative_pitch) <= 22.0
    if bucket == "right":
        return relative_yaw >= 32.0 and abs(relative_pitch) <= 24.0
    if bucket in {"vertical", "down"}:
        return pitch_matches_vertical_target(relative_pitch, bucket) and abs(relative_yaw) <= 24.0
    return False


def _embedding_key(embedding: np.ndarray) -> str:
    values = np.asarray(embedding, dtype=np.float32)
    return hashlib.sha256(values.tobytes(order="C")).hexdigest()


def _mean_pairwise_cosine(frames: list[ResearchFrame]) -> dict[str, float | None]:
    if len(frames) < 2:
        return {"meanCosine": None, "minCosine": None, "maxCosine": None, "meanDistance": None}
    similarities = [
        cosine_similarity(frames[i].embedding, frames[j].embedding)
        for i in range(len(frames))
        for j in range(i + 1, len(frames))
    ]
    return {
        "meanCosine": round(float(np.mean(similarities)), 6),
        "minCosine": round(float(np.min(similarities)), 6),
        "maxCosine": round(float(np.max(similarities)), 6),
        "meanDistance": round(float(np.mean([1.0 - value for value in similarities])), 6),
    }


def _template_payload(kind: str, source_frames: list[ResearchFrame], *, cluster: str | None = None) -> dict[str, Any]:
    weights = np.asarray([max(frame.quality_score, 0.05) for frame in source_frames], dtype=np.float32)
    centroid = l2_normalize(np.average(np.stack([frame.embedding for frame in source_frames]), axis=0, weights=weights))
    return {
        "templateId": f"{kind}:{_embedding_key(centroid)[:16]}",
        "kind": kind,
        "cluster": cluster,
        "embeddingKey": _embedding_key(centroid),
        "sourceFrameIds": [frame.frame_id for frame in source_frames],
        "sourceEmbeddingKeys": [frame.embedding_key for frame in source_frames],
        "weighting": "quality_score",
    }


def _select_by_quotas(frames: list[ResearchFrame], quotas: dict[str, int]) -> list[ResearchFrame]:
    selected: list[ResearchFrame] = []
    by_bucket = {
        bucket: sorted((frame for frame in frames if frame.bucket == bucket), key=lambda item: item.quality_score, reverse=True)
        for bucket in CANONICAL_BUCKETS
    }
    for bucket, count in quotas.items():
        selected.extend(by_bucket.get(bucket, [])[:count])
    return selected


def _strategy_payload(
    name: str,
    description: str,
    frames: list[ResearchFrame],
    *,
    templates: list[dict[str, Any]] | None = None,
    include_frame_embeddings: bool = True,
) -> dict[str, Any]:
    templates = templates or []
    active_frames = frames if include_frame_embeddings else []
    coverage = Counter(frame.bucket for frame in frames)
    return {
        "name": name,
        "description": description,
        "sourceFrameIds": [frame.frame_id for frame in frames],
        "sourceEmbeddingKeys": [frame.embedding_key for frame in frames],
        "sourceFrameCount": len(frames),
        "frameIds": [frame.frame_id for frame in active_frames],
        "embeddingKeys": [frame.embedding_key for frame in active_frames],
        "poseCoverage": {bucket: int(coverage.get(bucket, 0)) for bucket in CANONICAL_BUCKETS},
        "quality": {
            "mean": round(float(np.mean([frame.quality_score for frame in frames])), 6) if frames else None,
            "minimum": round(float(min(frame.quality_score for frame in frames)), 6) if frames else None,
            "maximum": round(float(max(frame.quality_score for frame in frames)), 6) if frames else None,
        },
        "embeddingDiversity": _mean_pairwise_cosine(frames),
        "frameEmbeddingCount": len(active_frames),
        "templateCount": len(templates),
        "totalTemplateCount": len(active_frames) + len(templates),
        "templates": templates,
        "estimatedMatchingCost": {
            "cosineComparisonsPerProbe": len(active_frames) + len(templates),
        },
    }


def _build_strategies(frames: list[ResearchFrame]) -> list[dict[str, Any]]:
    unique = [frame for frame in frames if frame.duplicate_of is None and not frame.outlier]
    strategies: list[dict[str, Any]] = []

    current = _select_by_quotas(unique, {bucket: 1 for bucket in CANONICAL_BUCKETS})
    current_templates = [_template_payload("global_weighted_centroid", current)] if len(current) > 1 else []
    strategies.append(_strategy_payload(
        "current_7_plus_centroid",
        "One highest-quality frame from each current pose bucket plus one quality-weighted centroid.",
        current,
        templates=current_templates,
    ))

    frontal_heavy = _select_by_quotas(unique, {
        "frontal": 4, "left_34": 2, "right_34": 2, "vertical": 1, "down": 1,
    })
    strategies.append(_strategy_payload(
        "frontal_heavy",
        "Biases toward frontal and moderate yaw while retaining limited vertical coverage.",
        frontal_heavy,
        templates=[_template_payload("global_weighted_centroid", frontal_heavy)] if len(frontal_heavy) > 1 else [],
    ))

    even = _select_by_quotas(unique, {bucket: 2 for bucket in CANONICAL_BUCKETS})
    strategies.append(_strategy_payload(
        "even_pose_distribution",
        "Up to two quality-ranked frames from every canonical pose bucket.",
        even,
        templates=[_template_payload("global_weighted_centroid", even)] if len(even) > 1 else [],
    ))

    highest_quality: list[ResearchFrame] = []
    per_bucket: Counter[str] = Counter()
    for frame in sorted(unique, key=lambda item: item.quality_score, reverse=True):
        if per_bucket[frame.bucket] >= 4:
            continue
        highest_quality.append(frame)
        per_bucket[frame.bucket] += 1
        if len(highest_quality) >= 12:
            break
    strategies.append(_strategy_payload(
        "highest_quality",
        "The twelve strongest non-duplicate, non-outlier frames with a four-per-pose cap.",
        highest_quality,
        templates=[_template_payload("global_weighted_centroid", highest_quality)] if len(highest_quality) > 1 else [],
    ))

    moderate = _select_by_quotas(unique, {
        "frontal": 3, "left_34": 2, "right_34": 2, "vertical": 2, "down": 2,
    })
    strategies.append(_strategy_payload(
        "moderate_pose",
        "Excludes deep profile frames and emphasizes frontal, three-quarter, up, and down poses.",
        moderate,
        templates=[_template_payload("global_weighted_centroid", moderate)] if len(moderate) > 1 else [],
    ))

    wide = _select_by_quotas(unique, {
        "frontal": 2, "left_34": 1, "left": 2, "right_34": 1, "right": 2, "vertical": 1, "down": 1,
    })
    strategies.append(_strategy_payload(
        "wide_pose",
        "Retains deeper left/right profiles while keeping a small frontal and vertical anchor set.",
        wide,
        templates=[_template_payload("global_weighted_centroid", wide)] if len(wide) > 1 else [],
    ))

    strategies.append(_strategy_payload(
        "global_weighted_centroid",
        "Uses all usable unique frames to construct one quality-weighted global template.",
        unique,
        templates=[_template_payload("global_weighted_centroid", unique)] if unique else [],
        include_frame_embeddings=False,
    ))

    cluster_templates = [
        _template_payload("pose_cluster_centroid", bucket_frames, cluster=bucket)
        for bucket in CANONICAL_BUCKETS
        if (bucket_frames := [frame for frame in unique if frame.bucket == bucket])
    ]
    strategies.append(_strategy_payload(
        "multiple_pose_cluster_centroids",
        "Constructs one quality-weighted centroid per populated canonical pose bucket.",
        unique,
        templates=cluster_templates,
        include_frame_embeddings=False,
    ))
    return strategies


def _mark_duplicates_and_outliers(frames: list[ResearchFrame]) -> None:
    representatives: list[ResearchFrame] = []
    for frame in sorted(frames, key=lambda item: item.quality_score, reverse=True):
        duplicate = next(
            (
                existing
                for existing in representatives
                if cosine_similarity(frame.embedding, existing.embedding) >= RESEARCH_DUPLICATE_SIMILARITY
            ),
            None,
        )
        if duplicate is not None:
            frame.duplicate_of = duplicate.frame_id
        else:
            representatives.append(frame)

    if len(representatives) < 4:
        return
    global_centroid = l2_normalize(np.mean(np.stack([frame.embedding for frame in representatives]), axis=0))
    bucket_centroids = {
        bucket: l2_normalize(np.mean(np.stack([frame.embedding for frame in representatives if frame.bucket == bucket]), axis=0))
        for bucket in CANONICAL_BUCKETS
        if any(frame.bucket == bucket for frame in representatives)
    }
    for frame in representatives:
        global_similarity = cosine_similarity(frame.embedding, global_centroid)
        bucket_similarity = cosine_similarity(frame.embedding, bucket_centroids[frame.bucket])
        frame.outlier = global_similarity < RESEARCH_OUTLIER_SIMILARITY and bucket_similarity < 0.82


def _public_frame(frame: ResearchFrame) -> dict[str, Any]:
    return {
        "frameId": frame.frame_id,
        "frameIndex": frame.frame_index,
        "objectKey": frame.object_key,
        "sourceSha256": frame.source_sha256,
        "timestampMs": round(frame.timestamp_ms, 3),
        "poseBucket": frame.bucket,
        "embeddingKey": frame.embedding_key,
        "qualityScore": round(frame.quality_score, 6),
        "faceConfidence": round(frame.face_confidence, 6),
        "blurScore": round(frame.blur_score, 3),
        "brightnessScore": round(frame.brightness_score, 3),
        "faceSize": frame.face_size,
        "browserPoseTrusted": frame.browser_pose_trusted,
        "browserPose": {
            "yaw": frame.browser_yaw,
            "pitch": frame.browser_pitch,
            "roll": frame.browser_roll,
            "relativeYaw": frame.browser_relative_yaw,
            "relativePitch": frame.browser_relative_pitch,
            "relativeRoll": frame.browser_relative_roll,
        },
        "jetsonPose": {
            "bucket": frame.backend_pose_bucket,
            "yaw": frame.backend_yaw,
            "pitch": frame.backend_pitch,
            "roll": frame.backend_roll,
        },
        "duplicateOf": frame.duplicate_of,
        "outlier": frame.outlier,
    }


def analyze_research_frame_files(
    *,
    frame_paths: list[str | Path],
    frame_records: list[dict[str, Any]],
    participant_label: str,
    session_id: str,
    source_manifest_hash: str | None,
    config: AppConfig,
    shared_embedder: Any,
) -> dict[str, Any]:
    if not frame_paths or len(frame_paths) != len(frame_records):
        raise ValueError("Research frame files and metadata must be non-empty and aligned")
    if len(frame_paths) > RESEARCH_MAX_REPORT_FRAMES:
        raise ValueError(f"Research enrollment accepts at most {RESEARCH_MAX_REPORT_FRAMES} curated frames")

    started = time.perf_counter()
    detection_ms = 0.0
    embedding_ms = 0.0
    detection_calls = 0
    rejection_counts: Counter[str] = Counter()
    pending: list[dict[str, Any]] = []
    accepted: list[ResearchFrame] = []
    embedding_batches = 0
    quality_gate = FaceQualityGate(config.face_quality)

    def flush() -> None:
        nonlocal pending, embedding_ms, embedding_batches
        if not pending:
            return
        batch_started = time.perf_counter()
        observations = shared_embedder.embed_detections_batch([item["detection"] for item in pending])
        embedding_ms += (time.perf_counter() - batch_started) * 1000.0
        embedding_batches += 1
        if len(observations) != len(pending):
            raise RuntimeError("Research enrollment batch embedding returned the wrong result count")
        for item, observation in zip(pending, observations, strict=True):
            score, face_size = _quality_score(config, observation)
            if score < MIN_QUALITY_SCORE:
                rejection_counts["quality_below_floor"] += 1
                continue
            pose = observation.pose
            guidance = item["guidance"]
            accepted.append(ResearchFrame(
                frame_id=f"f{item['frame_index']:03d}",
                frame_index=item["frame_index"],
                object_key=item["object_key"],
                source_sha256=item["source_sha256"],
                timestamp_ms=item["timestamp_ms"],
                bucket=item["bucket"],
                embedding=np.asarray(observation.embedding, dtype=np.float32),
                embedding_key=_embedding_key(observation.embedding),
                quality_score=float(score),
                face_confidence=float(observation.confidence),
                blur_score=float(observation.blur_score),
                brightness_score=float(observation.brightness_score),
                face_size=int(face_size),
                backend_pose_bucket=None if pose is None else getattr(pose, "bucket", None),
                backend_yaw=None if pose is None else _finite(getattr(pose, "yaw_deg", None)),
                backend_pitch=None if pose is None else _finite(getattr(pose, "pitch_deg", None)),
                backend_roll=None if pose is None else _finite(getattr(pose, "roll_deg", None)),
                browser_yaw=_finite(guidance.get("yaw")),
                browser_pitch=_finite(guidance.get("pitch")),
                browser_roll=_finite(guidance.get("roll")),
                browser_relative_yaw=_finite(guidance.get("relativeYaw")),
                browser_relative_pitch=_finite(guidance.get("relativePitch")),
                browser_relative_roll=_finite(guidance.get("relativeRoll")),
                browser_pose_trusted=item["browser_trusted"],
            ))
        pending = []

    for frame_index, (frame_path_value, record) in enumerate(zip(frame_paths, frame_records, strict=True)):
        frame_path = Path(frame_path_value)
        _validate_image_dimensions(frame_path)
        frame = cv2.imread(str(frame_path))
        if frame is None or frame.size == 0:
            rejection_counts["decode_failed"] += 1
            continue
        guidance = record.get("guidance") if isinstance(record.get("guidance"), dict) else {}
        requested_bucket = str(record.get("poseBucket") or guidance.get("poseBucket") or "").strip()
        if requested_bucket == "up":
            requested_bucket = "vertical"
        if requested_bucket not in CANONICAL_BUCKETS:
            rejection_counts["unknown_pose_bucket"] += 1
            continue
        browser_trusted = _browser_pose_metadata_trusted(requested_bucket, guidance)
        detect_started = time.perf_counter()
        detection_calls += 1
        detection, rejection = shared_embedder.detect_best(frame)
        detection_ms += (time.perf_counter() - detect_started) * 1000.0
        if detection is None:
            rejection_counts[rejection or "no_usable_face"] += 1
            continue
        selected_bucket = requested_bucket
        pose_ok = (
            _pose_plausible_for_target(detection.pose, requested_bucket, guidance)
            if browser_trusted
            else _pose_matches_target(detection.pose, requested_bucket)
        )
        if not pose_ok:
            rejection_counts["pose_contradiction"] += 1
            continue
        quality = quality_gate.evaluate(
            frame=frame,
            face_bbox=detection.bbox,
            face_crop=detection.crop,
            landmarks=getattr(detection, "landmarks", None),
        )
        if not quality.usable_for_face_id and not _trusted_pose_quality_is_usable(
            quality.reasons,
            selected_bucket,
            pose_ok,
        ):
            rejection_counts["face_quality:" + ",".join(quality.reasons or ["unknown"])] += 1
            continue
        pending.append({
            "detection": detection,
            "frame_index": frame_index,
            "object_key": str(record.get("objectKey") or ""),
            "source_sha256": str(record.get("sha256") or "") or None,
            "timestamp_ms": float(record.get("timestampMs") or frame_index * 350.0),
            "bucket": selected_bucket,
            "guidance": guidance,
            "browser_trusted": browser_trusted,
        })
        if len(pending) >= ENROLLMENT_EMBED_BATCH_SIZE:
            flush()
    flush()

    if not accepted:
        raise RuntimeError("Research scan produced no usable embedded frames")
    _mark_duplicates_and_outliers(accepted)
    strategies = _build_strategies(accepted)
    completed = time.perf_counter()
    coverage = Counter(frame.bucket for frame in accepted)
    report = {
        "reportVersion": RESEARCH_REPORT_VERSION,
        "scope": "enrollment_side_only",
        "recognitionClaim": "No recognition improvement is claimed until these candidates are tested against real doorway footage.",
        "session": {
            "sessionId": session_id,
            "participantLabel": participant_label,
            "sourceMediaManifestHash": source_manifest_hash,
            "sourceFrameCount": len(frame_paths),
            "acceptedFrameCount": len(accepted),
        },
        "embeddingBackend": shared_embedder.backend_id,
        "captureTrust": {
            "browserTrustedFrameCount": sum(frame.browser_pose_trusted for frame in accepted),
            "jetsonPlausibilityRequired": True,
            "pitchPolicy": "loose_opposition_check",
        },
        "poseCoverage": {bucket: int(coverage.get(bucket, 0)) for bucket in CANONICAL_BUCKETS},
        "quality": {
            "mean": round(float(np.mean([frame.quality_score for frame in accepted])), 6),
            "minimum": round(float(min(frame.quality_score for frame in accepted)), 6),
            "maximum": round(float(max(frame.quality_score for frame in accepted)), 6),
        },
        "duplicates": {
            "count": sum(frame.duplicate_of is not None for frame in accepted),
            "thresholdCosine": RESEARCH_DUPLICATE_SIMILARITY,
        },
        "outliers": {
            "count": sum(frame.outlier for frame in accepted),
            "globalThresholdCosine": RESEARCH_OUTLIER_SIMILARITY,
        },
        "embeddingDiversity": _mean_pairwise_cosine([frame for frame in accepted if frame.duplicate_of is None]),
        "frames": [_public_frame(frame) for frame in accepted],
        "strategies": strategies,
        "rejections": dict(sorted(rejection_counts.items())),
        "processingCost": {
            "sourceFramesDecoded": len(frame_paths),
            "scrfdCalls": detection_calls,
            "adafaceBatchCount": embedding_batches,
            "adafaceEmbeddedFrameCount": len(accepted),
            "detectMs": round(detection_ms, 3),
            "embedMs": round(embedding_ms, 3),
            "totalMs": round((completed - started) * 1000.0, 3),
        },
    }
    # Validate serializability before handing the report to the transport.
    json.dumps(report, separators=(",", ":"), sort_keys=True)
    return report
