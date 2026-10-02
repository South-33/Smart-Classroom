"""Compare face enrollment template strategies against recorded doorway data."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Iterable

import cv2
import numpy as np

from smartcampus.face.adaface_embedder import _FaceDetection
from smartcampus.runtime.backends import create_face_embedder
from smartcampus.config import AppConfig, load_config
from smartcampus.face.enrollment_video import _quality_score
from smartcampus.face.hosted_enrollment import ConvexHttpClient, _hosted_enrollment_env
from smartcampus.person.pose import estimate_face_pose
from smartcampus.utils import l2_normalize


DEFAULT_THRESHOLDS = (0.50, 0.55, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70)
POSE_BUCKETS = ("frontal", "left_34", "left", "right_34", "right", "up", "down")
REFERENCE_NEGATIVE_FIXTURES = {
    "picture of man.jpg",
    "image of man on phone.png",
    "man on monitor taken on iphone.jpg",
}


@dataclass(slots=True)
class EnrollmentFrame:
    frame_id: str
    bucket: str
    embedding: np.ndarray
    embedding_norm: float
    quality_score: float
    detector_pose: dict[str, Any]
    browser_pose: dict[str, Any]


@dataclass(slots=True)
class Probe:
    probe_id: str
    embedding: np.ndarray
    embedding_norm: float
    source: str
    camera: str | None = None
    frame_index: int | None = None
    timestamp_seconds: float | None = None
    master_seconds: float | None = None
    quality_score: float | None = None
    quality_pass: bool | None = None
    event_id: str | None = None
    interval_kind: str | None = None
    pose_bucket: str | None = None
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    label_kind: str = "positive"


@dataclass(slots=True)
class Strategy:
    name: str
    description: str
    templates: np.ndarray
    method: str = "max"
    template_labels: tuple[str, ...] = ()

    @property
    def comparison_cost(self) -> int:
        return int(self.templates.shape[0])


def _finite(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _pose_payload(pose: object | None) -> dict[str, Any]:
    if pose is None:
        return {"bucket": None, "verified": False, "yaw": None, "pitch": None, "roll": None}
    return {
        "bucket": getattr(pose, "bucket", None),
        "verified": bool(getattr(pose, "verified", False)),
        "yaw": _finite(getattr(pose, "yaw_deg", None)),
        "pitch": _finite(getattr(pose, "pitch_deg", None)),
        "roll": _finite(getattr(pose, "roll_deg", None)),
        "reason": getattr(pose, "reason", None),
    }


def _normalize_rows(vectors: Iterable[np.ndarray]) -> np.ndarray:
    rows = [l2_normalize(np.asarray(vector, dtype=np.float32)) for vector in vectors]
    if not rows:
        raise ValueError("At least one template vector is required")
    return np.stack(rows).astype(np.float32)


def _weighted_centroid(frames: list[EnrollmentFrame], weights: np.ndarray) -> np.ndarray:
    if len(frames) != len(weights):
        raise ValueError("Centroid weights do not align with frames")
    values = np.stack([frame.embedding for frame in frames]).astype(np.float32)
    safe = np.asarray(weights, dtype=np.float64)
    safe = np.maximum(safe, 1e-6)
    return l2_normalize(np.average(values, axis=0, weights=safe)).astype(np.float32)


def _extract_enrollment_frames(
    session_dir: Path,
    config: AppConfig,
    embedder: Any,
) -> tuple[list[EnrollmentFrame], dict[str, Any]]:
    manifest_path = session_dir / "session.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    frame_records = manifest.get("frames") or []
    detections: list[_FaceDetection] = []
    accepted_records: list[dict[str, Any]] = []
    rejections: dict[str, str] = {}

    for record in frame_records:
        path = session_dir / str(record["path"])
        frame = cv2.imread(str(path))
        if frame is None or frame.size == 0:
            rejections[str(record.get("poseBucket"))] = "decode_failed"
            continue
        detection, rejection = embedder.detect_best(frame)
        if detection is None:
            rejections[str(record.get("poseBucket"))] = rejection or "no_usable_face"
            continue
        detections.append(detection)
        accepted_records.append(record)

    observations = embedder.embed_detections_batch(detections)
    frames: list[EnrollmentFrame] = []
    for index, (record, observation) in enumerate(zip(accepted_records, observations, strict=True)):
        bucket = str(record.get("poseBucket") or "")
        if bucket == "vertical":
            bucket = "up"
        quality, _face_size = _quality_score(config, observation)
        guidance = record.get("guidance") if isinstance(record.get("guidance"), dict) else {}
        frames.append(
            EnrollmentFrame(
                frame_id=f"e{index:03d}",
                bucket=bucket,
                embedding=l2_normalize(np.asarray(observation.embedding, dtype=np.float32)),
                embedding_norm=float(observation.embedding_norm or 0.0),
                quality_score=float(quality),
                detector_pose=_pose_payload(observation.pose),
                browser_pose={
                    "yaw": _finite(guidance.get("yaw")),
                    "pitch": _finite(guidance.get("pitch")),
                    "roll": _finite(guidance.get("roll")),
                    "guideOk": guidance.get("guideOk"),
                    "centerOffset": _finite(guidance.get("centerOffset")),
                    "scale": _finite(guidance.get("scale")),
                    "blurScore": _finite(guidance.get("blurScore")),
                },
            )
        )

    by_bucket = {frame.bucket: frame for frame in frames}
    missing = [bucket for bucket in POSE_BUCKETS if bucket not in by_bucket]
    if missing:
        raise RuntimeError(f"Enrollment benchmark requires all seven poses; missing {missing}; rejections={rejections}")
    return [by_bucket[bucket] for bucket in POSE_BUCKETS], {
        "sessionId": manifest.get("sessionId"),
        "studentId": manifest.get("studentId"),
        "status": manifest.get("status"),
        "sourceMediaManifestHash": manifest.get("sourceMediaManifestHash"),
        "rejections": rejections,
    }


def _master_time_seconds(
    *,
    camera: str,
    frame_index: int,
    timestamp_ms: float,
    ground_truth: dict[str, Any],
) -> float:
    if camera == "cam_A.avi" or camera == "cam_A.mp4":
        return timestamp_ms / 1000.0
    inside = ground_truth["source_videos"]["inside"]
    outside = ground_truth["source_videos"]["outside"]
    outside_last = max(int(outside["frames"]) - 1, 1)
    inside_duration = (max(int(inside["frames"]) - 1, 1)) / float(inside["fps"])
    return (frame_index / outside_last) * inside_duration


def _interval_labels(master_seconds: float, ground_truth: dict[str, Any]) -> tuple[str | None, str | None]:
    for event in ground_truth.get("events") or []:
        if float(event["start_seconds"]) <= master_seconds <= float(event["end_seconds"]):
            return str(event["event_id"]), "crossing_event"
    for index, interval in enumerate(ground_truth.get("hard_negative_intervals") or []):
        if float(interval["start_seconds"]) <= master_seconds <= float(interval["end_seconds"]):
            return f"hard-motion-{index + 1}", "hard_motion_interval"
    return None, "other"


def _encode_aligned_in_chunks(
    embedder: Any,
    aligned: list[np.ndarray],
    *,
    chunk_size: int = 256,
) -> tuple[list[np.ndarray], list[float]]:
    embeddings: list[np.ndarray] = []
    norms: list[float] = []
    for start in range(0, len(aligned), chunk_size):
        chunk_embeddings, chunk_norms = embedder._encode_batch(aligned[start:start + chunk_size])
        embeddings.extend(chunk_embeddings)
        norms.extend(chunk_norms)
    return embeddings, norms


def _extract_cached_doorway_probes(
    *,
    cached_report_path: Path,
    video_dir: Path,
    ground_truth_path: Path,
    config: AppConfig,
    embedder: Any,
) -> tuple[list[Probe], dict[str, Any]]:
    cached = json.loads(cached_report_path.read_text(encoding="utf-8"))
    ground_truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    session_id = str(ground_truth["session_id"])
    records = [
        record
        for record in cached.get("records") or []
        if session_id in str(record.get("video") or "")
        and isinstance(record.get("scrfd"), dict)
        and record["scrfd"].get("found") is True
        and record["scrfd"].get("landmarks")
    ]
    by_camera: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        camera = Path(str(record["video"])).name
        by_camera[camera][int(record["frame_index"])].append(record)

    aligned: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    skipped_alignment = 0
    for camera, frame_records in sorted(by_camera.items()):
        local_path = video_dir / camera
        if not local_path.exists():
            fallback = video_dir / camera.replace(".avi", ".mp4")
            if fallback.exists():
                local_path = fallback
            else:
                raise FileNotFoundError(f"Missing local doorway video for {camera}")
        capture = cv2.VideoCapture(str(local_path))
        try:
            max_frame = max(frame_records)
            for frame_index in range(max_frame + 1):
                ok, frame = capture.read()
                if not ok:
                    break
                current = frame_records.get(frame_index)
                if not current:
                    continue
                for record in current:
                    scrfd = record["scrfd"]
                    landmarks = np.asarray(scrfd["landmarks"], dtype=np.float32)
                    aligned_face = embedder._align_face(frame, landmarks)
                    if aligned_face is None:
                        skipped_alignment += 1
                        continue
                    face_size = int(scrfd.get("face_size") or 0)
                    pose = estimate_face_pose(
                        landmarks,
                        frame.shape[:2],
                        face_size,
                        config.face.enrollment_pose,
                    )
                    timestamp_ms = float(record.get("timestamp_ms") or 0.0)
                    master_seconds = _master_time_seconds(
                        camera=camera,
                        frame_index=frame_index,
                        timestamp_ms=timestamp_ms,
                        ground_truth=ground_truth,
                    )
                    event_id, interval_kind = _interval_labels(master_seconds, ground_truth)
                    aligned.append(aligned_face)
                    metadata.append(
                        {
                            "camera": camera,
                            "frame_index": frame_index,
                            "timestamp_seconds": timestamp_ms / 1000.0,
                            "master_seconds": master_seconds,
                            "quality_score": _finite(scrfd.get("quality_score")),
                            "quality_pass": bool(scrfd.get("quality_pass")),
                            "event_id": event_id,
                            "interval_kind": interval_kind,
                            "pose": _pose_payload(pose),
                        }
                    )
        finally:
            capture.release()

    embeddings, norms = _encode_aligned_in_chunks(embedder, aligned)
    probes: list[Probe] = []
    for index, (meta, embedding, norm) in enumerate(zip(metadata, embeddings, norms, strict=True)):
        pose = meta["pose"]
        probes.append(
            Probe(
                probe_id=f"doorway-{index:04d}",
                embedding=l2_normalize(np.asarray(embedding, dtype=np.float32)),
                embedding_norm=float(norm),
                source="doorway_session4",
                camera=meta["camera"],
                frame_index=meta["frame_index"],
                timestamp_seconds=meta["timestamp_seconds"],
                master_seconds=meta["master_seconds"],
                quality_score=meta["quality_score"],
                quality_pass=meta["quality_pass"],
                event_id=meta["event_id"],
                interval_kind=meta["interval_kind"],
                pose_bucket=pose.get("bucket"),
                yaw=pose.get("yaw"),
                pitch=pose.get("pitch"),
                roll=pose.get("roll"),
                label_kind="positive",
            )
        )
    return probes, {
        "cachedRecordCount": len(records),
        "embeddedProbeCount": len(probes),
        "alignmentSkipped": skipped_alignment,
        "groundTruthSessionId": session_id,
    }


def _extract_cached_supplemental_probes(
    *,
    cached_report_path: Path,
    video_dir: Path,
    config: AppConfig,
    embedder: Any,
) -> tuple[list[Probe], dict[str, Any]]:
    cached = json.loads(cached_report_path.read_text(encoding="utf-8"))
    records = [
        record
        for record in cached.get("records") or []
        if isinstance(record.get("scrfd"), dict)
        and record["scrfd"].get("found") is True
        and record["scrfd"].get("landmarks")
    ]
    by_video: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        video_name = Path(str(record.get("video") or "")).name
        by_video[video_name][int(record["frame_index"])].append(record)

    aligned: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    skipped_alignment = 0
    missing_videos: list[str] = []
    for video_name, frame_records in sorted(by_video.items()):
        local_path = video_dir / video_name
        if not local_path.exists():
            missing_videos.append(video_name)
            continue
        capture = cv2.VideoCapture(str(local_path))
        try:
            max_frame = max(frame_records)
            for frame_index in range(max_frame + 1):
                ok, frame = capture.read()
                if not ok:
                    break
                current = frame_records.get(frame_index)
                if not current:
                    continue
                for record in current:
                    scrfd = record["scrfd"]
                    landmarks = np.asarray(scrfd["landmarks"], dtype=np.float32)
                    aligned_face = embedder._align_face(frame, landmarks)
                    if aligned_face is None:
                        skipped_alignment += 1
                        continue
                    face_size = int(scrfd.get("face_size") or 0)
                    pose = estimate_face_pose(
                        landmarks,
                        frame.shape[:2],
                        face_size,
                        config.face.enrollment_pose,
                    )
                    aligned.append(aligned_face)
                    metadata.append(
                        {
                            "video": video_name,
                            "frame_index": frame_index,
                            "timestamp_seconds": float(record.get("timestamp_ms") or 0.0) / 1000.0,
                            "quality_score": _finite(scrfd.get("quality_score")),
                            "quality_pass": bool(scrfd.get("quality_pass")),
                            "pose": _pose_payload(pose),
                        }
                    )
        finally:
            capture.release()

    embeddings, norms = _encode_aligned_in_chunks(embedder, aligned)
    probes: list[Probe] = []
    for index, (meta, embedding, norm) in enumerate(zip(metadata, embeddings, norms, strict=True)):
        pose = meta["pose"]
        probes.append(
            Probe(
                probe_id=f"supplemental-{index:05d}",
                embedding=l2_normalize(np.asarray(embedding, dtype=np.float32)),
                embedding_norm=float(norm),
                source=meta["video"],
                frame_index=meta["frame_index"],
                timestamp_seconds=meta["timestamp_seconds"],
                quality_score=meta["quality_score"],
                quality_pass=meta["quality_pass"],
                pose_bucket=pose.get("bucket"),
                yaw=pose.get("yaw"),
                pitch=pose.get("pitch"),
                roll=pose.get("roll"),
                label_kind="auxiliary_positive_ph_anith",
            )
        )
    return probes, {
        "cachedRecordCount": len(records),
        "embeddedProbeCount": len(probes),
        "alignmentSkipped": skipped_alignment,
        "videoCount": len(by_video) - len(missing_videos),
        "missingVideos": missing_videos,
    }


def _read_fixture_image(path: Path) -> np.ndarray | None:
    frame = cv2.imread(str(path))
    if frame is not None:
        return frame
    # Some retained fixtures have a legacy .jpg name but contain AVIF bytes.
    # Decode through ffmpeg into a temporary PNG without modifying the source.
    with tempfile.TemporaryDirectory(prefix="smartcampus-fixture-") as temp_dir:
        converted = Path(temp_dir) / "frame.png"
        try:
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-frames:v", "1", str(converted)],
                check=True,
                capture_output=True,
                text=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError):
            return None
        return cv2.imread(str(converted))


def _extract_fixture_probes(
    manifest_path: Path,
    config: AppConfig,
    embedder: Any,
) -> tuple[list[Probe], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fixture_dir = manifest_path.parent
    detections: list[_FaceDetection] = []
    metas: list[dict[str, Any]] = []
    rejected: dict[str, str] = {}
    for fixture in manifest.get("fixtures") or []:
        path = fixture_dir / str(fixture["file"])
        if not path.exists():
            continue
        frame = _read_fixture_image(path)
        if frame is None:
            rejected[path.name] = "decode_failed"
            continue
        detection, reason = embedder.detect_best(frame)
        if detection is None:
            rejected[path.name] = reason or "no_face"
            continue
        subject = fixture.get("subject")
        if subject == "reference" or path.name in REFERENCE_NEGATIVE_FIXTURES:
            label_kind = "negative_explicit_reference"
        elif subject == "operator":
            label_kind = "auxiliary_operator"
        elif fixture.get("label") == "spoof":
            label_kind = "auxiliary_spoof_unlabeled_identity"
        else:
            label_kind = "auxiliary_unlabeled"
        detections.append(detection)
        metas.append({"fixture": fixture, "label_kind": label_kind})

    observations = embedder.embed_detections_batch(detections)
    probes: list[Probe] = []
    for index, (meta, observation) in enumerate(zip(metas, observations, strict=True)):
        fixture = meta["fixture"]
        quality, _face_size = _quality_score(config, observation)
        pose = _pose_payload(observation.pose)
        probes.append(
            Probe(
                probe_id=f"fixture-{index:03d}-{fixture['file']}",
                embedding=l2_normalize(np.asarray(observation.embedding, dtype=np.float32)),
                embedding_norm=float(observation.embedding_norm or 0.0),
                source=str(fixture["file"]),
                quality_score=float(quality),
                quality_pass=True,
                pose_bucket=pose.get("bucket"),
                yaw=pose.get("yaw"),
                pitch=pose.get("pitch"),
                roll=pose.get("roll"),
                label_kind=meta["label_kind"],
            )
        )
    return probes, {"embeddedFixtureCount": len(probes), "rejections": rejected}


def _load_production_templates(
    *,
    backend_id: str,
    label: str,
    repo_root: Path,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    env = _hosted_enrollment_env([
        repo_root / ".env.local",
        repo_root / ".codex" / "jetson.env",
        repo_root / "ui" / "enrollment" / ".env.production",
        repo_root / "ui" / "enrollment" / ".env.local",
        repo_root / "backend" / ".env.local",
    ])
    convex_url = str(env.get("CONVEX_URL") or env.get("VITE_CONVEX_URL") or "").strip()
    worker_token = str(env.get("MODEL_WORKER_TOKEN") or "").strip()
    if not convex_url or not worker_token:
        return None, {"loaded": False, "reason": "missing_convex_configuration"}
    client = ConvexHttpClient(convex_url)
    try:
        available_backends = client.query(
            "identitySync:listBackendsForWorker",
            {"workerToken": worker_token},
        )
        identities = client.query(
            "identitySync:listForWorker",
            {"embeddingBackend": backend_id, "workerToken": worker_token},
        )
    except Exception as exc:  # pragma: no cover - operational boundary
        return None, {"loaded": False, "reason": type(exc).__name__}
    identity = next((row for row in identities if str(row.get("label")) == label), None)
    if identity is None:
        return None, {
            "loaded": False,
            "reason": "label_not_found_in_compatible_namespace",
            "requestedBackend": backend_id,
            "availableBackends": available_backends,
            "namespaceCompatibility": "Legacy non-RGB embeddings are not compared with the active RGB-v1 checkpoint namespace.",
        }
    embeddings = identity.get("embeddings") or []
    return _normalize_rows(np.asarray(row, dtype=np.float32) for row in embeddings), {
        "loaded": True,
        "revision": identity.get("revision"),
        "templateCount": len(embeddings),
        "contentHash": identity.get("contentHash"),
    }


def _strategy_score(strategy: Strategy, probe: Probe) -> float:
    similarities = strategy.templates @ probe.embedding
    if strategy.method == "max":
        return float(np.max(similarities))
    if strategy.method == "top2_mean":
        count = min(2, similarities.size)
        return float(np.mean(np.partition(similarities, -count)[-count:]))
    if strategy.method == "top3_mean":
        count = min(3, similarities.size)
        return float(np.mean(np.partition(similarities, -count)[-count:]))
    if strategy.method == "pose_router":
        preferred: set[str]
        yaw = probe.yaw or 0.0
        pitch = probe.pitch or 0.0
        if abs(pitch) >= 16 and abs(yaw) <= 24:
            preferred = {"up" if pitch > 0 else "down", "frontal"}
        elif yaw <= -18:
            preferred = {"left", "left_34", "frontal"}
        elif yaw >= 18:
            preferred = {"right", "right_34", "frontal"}
        else:
            preferred = {"frontal", "left_34", "right_34"}
        indices = [index for index, name in enumerate(strategy.template_labels) if name in preferred]
        selected = similarities[indices] if indices else similarities
        return float(np.max(selected))
    raise ValueError(f"Unknown strategy method {strategy.method}")


def _build_strategies(
    frames: list[EnrollmentFrame],
    production_templates: np.ndarray | None,
) -> list[Strategy]:
    by_bucket = {frame.bucket: frame for frame in frames}

    def templates(*buckets: str) -> np.ndarray:
        return _normalize_rows(by_bucket[bucket].embedding for bucket in buckets)

    qualities = np.asarray([frame.quality_score for frame in frames], dtype=np.float64)
    norms = np.asarray([frame.embedding_norm for frame in frames], dtype=np.float64)
    norm_weights = np.maximum(norms - np.min(norms) + 1e-3, 1e-3)
    combined_weights = np.maximum(qualities, 0.05) * norm_weights
    centroid_mean = _weighted_centroid(frames, np.ones(len(frames), dtype=np.float64))
    centroid_quality = _weighted_centroid(frames, qualities)
    centroid_norm = _weighted_centroid(frames, norm_weights)
    centroid_combined = _weighted_centroid(frames, combined_weights)
    moderate = [by_bucket[name] for name in ("frontal", "left_34", "right_34", "up", "down")]
    yaw = [by_bucket[name] for name in ("frontal", "left_34", "left", "right_34", "right")]
    left_frames = [by_bucket["left_34"], by_bucket["left"]]
    right_frames = [by_bucket["right_34"], by_bucket["right"]]
    center_frames = [by_bucket["frontal"], by_bucket["up"], by_bucket["down"]]
    left_centroid = _weighted_centroid(left_frames, np.ones(2))
    right_centroid = _weighted_centroid(right_frames, np.ones(2))
    vertical_centroid = _weighted_centroid([by_bucket["up"], by_bucket["down"]], np.ones(2))
    center_centroid = _weighted_centroid(center_frames, np.ones(3))
    quality_left_centroid = _weighted_centroid(left_frames, np.asarray([frame.quality_score for frame in left_frames]))
    quality_right_centroid = _weighted_centroid(right_frames, np.asarray([frame.quality_score for frame in right_frames]))
    quality_center_centroid = _weighted_centroid(center_frames, np.asarray([frame.quality_score for frame in center_frames]))
    moderate_centroid = _weighted_centroid(moderate, np.asarray([item.quality_score for item in moderate]))
    yaw_centroid = _weighted_centroid(yaw, np.asarray([item.quality_score for item in yaw]))
    all7 = templates(*POSE_BUCKETS)

    strategies = [
        Strategy("frontal_only", "Frontal enrollment frame only.", templates("frontal"), template_labels=("frontal",)),
        Strategy("frontal_partial3_max", "Frontal plus partial left/right; maximum similarity.", templates("frontal", "left_34", "right_34"), template_labels=("frontal", "left_34", "right_34")),
        Strategy("moderate5_max", "Frontal, partial yaw, and moderate up/down; excludes deep profiles.", templates("frontal", "left_34", "right_34", "up", "down"), template_labels=("frontal", "left_34", "right_34", "up", "down")),
        Strategy("yaw5_max", "Frontal plus partial and deep left/right yaw.", templates("frontal", "left_34", "left", "right_34", "right"), template_labels=("frontal", "left_34", "left", "right_34", "right")),
        Strategy("all7_max", "All seven enrollment frames with maximum similarity.", all7, template_labels=POSE_BUCKETS),
        Strategy("all7_top2_mean", "All seven frames; average the two strongest similarities.", all7, method="top2_mean", template_labels=POSE_BUCKETS),
        Strategy("all7_top3_mean", "All seven frames; average the three strongest similarities.", all7, method="top3_mean", template_labels=POSE_BUCKETS),
        Strategy("all7_pose_router", "Use backend probe pose to restrict matching to nearby enrollment poses plus frontal.", all7, method="pose_router", template_labels=POSE_BUCKETS),
        Strategy("centroid_all_mean", "Single unweighted centroid of all seven poses.", _normalize_rows([centroid_mean]), template_labels=("centroid",)),
        Strategy("centroid_all_quality", "Single browser/backend quality-weighted centroid.", _normalize_rows([centroid_quality]), template_labels=("centroid",)),
        Strategy("centroid_all_norm", "Single AdaFace feature-norm-weighted centroid.", _normalize_rows([centroid_norm]), template_labels=("centroid",)),
        Strategy("centroid_all_combined", "Single combined quality and feature-norm centroid.", _normalize_rows([centroid_combined]), template_labels=("centroid",)),
        Strategy("centroid_moderate5", "Single quality-weighted centroid without deep profiles.", _normalize_rows([moderate_centroid]), template_labels=("centroid",)),
        Strategy("centroid_yaw5", "Single quality-weighted centroid of frontal and yaw poses.", _normalize_rows([yaw_centroid]), template_labels=("centroid",)),
        Strategy("frontal_plus_quality_centroid", "Frontal anchor plus all-pose quality centroid.", _normalize_rows([by_bucket["frontal"].embedding, centroid_quality]), template_labels=("frontal", "centroid")),
        Strategy("yaw_centroid_plus_verticals", "Yaw centroid plus separate up and down templates.", _normalize_rows([yaw_centroid, by_bucket["up"].embedding, by_bucket["down"].embedding]), template_labels=("yaw_centroid", "up", "down")),
        Strategy("balanced4_centroids", "Frontal plus left, right, and vertical pair centroids.", _normalize_rows([by_bucket["frontal"].embedding, left_centroid, right_centroid, vertical_centroid]), template_labels=("frontal", "left", "right", "vertical")),
        Strategy("center_left_right3", "Center centroid plus left and right pair centroids.", _normalize_rows([center_centroid, left_centroid, right_centroid]), template_labels=("center", "left", "right")),
        Strategy("quality_center_left_right3", "Quality-weighted center, left, and right pose-cluster centroids.", _normalize_rows([quality_center_centroid, quality_left_centroid, quality_right_centroid]), template_labels=("center", "left", "right")),
        Strategy("pose_clusters3_plus_global4", "Three pose-cluster centroids plus one all-pose quality centroid.", _normalize_rows([center_centroid, left_centroid, right_centroid, centroid_quality]), template_labels=("center", "left", "right", "global")),
        Strategy("quality_pose_clusters3_plus_global4", "Three quality-weighted pose clusters plus one all-pose quality centroid.", _normalize_rows([quality_center_centroid, quality_left_centroid, quality_right_centroid, centroid_quality]), template_labels=("center", "left", "right", "global")),
        Strategy("all7_plus_quality_centroid", "All seven frames plus a quality-weighted centroid.", _normalize_rows([*all7, centroid_quality]), template_labels=(*POSE_BUCKETS, "centroid")),
    ]
    for subset_size in range(1, len(POSE_BUCKETS) + 1):
        for subset in combinations(POSE_BUCKETS, subset_size):
            subset_frames = [by_bucket[bucket] for bucket in subset]
            subset_slug = "_".join(subset)
            strategies.append(
                Strategy(
                    f"search_max__{subset_slug}",
                    f"Exhaustive raw-template subset: {', '.join(subset)}.",
                    templates(*subset),
                    template_labels=tuple(subset),
                )
            )
            subset_centroid = _weighted_centroid(
                subset_frames,
                np.asarray([frame.quality_score for frame in subset_frames], dtype=np.float64),
            )
            strategies.append(
                Strategy(
                    f"search_centroid__{subset_slug}",
                    f"Exhaustive quality-weighted centroid subset: {', '.join(subset)}.",
                    _normalize_rows([subset_centroid]),
                    template_labels=("centroid",),
                )
            )

    if production_templates is not None:
        strategies.append(
            Strategy(
                "production_current",
                "Currently published Phanith templates from Convex.",
                production_templates,
                template_labels=tuple(f"production_{index}" for index in range(len(production_templates))),
            )
        )
    return strategies


def _percentile(values: list[float], percentile: float) -> float | None:
    return None if not values else round(float(np.percentile(values, percentile)), 6)


def _score_stats(scores: list[float], thresholds: tuple[float, ...]) -> dict[str, Any]:
    if not scores:
        return {"count": 0}
    return {
        "count": len(scores),
        "mean": round(float(np.mean(scores)), 6),
        "minimum": round(float(np.min(scores)), 6),
        "p05": _percentile(scores, 5),
        "p10": _percentile(scores, 10),
        "median": _percentile(scores, 50),
        "p90": _percentile(scores, 90),
        "p95": _percentile(scores, 95),
        "maximum": round(float(np.max(scores)), 6),
        "acceptance": {
            f"{threshold:.2f}": round(sum(score >= threshold for score in scores) / len(scores), 6)
            for threshold in thresholds
        },
    }


def _group_stats(
    probes: list[Probe],
    scores: list[float],
    key_fn: Any,
    thresholds: tuple[float, ...],
) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for probe, score in zip(probes, scores, strict=True):
        key = key_fn(probe)
        if key is not None:
            grouped[str(key)].append(score)
    return {key: _score_stats(values, thresholds) for key, values in sorted(grouped.items())}


def _group_acceptance_stats(
    probes: list[Probe],
    scores: list[float],
    key_fn: Any,
    *,
    threshold: float = 0.62,
) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for probe, score in zip(probes, scores, strict=True):
        key = key_fn(probe)
        if key is not None:
            grouped[str(key)].append(score)
    details = {
        key: {
            "count": len(values),
            "maximum": round(float(max(values)), 6),
            "median": round(float(np.median(values)), 6),
            "maxAccepted": bool(max(values) >= threshold),
            "medianAccepted": bool(float(np.median(values)) >= threshold),
        }
        for key, values in sorted(grouped.items())
    }
    return {
        "threshold": threshold,
        "count": len(details),
        "maxAccepted": sum(bool(item["maxAccepted"]) for item in details.values()),
        "medianAccepted": sum(bool(item["medianAccepted"]) for item in details.values()),
        "maxAcceptanceRate": (
            round(sum(bool(item["maxAccepted"]) for item in details.values()) / len(details), 6)
            if details
            else None
        ),
        "medianAcceptanceRate": (
            round(sum(bool(item["medianAccepted"]) for item in details.values()) / len(details), 6)
            if details
            else None
        ),
        "groups": details,
    }


def _segment_stats(probes: list[Probe], scores: list[float], threshold: float = 0.62) -> dict[str, Any]:
    rows = sorted(
        ((probe, score) for probe, score in zip(probes, scores, strict=True) if probe.camera and probe.master_seconds is not None),
        key=lambda item: (str(item[0].camera), float(item[0].master_seconds or 0.0)),
    )
    segments: list[list[float]] = []
    current: list[float] = []
    previous_camera: str | None = None
    previous_time: float | None = None
    for probe, score in rows:
        current_time = float(probe.master_seconds or 0.0)
        if (
            previous_camera is None
            or probe.camera != previous_camera
            or previous_time is None
            or current_time - previous_time > 0.75
        ):
            if current:
                segments.append(current)
            current = []
        current.append(score)
        previous_camera = probe.camera
        previous_time = current_time
    if current:
        segments.append(current)
    return {
        "count": len(segments),
        "maxAccepted": sum(max(values) >= threshold for values in segments),
        "medianAccepted": sum(float(np.median(values)) >= threshold for values in segments),
        "maxAcceptanceRate": round(sum(max(values) >= threshold for values in segments) / len(segments), 6) if segments else None,
        "medianAcceptanceRate": round(sum(float(np.median(values)) >= threshold for values in segments) / len(segments), 6) if segments else None,
        "worstSegmentMax": round(min(max(values) for values in segments), 6) if segments else None,
        "worstSegmentMedian": round(min(float(np.median(values)) for values in segments), 6) if segments else None,
    }


def _evaluate_strategy(
    strategy: Strategy,
    doorway: list[Probe],
    supplemental: list[Probe],
    fixtures: list[Probe],
    thresholds: tuple[float, ...],
) -> dict[str, Any]:
    doorway_scores = [_strategy_score(strategy, probe) for probe in doorway]
    supplemental_scores = [_strategy_score(strategy, probe) for probe in supplemental]
    quality_pairs = [(probe, score) for probe, score in zip(doorway, doorway_scores, strict=True) if probe.quality_pass]
    event_pairs = [(probe, score) for probe, score in zip(doorway, doorway_scores, strict=True) if probe.interval_kind == "crossing_event"]
    event_quality_pairs = [(probe, score) for probe, score in event_pairs if probe.quality_pass]
    supplemental_quality_pairs = [
        (probe, score)
        for probe, score in zip(supplemental, supplemental_scores, strict=True)
        if probe.quality_pass
    ]
    explicit_negatives = [probe for probe in fixtures if probe.label_kind == "negative_explicit_reference"]
    auxiliary_operator = [probe for probe in fixtures if probe.label_kind == "auxiliary_operator"]
    auxiliary_spoof = [probe for probe in fixtures if probe.label_kind == "auxiliary_spoof_unlabeled_identity"]
    negative_scores = [_strategy_score(strategy, probe) for probe in explicit_negatives]
    operator_scores = [_strategy_score(strategy, probe) for probe in auxiliary_operator]
    spoof_scores = [_strategy_score(strategy, probe) for probe in auxiliary_spoof]

    event_quality_scores = [score for _probe, score in event_quality_pairs]
    supplemental_quality_scores = [score for _probe, score in supplemental_quality_pairs]
    event_group_acceptance = _group_acceptance_stats(
        [probe for probe, _score in event_quality_pairs],
        event_quality_scores,
        lambda probe: probe.event_id,
        threshold=0.62,
    )
    supplemental_clip_acceptance = _group_acceptance_stats(
        [probe for probe, _score in supplemental_quality_pairs],
        supplemental_quality_scores,
        lambda probe: probe.source,
        threshold=0.62,
    )
    recall_062 = (
        sum(score >= 0.62 for score in event_quality_scores) / len(event_quality_scores)
        if event_quality_scores
        else 0.0
    )
    negative_max = max(negative_scores) if negative_scores else None
    guard_penalty = 0.0 if negative_max is None else max(0.0, negative_max - 0.50) * 30.0
    event_success = float(event_group_acceptance.get("maxAcceptanceRate") or 0.0)
    supplemental_success = float(supplemental_clip_acceptance.get("maxAcceptanceRate") or 0.0)
    rank_score = (
        event_success * 100.0
        + supplemental_success * 50.0
        + recall_062 * 20.0
        + (float(np.percentile(event_quality_scores, 5)) if event_quality_scores else 0.0) * 10.0
        - max(strategy.comparison_cost - 4, 0) * 0.15
        - guard_penalty
    )

    return {
        "name": strategy.name,
        "description": strategy.description,
        "method": strategy.method,
        "templateCount": strategy.comparison_cost,
        "rankingScore": round(rank_score, 6),
        "doorwayAll": _score_stats(doorway_scores, thresholds),
        "doorwayQualityPass": _score_stats([score for _probe, score in quality_pairs], thresholds),
        "crossingEvents": _score_stats([score for _probe, score in event_pairs], thresholds),
        "crossingEventsQualityPass": _score_stats(event_quality_scores, thresholds),
        "crossingEventSuccess": event_group_acceptance,
        "supplementalAll": _score_stats(supplemental_scores, thresholds),
        "supplementalQualityPass": _score_stats(supplemental_quality_scores, thresholds),
        "supplementalClipSuccess": supplemental_clip_acceptance,
        "byCamera": _group_stats(doorway, doorway_scores, lambda probe: probe.camera, thresholds),
        "byCameraQualityPass": _group_stats(
            [probe for probe, _score in quality_pairs],
            [score for _probe, score in quality_pairs],
            lambda probe: probe.camera,
            thresholds,
        ),
        "byEvent": _group_stats(doorway, doorway_scores, lambda probe: probe.event_id if probe.interval_kind == "crossing_event" else None, thresholds),
        "byEventQualityPass": _group_stats(
            [probe for probe, _score in event_quality_pairs],
            event_quality_scores,
            lambda probe: probe.event_id,
            thresholds,
        ),
        "byPoseBucket": _group_stats(doorway, doorway_scores, lambda probe: probe.pose_bucket, thresholds),
        "segments": _segment_stats(doorway, doorway_scores, threshold=0.62),
        "explicitNegativeReference": _score_stats(negative_scores, thresholds),
        "auxiliaryOperator": _score_stats(operator_scores, thresholds),
        "auxiliarySpoofUnlabeledIdentity": _score_stats(spoof_scores, thresholds),
    }


def _enrollment_similarity(frames: list[EnrollmentFrame]) -> dict[str, Any]:
    vectors = np.stack([frame.embedding for frame in frames])
    matrix = vectors @ vectors.T
    return {
        "buckets": [frame.bucket for frame in frames],
        "cosineMatrix": [[round(float(value), 6) for value in row] for row in matrix],
        "nearestOther": {
            frame.bucket: {
                "bucket": frames[int(np.argsort(matrix[index])[-2])].bucket,
                "cosine": round(float(np.sort(matrix[index])[-2]), 6),
            }
            for index, frame in enumerate(frames)
        },
        "meanOffDiagonal": round(float((np.sum(matrix) - len(frames)) / (len(frames) * (len(frames) - 1))), 6),
        "minimumOffDiagonal": round(float(np.min(matrix + np.eye(len(frames)) * 2.0)), 6),
    }


def _write_summary_csv(path: Path, evaluations: list[dict[str, Any]]) -> None:
    import csv

    fields = [
        "rank",
        "name",
        "template_count",
        "ranking_score",
        "event_quality_count",
        "event_quality_recall_062",
        "event_quality_p05",
        "event_quality_median",
        "event_success_062",
        "supplemental_quality_recall_062",
        "supplemental_clip_success_062",
        "all_quality_recall_062",
        "camera_a_recall_062",
        "camera_b_recall_062",
        "negative_reference_max",
        "segment_max_acceptance_062",
    ]
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for rank, item in enumerate(evaluations, 1):
            event = item["crossingEventsQualityPass"]
            all_quality = item["doorwayQualityPass"]
            camera_a = item["byCamera"].get("cam_A.avi") or item["byCamera"].get("cam_A.mp4") or {}
            camera_b = item["byCamera"].get("cam_B.avi") or item["byCamera"].get("cam_B.mp4") or {}
            negative = item["explicitNegativeReference"]
            writer.writerow(
                {
                    "rank": rank,
                    "name": item["name"],
                    "template_count": item["templateCount"],
                    "ranking_score": item["rankingScore"],
                    "event_quality_count": event.get("count", 0),
                    "event_quality_recall_062": (event.get("acceptance") or {}).get("0.62"),
                    "event_quality_p05": event.get("p05"),
                    "event_quality_median": event.get("median"),
                    "event_success_062": item["crossingEventSuccess"].get("maxAcceptanceRate"),
                    "supplemental_quality_recall_062": (item["supplementalQualityPass"].get("acceptance") or {}).get("0.62"),
                    "supplemental_clip_success_062": item["supplementalClipSuccess"].get("maxAcceptanceRate"),
                    "all_quality_recall_062": (all_quality.get("acceptance") or {}).get("0.62"),
                    "camera_a_recall_062": (camera_a.get("acceptance") or {}).get("0.62"),
                    "camera_b_recall_062": (camera_b.get("acceptance") or {}).get("0.62"),
                    "negative_reference_max": negative.get("maximum"),
                    "segment_max_acceptance_062": item["segments"].get("maxAcceptanceRate"),
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark seven-pose enrollment template strategies against cached real doorway faces.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--session-dir", required=True)
    parser.add_argument("--cached-detections", default="output/pose_identity_eval/detector_face_path_benchmark_raw.json")
    parser.add_argument("--video-dir", default="output/dataset_recordings/doorway_session4_20260730_180318")
    parser.add_argument("--ground-truth", required=True, help="Reviewed source-bound labels for the doorway probes")
    parser.add_argument("--supplemental-detections", default="output/pose_identity_eval/detector_face_path_benchmark.json")
    parser.add_argument("--supplemental-video-dir", default="data/evaluation/liveness")
    parser.add_argument("--fixture-manifest", default="data/evaluation/liveness/manifest.json")
    parser.add_argument("--label", default="Phanith")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-csv")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[5]
    config = load_config(args.config)
    embedder = create_face_embedder(config)
    try:
        enrollment_frames, session_meta = _extract_enrollment_frames(Path(args.session_dir), config, embedder)
        doorway_probes, doorway_meta = _extract_cached_doorway_probes(
            cached_report_path=Path(args.cached_detections),
            video_dir=Path(args.video_dir),
            ground_truth_path=Path(args.ground_truth),
            config=config,
            embedder=embedder,
        )
        supplemental_probes, supplemental_meta = _extract_cached_supplemental_probes(
            cached_report_path=Path(args.supplemental_detections),
            video_dir=Path(args.supplemental_video_dir),
            config=config,
            embedder=embedder,
        )
        fixture_probes, fixture_meta = _extract_fixture_probes(Path(args.fixture_manifest), config, embedder)
        production_templates, production_meta = _load_production_templates(
            backend_id=embedder.backend_id,
            label=args.label,
            repo_root=repo_root,
        )
        strategies = _build_strategies(enrollment_frames, production_templates)
        evaluations = [
            _evaluate_strategy(strategy, doorway_probes, supplemental_probes, fixture_probes, DEFAULT_THRESHOLDS)
            for strategy in strategies
        ]
        evaluations.sort(key=lambda item: (item["rankingScore"], -item["templateCount"]), reverse=True)
        report = {
            "reportVersion": "seven-pose-template-benchmark-v1",
            "scope": "offline_no_registry_mutation",
            "recognitionClaim": "Candidate ranking is valid only for the labeled and auxiliary evidence described in this report.",
            "embeddingBackend": embedder.backend_id,
            "label": args.label,
            "thresholds": list(DEFAULT_THRESHOLDS),
            "session": session_meta,
            "productionBaseline": production_meta,
            "enrollmentFrames": [
                {
                    "frameId": frame.frame_id,
                    "bucket": frame.bucket,
                    "embeddingNorm": round(frame.embedding_norm, 6),
                    "qualityScore": round(frame.quality_score, 6),
                    "detectorPose": frame.detector_pose,
                    "browserPose": frame.browser_pose,
                }
                for frame in enrollment_frames
            ],
            "enrollmentSimilarity": _enrollment_similarity(enrollment_frames),
            "probeEvidence": {
                "doorway": doorway_meta,
                "doorwayCounts": {
                    "all": len(doorway_probes),
                    "qualityPass": sum(probe.quality_pass is True for probe in doorway_probes),
                    "crossingEvents": sum(probe.interval_kind == "crossing_event" for probe in doorway_probes),
                    "crossingEventsQualityPass": sum(probe.interval_kind == "crossing_event" and probe.quality_pass is True for probe in doorway_probes),
                    "camera": {
                        camera: sum(probe.camera == camera for probe in doorway_probes)
                        for camera in sorted({probe.camera for probe in doorway_probes if probe.camera})
                    },
                },
                "supplemental": supplemental_meta,
                "supplementalCounts": {
                    "all": len(supplemental_probes),
                    "qualityPass": sum(probe.quality_pass is True for probe in supplemental_probes),
                    "clips": len({probe.source for probe in supplemental_probes}),
                },
                "fixtures": fixture_meta,
                "fixtureKinds": {
                    kind: sum(probe.label_kind == kind for probe in fixture_probes)
                    for kind in sorted({probe.label_kind for probe in fixture_probes})
                },
            },
            "rankingMethod": {
                "primary": "observable crossing-event success plus supplemental clip success at cosine 0.62",
                "secondary": "crossing-event quality-pass frame recall and p05",
                "guard": "explicit reference-subject negative score; limited by small negative sample count",
                "costPenalty": "0.15 points per comparison above four",
            },
            "strategies": evaluations,
        }
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        csv_path = Path(args.summary_csv) if args.summary_csv else output_path.with_suffix(".csv")
        _write_summary_csv(csv_path, evaluations)
        print(
            json.dumps(
                {
                    "output": str(output_path),
                    "summaryCsv": str(csv_path),
                    "enrollmentFrames": len(enrollment_frames),
                    "doorwayProbes": len(doorway_probes),
                    "supplementalProbes": len(supplemental_probes),
                    "fixtureProbes": len(fixture_probes),
                    "topStrategies": [item["name"] for item in evaluations[:5]],
                }
            )
        )
    finally:
        close = getattr(embedder, "close", None)
        if callable(close):
            close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
