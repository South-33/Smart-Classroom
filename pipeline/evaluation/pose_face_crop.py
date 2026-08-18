"""Compare SCRFD landmarks with pose-keypoint face crops on identical frames.

This is an offline Jetson experiment.  It deliberately invokes SCRFD once for
the reference and then uses the same AdaFace owner for reference, three-point
control, and pose-derived crops.  It does not change the production engine.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import sys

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
    align_from_three_points,
    pose_face_detection,
)
from smartcampus.backends.ultralytics_batched import UltralyticsBatchedByteTracker  # noqa: E402
from smartcampus.config import load_config  # noqa: E402
from smartcampus.face_quality import FaceQualityGate  # noqa: E402
from smartcampus.identity import EnrollmentRegistry  # noqa: E402


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile / 100.0)
    return float(ordered[max(0, min(len(ordered) - 1, index))])


def _summary(values: list[float]) -> dict[str, float | None]:
    return {
        "count": len(values),
        "p50": _percentile(values, 50.0),
        "p95": _percentile(values, 95.0),
        "mean": statistics.fmean(values) if values else None,
    }


def _bbox_iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return 0.0 if union <= 0 else intersection / union


def _full_bbox(
    detection: object,
    offset: tuple[int, int],
) -> tuple[int, int, int, int]:
    ox, oy = offset
    bbox = detection.bbox
    return (
        int(bbox[0] + ox),
        int(bbox[1] + oy),
        int(bbox[2] + ox),
        int(bbox[3] + oy),
    )


def _full_landmarks(detection: object, offset: tuple[int, int]) -> np.ndarray:
    ox, oy = offset
    landmarks = np.asarray(detection.landmarks, dtype=np.float32).copy()
    landmarks += np.asarray([ox, oy], dtype=np.float32)
    return landmarks


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float32).reshape(-1)
    second = np.asarray(second, dtype=np.float32).reshape(-1)
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    return 0.0 if denominator <= 1e-9 else float(np.dot(first, second) / denominator)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare SCRFD and pose-derived AdaFace crops on identical replay frames."
    )
    parser.add_argument("video_a", type=Path)
    parser.add_argument("video_b", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--registry",
        type=Path,
        help="Optional enrollment registry for identity-score parity checks.",
    )
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--detector-model", type=Path)
    parser.add_argument("--detector-task", choices=("detect", "pose"))
    parser.add_argument("--tracker-config", type=Path)
    parser.add_argument("--topdown-pose-model", type=Path)
    parser.add_argument("--topdown-pose-input", nargs=2, type=int, default=(192, 256), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--topdown-detect-every", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--topdown-pose-schedule", choices=("all", "skip"), default="skip")
    parser.add_argument("--topdown-pose-cache-frames", type=int, default=2)
    parser.add_argument("--topdown-adaptive-confirm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup-pairs", type=int, default=20)
    parser.add_argument("--max-pairs", type=int, default=400)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--pose-min-confidence", type=float, default=0.45)
    parser.add_argument("--pose-min-eye-span-ratio", type=float, default=0.025)
    parser.add_argument(
        "--pose-max-nose-offset-ratio",
        type=float,
        default=None,
        help="Optional frontal gate; rejected pose candidates can fall back to SCRFD.",
    )
    parser.add_argument(
        "--pose-max-calibration-disagreement-ratio",
        type=float,
        default=None,
        help="Optional direct-vs-calibrated landmark disagreement gate.",
    )
    parser.add_argument(
        "--calibration-json",
        type=Path,
        help="Optional held-out diagnostic pose-to-five-point calibration JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "pose_face_crop_comparison.json",
    )
    return parser.parse_args()


def _read_sampled(capture: cv2.VideoCapture, sample_every: int, *, loop: bool):
    def advance() -> bool:
        if capture.grab():
            return True
        if not loop or not capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
            return False
        return capture.grab()

    for _ in range(max(0, sample_every - 1)):
        if not advance():
            return False, None
    ok, frame = capture.read()
    if ok:
        return True, frame
    if not loop or not capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
        return False, None
    return capture.read()


def run(args: argparse.Namespace) -> dict[str, object]:
    captures = [cv2.VideoCapture(str(path)) for path in (args.video_a, args.video_b)]
    if not all(capture.isOpened() for capture in captures):
        for capture in captures:
            capture.release()
        raise RuntimeError(f"Unable to open both clips: {args.video_a}, {args.video_b}")

    config = load_config(args.config)
    native_fps = [float(capture.get(cv2.CAP_PROP_FPS) or args.sample_fps) for capture in captures]
    sample_every = [max(1, round(fps / max(1.0, args.sample_fps))) for fps in native_fps]
    detector_model = (
        str(args.detector_model.expanduser().resolve())
        if args.detector_model is not None
        else config.model.yolo_model
    )
    detector_task = args.detector_task or config.model.yolo_task
    tracker_name = (
        str(args.tracker_config.expanduser().resolve())
        if args.tracker_config is not None
        else config.model.tracker
    )
    tracker = UltralyticsBatchedByteTracker(
        model_name=detector_model,
        tracker_name=tracker_name,
        confidence=config.model.person_confidence,
        task=detector_task,
        detector_max_side=config.model.detector_max_side,
        detector_iou=config.model.detector_iou,
        stream_count=2,
        frame_rate=round(args.sample_fps),
    )
    if args.topdown_pose_model is not None:
        if detector_task != "detect":
            raise ValueError("--topdown-pose-model requires --detector-task detect")
        from smartcampus.backends.rtmpose_topdown import RTMPoseTopDownTracker

        tracker = RTMPoseTopDownTracker(
            tracker,
            pose_model=args.topdown_pose_model.expanduser().resolve(),
            pose_input=(int(args.topdown_pose_input[0]), int(args.topdown_pose_input[1])),
            detect_every=int(args.topdown_detect_every),
            pose_schedule=str(args.topdown_pose_schedule),
            pose_cache_frames=int(args.topdown_pose_cache_frames),
            adaptive_confirm=bool(args.topdown_adaptive_confirm),
        )
    embedder = AdaFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        model_path=config.model.adaface_model_path,
        face_config=config.face,
    )
    registry = EnrollmentRegistry.load(args.registry) if args.registry is not None else None
    matcher = (
        registry.get_store(embedder.backend_id).snapshot()
        if registry is not None
        else None
    )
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
    metrics: dict[str, list[float]] = {
        "bbox_iou": [],
        "landmark_mae_over_eye_span": [],
        "embedding_cosine_scrfd_vs_pose": [],
        "embedding_cosine_scrfd_vs_three_point": [],
        "scrfd_quality_score": [],
        "pose_quality_score": [],
        "three_point_quality_score": [],
        "pose_eye_span": [],
        "scrfd_eye_span": [],
        "scrfd_match_score": [],
        "pose_match_score": [],
    }
    counts = {
        "pairs_seen": 0,
        "timed_pairs": 0,
        "tracks_seen": 0,
        "scrfd_found": 0,
        "pose_found": 0,
        "both_found": 0,
        "scrfd_only": 0,
        "pose_only": 0,
        "scrfd_quality_pass": 0,
        "pose_quality_pass": 0,
        "three_point_quality_pass": 0,
        "quality_agree": 0,
        "pose_rejects": 0,
        "scrfd_match_accepted": 0,
        "pose_match_accepted": 0,
    }
    pose_rejection_reasons: dict[str, int] = {}
    mismatch_examples: list[dict[str, object]] = []
    quality_mismatch_examples: list[dict[str, object]] = []
    per_stream = [dict(counts), dict(counts)]
    paired_samples: list[dict[str, object]] = []
    raw_calibration_samples: list[dict[str, object]] = []
    pair_index = 0

    try:
        while pair_index < max(1, args.max_pairs):
            frames = []
            for capture, every in zip(captures, sample_every, strict=True):
                ok, frame = _read_sampled(capture, every, loop=args.loop)
                if not ok:
                    frames = []
                    break
                frames.append(frame)
            if len(frames) != 2:
                break
            pair_index += 1
            tracked = tracker.track_frames(frames, [0, 1])
            if pair_index <= max(0, args.warmup_pairs):
                continue
            counts["timed_pairs"] += 1

            for stream_index, (frame, result) in enumerate(zip(frames, tracked, strict=True)):
                for track in result.person_tracks:
                    counts["tracks_seen"] += 1
                    stream_counts = per_stream[stream_index]
                    stream_counts["tracks_seen"] += 1
                    crop, offset, crop_rejection = _track_crop(frame, track, config.face)
                    if crop is None:
                        continue
                    scrfd_detection, _scrfd_rejection = embedder.detect_best(crop)
                    stream_calibration = calibration.for_stream(stream_index)
                    pose_detection, pose_rejection = pose_face_detection(
                        frame,
                        track,
                        config.face,
                        stream_calibration,
                    )
                    if pose_detection is None:
                        counts["pose_rejects"] += 1
                        stream_counts["pose_rejects"] += 1
                        reason = pose_rejection or "unknown"
                        pose_rejection_reasons[reason] = pose_rejection_reasons.get(reason, 0) + 1
                    if scrfd_detection is not None:
                        counts["scrfd_found"] += 1
                        stream_counts["scrfd_found"] += 1
                        try:
                            raw_pose_points = np.asarray(track.pose_keypoints, dtype=np.float32)[[1, 2, 0], :2]
                        except (TypeError, ValueError, IndexError):
                            raw_pose_points = np.empty((0, 2), dtype=np.float32)
                        if raw_pose_points.shape == (3, 2) and np.isfinite(raw_pose_points).all():
                            raw_calibration_samples.append(
                                {
                                    "stream": stream_index,
                                    "pair_index": pair_index,
                                    "track_id": int(track.track_id),
                                    "person_bbox": list(track.bbox),
                                    "pose_eye_nose": raw_pose_points.round(4).tolist(),
                                    "scrfd_landmarks": _full_landmarks(scrfd_detection, offset).round(4).tolist(),
                                    "pose_gate_result": "accepted" if pose_detection is not None else (pose_rejection or "unknown"),
                                }
                            )
                    if pose_detection is not None:
                        counts["pose_found"] += 1
                        stream_counts["pose_found"] += 1
                    if scrfd_detection is None and pose_detection is not None:
                        counts["pose_only"] += 1
                        stream_counts["pose_only"] += 1
                        if len(mismatch_examples) < 64:
                            mismatch_examples.append(
                                {
                                    "kind": "pose_only",
                                    "stream": stream_index,
                                    "pair_index": pair_index,
                                    "track_id": int(track.track_id),
                                    "pose_eye_nose": np.asarray(
                                        track.pose_keypoints,
                                        dtype=np.float32,
                                    )[[1, 2, 0], :].round(4).tolist(),
                                    "scrfd_rejection": _scrfd_rejection,
                                }
                            )
                    if scrfd_detection is not None and pose_detection is None:
                        counts["scrfd_only"] += 1
                        stream_counts["scrfd_only"] += 1
                        if len(mismatch_examples) < 64:
                            mismatch_examples.append(
                                {
                                    "kind": "scrfd_only",
                                    "stream": stream_index,
                                    "pair_index": pair_index,
                                    "track_id": int(track.track_id),
                                    "pose_eye_nose": np.asarray(
                                        track.pose_keypoints,
                                        dtype=np.float32,
                                    )[[1, 2, 0], :].round(4).tolist(),
                                    "pose_rejection": pose_rejection,
                                    "scrfd_rejection": _scrfd_rejection,
                                }
                            )
                    if scrfd_detection is None or pose_detection is None:
                        continue

                    counts["both_found"] += 1
                    stream_counts["both_found"] += 1
                    scrfd_bbox = _full_bbox(scrfd_detection, offset)
                    scrfd_landmarks = _full_landmarks(scrfd_detection, offset)
                    pose_bbox = _full_bbox(pose_detection, (0, 0))
                    pose_landmarks = _full_landmarks(pose_detection, (0, 0))
                    pose_points = np.asarray(
                        track.pose_keypoints,
                        dtype=np.float32,
                    )[[1, 2, 0], :2]
                    paired_samples.append(
                        {
                            "stream": stream_index,
                            "pair_index": pair_index,
                            "track_id": int(track.track_id),
                            "person_bbox": list(track.bbox),
                            "pose_eye_nose": pose_points.round(4).tolist(),
                            "scrfd_landmarks": scrfd_landmarks.round(4).tolist(),
                        }
                    )
                    scrfd_eye_span = float(np.linalg.norm(scrfd_landmarks[1] - scrfd_landmarks[0]))
                    pose_eye_span = float(np.linalg.norm(pose_landmarks[1] - pose_landmarks[0]))
                    if scrfd_eye_span > 1e-6:
                        metrics["bbox_iou"].append(_bbox_iou(scrfd_bbox, pose_bbox))
                        metrics["landmark_mae_over_eye_span"].append(
                            float(np.linalg.norm(scrfd_landmarks - pose_landmarks, axis=1).mean())
                            / scrfd_eye_span
                        )
                    metrics["scrfd_eye_span"].append(scrfd_eye_span)
                    metrics["pose_eye_span"].append(pose_eye_span)

                    scrfd_quality = quality_gate.evaluate(
                        frame=frame,
                        face_bbox=scrfd_bbox,
                        face_crop=scrfd_detection.crop,
                        landmarks=scrfd_landmarks,
                    )
                    pose_quality = quality_gate.evaluate(
                        frame=frame,
                        face_bbox=pose_bbox,
                        face_crop=pose_detection.crop,
                        landmarks=pose_landmarks,
                    )
                    if scrfd_quality.usable_for_face_id:
                        counts["scrfd_quality_pass"] += 1
                        stream_counts["scrfd_quality_pass"] += 1
                    if pose_quality.usable_for_face_id:
                        counts["pose_quality_pass"] += 1
                        stream_counts["pose_quality_pass"] += 1
                    metrics["scrfd_quality_score"].append(float(scrfd_quality.quality_score))
                    metrics["pose_quality_score"].append(float(pose_quality.quality_score))
                    if scrfd_quality.usable_for_face_id == pose_quality.usable_for_face_id:
                        counts["quality_agree"] += 1
                        stream_counts["quality_agree"] += 1
                    elif len(quality_mismatch_examples) < 64:
                        quality_mismatch_examples.append(
                            {
                                "stream": stream_index,
                                "pair_index": pair_index,
                                "track_id": int(track.track_id),
                                "pose_eye_nose": np.asarray(
                                    track.pose_keypoints,
                                    dtype=np.float32,
                                )[[1, 2, 0], :].round(4).tolist(),
                                "scrfd_quality": {
                                    "usable_for_face_id": scrfd_quality.usable_for_face_id,
                                    "score": scrfd_quality.quality_score,
                                    "reasons": scrfd_quality.reasons,
                                    "metrics": scrfd_quality.metrics,
                                },
                                "pose_quality": {
                                    "usable_for_face_id": pose_quality.usable_for_face_id,
                                    "score": pose_quality.quality_score,
                                    "reasons": pose_quality.reasons,
                                    "metrics": pose_quality.metrics,
                                },
                            }
                        )

                    three_point_result = align_from_three_points(
                        crop,
                        scrfd_detection.landmarks,
                        calibration,
                    )
                    three_point_detection = (
                        None
                        if three_point_result is None
                        else replace(scrfd_detection, aligned=three_point_result[0])
                    )
                    if three_point_detection is not None:
                        three_point_quality = quality_gate.evaluate(
                            frame=frame,
                            face_bbox=scrfd_bbox,
                            face_crop=three_point_detection.crop,
                            landmarks=scrfd_landmarks,
                        )
                        metrics["three_point_quality_score"].append(
                            float(three_point_quality.quality_score)
                        )
                        if three_point_quality.usable_for_face_id:
                            counts["three_point_quality_pass"] += 1
                            stream_counts["three_point_quality_pass"] += 1

                    to_embed = [scrfd_detection, pose_detection]
                    if three_point_detection is not None:
                        to_embed.append(three_point_detection)
                    observations = embedder.embed_detections_batch(to_embed)
                    if matcher is not None:
                        for observation, metric_name, accepted_key in (
                            (observations[0], "scrfd_match_score", "scrfd_match_accepted"),
                            (observations[1], "pose_match_score", "pose_match_accepted"),
                        ):
                            match = matcher.match(
                                observation.embedding,
                                config.face.match_threshold,
                                embedder.backend_id,
                            )
                            if match.best_score is not None:
                                metrics[metric_name].append(float(match.best_score))
                            if match.status == "accepted":
                                counts[accepted_key] += 1
                    metrics["embedding_cosine_scrfd_vs_pose"].append(
                        _cosine(observations[0].embedding, observations[1].embedding)
                    )
                    if three_point_detection is not None:
                        metrics["embedding_cosine_scrfd_vs_three_point"].append(
                            _cosine(observations[0].embedding, observations[2].embedding)
                        )
    finally:
        for capture in captures:
            capture.release()
        embedder.close()
        tracker.reset()

    return {
        "config": str(args.config),
        "videos": [str(args.video_a), str(args.video_b)],
        "registry": None if args.registry is None else str(args.registry),
        "match_threshold": None if matcher is None else config.face.match_threshold,
        "native_fps": native_fps,
        "sample_every": sample_every,
        "sample_fps": args.sample_fps,
        "warmup_pairs": args.warmup_pairs,
        "face_path": "scrfd-reference-vs-pose",
        "detector_model": detector_model,
        "detector_task": detector_task,
        "tracker_config": tracker_name,
        "topdown_pose_model": None if args.topdown_pose_model is None else str(args.topdown_pose_model),
        "pose_calibration": {
            "min_keypoint_confidence": float(args.pose_min_confidence),
            "min_eye_span_ratio": float(args.pose_min_eye_span_ratio),
            "max_nose_offset_ratio": args.pose_max_nose_offset_ratio,
            "max_calibration_disagreement_ratio": args.pose_max_calibration_disagreement_ratio,
            "calibration_json": None
            if args.calibration_json is None
            else str(args.calibration_json),
        },
        "counts": counts,
        "per_stream": per_stream,
        "paired_samples": paired_samples,
        "raw_calibration_samples": raw_calibration_samples,
        "pose_rejection_reasons": pose_rejection_reasons,
        "mismatch_examples": mismatch_examples,
        "quality_mismatch_examples": quality_mismatch_examples,
        "metrics": {name: _summary(values) for name, values in metrics.items()},
        "limitations": [
            "SCRFD output is used as the reference, not as human landmark ground truth.",
            "Embedding comparisons use the same AdaFace owner and do not measure identity accuracy without labeled enrollment probes.",
            "The experiment invokes both paths and therefore measures equivalence, not standalone throughput.",
        ],
    }


def main() -> None:
    args = _arguments()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
