"""Measure the deployed detector + face-recognition pipeline on recorded clips.

The live camera and enrollment services remain stopped while this runs. The
test uses the production ``UltralyticsBatchedByteTracker``,
``RecognitionPipeline``, and shared ``AdaFaceEmbedder`` in the same order as
``ProductionEngine``; only the camera-reader and display stages are omitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from collections.abc import Iterator

import cv2

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.backends.adaface_embedder import AdaFaceEmbedder  # noqa: E402
from smartcampus.backends.pose_face_crop import (  # noqa: E402
    PoseFaceCalibration,
    PoseKeypointFaceEmbedder,
    ThreePointScrfdFaceEmbedder,
)
from smartcampus.backends.ultralytics_batched import UltralyticsBatchedByteTracker  # noqa: E402
from smartcampus.config import load_config  # noqa: E402
from smartcampus.edge.recognition import RecognitionPipeline  # noqa: E402
from smartcampus.identity import EnrollmentRegistry, EnrollmentStore  # noqa: E402


class _ReservoirSamples:
    """Bounded deterministic reservoir for long-running benchmark metrics."""

    def __init__(self, capacity: int, *, seed: int) -> None:
        self.capacity = max(1, capacity)
        self.values: list[float] = []
        self.seen = 0
        self._random = random.Random(seed)

    def append(self, value: float) -> None:
        self.seen += 1
        if len(self.values) < self.capacity:
            self.values.append(value)
            return
        index = self._random.randrange(self.seen)
        if index < self.capacity:
            self.values[index] = value

    def __iter__(self) -> Iterator[float]:
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)


def _percentile(values: _ReservoirSamples, percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile / 100.0)
    return float(ordered[max(0, min(len(ordered) - 1, index))])


def _summary(values: _ReservoirSamples) -> dict[str, float | None]:
    return {
        "p50_ms": _percentile(values, 50.0),
        "p95_ms": _percentile(values, 95.0),
        "mean_ms": statistics.fmean(values) if values else None,
    }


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


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the deployed detector and face-recognition pipeline on two clips."
    )
    parser.add_argument("video_a", type=Path)
    parser.add_argument("video_b", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument(
        "--target-label",
        help="Expected identity label for positive face-ID accounting (for example, Phanith).",
    )
    parser.add_argument(
        "--max-identity-observations",
        type=int,
        default=100_000,
        help="Bound the optional per-snapshot identity timeline retained in the report.",
    )
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--warmup-pairs", type=int, default=15)
    parser.add_argument("--max-pairs", type=int, default=180)
    parser.add_argument(
        "--max-retained-samples",
        type=int,
        default=20_000,
        help="Bound each timing reservoir so long soaks do not grow with pair count.",
    )
    parser.add_argument("--loop", action="store_true", help="Loop each clip until --max-pairs is reached.")
    parser.add_argument(
        "--face-path",
        choices=("scrfd", "three-point-scrfd", "pose", "hybrid"),
        default="scrfd",
        help=(
            "Face candidate path: production SCRFD; SCRFD with three-point "
            "alignment control; pose-keypoint crop; or pose with SCRFD fallback."
        ),
    )
    parser.add_argument(
        "--pose-min-confidence",
        type=float,
        default=0.45,
        help="Minimum confidence for pose nose and eye keypoints in pose/hybrid paths.",
    )
    parser.add_argument(
        "--pose-min-eye-span-ratio",
        type=float,
        default=0.025,
        help="Minimum inter-eye span as a fraction of the tracked person width.",
    )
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
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "active_full_pipeline_benchmark.json")
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict[str, object]:
    _assert_engine_stopped()
    config = load_config(args.config)
    captures = [cv2.VideoCapture(str(path)) for path in (args.video_a, args.video_b)]
    if not all(capture.isOpened() for capture in captures):
        for capture in captures:
            capture.release()
        raise RuntimeError(f"Unable to open both clips: {args.video_a}, {args.video_b}")

    native_fps = [float(capture.get(cv2.CAP_PROP_FPS) or args.sample_fps) for capture in captures]
    sample_every = [max(1, round(fps / max(1.0, args.sample_fps))) for fps in native_fps]
    tracker = UltralyticsBatchedByteTracker(
        model_name=config.model.yolo_model,
        tracker_name=config.model.tracker,
        confidence=config.model.person_confidence,
        task=config.model.yolo_task,
        detector_max_side=config.model.detector_max_side,
        detector_iou=config.model.detector_iou,
        stream_count=2,
        frame_rate=round(args.sample_fps),
    )
    source_embedder = AdaFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        model_path=config.model.adaface_model_path,
        face_config=config.face,
    )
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
    if args.face_path == "scrfd":
        pipeline_embedders = [source_embedder, source_embedder]
    elif args.face_path == "three-point-scrfd":
        three_point_embedder = ThreePointScrfdFaceEmbedder(source_embedder, calibration)
        pipeline_embedders = [three_point_embedder, three_point_embedder]
    else:
        pipeline_embedders = [
            PoseKeypointFaceEmbedder(
                source_embedder,
                mode=args.face_path,
                calibration=calibration,
                stream_index=stream_index,
            )
            for stream_index in range(2)
        ]
    registry = EnrollmentRegistry.load(args.registry)
    if not registry.stores:
        legacy_store = EnrollmentStore.load(args.registry)
        if legacy_store.embedding_backend is not None:
            registry = EnrollmentRegistry({legacy_store.embedding_backend: legacy_store})
    store = registry.get_store(source_embedder.backend_id)
    if args.target_label is not None and not store.has_label(args.target_label):
        available = ", ".join(store.labels()) or "none"
        raise RuntimeError(
            f"Target identity '{args.target_label}' is not present in the compatible "
            f"enrollment backend '{source_embedder.backend_id}'. Available: {available}"
        )
    pipelines = [
        RecognitionPipeline(config, store, pipeline_embedders[index])
        for index in range(2)
    ]

    sample_capacity = max(1, args.max_retained_samples)
    metric_seed = 0

    def samples() -> _ReservoirSamples:
        nonlocal metric_seed
        metric_seed += 1
        return _ReservoirSamples(sample_capacity, seed=metric_seed)

    cycle_times = samples()
    tracker_times = samples()
    prepare_times = samples()
    scrfd_times = samples()
    quality_times = samples()
    embed_times = samples()
    match_times = samples()
    predict_breakdowns = {name: samples() for name in ("preprocess", "inference", "postprocess")}
    pose_decode_times = samples()
    tracking_times = samples()
    candidates_by_stream = [0, 0]
    checks_by_stream = [0, 0]
    active_streams = [0, 0]
    track_observations = [0, 0]
    unique_track_ids = [set(), set()]
    target_candidate_frames = [0, 0]
    target_accepted_frames = [0, 0]
    target_candidate_track_ids = [set(), set()]
    target_accepted_track_ids = [set(), set()]
    target_first_acceptances: list[dict[str, object]] = []
    accepted_label_frames: dict[str, int] = {}
    candidate_label_frames: dict[str, int] = {}
    identity_timeline: list[dict[str, object]] = []
    timed_pairs = 0
    warmup_pairs = 0
    pair_index = 0

    def reset_policies() -> None:
        nonlocal pipelines
        tracker.reset()
        for pipeline_embedder in pipeline_embedders:
            if isinstance(pipeline_embedder, PoseKeypointFaceEmbedder):
                pipeline_embedder.reset_path_metrics()
        pipelines = [
            RecognitionPipeline(config, store, pipeline_embedders[index])
            for index in range(2)
        ]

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

            cycle_started = time.perf_counter()
            tracked_started = time.perf_counter()
            tracked = tracker.track_frames(frames, [0, 1])
            tracker_ms = (time.perf_counter() - tracked_started) * 1000.0

            prepared = []
            all_candidates = []
            prepare_started = time.perf_counter()
            for index, (frame, result) in enumerate(zip(frames, tracked, strict=True)):
                item = pipelines[index].prepare(
                    frame,
                    result.person_tracks,
                    frame_index=pair_index,
                    timestamp_ms=pair_index * 1000.0 / max(1.0, args.sample_fps),
                )
                prepared.append(item)
                all_candidates.extend(candidate.detection for candidate in item.candidates)
            prepare_ms = (time.perf_counter() - prepare_started) * 1000.0

            embed_started = time.perf_counter()
            observations = source_embedder.embed_detections_batch(all_candidates)
            embed_ms = (time.perf_counter() - embed_started) * 1000.0
            observation_offset = 0
            resolve_match_ms = 0.0
            snapshots_by_stream = []
            for index, item in enumerate(prepared):
                count = len(item.candidates)
                started = time.perf_counter()
                snapshots = pipelines[index].resolve(
                    item,
                    observations[observation_offset:observation_offset + count],
                )
                snapshots_by_stream.append(snapshots)
                resolve_match_ms += (time.perf_counter() - started) * 1000.0
                observation_offset += count

            if pair_index <= max(0, args.warmup_pairs):
                warmup_pairs += 1
                if pair_index == max(0, args.warmup_pairs):
                    reset_policies()
                continue

            timed_pairs += 1
            cycle_times.append((time.perf_counter() - cycle_started) * 1000.0)
            tracker_times.append(tracker_ms)
            prepare_times.append(prepare_ms)
            scrfd_times.append(sum(item.scrfd_ms for item in prepared))
            quality_times.append(sum(item.quality_ms for item in prepared))
            embed_times.append(embed_ms)
            match_times.append(resolve_match_ms)
            for name, value in tracker.last_predict_breakdown_ms.items():
                predict_breakdowns[name].append(float(value))
            pose_decode_times.append(float(tracker.last_pose_decode_ms))
            tracking_times.append(float(tracker.last_tracking_ms))
            for index, result in enumerate(tracked):
                if result.person_tracks:
                    active_streams[index] += 1
                track_observations[index] += len(result.person_tracks)
                unique_track_ids[index].update(track.track_id for track in result.person_tracks)
            for index, snapshots in enumerate(snapshots_by_stream):
                for snapshot in snapshots:
                    if (
                        args.target_label is not None
                        and len(identity_timeline) < max(0, args.max_identity_observations)
                    ):
                        identity_timeline.append(
                            {
                                "stream": index,
                                "pair_index": pair_index,
                                "track_id": int(snapshot.track_id),
                                "candidate_label": snapshot.candidate_label,
                                "candidate_score": snapshot.candidate_score,
                                "decision_label": snapshot.decision_label,
                                "decision_status": snapshot.decision_status,
                                "decision_score": snapshot.decision_score,
                                "is_known": snapshot.is_known,
                                "face_checks": snapshot.face_checks,
                                "face_quality_score": snapshot.face_quality_score,
                                "face_rejection_reason": snapshot.face_rejection_reason,
                            }
                        )
                    if snapshot.candidate_label is not None:
                        candidate_label_frames[snapshot.candidate_label] = (
                            candidate_label_frames.get(snapshot.candidate_label, 0) + 1
                        )
                    if snapshot.is_known and snapshot.decision_label is not None:
                        accepted_label_frames[snapshot.decision_label] = (
                            accepted_label_frames.get(snapshot.decision_label, 0) + 1
                        )
                    if args.target_label is None:
                        continue
                    if snapshot.candidate_label == args.target_label:
                        target_candidate_frames[index] += 1
                        target_candidate_track_ids[index].add(snapshot.track_id)
                    if (
                        snapshot.is_known
                        and snapshot.decision_status == "accepted"
                        and snapshot.decision_label == args.target_label
                    ):
                        target_accepted_frames[index] += 1
                        if snapshot.track_id not in target_accepted_track_ids[index]:
                            target_first_acceptances.append(
                                {
                                    "stream": index,
                                    "track_id": int(snapshot.track_id),
                                    "pair_index": pair_index,
                                    "frame_index": int(snapshot.frame_index),
                                    "score": snapshot.decision_score,
                                }
                            )
                        target_accepted_track_ids[index].add(snapshot.track_id)
            for index, item in enumerate(prepared):
                checks_by_stream[index] += sum(candidate.evidence.face_checks > 0 for candidate in item.candidates)
                candidates_by_stream[index] += len(item.candidates)
    finally:
        for capture in captures:
            capture.release()
        source_embedder.close()
        tracker.reset()

    result = {
        "config": str(args.config),
        "registry": str(args.registry),
        "embedding_backend": source_embedder.backend_id,
        "target_label": args.target_label,
        "videos": [str(args.video_a), str(args.video_b)],
        "face_path": args.face_path,
        "pose_calibration": {
            "min_keypoint_confidence": float(args.pose_min_confidence),
            "min_eye_span_ratio": float(args.pose_min_eye_span_ratio),
            "max_nose_offset_ratio": args.pose_max_nose_offset_ratio,
            "max_calibration_disagreement_ratio": args.pose_max_calibration_disagreement_ratio,
            "calibration_json": None
            if args.calibration_json is None
            else str(args.calibration_json),
        },
        "native_fps": native_fps,
        "sample_every": sample_every,
        "sample_fps": args.sample_fps,
        "warmup_pairs": warmup_pairs,
        "timed_pairs": timed_pairs,
        "timing_sample_capacity": sample_capacity,
        "timing_sample_counts": {
            "cycle": len(cycle_times),
            "tracker": len(tracker_times),
            "prepare": len(prepare_times),
            "scrfd": len(scrfd_times),
            "quality": len(quality_times),
            "adaface_embed": len(embed_times),
            "matching": len(match_times),
            "pose_decode": len(pose_decode_times),
            "tracking": len(tracking_times),
            **{name: len(values) for name, values in predict_breakdowns.items()},
        },
        "cycle_ms": _summary(cycle_times),
        "tracker_call_ms": _summary(tracker_times),
        "predict_breakdown_ms": {name: _summary(values) for name, values in predict_breakdowns.items()},
        "pose_decode_ms": _summary(pose_decode_times),
        "tracking_ms": _summary(tracking_times),
        "recognition_prepare_ms": _summary(prepare_times),
        "scrfd_ms": _summary(scrfd_times),
        "timing_semantics": {
            "scrfd_ms": (
                "SCRFD detection time for the production path; for pose and hybrid "
                "paths this field is total face-candidate preparation time and "
                "includes pose geometry plus any SCRFD fallback."
            ),
        },
        "quality_ms": _summary(quality_times),
        "adaface_embed_ms": _summary(embed_times),
        "matching_ms": _summary(match_times),
        "pipeline_pairs_per_second": 1000.0 / statistics.fmean(cycle_times) if cycle_times else None,
        "active_stream_ratio": [value / max(1, timed_pairs) for value in active_streams],
        "track_observations": track_observations,
        "unique_track_ids": [len(values) for values in unique_track_ids],
        "face_candidates_by_stream": [value / max(1, timed_pairs) for value in candidates_by_stream],
        "face_checks_by_stream": [value / max(1, timed_pairs) for value in checks_by_stream],
        "enrollment_count": store.identity_count(),
        "enrollment_labels": store.labels(),
        "identity_outcomes": {
            "candidate_label_frame_counts": dict(sorted(candidate_label_frames.items())),
            "accepted_label_frame_counts": dict(sorted(accepted_label_frames.items())),
            "target_candidate_frames_by_stream": target_candidate_frames,
            "target_accepted_frames_by_stream": target_accepted_frames,
            "target_candidate_track_counts_by_stream": [
                len(track_ids) for track_ids in target_candidate_track_ids
            ],
            "target_accepted_track_counts_by_stream": [
                len(track_ids) for track_ids in target_accepted_track_ids
            ],
            "target_first_acceptances": target_first_acceptances,
            "timeline_count": len(identity_timeline),
            "identity_timeline": identity_timeline,
        },
        "limitations": [
            "Recorded decode, preview, exposure, passage, and status publication are omitted; their live metrics must be added for the final soak.",
            "Target identity accounting assumes the requested label is the subject visible in the replay; it does not infer identity ground truth from the video.",
        ],
    }
    pose_embedders = [
        embedder
        for embedder in pipeline_embedders
        if isinstance(embedder, PoseKeypointFaceEmbedder)
    ]
    if pose_embedders:
        result["pose_path_counts"] = {
            "attempts": sum(embedder.pose_attempts for embedder in pose_embedders),
            "accepted": sum(embedder.pose_accepted for embedder in pose_embedders),
            "rejected": sum(embedder.pose_rejected for embedder in pose_embedders),
            "scrfd_fallbacks": sum(embedder.scrfd_fallbacks for embedder in pose_embedders),
        }
        result["pose_path_timing_ms"] = [
            {
                "stream": embedder.stream_index,
                "pose_candidate_mean": (
                    embedder.pose_detection_ms / embedder.pose_detection_samples
                    if embedder.pose_detection_samples
                    else None
                ),
                "scrfd_fallback_mean": (
                    embedder.scrfd_fallback_ms / embedder.scrfd_fallback_samples
                    if embedder.scrfd_fallback_samples
                    else None
                ),
            }
            for embedder in pose_embedders
        ]
    return result


def main() -> None:
    args = _arguments()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
