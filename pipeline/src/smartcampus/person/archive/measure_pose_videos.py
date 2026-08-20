"""Archived pose-video measurement script."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

import cv2

from smartcampus.person.ultralytics_batched import UltralyticsBatchedByteTracker
from smartcampus.pipeline_contract import CANONICAL_DETECTOR_MAX_SIDE, CANONICAL_DETECTOR_SOURCE


ROOT = Path(__file__).resolve().parents[5]


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure YOLO pose, ByteTrack, and body-direction stability on recorded videos."
    )
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--model", default=str(ROOT / CANONICAL_DETECTOR_SOURCE))
    parser.add_argument(
        "--tracker",
        default=str(Path(__file__).resolve().parent / "tracker_configs" / "bytetrack.yaml"),
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--max-side", type=int, default=CANONICAL_DETECTOR_MAX_SIDE)
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--output", type=Path, default=ROOT / "output/pose_video_evaluation.json")
    return parser.parse_args()


def _percentile(values: list[float], percentile: float) -> float:
    return float(statistics.median(values)) if percentile == 50 else float(
        sorted(values)[min(len(values) - 1, round((len(values) - 1) * percentile / 100.0))]
    )


def _evaluate(video: Path, tracker: UltralyticsBatchedByteTracker, sample_fps: float) -> dict:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {video}")
    native_fps = float(capture.get(cv2.CAP_PROP_FPS) or sample_fps)
    sample_every = max(1, round(native_fps / max(1.0, sample_fps)))
    tracker.set_frame_rates([min(native_fps, sample_fps)])

    frames = 0
    sampled = 0
    active_frames = 0
    track_observations = 0
    pose_observations = 0
    lower_body_observations = 0
    visible_keypoints: list[int] = []
    track_ids: set[int] = set()
    directions: Counter[str] = Counter()
    predict_ms: list[float] = []
    tracking_ms: list[float] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames += 1
            if (frames - 1) % sample_every:
                continue
            result = tracker.track_frames([frame], [0])[0]
            sampled += 1
            predict_ms.append(tracker.last_predict_ms)
            tracking_ms.append(tracker.last_tracking_ms)
            if result.person_tracks:
                active_frames += 1
            for track in result.person_tracks:
                track_observations += 1
                track_ids.add(track.track_id)
                points = track.pose_keypoints
                if points is None:
                    continue
                pose_observations += 1
                visible_keypoints.append(sum(point[2] >= 0.35 for point in points))
                if all(points[index][2] >= 0.35 for index in (11, 12, 15, 16)):
                    lower_body_observations += 1
                directions[track.pose_direction or "UNCERTAIN"] += 1
    finally:
        capture.release()
        tracker.reset()

    return {
        "video": str(video),
        "native_fps": native_fps,
        "source_frames": frames,
        "sampled_frames": sampled,
        "person_active_frame_ratio": active_frames / max(sampled, 1),
        "track_observations": track_observations,
        "unique_track_ids": len(track_ids),
        "pose_observation_ratio": pose_observations / max(track_observations, 1),
        "lower_body_visible_ratio": lower_body_observations / max(pose_observations, 1),
        "mean_visible_keypoints": (
            statistics.mean(visible_keypoints) if visible_keypoints else 0.0
        ),
        "directions": dict(sorted(directions.items())),
        "predict_ms": {
            "p50": _percentile(predict_ms, 50) if predict_ms else None,
            "p95": _percentile(predict_ms, 95) if predict_ms else None,
        },
        "tracking_ms": {
            "p50": _percentile(tracking_ms, 50) if tracking_ms else None,
            "p95": _percentile(tracking_ms, 95) if tracking_ms else None,
        },
    }


def main() -> None:
    args = _arguments()
    tracker = UltralyticsBatchedByteTracker(
        model_name=args.model,
        tracker_name=args.tracker,
        confidence=args.confidence,
        task="pose",
        detector_max_side=args.max_side,
        stream_count=1,
        frame_rate=round(args.sample_fps),
    )
    results = [_evaluate(video.resolve(), tracker, args.sample_fps) for video in args.videos]
    payload = {
        "model": args.model,
        "confidence": args.confidence,
        "detector_max_side": args.max_side,
        "limitations": [
            "Single-video results do not measure production batch-2 throughput.",
            "Direction labels are camera-relative hints, not entry/exit decisions.",
            "Entry accuracy requires calibrated doorway zones and labeled passage clips.",
        ],
        "videos": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
