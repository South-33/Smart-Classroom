"""ARCHIVED detector/tracker-only replay benchmark.

This is deliberately narrower than the production engine and must not be used
as evidence for end-to-end SmartCampus pipeline behavior. Use
``tools/benchmark_active_full_pipeline.py`` for canonical replay work.

It uses the same
``UltralyticsBatchedByteTracker`` implementation and the deployed TensorRT
engine, but replaces live camera readers with deterministic video readers.
That makes model, output-decode, and ByteTrack timing reproducible without
creating a second camera owner or a second live GPU workload.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

import cv2

from smartcampus.backends.ultralytics_batched import UltralyticsBatchedByteTracker


ROOT = Path(__file__).resolve().parents[1]


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile / 100.0)
    return float(ordered[max(0, min(len(ordered) - 1, index))])


def _summary(values: list[float]) -> dict[str, float | None]:
    return {
        "p50_ms": _percentile(values, 50.0),
        "p95_ms": _percentile(values, 95.0),
        "mean_ms": statistics.fmean(values) if values else None,
    }


def _read_sampled(capture: cv2.VideoCapture, sample_every: int) -> tuple[bool, object | None]:
    for _ in range(max(0, sample_every - 1)):
        if not capture.grab():
            return False, None
    return capture.read()


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark the deployed batch-2 pose/tracking path on two recorded clips."
    )
    parser.add_argument("video_a", type=Path)
    parser.add_argument("video_b", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tracker", default=str(ROOT / "configs" / "bytetrack_live.yaml"))
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--warmup-pairs", type=int, default=30)
    parser.add_argument("--max-pairs", type=int, default=300)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "active_pipeline_benchmark.json")
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict[str, object]:
    captures = [cv2.VideoCapture(str(path)) for path in (args.video_a, args.video_b)]
    if not all(capture.isOpened() for capture in captures):
        for capture in captures:
            capture.release()
        raise RuntimeError(f"Unable to open both clips: {args.video_a}, {args.video_b}")

    native_fps = [float(capture.get(cv2.CAP_PROP_FPS) or args.sample_fps) for capture in captures]
    sample_every = [max(1, round(fps / max(1.0, args.sample_fps))) for fps in native_fps]
    tracker = UltralyticsBatchedByteTracker(
        model_name=args.model,
        tracker_name=args.tracker,
        confidence=args.confidence,
        task="pose",
        detector_max_side=args.max_side,
        stream_count=2,
        frame_rate=round(args.sample_fps),
    )

    read_times: list[float] = []
    call_times: list[float] = []
    breakdowns = {name: [] for name in ("preprocess", "inference", "postprocess")}
    pose_decode_times: list[float] = []
    tracking_times: list[float] = []
    tracking_by_stream = [[], []]
    detection_counts = [0, 0]
    active_streams = [0, 0]
    track_observations = [0, 0]
    pose_observations = [0, 0]
    visible_keypoints = [[], []]
    track_ids = [set(), set()]
    pairs = 0
    warmup_pairs = 0

    try:
        while pairs < max(1, args.max_pairs):
            read_started = time.perf_counter()
            frames = []
            for capture, every in zip(captures, sample_every, strict=True):
                ok, frame = _read_sampled(capture, every)
                if not ok:
                    frames = []
                    break
                frames.append(frame)
            read_ms = (time.perf_counter() - read_started) * 1000.0
            if len(frames) != 2:
                break

            result_started = time.perf_counter()
            results = tracker.track_frames(frames, [0, 1])
            call_ms = (time.perf_counter() - result_started) * 1000.0
            pairs += 1

            if pairs <= max(0, args.warmup_pairs):
                warmup_pairs += 1
                if pairs == max(0, args.warmup_pairs):
                    tracker.reset()
                continue

            read_times.append(read_ms)
            call_times.append(call_ms)
            for name, value in tracker.last_predict_breakdown_ms.items():
                breakdowns[name].append(float(value))
            pose_decode_times.append(float(tracker.last_pose_decode_ms))
            tracking_times.append(float(tracker.last_tracking_ms))
            for index, value in enumerate(tracker.last_tracking_ms_by_stream):
                tracking_by_stream[index].append(float(value))
            for index, result in enumerate(results):
                detection_counts[index] += len(result.person_tracks)
                if result.person_tracks:
                    active_streams[index] += 1
                for person in result.person_tracks:
                    track_observations[index] += 1
                    track_ids[index].add(person.track_id)
                    if person.pose_keypoints is not None:
                        pose_observations[index] += 1
                        visible_keypoints[index].append(
                            sum(point[2] >= 0.35 for point in person.pose_keypoints)
                        )
    finally:
        for capture in captures:
            capture.release()
        tracker.reset()

    timed_pairs = len(call_times)
    result: dict[str, object] = {
        "model": args.model,
        "tracker": args.tracker,
        "confidence": args.confidence,
        "detector_max_side": args.max_side,
        "sample_fps": args.sample_fps,
        "videos": [str(args.video_a), str(args.video_b)],
        "native_fps": native_fps,
        "sample_every": sample_every,
        "warmup_pairs": warmup_pairs,
        "timed_pairs": timed_pairs,
        "read_ms": _summary(read_times),
        "batch_call_ms": _summary(call_times),
        "predict_breakdown_ms": {name: _summary(values) for name, values in breakdowns.items()},
        "pose_decode_ms": _summary(pose_decode_times),
        "tracking_ms": _summary(tracking_times),
        "tracking_ms_by_stream": [_summary(values) for values in tracking_by_stream],
        "batch_pairs_per_second": (
            1000.0 / statistics.fmean(call_times) if call_times else None
        ),
        "camera_frames_per_second_per_stream": (
            1000.0 / statistics.fmean(call_times) if call_times else None
        ),
        "active_stream_ratio": [
            value / max(1, timed_pairs) for value in active_streams
        ],
        "active_streams_per_pair": sum(active_streams) / max(1, timed_pairs),
        "detections_per_stream_per_timed_pair": [
            value / max(1, timed_pairs) for value in detection_counts
        ],
        "track_observations": track_observations,
        "unique_track_ids": [len(values) for values in track_ids],
        "pose_observation_ratio": [
            pose_observations[index] / max(1, track_observations[index])
            for index in range(2)
        ],
        "mean_visible_keypoints": [
            statistics.fmean(values) if values else 0.0 for values in visible_keypoints
        ],
        "limitations": [
            "Recorded decode time is reported separately; production camera readers decode in child processes.",
            "This measures detector/tracker throughput and output quality, not face recognition or passage decisions.",
            "The two clips are independent streams and do not provide ground-truth entry accuracy.",
        ],
    }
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
