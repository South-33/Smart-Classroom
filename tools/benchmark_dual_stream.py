from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.backends.ultralytics_tracker import detector_imgsz_for_shape  # noqa: E402
from smartcampus.pipeline import DoorwayPipeline  # noqa: E402
from smartcampus.runtime import SmartCampusRuntime  # noqa: E402


DEFAULT_RESULTS_PATH = ROOT_DIR / "output" / "dual_stream_benchmark.json"
DEFAULT_VIDEO_A = ROOT_DIR / "Liveness test" / "2026-04-25 07-37-24.mkv"
DEFAULT_VIDEO_B = ROOT_DIR / "Liveness test" / "2026-04-25 07-37-35.mkv"


def _format_float(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return "--"
    return f"{value:.{decimals}f}"


def _synchronize_cuda() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _open_video(video_path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    return capture


def _load_config(config_path: Path) -> dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


def _pad_to_width(frame: np.ndarray, target_width: int) -> np.ndarray:
    if frame.shape[1] == target_width:
        return frame
    pad_width = target_width - frame.shape[1]
    if pad_width <= 0:
        return frame
    left_pad = pad_width // 2
    right_pad = pad_width - left_pad
    return cv2.copyMakeBorder(frame, 0, 0, left_pad, right_pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def _iter_paired_frames(
    *,
    video_a: Path,
    video_b: Path,
    warmup_pairs: int,
    max_pairs: int | None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    capture_a = _open_video(video_a)
    capture_b = _open_video(video_b)
    metadata = {
        "video_a": video_a.name,
        "video_b": video_b.name,
        "width_a": int(capture_a.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        "height_a": int(capture_a.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
        "width_b": int(capture_b.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        "height_b": int(capture_b.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
        "fps_a": float(capture_a.get(cv2.CAP_PROP_FPS) or 0.0),
        "fps_b": float(capture_b.get(cv2.CAP_PROP_FPS) or 0.0),
    }
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    seen_pairs = 0

    try:
        while capture_a.isOpened() and capture_b.isOpened():
            ok_a, frame_a = capture_a.read()
            ok_b, frame_b = capture_b.read()
            if not ok_a or not ok_b:
                break
            seen_pairs += 1
            if seen_pairs <= warmup_pairs:
                continue
            pairs.append((frame_a, frame_b))
            if max_pairs is not None and len(pairs) >= max_pairs:
                break
    finally:
        capture_a.release()
        capture_b.release()

    if not pairs:
        raise RuntimeError("No timed dual-stream frame pairs were collected.")
    return pairs, metadata


def _collect_result_counts(result: Any) -> tuple[int, int]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return 0, 0
    total_boxes = int(len(boxes))
    person_boxes = 0
    class_ids = getattr(boxes, "cls", None)
    if class_ids is not None:
        person_boxes = int(np.count_nonzero(class_ids.cpu().numpy().astype(int) == 0))
    return total_boxes, person_boxes


def run_predict_strategies(
    *,
    video_a: Path,
    video_b: Path,
    model_name: str,
    confidence: float,
    detector_max_side: int | None,
    warmup_pairs: int,
    max_pairs: int | None,
) -> list[dict[str, Any]]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Run: pip install -e .[prototype]") from exc

    paired_frames, metadata = _iter_paired_frames(
        video_a=video_a,
        video_b=video_b,
        warmup_pairs=warmup_pairs,
        max_pairs=max_pairs,
    )
    sample_a, sample_b = paired_frames[0]
    detector_imgsz_a = detector_imgsz_for_shape(sample_a.shape, detector_max_side)
    detector_imgsz_b = detector_imgsz_for_shape(sample_b.shape, detector_max_side)
    stacked_width = max(sample_a.shape[1], sample_b.shape[1])
    padded_a = _pad_to_width(sample_a, stacked_width)
    padded_b = _pad_to_width(sample_b, stacked_width)
    stacked_shape = np.vstack((padded_a, padded_b)).shape
    detector_imgsz_stacked = detector_imgsz_for_shape(stacked_shape, detector_max_side)

    model = YOLO(model_name)
    predict_kwargs: dict[str, Any] = {
        "conf": confidence,
        "verbose": False,
    }

    results: list[dict[str, Any]] = []
    strategies = ("separate", "batch", "stacked")
    for strategy in strategies:
        pair_times_ms: list[float] = []
        total_boxes = 0
        person_boxes = 0

        for frame_a, frame_b in paired_frames:
            _synchronize_cuda()
            started = time.perf_counter()
            if strategy == "separate":
                kwargs_a = dict(predict_kwargs)
                kwargs_b = dict(predict_kwargs)
                if detector_imgsz_a is not None:
                    kwargs_a["imgsz"] = detector_imgsz_a
                if detector_imgsz_b is not None:
                    kwargs_b["imgsz"] = detector_imgsz_b
                result_a = model.predict(frame_a, **kwargs_a)[0]
                result_b = model.predict(frame_b, **kwargs_b)[0]
                frame_results = (result_a, result_b)
            elif strategy == "batch":
                kwargs = dict(predict_kwargs)
                if detector_imgsz_a is not None and detector_imgsz_a == detector_imgsz_b:
                    kwargs["imgsz"] = detector_imgsz_a
                batch_results = model.predict([frame_a, frame_b], **kwargs)
                frame_results = (batch_results[0], batch_results[1])
            elif strategy == "stacked":
                kwargs = dict(predict_kwargs)
                if detector_imgsz_stacked is not None:
                    kwargs["imgsz"] = detector_imgsz_stacked
                stacked_frame = np.vstack((_pad_to_width(frame_a, stacked_width), _pad_to_width(frame_b, stacked_width)))
                frame_results = (model.predict(stacked_frame, **kwargs)[0],)
            else:
                raise ValueError(f"Unsupported strategy: {strategy}")
            _synchronize_cuda()
            pair_times_ms.append((time.perf_counter() - started) * 1000.0)

            for result in frame_results:
                result_boxes, result_person_boxes = _collect_result_counts(result)
                total_boxes += result_boxes
                person_boxes += result_person_boxes

        average_ms = statistics.fmean(pair_times_ms)
        results.append(
            {
                "kind": "detector_only",
                "strategy": strategy,
                "video_a": metadata["video_a"],
                "video_b": metadata["video_b"],
                "model": model_name,
                "pair_count": len(paired_frames),
                "pair_fps": (1000.0 / average_ms) if average_ms > 0 else None,
                "stream_fps_equivalent": ((1000.0 / average_ms) * 2.0) if average_ms > 0 else None,
                "average_pair_ms": average_ms,
                "average_boxes_per_pair": float(total_boxes) / float(len(paired_frames)) if paired_frames else 0.0,
                "average_person_boxes_per_pair": float(person_boxes) / float(len(paired_frames)) if paired_frames else 0.0,
                "detector_imgsz_a": list(detector_imgsz_a) if detector_imgsz_a is not None else None,
                "detector_imgsz_b": list(detector_imgsz_b) if detector_imgsz_b is not None else None,
                "detector_imgsz_stacked": list(detector_imgsz_stacked) if detector_imgsz_stacked is not None else None,
                "source_metadata": metadata,
            }
        )
    results.append(
        _run_parallel_predict_strategy(
            paired_frames=paired_frames,
            metadata=metadata,
            model_name=model_name,
            confidence=confidence,
            detector_imgsz_a=detector_imgsz_a,
            detector_imgsz_b=detector_imgsz_b,
        )
    )
    return results


def _run_parallel_predict_strategy(
    *,
    paired_frames: list[tuple[np.ndarray, np.ndarray]],
    metadata: dict[str, Any],
    model_name: str,
    confidence: float,
    detector_imgsz_a: tuple[int, int] | None,
    detector_imgsz_b: tuple[int, int] | None,
) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Run: pip install -e .[prototype]") from exc

    model_a = YOLO(model_name)
    model_b = YOLO(model_name)
    kwargs_a: dict[str, Any] = {"conf": confidence, "verbose": False}
    kwargs_b: dict[str, Any] = {"conf": confidence, "verbose": False}
    if detector_imgsz_a is not None:
        kwargs_a["imgsz"] = detector_imgsz_a
    if detector_imgsz_b is not None:
        kwargs_b["imgsz"] = detector_imgsz_b

    output_a: dict[str, Any] = {}
    output_b: dict[str, Any] = {}

    def _worker(
        *,
        model: Any,
        frames: list[np.ndarray],
        kwargs: dict[str, Any],
        output: dict[str, Any],
    ) -> None:
        total_boxes = 0
        person_boxes = 0
        started = time.perf_counter()
        for frame in frames:
            _synchronize_cuda()
            result = model.predict(frame, **kwargs)[0]
            _synchronize_cuda()
            result_boxes, result_person_boxes = _collect_result_counts(result)
            total_boxes += result_boxes
            person_boxes += result_person_boxes
        output["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
        output["total_boxes"] = total_boxes
        output["person_boxes"] = person_boxes

    frames_a = [frame_a for frame_a, _ in paired_frames]
    frames_b = [frame_b for _, frame_b in paired_frames]
    thread_a = threading.Thread(
        target=_worker,
        kwargs={"model": model_a, "frames": frames_a, "kwargs": kwargs_a, "output": output_a},
        name="predict-a",
    )
    thread_b = threading.Thread(
        target=_worker,
        kwargs={"model": model_b, "frames": frames_b, "kwargs": kwargs_b, "output": output_b},
        name="predict-b",
    )
    started = time.perf_counter()
    thread_a.start()
    thread_b.start()
    thread_a.join()
    thread_b.join()
    wall_ms = (time.perf_counter() - started) * 1000.0
    pair_count = len(paired_frames)
    return {
        "kind": "detector_only",
        "strategy": "separate_parallel",
        "video_a": metadata["video_a"],
        "video_b": metadata["video_b"],
        "model": model_name,
        "pair_count": pair_count,
        "pair_fps": (1000.0 / (wall_ms / float(pair_count))) if wall_ms > 0 and pair_count else None,
        "stream_fps_equivalent": ((1000.0 / (wall_ms / float(pair_count))) * 2.0) if wall_ms > 0 and pair_count else None,
        "average_pair_ms": (wall_ms / float(pair_count)) if pair_count else None,
        "average_boxes_per_pair": float((output_a["total_boxes"] + output_b["total_boxes"])) / float(pair_count) if pair_count else 0.0,
        "average_person_boxes_per_pair": float((output_a["person_boxes"] + output_b["person_boxes"])) / float(pair_count) if pair_count else 0.0,
        "detector_imgsz_a": list(detector_imgsz_a) if detector_imgsz_a is not None else None,
        "detector_imgsz_b": list(detector_imgsz_b) if detector_imgsz_b is not None else None,
        "detector_imgsz_stacked": None,
        "source_metadata": metadata,
        "worker_elapsed_ms_a": output_a.get("elapsed_ms"),
        "worker_elapsed_ms_b": output_b.get("elapsed_ms"),
    }


def _run_pipeline_case(
    *,
    video_path: Path,
    config_payload: dict[str, Any],
    output: dict[str, Any],
) -> None:
    runtime = SmartCampusRuntime(
        jobs_dir=output["jobs_dir"],
        benchmarks_dir=output["benchmarks_dir"],
        runtime_dir=output["runtime_dir"],
        config_path=None,
    )
    config = runtime.app_config_from_payload(config_payload)
    store = runtime.store_for_config(config)
    pipeline = DoorwayPipeline(config, store)

    processing_samples_ms: list[float] = []
    frame_count = 0
    event_count = 0

    def on_frame_processed(rendered, snapshots, events, frame_index, timestamp_ms) -> None:
        nonlocal event_count
        event_count += len(events)

    def on_frame_timing(frame_index: int, timestamp_ms: float, processing_ms: float, payload: dict[str, Any] | None) -> None:
        nonlocal frame_count
        frame_count = frame_index + 1
        processing_samples_ms.append(float(processing_ms))

    started = time.monotonic()
    pipeline.process_source(
        source=str(video_path),
        output_video=None,
        events_path=None,
        display=False,
        on_frame_processed=on_frame_processed,
        on_frame_timing=on_frame_timing,
    )
    wall_seconds = time.monotonic() - started
    average_ms = statistics.fmean(processing_samples_ms) if processing_samples_ms else None
    output["result"] = {
        "video": video_path.name,
        "frame_count": frame_count,
        "wall_seconds": wall_seconds,
        "pipeline_fps": (1000.0 / average_ms) if average_ms and average_ms > 0 else None,
        "average_ms": average_ms,
        "event_count": event_count,
    }


def run_parallel_pipeline_baseline(
    *,
    video_a: Path,
    video_b: Path,
    config_payload: dict[str, Any],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="smartcampus-dual-pipeline-") as temp_dir:
        temp_root = Path(temp_dir)
        output_a: dict[str, Any] = {
            "jobs_dir": temp_root / "jobs_a",
            "benchmarks_dir": temp_root / "bench_a",
            "runtime_dir": temp_root / "runtime_a",
        }
        output_b: dict[str, Any] = {
            "jobs_dir": temp_root / "jobs_b",
            "benchmarks_dir": temp_root / "bench_b",
            "runtime_dir": temp_root / "runtime_b",
        }
        thread_a = threading.Thread(
            target=_run_pipeline_case,
            kwargs={"video_path": video_a, "config_payload": config_payload, "output": output_a},
            name="dual-pipeline-a",
        )
        thread_b = threading.Thread(
            target=_run_pipeline_case,
            kwargs={"video_path": video_b, "config_payload": config_payload, "output": output_b},
            name="dual-pipeline-b",
        )
        started = time.monotonic()
        thread_a.start()
        thread_b.start()
        thread_a.join()
        thread_b.join()
        wall_seconds = time.monotonic() - started

    result_a = output_a["result"]
    result_b = output_b["result"]
    return {
        "kind": "full_pipeline_parallel",
        "strategy": "separate_parallel",
        "video_a": result_a["video"],
        "video_b": result_b["video"],
        "wall_seconds": wall_seconds,
        "stream_a_fps": result_a["pipeline_fps"],
        "stream_b_fps": result_b["pipeline_fps"],
        "combined_stream_fps": (result_a["pipeline_fps"] or 0.0) + (result_b["pipeline_fps"] or 0.0),
        "stream_a_average_ms": result_a["average_ms"],
        "stream_b_average_ms": result_b["average_ms"],
        "stream_a_events": result_a["event_count"],
        "stream_b_events": result_b["event_count"],
    }


def print_summary(results: list[dict[str, Any]]) -> None:
    header = f"{'Kind':20} {'Strategy':18} {'Pair FPS':>9} {'Stream Eq':>9} {'Avg ms':>9} {'Boxes':>8}"
    print(header)
    print("-" * len(header))
    for row in results:
        if row["kind"] == "detector_only":
            print(
                f"{row['kind']:20} "
                f"{row['strategy']:18} "
                f"{_format_float(row['pair_fps']):>9} "
                f"{_format_float(row['stream_fps_equivalent']):>9} "
                f"{_format_float(row['average_pair_ms']):>9} "
                f"{_format_float(row['average_person_boxes_per_pair']):>8}"
            )
        else:
            print(
                f"{row['kind']:20} "
                f"{row['strategy']:18} "
                f"{_format_float(row['combined_stream_fps']):>9} "
                f"{_format_float(row['stream_a_fps']):>9} "
                f"{_format_float(row['stream_a_average_ms']):>9} "
                f"{row['stream_a_events']:>8}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark dual-stream strategies for SmartCampus: raw detector-only separate/batch/stacked "
            "and the current full-pipeline parallel baseline."
        )
    )
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--video-a", type=Path, default=DEFAULT_VIDEO_A)
    parser.add_argument("--video-b", type=Path, default=DEFAULT_VIDEO_B)
    parser.add_argument("--model", type=str, help="Override detector model used for detector-only strategies.")
    parser.add_argument("--warmup-pairs", type=int, default=30)
    parser.add_argument("--max-pairs", type=int, default=180)
    parser.add_argument("--skip-detector", action="store_true")
    parser.add_argument("--skip-pipeline", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    config_payload = _load_config(args.config)
    confidence = float(config_payload.get("model", {}).get("person_confidence") or 0.25)
    detector_max_side = config_payload.get("model", {}).get("detector_max_side")
    model_name = args.model or str(config_payload.get("model", {}).get("yolo_model") or "yolo26s.pt")

    results: list[dict[str, Any]] = []
    if not args.skip_detector:
        print(f"Running detector-only dual-stream strategies on {args.video_a.name} + {args.video_b.name} ...")
        results.extend(
            run_predict_strategies(
                video_a=args.video_a,
                video_b=args.video_b,
                model_name=model_name,
                confidence=confidence,
                detector_max_side=int(detector_max_side) if detector_max_side is not None else None,
                warmup_pairs=args.warmup_pairs,
                max_pairs=args.max_pairs,
            )
        )

    if not args.skip_pipeline:
        print(f"Running full-pipeline parallel baseline on {args.video_a.name} + {args.video_b.name} ...")
        results.append(
            run_parallel_pipeline_baseline(
                video_a=args.video_a,
                video_b=args.video_b,
                config_payload=config_payload,
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print_summary(results)
    print()
    print(f"Saved results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
