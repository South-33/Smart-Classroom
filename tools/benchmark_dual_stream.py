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
from smartcampus.backends.ultralytics_batched import UltralyticsBatchedByteTracker  # noqa: E402
from smartcampus.pipeline import DoorwayPipeline  # noqa: E402
from smartcampus.runtime import SmartCampusRuntime  # noqa: E402
from smartcampus.types import PersonTrack  # noqa: E402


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


def _stack_frames_with_layout(frame_a: np.ndarray, frame_b: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    target_width = max(frame_a.shape[1], frame_b.shape[1])
    pad_width_a = target_width - frame_a.shape[1]
    pad_width_b = target_width - frame_b.shape[1]
    left_pad_a = pad_width_a // 2
    left_pad_b = pad_width_b // 2
    padded_a = _pad_to_width(frame_a, target_width)
    padded_b = _pad_to_width(frame_b, target_width)
    stacked = np.vstack((padded_a, padded_b))
    layout = {
        "a": {
            "x_offset": left_pad_a,
            "y_offset": 0,
            "width": frame_a.shape[1],
            "height": frame_a.shape[0],
        },
        "b": {
            "x_offset": left_pad_b,
            "y_offset": padded_a.shape[0],
            "width": frame_b.shape[1],
            "height": frame_b.shape[0],
        },
    }
    return stacked, layout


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
    detector_iou: float | None,
    detector_max_side: int | None,
    half: bool,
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

    model = YOLO(model_name, task="detect")
    predict_kwargs: dict[str, Any] = {
        "conf": confidence,
        "verbose": False,
    }
    if detector_iou is not None:
        predict_kwargs["iou"] = float(detector_iou)
    if half:
        predict_kwargs["half"] = True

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
                "half": half,
                "source_metadata": metadata,
            }
        )
    results.append(
        _run_parallel_predict_strategy(
            paired_frames=paired_frames,
            metadata=metadata,
            model_name=model_name,
            confidence=confidence,
            detector_iou=detector_iou,
            detector_imgsz_a=detector_imgsz_a,
            detector_imgsz_b=detector_imgsz_b,
            half=half,
        )
    )
    return results


def _run_parallel_predict_strategy(
    *,
    paired_frames: list[tuple[np.ndarray, np.ndarray]],
    metadata: dict[str, Any],
    model_name: str,
    confidence: float,
    detector_iou: float | None,
    detector_imgsz_a: tuple[int, int] | None,
    detector_imgsz_b: tuple[int, int] | None,
    half: bool,
) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Run: pip install -e .[prototype]") from exc

    model_a = YOLO(model_name, task="detect")
    model_b = YOLO(model_name, task="detect")
    kwargs_a: dict[str, Any] = {"conf": confidence, "verbose": False}
    kwargs_b: dict[str, Any] = {"conf": confidence, "verbose": False}
    if detector_iou is not None:
        kwargs_a["iou"] = float(detector_iou)
        kwargs_b["iou"] = float(detector_iou)
    if half:
        kwargs_a["half"] = True
        kwargs_b["half"] = True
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
        "half": half,
        "source_metadata": metadata,
        "worker_elapsed_ms_a": output_a.get("elapsed_ms"),
        "worker_elapsed_ms_b": output_b.get("elapsed_ms"),
    }


def _build_stacked_tracker(
    *,
    model_name: str,
    tracker_name: str,
    confidence: float,
    frame_rate: int,
):
    try:
        from ultralytics import YOLO
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.trackers.track import YAML, check_yaml
        from ultralytics.utils import IterableSimpleNamespace
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Run: pip install -e .[prototype]") from exc
    model = YOLO(model_name, task="detect")
    tracker_cfg = IterableSimpleNamespace(**YAML.load(check_yaml(tracker_name)))
    try:
        tracker = BYTETracker(args=tracker_cfg)
    except TypeError:
        tracker = BYTETracker(args=tracker_cfg, frame_rate=frame_rate)
    return model, tracker


def _split_stacked_tracked_rows(rows: np.ndarray, layout: dict[str, Any]) -> tuple[list[PersonTrack], list[PersonTrack]]:
    tracks_a: list[PersonTrack] = []
    tracks_b: list[PersonTrack] = []
    for row in rows:
        x1, y1, x2, y2, track_id, score, class_id = row[:7]
        if int(class_id) != 0:
            continue
        center_y = (float(y1) + float(y2)) / 2.0
        if center_y < layout["b"]["y_offset"]:
            meta = layout["a"]
            bucket = tracks_a
        else:
            meta = layout["b"]
            bucket = tracks_b
        mapped_x1 = int(round(float(x1) - float(meta["x_offset"])))
        mapped_x2 = int(round(float(x2) - float(meta["x_offset"])))
        mapped_y1 = int(round(float(y1) - float(meta["y_offset"])))
        mapped_y2 = int(round(float(y2) - float(meta["y_offset"])))
        mapped_x1 = max(0, min(meta["width"] - 1, mapped_x1))
        mapped_y1 = max(0, min(meta["height"] - 1, mapped_y1))
        mapped_x2 = max(mapped_x1 + 1, min(meta["width"], mapped_x2))
        mapped_y2 = max(mapped_y1 + 1, min(meta["height"], mapped_y2))
        bucket.append(
            PersonTrack(
                track_id=int(track_id),
                bbox=(mapped_x1, mapped_y1, mapped_x2, mapped_y2),
                confidence=float(score),
                class_id=int(class_id),
                class_name="person",
            )
        )
    return tracks_a, tracks_b


def _build_pipeline(*, config_payload: dict[str, Any], root: Path) -> DoorwayPipeline:
    runtime = SmartCampusRuntime(
        jobs_dir=root / "jobs",
        benchmarks_dir=root / "benchmarks",
        runtime_dir=root / "runtime",
        config_path=None,
    )
    config = runtime.app_config_from_payload(config_payload)
    store = runtime.store_for_config(config)
    return DoorwayPipeline(config, store)


def _run_pipeline_frame_call(
    *,
    pipeline: DoorwayPipeline,
    frame: np.ndarray,
    frame_index: int,
    timestamp_ms: float,
    output: dict[str, Any],
    tracks: list[PersonTrack] | None = None,
    non_person_detections: list[Any] | None = None,
    detect_ms: float = 0.0,
) -> None:
    if tracks is None:
        _rendered, snapshots, events = pipeline.process_frame(frame, frame_index, timestamp_ms)
    else:
        _rendered, snapshots, events = pipeline.process_frame_with_tracks(
            frame,
            frame_index,
            timestamp_ms,
            tracks,
            non_person_detections=non_person_detections,
            detect_ms=detect_ms,
        )
    output["events"] = len(events)
    output["tracks"] = len(snapshots)

def run_pipeline_strategies(
    *,
    video_a: Path,
    video_b: Path,
    config_payload: dict[str, Any],
    warmup_pairs: int,
    max_pairs: int | None,
) -> list[dict[str, Any]]:
    paired_frames, metadata = _iter_paired_frames(
        video_a=video_a,
        video_b=video_b,
        warmup_pairs=warmup_pairs,
        max_pairs=max_pairs,
    )
    fps_a = metadata["fps_a"] or 30.0
    fps_b = metadata["fps_b"] or 30.0

    strategy_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="smartcampus-dual-pipeline-") as temp_dir:
        temp_root = Path(temp_dir)
        for strategy in ("separate_parallel", "batched_detector_parallel", "stacked_detector_parallel"):
            pipeline_a = _build_pipeline(config_payload=config_payload, root=temp_root / f"a_{strategy}")
            pipeline_b = _build_pipeline(config_payload=config_payload, root=temp_root / f"b_{strategy}")
            detector = None
            stacked_model = None
            stacked_tracker = None
            if strategy == "batched_detector_parallel":
                detector = UltralyticsBatchedByteTracker(
                    model_name=config_payload.get("model", {}).get("yolo_model") or "yolo26s.pt",
                    tracker_name=config_payload.get("model", {}).get("tracker") or "bytetrack.yaml",
                    confidence=float(config_payload.get("model", {}).get("person_confidence") or 0.3),
                    detector_max_side=int(config_payload.get("model", {}).get("detector_max_side") or 640),
                    detector_iou=(
                        float(config_payload.get("model", {}).get("detector_iou"))
                        if config_payload.get("model", {}).get("detector_iou") is not None
                        else None
                    ),
                    stream_count=2,
                    frame_rate=int(round(min(fps_a, fps_b))) if min(fps_a, fps_b) > 0 else 30,
                )
            elif strategy == "stacked_detector_parallel":
                stacked_model, stacked_tracker = _build_stacked_tracker(
                    model_name=config_payload.get("model", {}).get("yolo_model") or "yolo26s.pt",
                    tracker_name=config_payload.get("model", {}).get("tracker") or "bytetrack.yaml",
                    confidence=float(config_payload.get("model", {}).get("person_confidence") or 0.3),
                    frame_rate=int(round(min(fps_a, fps_b))) if min(fps_a, fps_b) > 0 else 30,
                )

            pair_times_ms: list[float] = []
            detect_pair_samples_ms: list[float] = []
            stream_a_events = 0
            stream_b_events = 0
            stream_a_tracks = 0
            stream_b_tracks = 0

            for pair_index, (frame_a, frame_b) in enumerate(paired_frames):
                timestamp_ms_a = (float(pair_index) * 1000.0) / float(fps_a)
                timestamp_ms_b = (float(pair_index) * 1000.0) / float(fps_b)
                output_a: dict[str, Any] = {}
                output_b: dict[str, Any] = {}

                started = time.perf_counter()
                if strategy == "separate_parallel":
                    thread_a = threading.Thread(
                        target=_run_pipeline_frame_call,
                        kwargs={
                            "pipeline": pipeline_a,
                            "frame": frame_a,
                            "frame_index": pair_index,
                            "timestamp_ms": timestamp_ms_a,
                            "output": output_a,
                        },
                    )
                    thread_b = threading.Thread(
                        target=_run_pipeline_frame_call,
                        kwargs={
                            "pipeline": pipeline_b,
                            "frame": frame_b,
                            "frame_index": pair_index,
                            "timestamp_ms": timestamp_ms_b,
                            "output": output_b,
                        },
                    )
                    thread_a.start()
                    thread_b.start()
                    thread_a.join()
                    thread_b.join()
                else:
                    detect_started = time.perf_counter()
                    if strategy == "batched_detector_parallel":
                        if detector is None:
                            raise RuntimeError("batched_detector_parallel requires an initialized batched detector")
                        batch_results = detector.track_frames([frame_a, frame_b])
                    else:
                        if stacked_model is None or stacked_tracker is None:
                            raise RuntimeError("stacked_detector_parallel requires initialized stacked model and tracker")
                        stacked_frame, layout = _stack_frames_with_layout(frame_a, frame_b)
                        stacked_kwargs: dict[str, Any] = {
                            "conf": float(config_payload.get("model", {}).get("person_confidence") or 0.3),
                            "verbose": False,
                        }
                        if config_payload.get("model", {}).get("detector_iou") is not None:
                            stacked_kwargs["iou"] = float(config_payload.get("model", {}).get("detector_iou"))
                        stacked_imgsz = detector_imgsz_for_shape(
                            stacked_frame.shape,
                            int(config_payload.get("model", {}).get("detector_max_side") or 640),
                        )
                        if stacked_imgsz is not None:
                            stacked_kwargs["imgsz"] = stacked_imgsz
                        stacked_predict = stacked_model.predict(stacked_frame, **stacked_kwargs)[0]
                        stacked_rows = stacked_tracker.update(stacked_predict.boxes.cpu(), img=stacked_frame)
                        tracks_a, tracks_b = _split_stacked_tracked_rows(stacked_rows, layout)
                        batch_results = [
                            type("BatchedResult", (), {"person_tracks": tracks_a, "non_person_detections": []})(),
                            type("BatchedResult", (), {"person_tracks": tracks_b, "non_person_detections": []})(),
                        ]
                    detect_pair_ms = (time.perf_counter() - detect_started) * 1000.0
                    detect_pair_samples_ms.append(detect_pair_ms)
                    thread_a = threading.Thread(
                        target=_run_pipeline_frame_call,
                        kwargs={
                            "pipeline": pipeline_a,
                            "frame": frame_a,
                            "frame_index": pair_index,
                            "timestamp_ms": timestamp_ms_a,
                            "tracks": batch_results[0].person_tracks,
                            "non_person_detections": batch_results[0].non_person_detections,
                            "detect_ms": detect_pair_ms / 2.0,
                            "output": output_a,
                        },
                    )
                    thread_b = threading.Thread(
                        target=_run_pipeline_frame_call,
                        kwargs={
                            "pipeline": pipeline_b,
                            "frame": frame_b,
                            "frame_index": pair_index,
                            "timestamp_ms": timestamp_ms_b,
                            "tracks": batch_results[1].person_tracks,
                            "non_person_detections": batch_results[1].non_person_detections,
                            "detect_ms": detect_pair_ms / 2.0,
                            "output": output_b,
                        },
                    )
                    thread_a.start()
                    thread_b.start()
                    thread_a.join()
                    thread_b.join()
                pair_times_ms.append((time.perf_counter() - started) * 1000.0)
                stream_a_events += int(output_a.get("events", 0))
                stream_b_events += int(output_b.get("events", 0))
                stream_a_tracks += int(output_a.get("tracks", 0))
                stream_b_tracks += int(output_b.get("tracks", 0))

            average_pair_ms = statistics.fmean(pair_times_ms)
            strategy_rows.append(
                {
                    "kind": "full_pipeline_parallel",
                    "strategy": strategy,
                    "video_a": metadata["video_a"],
                    "video_b": metadata["video_b"],
                    "pair_count": len(paired_frames),
                    "pair_fps": (1000.0 / average_pair_ms) if average_pair_ms > 0 else None,
                    "stream_fps_equivalent": ((1000.0 / average_pair_ms) * 2.0) if average_pair_ms > 0 else None,
                    "average_pair_ms": average_pair_ms,
                    "average_detect_pair_ms": statistics.fmean(detect_pair_samples_ms) if detect_pair_samples_ms else None,
                    "stream_a_events": stream_a_events,
                    "stream_b_events": stream_b_events,
                    "average_stream_a_tracks": (float(stream_a_tracks) / float(len(paired_frames))) if paired_frames else 0.0,
                    "average_stream_b_tracks": (float(stream_b_tracks) / float(len(paired_frames))) if paired_frames else 0.0,
                    "source_metadata": metadata,
                }
            )
    return strategy_rows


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
                f"{_format_float(row['pair_fps']):>9} "
                f"{_format_float(row['stream_fps_equivalent']):>9} "
                f"{_format_float(row['average_pair_ms']):>9} "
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
    parser.add_argument("--half", action="store_true", help="Run detector-only Ultralytics inference with half=True.")
    parser.add_argument("--skip-detector", action="store_true")
    parser.add_argument("--skip-pipeline", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    config_payload = _load_config(args.config)
    confidence = float(config_payload.get("model", {}).get("person_confidence") or 0.25)
    detector_iou = config_payload.get("model", {}).get("detector_iou")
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
                detector_iou=float(detector_iou) if detector_iou is not None else None,
                detector_max_side=int(detector_max_side) if detector_max_side is not None else None,
                half=bool(args.half),
                warmup_pairs=args.warmup_pairs,
                max_pairs=args.max_pairs,
            )
        )

    if not args.skip_pipeline:
        print(f"Running full-pipeline parallel baseline on {args.video_a.name} + {args.video_b.name} ...")
        results.extend(
            run_pipeline_strategies(
                video_a=args.video_a,
                video_b=args.video_b,
                config_payload=config_payload,
                warmup_pairs=args.warmup_pairs,
                max_pairs=args.max_pairs,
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
