from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import cv2


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.backends.ultralytics_tracker import detector_imgsz_for_shape  # noqa: E402


DEFAULT_RESULTS_PATH = ROOT_DIR / "output" / "yolo_only_benchmark.json"
DEFAULT_VIDEOS = (
    ROOT_DIR / "Liveness test" / "phone_indoor_fullbody_walk.MOV",
    ROOT_DIR / "Liveness test" / "phone_backlit_close_walk.MOV",
)
DEFAULT_MODELS = ("yolo26n.pt", "yolo26s.pt")


def _load_config_payload(config_path: Path) -> dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


def _default_videos() -> list[Path]:
    videos = [path for path in DEFAULT_VIDEOS if path.exists()]
    if videos:
        return videos

    fallbacks = sorted(
        (
            path
            for path in ROOT_DIR.glob("data/jobs/*/input/*")
            if path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}
        ),
        key=lambda path: path.stat().st_size,
        reverse=True,
    )
    if fallbacks:
        return [fallbacks[0]]
    raise FileNotFoundError("No local benchmark videos were found.")


def _resolve_models(config_payload: dict[str, Any], requested_models: list[str] | None) -> list[str]:
    if requested_models:
        return requested_models

    current_model = str(config_payload.get("model", {}).get("yolo_model") or "").strip()
    ordered: list[str] = []
    for candidate in (*DEFAULT_MODELS, current_model):
        if candidate and candidate not in ordered:
            ordered.append(candidate)
    return ordered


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


def _percentile(samples: list[float], percentile: float) -> float | None:
    if not samples:
        return None
    if len(samples) == 1:
        return samples[0]
    ordered = sorted(samples)
    index = max(0, min(len(ordered) - 1, round((percentile / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def _collect_frame_stats(result: Any) -> tuple[int, int]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return 0, 0
    total_boxes = len(boxes)
    tracked_boxes = 0
    if getattr(boxes, "id", None) is not None:
        tracked_boxes = int(len(boxes.id))
    return int(total_boxes), tracked_boxes


def run_case(
    *,
    video_path: Path,
    model_name: str,
    mode: str,
    confidence: float,
    detector_iou: float | None,
    detector_max_side: int | None,
    tracker_name: str,
    half: bool,
    warmup_frames: int,
    max_frames: int | None,
) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Run: pip install -e .[prototype]") from exc

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    model = YOLO(model_name, task="detect")
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    reported_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    detector_imgsz = detector_imgsz_for_shape((frame_height, frame_width, 3), detector_max_side)

    infer_kwargs: dict[str, Any] = {
        "conf": confidence,
        "verbose": False,
    }
    if detector_iou is not None:
        infer_kwargs["iou"] = float(detector_iou)
    if detector_imgsz is not None:
        infer_kwargs["imgsz"] = detector_imgsz
    if half:
        infer_kwargs["half"] = True

    frame_times_ms: list[float] = []
    total_boxes = 0
    total_tracked_boxes = 0
    timed_frames = 0
    seen_frames = 0

    try:
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                break
            seen_frames += 1

            _synchronize_cuda()
            started = time.perf_counter()
            if mode == "predict":
                results = model.predict(frame, **infer_kwargs)
            elif mode == "track":
                results = model.track(frame, persist=True, tracker=tracker_name, **infer_kwargs)
            else:
                raise ValueError(f"Unsupported mode: {mode}")
            _synchronize_cuda()
            elapsed_ms = (time.perf_counter() - started) * 1000.0

            if seen_frames <= warmup_frames:
                continue

            timed_frames += 1
            frame_times_ms.append(elapsed_ms)
            frame_boxes, frame_tracked_boxes = _collect_frame_stats(results[0])
            total_boxes += frame_boxes
            total_tracked_boxes += frame_tracked_boxes

            if max_frames is not None and timed_frames >= max_frames:
                break
    finally:
        capture.release()

    if not frame_times_ms:
        raise RuntimeError(f"{video_path.name} with {model_name} produced no timed frames.")

    average_ms = statistics.fmean(frame_times_ms)
    return {
        "video": video_path.name,
        "source_path": str(video_path),
        "mode": mode,
        "model": model_name,
        "frame_count": timed_frames,
        "warmup_frames": warmup_frames,
        "source_width": frame_width,
        "source_height": frame_height,
        "reported_source_fps": reported_fps,
        "detector_max_side": detector_max_side,
        "detector_imgsz": list(detector_imgsz) if detector_imgsz is not None else None,
        "confidence": confidence,
        "detector_iou": detector_iou,
        "tracker": tracker_name if mode == "track" else None,
        "half": half,
        "average_ms": average_ms,
        "p50_ms": _percentile(frame_times_ms, 50.0),
        "p95_ms": _percentile(frame_times_ms, 95.0),
        "pipeline_fps": (1000.0 / average_ms) if average_ms > 0 else None,
        "average_boxes": (float(total_boxes) / float(timed_frames)) if timed_frames else 0.0,
        "average_tracked_boxes": (float(total_tracked_boxes) / float(timed_frames)) if timed_frames else 0.0,
    }


def print_summary(results: list[dict[str, Any]]) -> None:
    header = (
        f"{'Video':24} {'Mode':>7} {'Model':>12} {'FPS':>8} "
        f"{'Avg ms':>9} {'P95 ms':>9} {'Boxes':>8} {'Tracks':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in results:
        print(
            f"{row['video'][:24]:24} "
            f"{row['mode']:>7} "
            f"{row['model'][:12]:>12} "
            f"{_format_float(row['pipeline_fps']):>8} "
            f"{_format_float(row['average_ms']):>9} "
            f"{_format_float(row['p95_ms']):>9} "
            f"{_format_float(row['average_boxes']):>8} "
            f"{_format_float(row['average_tracked_boxes']):>8}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the raw Ultralytics detector/tracker path on local videos, "
            "without SmartCampus identity or render stages."
        )
    )
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--video", type=Path, action="append", help="Video to benchmark. Can be passed multiple times.")
    parser.add_argument("--model", action="append", help="Model filename/path. Can be passed multiple times.")
    parser.add_argument("--mode", choices=("predict", "track"), nargs="+", default=["predict", "track"])
    parser.add_argument("--max-frames", type=int, default=300, help="Timed frames per case after warmup.")
    parser.add_argument("--warmup-frames", type=int, default=30, help="Untimed warmup frames per case.")
    parser.add_argument("--half", action="store_true", help="Run Ultralytics inference with half=True.")
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    args = parser.parse_args()

    config_payload = _load_config_payload(args.config)
    videos = args.video or _default_videos()
    models = _resolve_models(config_payload, args.model)
    confidence = float(config_payload.get("model", {}).get("person_confidence") or 0.25)
    detector_iou = config_payload.get("model", {}).get("detector_iou")
    detector_max_side = config_payload.get("model", {}).get("detector_max_side")
    tracker_name = str(config_payload.get("model", {}).get("tracker") or "bytetrack.yaml")

    results: list[dict[str, Any]] = []
    for video_path in videos:
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        for mode in args.mode:
            for model_name in models:
                print(f"Running {video_path.name} | {mode} | {model_name} ...")
                results.append(
                    run_case(
                        video_path=video_path,
                        model_name=model_name,
                        mode=mode,
                        confidence=confidence,
                        detector_iou=float(detector_iou) if detector_iou is not None else None,
                        detector_max_side=int(detector_max_side) if detector_max_side is not None else None,
                        tracker_name=tracker_name,
                        half=bool(args.half),
                        warmup_frames=args.warmup_frames,
                        max_frames=args.max_frames,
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
