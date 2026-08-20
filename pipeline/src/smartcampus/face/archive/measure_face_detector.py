"""Archived standalone face-detector measurement script."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[5]
SRC_DIR = ROOT_DIR / "pipeline" / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.face.adaface_embedder import AdaFaceEmbedder  # noqa: E402
from smartcampus.config import FaceConfig, default_app_config, load_config  # noqa: E402
from smartcampus.cameras.camera_capture import normalize_camera_frame, open_video_capture  # noqa: E402


DEFAULT_RESULTS_PATH = ROOT_DIR / "output" / "face_detector_benchmark.json"


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean_ms": None, "median_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int(round((len(ordered) - 1) * 0.95)))
    return {
        "mean_ms": round(float(statistics.fmean(values)), 2),
        "median_ms": round(float(statistics.median(values)), 2),
        "p95_ms": round(float(ordered[p95_index]), 2),
        "min_ms": round(float(ordered[0]), 2),
        "max_ms": round(float(ordered[-1]), 2),
    }


def _parse_sizes(raw: str) -> list[tuple[int, int]]:
    sizes: list[tuple[int, int]] = []
    for chunk in raw.split(","):
        value = chunk.strip().lower()
        if not value:
            continue
        if "x" in value:
            width_text, height_text = value.split("x", 1)
            sizes.append((int(width_text), int(height_text)))
        else:
            size = int(value)
            sizes.append((size, size))
    if not sizes:
        raise ValueError("At least one detector size is required")
    return sizes


def _load_frames(args: argparse.Namespace, camera_cfg) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    if args.image:
        for image_path in args.image:
            frame = cv2.imread(str(image_path))
            if frame is None:
                raise RuntimeError(f"Unable to read image: {image_path}")
            frames.append(frame)
        return frames

    source: int | str
    if args.video is not None:
        source = str(args.video)
    elif args.camera is not None:
        source = int(args.camera)
    else:
        raise RuntimeError("Provide --camera, --video, or --image")

    capture, _negotiation = open_video_capture(source, camera_cfg) if isinstance(source, int) else (cv2.VideoCapture(source), None)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open source: {source}")
    try:
        read_count = 0
        while len(frames) < args.frames:
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                break
            read_count += 1
            if read_count <= args.warmup_reads:
                continue
            if args.frame_stride > 1 and (read_count - args.warmup_reads - 1) % args.frame_stride != 0:
                continue
            if isinstance(source, int):
                frame = normalize_camera_frame(frame, camera_cfg)
            frames.append(frame)
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"No frames captured from source: {source}")
    return frames


def _person_crop(frame: np.ndarray, crop: str) -> np.ndarray:
    height, width = frame.shape[:2]
    if crop == "full":
        return frame
    if crop == "center":
        x1 = int(round(width * 0.2))
        x2 = int(round(width * 0.8))
        y1 = int(round(height * 0.05))
        y2 = int(round(height * 0.95))
    elif crop == "lower-center":
        x1 = int(round(width * 0.2))
        x2 = int(round(width * 0.8))
        y1 = int(round(height * 0.2))
        y2 = height
    else:
        raise ValueError(f"Unknown crop mode: {crop}")
    return frame[y1:y2, x1:x2]


def _benchmark_size(
    *,
    frames: list[np.ndarray],
    size: tuple[int, int],
    providers: tuple[str, ...],
    model_path: str | None,
    face_config: FaceConfig,
    crop_mode: str,
) -> dict[str, Any]:
    embedder = AdaFaceEmbedder(
        det_size=size,
        providers=providers,
        model_path=model_path,
        face_config=face_config,
    )
    provider_info = None
    try:
        provider_info = embedder.detector.models["detection"].session.get_providers()
    except Exception:
        provider_info = None

    times_ms: list[float] = []
    successes = 0
    rejections: dict[str, int] = {}
    face_sizes: list[int] = []
    confidences: list[float] = []

    for frame in frames:
        crop = _person_crop(frame, crop_mode)
        started = time.perf_counter()
        det, rejection = embedder.detect_best(crop)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        times_ms.append(elapsed_ms)
        if det is None:
            reason = rejection or "unknown"
            rejections[reason] = rejections.get(reason, 0) + 1
            continue
        successes += 1
        x1, y1, x2, y2 = det.bbox
        face_sizes.append(min(max(0, x2 - x1), max(0, y2 - y1)))
        confidences.append(float(det.confidence))

    return {
        "det_size": list(size),
        "providers": provider_info,
        "frames": len(frames),
        "successes": successes,
        "success_rate": round(successes / max(1, len(frames)), 3),
        "rejections": dict(sorted(rejections.items())),
        "latency": _summary(times_ms),
        "face_size_median": None if not face_sizes else round(float(statistics.median(face_sizes)), 1),
        "confidence_median": None if not confidences else round(float(statistics.median(confidences)), 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark SCRFD face detection latency and yield across detector sizes.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", type=int)
    source.add_argument("--video", type=Path)
    source.add_argument("--image", type=Path, nargs="+")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--sizes", default="320,416,512,640")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--warmup-reads", type=int, default=10)
    parser.add_argument("--frame-stride", type=int, default=3)
    parser.add_argument("--crop", choices=("full", "center", "lower-center"), default="full")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config) if args.config else default_app_config()
    frames = _load_frames(args, config.camera)
    sizes = _parse_sizes(args.sizes)
    results = [
        _benchmark_size(
            frames=frames,
            size=size,
            providers=config.model.face_providers,
            model_path=config.model.adaface_model_path,
            face_config=config.face,
            crop_mode=args.crop,
        )
        for size in sizes
    ]
    payload = {
        "source": (
            f"camera:{args.camera}" if args.camera is not None
            else str(args.video) if args.video is not None
            else [str(path) for path in args.image]
        ),
        "crop": args.crop,
        "frames": len(frames),
        "results": results,
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
