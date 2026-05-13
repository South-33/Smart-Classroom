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


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smartcampus.backends.adaface_embedder import AdaFaceEmbedder  # noqa: E402
from smartcampus.config import load_config  # noqa: E402


DEFAULT_RESULTS_PATH = ROOT_DIR / "output" / "adaface_batch_benchmark.json"
DEFAULT_SOURCE_DIR = ROOT_DIR / "Liveness test"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _synchronize_cuda() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean_ms": None, "median_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int(round((len(ordered) - 1) * 0.95)))
    return {
        "mean_ms": round(float(statistics.fmean(values)), 3),
        "median_ms": round(float(statistics.median(values)), 3),
        "p95_ms": round(float(ordered[p95_index]), 3),
        "min_ms": round(float(ordered[0]), 3),
        "max_ms": round(float(ordered[-1]), 3),
    }


def _default_images(limit: int) -> list[Path]:
    paths = sorted(path for path in DEFAULT_SOURCE_DIR.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"No image fixtures found in {DEFAULT_SOURCE_DIR}")
    return paths[:limit]


def _collect_aligned_crops(embedder: AdaFaceEmbedder, images: list[Path]) -> tuple[list[np.ndarray], dict[str, Any]]:
    aligned: list[np.ndarray] = []
    rejections: dict[str, int] = {}
    for image_path in images:
        frame = cv2.imread(str(image_path))
        if frame is None:
            rejections["unreadable"] = rejections.get("unreadable", 0) + 1
            continue
        det, rejection = embedder.detect_best(frame)
        if det is None:
            reason = rejection or "unknown"
            rejections[reason] = rejections.get(reason, 0) + 1
            continue
        aligned.append(np.array(det.aligned, copy=True))
    return aligned, {"images": len(images), "aligned_crops": len(aligned), "rejections": dict(sorted(rejections.items()))}


def _cycle_batch(crops: list[np.ndarray], start: int, batch_size: int) -> list[np.ndarray]:
    return [crops[(start + offset) % len(crops)] for offset in range(batch_size)]


def _bench_encode_modes(
    *,
    embedder: AdaFaceEmbedder,
    crops: list[np.ndarray],
    batch_sizes: list[int],
    iterations: int,
    warmup: int,
) -> list[dict[str, Any]]:
    if not crops:
        raise RuntimeError("No aligned AdaFace crops were collected")

    rows: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        if batch_size <= 0:
            continue
        for index in range(warmup):
            batch = _cycle_batch(crops, index * batch_size, batch_size)
            for crop in batch:
                embedder._encode(crop)
            embedder._encode_batch(batch)
        _synchronize_cuda()

        sequential_times: list[float] = []
        batched_times: list[float] = []
        for index in range(iterations):
            batch = _cycle_batch(crops, index * batch_size, batch_size)

            _synchronize_cuda()
            started = time.perf_counter()
            for crop in batch:
                embedder._encode(crop)
            _synchronize_cuda()
            sequential_times.append((time.perf_counter() - started) * 1000.0)

            _synchronize_cuda()
            started = time.perf_counter()
            embedder._encode_batch(batch)
            _synchronize_cuda()
            batched_times.append((time.perf_counter() - started) * 1000.0)

        seq_mean = statistics.fmean(sequential_times)
        batch_mean = statistics.fmean(batched_times)
        rows.append(
            {
                "batch_size": batch_size,
                "iterations": iterations,
                "sequential": _summary(sequential_times),
                "batched": _summary(batched_times),
                "sequential_per_face_ms": round(seq_mean / float(batch_size), 3),
                "batched_per_face_ms": round(batch_mean / float(batch_size), 3),
                "batch_speedup": round(seq_mean / batch_mean, 3) if batch_mean > 0 else None,
                "per_face_speedup": round((seq_mean / float(batch_size)) / (batch_mean / float(batch_size)), 3)
                if batch_mean > 0 else None,
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark AdaFace sequential vs batched embedding on local face crops.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--image", type=Path, action="append", help="Image fixture to use. Can be passed multiple times.")
    parser.add_argument("--image-limit", type=int, default=24)
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    embedder = AdaFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        model_path=config.model.adaface_model_path,
        face_config=config.face,
    )
    images = args.image or _default_images(args.image_limit)
    crops, collection = _collect_aligned_crops(embedder, images)
    batch_sizes = [int(chunk.strip()) for chunk in args.batch_sizes.split(",") if chunk.strip()]
    rows = _bench_encode_modes(
        embedder=embedder,
        crops=crops,
        batch_sizes=batch_sizes,
        iterations=args.iterations,
        warmup=args.warmup,
    )
    provider_info = None
    try:
        provider_info = embedder.detector.models["detection"].session.get_providers()
    except Exception:
        provider_info = None
    payload = {
        "source_images": [str(path) for path in images],
        "collection": collection,
        "device": str(embedder.device),
        "detector_providers": provider_info,
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
