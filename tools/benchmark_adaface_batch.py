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
from smartcampus.liveness import AntiSpoofModel  # noqa: E402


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


def _collect_face_candidates(embedder: AdaFaceEmbedder, images: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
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
        candidates.append(
            {
                "image": str(image_path),
                "frame": frame,
                "aligned": np.array(det.aligned, copy=True),
                "pad_bbox": tuple(int(value) for value in det.pad_bbox),
            }
        )
    return candidates, {"images": len(images), "face_candidates": len(candidates), "rejections": dict(sorted(rejections.items()))}


def _cycle_batch(items: list[Any], start: int, batch_size: int) -> list[Any]:
    return [items[(start + offset) % len(items)] for offset in range(batch_size)]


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


def _pad_scores_sequential(model: AntiSpoofModel, candidates: list[dict[str, Any]]) -> list[float | None]:
    return [
        model.score(candidate["frame"], candidate["pad_bbox"], track_id=index)
        for index, candidate in enumerate(candidates)
    ]


def _pad_scores_batched(model: AntiSpoofModel, candidates: list[dict[str, Any]]) -> list[float | None]:
    tensors: list[np.ndarray] = []
    valid_indices: list[int] = []
    for index, candidate in enumerate(candidates):
        crop = model._adapter.crop(  # noqa: SLF001
            candidate["frame"],
            candidate["pad_bbox"],
            model._expand,  # noqa: SLF001
        )
        if crop is None or crop.size == 0:
            continue
        tensors.append(model._adapter.preprocess(crop, model._size)[0])  # noqa: SLF001
        valid_indices.append(index)
    scores: list[float | None] = [None] * len(candidates)
    if not tensors:
        return scores
    batch = np.stack(tensors, axis=0).astype(np.float32)
    raw_out = model._session.run(None, {model._input_name: batch})  # noqa: SLF001
    raw = np.asarray(raw_out[0])
    if raw.shape[0] != len(valid_indices):
        raw = raw.reshape(len(valid_indices), -1)
    for index, row in zip(valid_indices, raw, strict=True):
        scores[index] = model._adapter.interpret(np.asarray(row).flatten())  # noqa: SLF001
    return scores


def _bench_pad_modes(
    *,
    model: AntiSpoofModel,
    candidates: list[dict[str, Any]],
    batch_sizes: list[int],
    iterations: int,
    warmup: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        if batch_size <= 0:
            continue
        for index in range(warmup):
            batch = _cycle_batch(candidates, index * batch_size, batch_size)
            _pad_scores_sequential(model, batch)
            _pad_scores_batched(model, batch)

        sequential_times: list[float] = []
        batched_times: list[float] = []
        for index in range(iterations):
            batch = _cycle_batch(candidates, index * batch_size, batch_size)

            started = time.perf_counter()
            _pad_scores_sequential(model, batch)
            sequential_times.append((time.perf_counter() - started) * 1000.0)

            started = time.perf_counter()
            _pad_scores_batched(model, batch)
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
            }
        )
    return rows


def _bench_combined_modes(
    *,
    embedder: AdaFaceEmbedder,
    pad_model: AntiSpoofModel,
    candidates: list[dict[str, Any]],
    batch_sizes: list[int],
    iterations: int,
    warmup: int,
    live_threshold: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        if batch_size <= 0:
            continue
        for index in range(warmup):
            batch = _cycle_batch(candidates, index * batch_size, batch_size)
            _run_combined_strategy(embedder, pad_model, batch, live_threshold, "current")
            _run_combined_strategy(embedder, pad_model, batch, live_threshold, "pad_batch")
            _run_combined_strategy(embedder, pad_model, batch, live_threshold, "speculative_all")

        strategy_times: dict[str, list[float]] = {"current": [], "pad_batch": [], "speculative_all": []}
        live_counts: dict[str, list[int]] = {key: [] for key in strategy_times}
        for index in range(iterations):
            batch = _cycle_batch(candidates, index * batch_size, batch_size)
            for strategy in strategy_times:
                _synchronize_cuda()
                started = time.perf_counter()
                live_count = _run_combined_strategy(embedder, pad_model, batch, live_threshold, strategy)
                _synchronize_cuda()
                strategy_times[strategy].append((time.perf_counter() - started) * 1000.0)
                live_counts[strategy].append(live_count)

        for strategy, values in strategy_times.items():
            mean_ms = statistics.fmean(values)
            rows.append(
                {
                    "batch_size": batch_size,
                    "strategy": strategy,
                    "iterations": iterations,
                    "latency": _summary(values),
                    "per_candidate_ms": round(mean_ms / float(batch_size), 3),
                    "average_embedded_faces": round(float(statistics.fmean(live_counts[strategy])), 2),
                }
            )
    return rows


def _run_combined_strategy(
    embedder: AdaFaceEmbedder,
    pad_model: AntiSpoofModel,
    batch: list[dict[str, Any]],
    live_threshold: float,
    strategy: str,
) -> int:
    if strategy == "current":
        scores = _pad_scores_sequential(pad_model, batch)
        live = [
            candidate["aligned"]
            for candidate, score in zip(batch, scores, strict=True)
            if score is not None and score >= live_threshold
        ]
        if live:
            embedder._encode_batch(live)
        return len(live)
    if strategy == "pad_batch":
        scores = _pad_scores_batched(pad_model, batch)
        live = [
            candidate["aligned"]
            for candidate, score in zip(batch, scores, strict=True)
            if score is not None and score >= live_threshold
        ]
        if live:
            embedder._encode_batch(live)
        return len(live)
    if strategy == "speculative_all":
        scores = _pad_scores_batched(pad_model, batch)
        embedder._encode_batch([candidate["aligned"] for candidate in batch])
        return sum(1 for score in scores if score is not None and score >= live_threshold)
    raise ValueError(f"Unknown combined strategy: {strategy}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark AdaFace sequential vs batched embedding on local face crops.")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.json")
    parser.add_argument("--image", type=Path, action="append", help="Image fixture to use. Can be passed multiple times.")
    parser.add_argument("--image-limit", type=int, default=24)
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument(
        "--pad-providers",
        default=None,
        help="Comma-separated ONNX Runtime providers for PAD, e.g. CPUExecutionProvider",
    )
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    if args.pad_providers:
        config.liveness.antispoof_providers = tuple(
            chunk.strip() for chunk in args.pad_providers.split(",") if chunk.strip()
        )
    embedder = AdaFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        model_path=config.model.adaface_model_path,
        face_config=config.face,
    )
    pad_model = AntiSpoofModel(config.liveness)
    pad_model._debug = False  # noqa: SLF001 - benchmark model cost, not debug crop I/O
    images = args.image or _default_images(args.image_limit)
    candidates, collection = _collect_face_candidates(embedder, images)
    crops = [candidate["aligned"] for candidate in candidates]
    batch_sizes = [int(chunk.strip()) for chunk in args.batch_sizes.split(",") if chunk.strip()]
    adaface_rows = _bench_encode_modes(
        embedder=embedder,
        crops=crops,
        batch_sizes=batch_sizes,
        iterations=args.iterations,
        warmup=args.warmup,
    )
    pad_rows = _bench_pad_modes(
        model=pad_model,
        candidates=candidates,
        batch_sizes=batch_sizes,
        iterations=args.iterations,
        warmup=args.warmup,
    )
    combined_rows = _bench_combined_modes(
        embedder=embedder,
        pad_model=pad_model,
        candidates=candidates,
        batch_sizes=batch_sizes,
        iterations=args.iterations,
        warmup=args.warmup,
        live_threshold=float(config.liveness.antispoof_threshold),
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
        "adaface_embedding": adaface_rows,
        "pad_antispoof": pad_rows,
        "combined_downstream": combined_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
