"""Measure AdaFace batch scaling without running a second production owner.

The caller must stop ``smartcampus-engine.service`` before invoking this tool.
Each invocation measures one batch size in a fresh process so CUDA allocator
peaks are not contaminated by earlier sizes. Distinct aligned detections from
one replay are batched when available, with repetition only if the clip has
fewer detections than the requested batch; this is a throughput/memory probe,
not a recognition-quality dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time

try:
    import resource
except ImportError:  # pragma: no cover - the probe normally runs on Linux Jetson
    resource = None

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "pipeline" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from smartcampus.runtime_env import configure_inference_process_environment  # noqa: E402

configure_inference_process_environment()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from smartcampus.backends.adaface_embedder import (  # noqa: E402
    ADAFACE_MAX_BATCH_ENV,
    AdaFaceEmbedder,
)
from smartcampus.config import load_config  # noqa: E402


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile / 100.0)
    return float(ordered[max(0, min(len(ordered) - 1, index))])


def _summary(values: list[float]) -> dict[str, float | None]:
    return {
        "count": len(values),
        "p50_ms": _percentile(values, 50.0),
        "p95_ms": _percentile(values, 95.0),
        "mean_ms": statistics.fmean(values) if values else None,
    }


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float32).reshape(-1)
    second = np.asarray(second, dtype=np.float32).reshape(-1)
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    return (
        0.0
        if denominator <= 1e-9
        else float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))
    )


def _find_aligned_detections(
    embedder: AdaFaceEmbedder,
    video: Path,
    limit: int,
):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {video}")
    try:
        frame_index = 0
        detections = []
        frame_indices = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % 2:
                continue
            detection, _rejection = embedder.detect_best(frame)
            if detection is not None:
                detections.append(detection)
                frame_indices.append(frame_index)
                if len(detections) >= limit:
                    return detections, frame_indices, frame.shape[:2]
    finally:
        capture.release()
    if detections:
        return detections, frame_indices, frame.shape[:2]
    raise RuntimeError(f"No usable SCRFD face candidate found in {video}")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark one AdaFace embedding batch size.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=40)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict[str, object]:
    batch_size = max(1, int(args.batch_size))
    iterations = max(1, int(args.iterations))
    warmup = max(0, int(args.warmup))
    # Must be set before AdaFaceEmbedder chooses its Jetson chunk limit and
    # warms the matching CUDA input buffer.
    import os

    os.environ[ADAFACE_MAX_BATCH_ENV] = str(batch_size)
    config = load_config(args.config)
    embedder = AdaFaceEmbedder(
        det_size=config.model.face_det_size,
        providers=config.model.face_providers,
        model_path=config.model.adaface_model_path,
        engine_path=config.model.adaface_engine_path,
        face_config=config.face,
    )
    try:
        distinct_detections, frame_indices, frame_shape = _find_aligned_detections(
            embedder,
            args.video,
            batch_size,
        )
        detections = [
            distinct_detections[index % len(distinct_detections)]
            for index in range(batch_size)
        ]
        for _ in range(warmup):
            embedder.embed_detections_batch(detections)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        distinct_references = [
            observation.embedding
            for observation in embedder.embed_detections_batch(distinct_detections)
        ]
        references = [
            distinct_references[index % len(distinct_references)]
            for index in range(batch_size)
        ]
        timings: list[float] = []
        max_abs_diffs: list[float] = []
        cosines: list[float] = []
        for _ in range(iterations):
            started = time.perf_counter()
            observations = embedder.embed_detections_batch(detections)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            timings.append(elapsed_ms)
            for observation, reference in zip(observations, references, strict=True):
                max_abs_diffs.append(
                    float(np.max(np.abs(observation.embedding - reference)))
                )
                cosines.append(_cosine(observation.embedding, reference))

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            cuda_memory = {
                "allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 3),
                "reserved_mib": round(torch.cuda.memory_reserved() / 2**20, 3),
                "max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 3),
                "max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 3),
            }
        else:
            cuda_memory = None

        return {
            "video": str(args.video),
            "config": str(args.config),
            "batch_size": batch_size,
            "warmup": warmup,
            "iterations": iterations,
            "candidate_frame_indices": frame_indices,
            "distinct_detection_count": len(distinct_detections),
            "candidate_frame_shape": list(frame_shape),
            "max_embedding_batch_size": embedder.max_embedding_batch_size,
            "embedding_runtime": embedder.embedding_runtime,
            "batch_ms": _summary(timings),
            "per_face_ms": _summary([value / batch_size for value in timings]),
            "embedding_max_abs_diff": {
                "max": max(max_abs_diffs) if max_abs_diffs else None,
                "p95": _percentile(max_abs_diffs, 95.0),
            },
            "embedding_cosine_to_batch1_reference": {
                "min": min(cosines) if cosines else None,
                "p05": _percentile(cosines, 5.0),
                "mean": statistics.fmean(cosines) if cosines else None,
            },
            "cuda_memory": cuda_memory,
            "process_max_rss_mib": (
                round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 3)
                if resource is not None
                else None
            ),
            "limitations": [
                "Distinct detections from one replay clip are batched when available; this does not measure multi-person recognition accuracy.",
                "Each batch size must be run in a fresh process for an uncontaminated allocator peak.",
            ],
        }
    finally:
        embedder.close()


def main() -> None:
    args = _arguments()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
