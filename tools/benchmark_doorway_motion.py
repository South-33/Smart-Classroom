from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from smartcampus.doorway_motion import OnnxMotionClassifier  # noqa: E402
from smartcampus.entry_classifier import load_samples_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure production-style single-track doorway ONNX latency."
    )
    parser.add_argument(
        "--outside-model",
        type=Path,
        default=PROJECT_ROOT / "data" / "models" / "doorway_motion_outside_v1.onnx",
    )
    parser.add_argument(
        "--inside-model",
        type=Path,
        default=PROJECT_ROOT / "data" / "models" / "doorway_motion_inside_v1.onnx",
    )
    parser.add_argument(
        "--outside-samples",
        type=Path,
        default=PROJECT_ROOT / "output" / "doorway_motion_v1" / "hall_facing" / "validation.jsonl",
    )
    parser.add_argument(
        "--inside-samples",
        type=Path,
        default=PROJECT_ROOT / "output" / "doorway_motion_v1" / "inside_facing" / "validation.jsonl",
    )
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _measure(
    classifier: OnnxMotionClassifier,
    samples: list[dict],
    *,
    iterations: int,
    warmup: int,
) -> dict[str, float | int | str]:
    if not samples:
        raise ValueError(f"no samples supplied for {classifier.role}")
    for index in range(max(0, warmup)):
        classifier.predict(samples[index % len(samples)])
    durations_ms: list[float] = []
    for index in range(iterations):
        started = time.perf_counter()
        classifier.predict(samples[index % len(samples)])
        durations_ms.append((time.perf_counter() - started) * 1000.0)
    values = np.asarray(durations_ms, dtype=np.float64)
    return {
        "role": classifier.role,
        "iterations": iterations,
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "model_size_bytes": classifier.model_path.stat().st_size,
    }


def main() -> None:
    args = parse_args()
    if args.iterations <= 0:
        raise ValueError("iterations must be positive")
    outside = _measure(
        OnnxMotionClassifier(args.outside_model),
        load_samples_jsonl(args.outside_samples),
        iterations=args.iterations,
        warmup=args.warmup,
    )
    inside = _measure(
        OnnxMotionClassifier(args.inside_model),
        load_samples_jsonl(args.inside_samples),
        iterations=args.iterations,
        warmup=args.warmup,
    )
    report = {
        "provider": "CPUExecutionProvider",
        "runtime_pattern": "single completed track window",
        "outside": outside,
        "inside": inside,
        "combined_model_size_bytes": int(
            outside["model_size_bytes"] + inside["model_size_bytes"]
        ),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
