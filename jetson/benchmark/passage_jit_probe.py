from __future__ import annotations

import json
import statistics
import time

import torch

from pipeline.production.config import PRODUCTION_CONFIG_PATH, load_production_config
import pipeline.passage.scene_crossing as passage


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[int((len(ordered) - 1) * q)]


def main() -> None:
    torch.set_num_threads(1)
    config = load_production_config(PRODUCTION_CONFIG_PATH)
    model, metadata, digest = passage.load_scene_crossing_checkpoint(config.passage.model_path)

    original_optimize = torch.jit.optimize_for_inference
    torch.jit.optimize_for_inference = lambda kernel: kernel
    try:
        baseline_state = model.new_step_state()
    finally:
        torch.jit.optimize_for_inference = original_optimize
    optimized_state = model.new_step_state()

    generator = torch.Generator().manual_seed(20261012)
    rows = 96
    people = torch.randn(
        rows, 2, passage.MAX_PEOPLE, passage.PERSON_DIM,
        generator=generator, dtype=torch.float32,
    )
    masks = torch.rand(rows, 2, passage.MAX_PEOPLE, generator=generator) > 0.25
    camera = torch.rand(rows, 2, passage.CAMERA_META_DIM, generator=generator)

    baseline_ms: list[float] = []
    optimized_ms: list[float] = []
    exact = True
    max_abs_delta = 0.0
    baseline_outputs = []
    optimized_outputs = []
    with torch.inference_mode():
        for step in range(1400):
            row = step % rows
            args = (people[row], masks[row], camera[row])
            timestamp_ms = float(step * 50)

            started = time.process_time_ns()
            baseline = model.forward_step(
                *args, baseline_state, timestamp_ms=timestamp_ms
            )
            baseline_elapsed = (time.process_time_ns() - started) / 1_000_000.0

            started = time.process_time_ns()
            optimized = model.forward_step(
                *args, optimized_state, timestamp_ms=timestamp_ms
            )
            optimized_elapsed = (time.process_time_ns() - started) / 1_000_000.0

            if step >= 200:
                baseline_ms.append(baseline_elapsed)
                optimized_ms.append(optimized_elapsed)
            if not torch.equal(baseline, optimized):
                exact = False
                max_abs_delta = max(
                    max_abs_delta,
                    float((baseline - optimized).abs().max().item()),
                )
            if step >= 1390:
                baseline_outputs.append(baseline.detach().clone())
                optimized_outputs.append(optimized.detach().clone())

    assert len(baseline_ms) == len(optimized_ms) == 1200
    summary = {
        "model_sha256": digest,
        "checkpoint_version": metadata.get("checkpoint_version"),
        "exact_outputs": exact,
        "max_abs_delta": max_abs_delta,
        "tail_exact": torch.equal(
            torch.stack(baseline_outputs), torch.stack(optimized_outputs)
        ),
        "baseline": {
            "mean_ms": statistics.mean(baseline_ms),
            "median_ms": statistics.median(baseline_ms),
            "p95_ms": percentile(baseline_ms, 0.95),
        },
        "optimized": {
            "mean_ms": statistics.mean(optimized_ms),
            "median_ms": statistics.median(optimized_ms),
            "p95_ms": percentile(optimized_ms, 0.95),
        },
    }
    summary["mean_saving_percent"] = 100.0 * (
        1.0 - summary["optimized"]["mean_ms"] / summary["baseline"]["mean_ms"]
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
