from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "tools" / "benchmark_active_full_pipeline.py"
SPEC = importlib.util.spec_from_file_location("benchmark_active_full_pipeline", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


def test_timing_reservoir_is_bounded_and_reproducible() -> None:
    first = BENCHMARK._ReservoirSamples(8, seed=17)
    second = BENCHMARK._ReservoirSamples(8, seed=17)

    for value in range(10_000):
        first.append(float(value))
        second.append(float(value))

    assert first.seen == 10_000
    assert len(first) == 8
    assert first.values == second.values


def test_timing_reservoir_summary_uses_retained_samples() -> None:
    samples = BENCHMARK._ReservoirSamples(4, seed=3)
    for value in (1.0, 2.0, 3.0, 4.0, 5.0):
        samples.append(value)

    summary = BENCHMARK._summary(samples)

    assert summary["mean_ms"] is not None
    assert 1.0 <= summary["p50_ms"] <= 5.0
    assert 1.0 <= summary["p95_ms"] <= 5.0
