from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace


MODULE_PATH = Path(__file__).parents[1] / "pipeline" / "evaluation" / "replay.py"
ADAFACE_BATCH_PATH = MODULE_PATH.with_name("adaface_batch_sizes.py")
SPEC = importlib.util.spec_from_file_location("benchmark_active_full_pipeline", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


def test_replay_applies_production_thread_limits_before_model_imports() -> None:
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        assert os.environ[variable] == "1"


def test_runtime_metadata_hashes_the_canonical_production_modules() -> None:
    metadata = BENCHMARK._runtime_metadata(
        SimpleNamespace(config=MODULE_PATH),
        SimpleNamespace(model=SimpleNamespace(adaface_model_path=MODULE_PATH)),
        SimpleNamespace(backend_id="test-backend"),
    )

    assert metadata["production_adapter_source_sha256"] is not None
    assert metadata["shared_execution_module_sha256"] is not None


def test_production_replay_uses_the_exact_deployed_face_path() -> None:
    production_config = SimpleNamespace(
        recognition=SimpleNamespace(face_path_mode="pose")
    )

    assert BENCHMARK._resolve_face_path("production", production_config) == "pose"
    assert BENCHMARK._resolve_face_path("hybrid", production_config) == "hybrid"


def test_replay_face_attempt_budget_allows_explicit_override() -> None:
    production_config = SimpleNamespace(
        recognition=SimpleNamespace(max_face_attempts_per_batch=1)
    )

    assert BENCHMARK._resolve_face_attempt_budget(0, production_config) == 1
    assert BENCHMARK._resolve_face_attempt_budget(4, production_config) == 4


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


def test_cpu_utilization_is_derived_from_counter_deltas() -> None:
    previous = {"cpu0": (100, 0, 100, 700, 100)}
    current = {"cpu0": (150, 0, 150, 750, 100)}

    assert BENCHMARK._cpu_utilization(previous, current) == {"cpu0": 66.67}


def test_telemetry_summary_keeps_unavailable_values_null() -> None:
    summary = BENCHMARK._telemetry_summary(
        [
            {
                "memory": {"memory_available_bytes": 2 * 1024**3, "process_rss_bytes": None},
                "thermal": {"gpu_temp_c": None, "cpu_temp_c": 50.0, "oc3_count": 7},
                "clocks": {"gpu_clock_hz": None, "emc_clock_hz": 1_600_000_000},
                "gpu_utilization_pct": None,
                "cpu": {
                    "utilization_pct_by_core": {"cpu0": 25.0},
                    "process_cpu_pct": None,
                },
            }
        ]
    )

    assert summary["memory_available_mib"]["p50"] == 2048.0
    assert summary["process_rss_mib"]["p50"] is None
    assert summary["gpu_utilization_pct"]["p50"] is None
    assert summary["cpu_utilization_pct_by_core"]["cpu0"]["p50"] == 25.0
    assert summary["oc3_start"] == 7
    assert summary["oc3_end"] == 7


def test_pair_record_face_batch_size_uses_shared_prepared_candidates() -> None:
    source = MODULE_PATH.read_text(encoding="utf-8")

    assert '"face_batch_size": sum(len(item.candidates) for item in prepared)' in source
    assert "len(all_candidates)" not in source


def test_adaface_batch_probe_uses_the_configured_production_runtime() -> None:
    source = ADAFACE_BATCH_PATH.read_text(encoding="utf-8")

    assert "engine_path=config.model.adaface_engine_path" in source
    assert '"embedding_runtime": embedder.embedding_runtime' in source
