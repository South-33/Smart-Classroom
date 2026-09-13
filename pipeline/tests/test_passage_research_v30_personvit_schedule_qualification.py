from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest

from pipeline.validation.experiments.passage_research.v30_personvit_schedule_qualification import (
    qualify,
)


def _write(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sources(tmp_path: Path) -> tuple[Path, Path, Path]:
    runtime = tmp_path / "v30_runtime.py"
    runtime.write_text("runtime scheduler\n", encoding="utf-8")
    probe = tmp_path / "probe.py"
    probe.write_text("development probe\n", encoding="utf-8")
    engine = tmp_path / "engine.py"
    engine.write_text(
        "runtime.embedding_schedule_decision(\n"
        "runtime.record_embedding_batch(\n"
        "runtime.max_embed_batch\n"
        "personvit.embed_crops(\n",
        encoding="utf-8",
    )
    return runtime, probe, engine


def _design(maximum_batch: int = 2) -> dict[str, object]:
    return {
        "candidate_id": "v30_endpoint_demand_personvit_schedule_v1",
        "production_deploy_allowed": False,
        "schedule": {
            "bootstrap_new_raw_track_once": True,
            "hot_predicate": "V30PassageRuntime.appearance_relevant",
            "hot_refresh_ms": 100.0,
            "hot_hold_ms": 400.0,
            "cold_refresh_ms": 10000.0,
            "maximum_batch": maximum_batch,
        },
        "frozen_inputs": {
            "personvit_model_sha256": "model",
            "production_config": {"sha256": "config"},
        },
    }


def _replay(runtime_sha: str, probe_sha: str) -> dict[str, object]:
    common_score = {
        "truth_crossings": 6,
        "true_positive": 5,
        "false_events": 0,
        "wrong_direction_events": 0,
        "negative_target_false_events": 0,
    }
    return {
        "schema_version": 1,
        "probe_id": "v30_compute_schedule_probe_sep04_development_only",
        "acceptance_eligible": False,
        "inputs": {
            "model": {"sha256": "model"},
            "config": {"sha256": "config"},
            "implementation": {
                "runtime_source": {"sha256": runtime_sha},
                "probe_source": {"sha256": probe_sha},
                "runtime_schedule_contract": {
                    "schedule_id": "endpoint_demand_v1",
                    "hot_refresh_ms": 100.0,
                    "hot_hold_ms": 400.0,
                    "cold_refresh_ms": 10000.0,
                    "maximum_batch": 2,
                },
            },
        },
        "results": [
            {
                "schedule": {"name": "production_baseline", "maximum_batch": 2},
                "compute": {
                    "selected": 4,
                    "batch_calls": 3,
                    "batch_size_1": 2,
                    "batch_size_2": 1,
                },
                "unit_count": 2,
                "semantic_event_units": 2,
                "semantic_mismatches": [],
                "score": common_score,
            },
            {
                "schedule": {
                    "name": "hot_endpoint_any_cold_10000ms_hold_400ms",
                    "hot_gate": "endpoint_any",
                    "cold_refresh_ms": 10000.0,
                    "hot_hold_ms": 400.0,
                    "frozen_hot_refresh_ms": 100.0,
                    "bootstrap_new_tracks": True,
                    "maximum_batch": 2,
                },
                "compute": {
                    "selected": 2,
                    "batch_calls": 1,
                    "batch_size_1": 0,
                    "batch_size_2": 1,
                },
                "unit_count": 2,
                "semantic_event_units": 2,
                "semantic_mismatches": [],
                "score": common_score,
            },
        ],
    }


def _benchmark() -> dict[str, object]:
    return {
        "schema_version": 2,
        "benchmark_id": "personvit_jetson_benchmark_v2_production_tensorrt",
        "model": {"sha256": "model"},
        "production_config": {"sha256": "config"},
        "engine_service": {
            "active_before": True,
            "active_after": True,
            "nrestarts_delta": 0,
        },
        "runner": {"runtime_name": "tensorrt-fp16/test"},
        "engine_artifact": {"sha256": "engine"},
        "batches": {
            "1": {
                "crop_ms": {"mean": 1.0},
                "tensorrt_stream_ms": {"mean": 5.0},
                "crop_plus_embed_wall_ms": {"mean": 6.0},
            },
            "2": {
                "crop_ms": {"mean": 2.0},
                "tensorrt_stream_ms": {"mean": 7.0},
                "crop_plus_embed_wall_ms": {"mean": 9.0},
            },
        },
    }


def test_qualify_binds_replay_histogram_to_measured_batch_costs(tmp_path: Path) -> None:
    runtime, probe, engine = _sources(tmp_path)
    replay = _write(tmp_path / "replay.json", _replay(_sha256(runtime), _sha256(probe)))
    benchmark = _write(tmp_path / "benchmark.json", _benchmark())
    design = _write(tmp_path / "design.json", _design())

    result = qualify(
        replay,
        benchmark,
        design_path=design,
        runtime_source_path=runtime,
        engine_source_path=engine,
        probe_source_path=probe,
    )

    assert result["production_deploy_allowed"] is False
    assert result["replay_guard"]["semantic_event_units_equal_to_baseline"] == 2
    assert result["work"]["selected_crop_reduction_fraction"] == 0.5
    assert result["work"]["batch_call_reduction_fraction"] == pytest.approx(2 / 3)
    assert result["hardware_weighted_replay"]["crop_plus_embed_wall_mean_ms"] == {
        "baseline_total_ms": 21.0,
        "candidate_total_ms": 9.0,
        "reduction_fraction": pytest.approx(4 / 7),
    }


def test_qualify_rejects_semantic_mismatch(tmp_path: Path) -> None:
    runtime, probe, engine = _sources(tmp_path)
    replay_payload = _replay(_sha256(runtime), _sha256(probe))
    candidate = replay_payload["results"][1]
    candidate["semantic_event_units"] = 1
    replay = _write(tmp_path / "replay.json", replay_payload)
    benchmark = _write(tmp_path / "benchmark.json", _benchmark())
    design = _write(tmp_path / "design.json", _design())

    with pytest.raises(RuntimeError, match="semantic parity"):
        qualify(
            replay,
            benchmark,
            design_path=design,
            runtime_source_path=runtime,
            engine_source_path=engine,
            probe_source_path=probe,
        )


def test_qualify_rejects_replay_from_different_runtime_source(tmp_path: Path) -> None:
    runtime, probe, engine = _sources(tmp_path)
    replay = _write(tmp_path / "replay.json", _replay("stale-runtime", _sha256(probe)))
    benchmark = _write(tmp_path / "benchmark.json", _benchmark())
    design = _write(tmp_path / "design.json", _design())

    with pytest.raises(RuntimeError, match="current V30 runtime scheduler source"):
        qualify(
            replay,
            benchmark,
            design_path=design,
            runtime_source_path=runtime,
            engine_source_path=engine,
            probe_source_path=probe,
        )
