"""Bind V30 PersonViT scheduler replay savings to measured Jetson batch costs.

This is a compute qualification, not detector acceptance.  It consumes only a
spent-development scheduling replay plus an isolated benchmark of the exact
production TensorRT PersonViT runner.  It never reads prospective media or live
passage output and therefore cannot tune or reinterpret the active V30 cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


EXPECTED_PROBE_ID = "v30_compute_schedule_probe_sep04_development_only"
EXPECTED_BENCHMARK_ID = "personvit_jetson_benchmark_v2_production_tensorrt"
EXPECTED_BASELINE = "production_baseline"
EXPECTED_CANDIDATE = "hot_endpoint_any_cold_10000ms_hold_400ms"
EXPECTED_DESIGN_ID = "v30_endpoint_demand_personvit_schedule_v1"

_HERE = Path(__file__).resolve().parent
_PIPELINE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DESIGN = _HERE / "frozen" / "v30_endpoint_demand_personvit_schedule_v1.json"
DEFAULT_RUNTIME_SOURCE = _PIPELINE_ROOT / "src" / "smartcampus" / "passage" / "v30_runtime.py"
DEFAULT_ENGINE_SOURCE = _PIPELINE_ROOT / "src" / "smartcampus" / "runtime" / "engine.py"
DEFAULT_PROBE_SOURCE = _HERE / "v30_compute_schedule_probe.py"


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"JSON root must be an object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _schedule_result(report: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    matches = [
        row
        for row in report.get("results") or []
        if isinstance(row, Mapping)
        and isinstance(row.get("schedule"), Mapping)
        and str(row["schedule"].get("name") or "") == name
    ]
    if len(matches) != 1:
        raise RuntimeError(f"replay report must contain exactly one {name!r} schedule")
    return matches[0]


def _batch_histogram(row: Mapping[str, Any], maximum_batch: int) -> dict[int, int]:
    compute = row.get("compute")
    if not isinstance(compute, Mapping):
        raise RuntimeError("schedule replay row is missing compute counters")
    histogram = {
        batch_size: int(compute.get(f"batch_size_{batch_size}") or 0)
        for batch_size in range(1, maximum_batch + 1)
    }
    calls = int(compute.get("batch_calls") or 0)
    if sum(histogram.values()) != calls:
        raise RuntimeError(
            f"schedule batch histogram sums to {sum(histogram.values())}, expected {calls} calls"
        )
    images = sum(batch_size * count for batch_size, count in histogram.items())
    selected = int(compute.get("selected") or 0)
    if images != selected:
        raise RuntimeError(
            f"schedule batch histogram represents {images} images, expected {selected} selected crops"
        )
    return histogram


def _benchmark_costs(
    benchmark: Mapping[str, Any], maximum_batch: int
) -> dict[int, dict[str, float]]:
    batches = benchmark.get("batches")
    if not isinstance(batches, Mapping):
        raise RuntimeError("Jetson benchmark is missing batch measurements")
    result: dict[int, dict[str, float]] = {}
    for batch_size in range(1, maximum_batch + 1):
        row = batches.get(str(batch_size))
        if not isinstance(row, Mapping):
            raise RuntimeError(f"Jetson benchmark is missing batch {batch_size}")
        costs: dict[str, float] = {}
        for source_name, output_name in (
            ("crop_ms", "crop_mean_ms"),
            ("tensorrt_stream_ms", "tensorrt_stream_mean_ms"),
            ("crop_plus_embed_wall_ms", "crop_plus_embed_wall_mean_ms"),
        ):
            metric = row.get(source_name)
            if not isinstance(metric, Mapping) or not isinstance(metric.get("mean"), (int, float)):
                raise RuntimeError(
                    f"Jetson benchmark batch {batch_size} is missing {source_name}.mean"
                )
            costs[output_name] = float(metric["mean"])
        result[batch_size] = costs
    return result


def _weighted_cost(
    histogram: Mapping[int, int], costs: Mapping[int, Mapping[str, float]], metric: str
) -> float:
    return sum(int(count) * float(costs[batch_size][metric]) for batch_size, count in histogram.items())


def _reduction(before: float, after: float) -> float:
    if before <= 0.0:
        raise RuntimeError("cannot compute reduction from non-positive baseline")
    return 1.0 - (after / before)


def _source_hash_from_replay(implementation: Mapping[str, Any], key: str) -> str:
    row = implementation.get(key)
    if not isinstance(row, Mapping) or not str(row.get("sha256") or ""):
        raise RuntimeError(f"replay is missing {key} source binding")
    return str(row["sha256"])


def _verify_design_schedule(
    design: Mapping[str, Any],
    candidate_schedule: Mapping[str, Any],
    runtime_contract: Mapping[str, Any],
) -> dict[str, Any]:
    if str(design.get("candidate_id") or "") != EXPECTED_DESIGN_ID:
        raise RuntimeError("unexpected frozen PersonViT scheduler design")
    if bool(design.get("production_deploy_allowed")):
        raise RuntimeError("frozen scheduler design must remain deployment-ineligible")
    schedule = design.get("schedule")
    if not isinstance(schedule, Mapping):
        raise RuntimeError("frozen scheduler design has no schedule")
    if str(candidate_schedule.get("hot_gate") or "") != "endpoint_any":
        raise RuntimeError("replay candidate does not use the frozen endpoint-demand hot gate")
    if "appearance_relevant" not in str(schedule.get("hot_predicate") or ""):
        raise RuntimeError("frozen scheduler design does not name the shared appearance predicate")

    comparisons = {
        "bootstrap_new_raw_track_once": (
            bool(schedule.get("bootstrap_new_raw_track_once")),
            bool(candidate_schedule.get("bootstrap_new_tracks")),
        ),
        "hot_refresh_ms": (
            float(schedule.get("hot_refresh_ms") or 0.0),
            float(candidate_schedule.get("frozen_hot_refresh_ms") or 0.0),
        ),
        "hot_hold_ms": (
            float(schedule.get("hot_hold_ms") or 0.0),
            float(candidate_schedule.get("hot_hold_ms") or 0.0),
        ),
        "cold_refresh_ms": (
            float(schedule.get("cold_refresh_ms") or 0.0),
            float(candidate_schedule.get("cold_refresh_ms") or 0.0),
        ),
        "maximum_batch": (
            int(schedule.get("maximum_batch") or 0),
            int(candidate_schedule.get("maximum_batch") or 0),
        ),
    }
    mismatches = {
        key: {"design": expected, "replay": actual}
        for key, (expected, actual) in comparisons.items()
        if expected != actual
    }
    if mismatches:
        raise RuntimeError(f"replay candidate differs from frozen scheduler design: {mismatches}")

    runtime_expected = {
        "schedule_id": "endpoint_demand_v1",
        "hot_refresh_ms": float(schedule["hot_refresh_ms"]),
        "hot_hold_ms": float(schedule["hot_hold_ms"]),
        "cold_refresh_ms": float(schedule["cold_refresh_ms"]),
        "maximum_batch": int(schedule["maximum_batch"]),
    }
    runtime_actual = {key: runtime_contract.get(key) for key in runtime_expected}
    if runtime_actual != runtime_expected:
        raise RuntimeError(
            f"runtime schedule contract differs from frozen design: expected={runtime_expected}, actual={runtime_actual}"
        )
    return runtime_expected


def _verify_engine_integration(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    required = (
        "embedding_schedule_decision(",
        "record_embedding_batch(",
        "runtime.max_embed_batch",
        "personvit.embed_crops(",
    )
    missing = [token for token in required if token not in text]
    if missing:
        raise RuntimeError(
            "production engine does not contain the shared PersonViT scheduler integration: "
            + ", ".join(missing)
        )


def qualify(
    replay_path: Path,
    benchmark_path: Path,
    *,
    design_path: Path = DEFAULT_DESIGN,
    runtime_source_path: Path = DEFAULT_RUNTIME_SOURCE,
    engine_source_path: Path = DEFAULT_ENGINE_SOURCE,
    probe_source_path: Path = DEFAULT_PROBE_SOURCE,
    output_path: Path | None = None,
    prospective_policy_path: Path | None = None,
) -> dict[str, Any]:
    replay = _read_json(replay_path)
    benchmark = _read_json(benchmark_path)
    design = _read_json(design_path)
    if str(replay.get("probe_id") or "") != EXPECTED_PROBE_ID:
        raise RuntimeError("unexpected V30 compute replay probe")
    if bool(replay.get("acceptance_eligible")):
        raise RuntimeError("compute replay must remain development-only and acceptance-ineligible")
    if str(benchmark.get("benchmark_id") or "") != EXPECTED_BENCHMARK_ID:
        raise RuntimeError("unexpected PersonViT Jetson benchmark")

    replay_inputs = replay.get("inputs")
    replay_inputs = replay_inputs if isinstance(replay_inputs, Mapping) else {}
    replay_model = replay_inputs.get("model")
    replay_model = replay_model if isinstance(replay_model, Mapping) else {}
    replay_config = replay_inputs.get("config")
    replay_config = replay_config if isinstance(replay_config, Mapping) else {}
    benchmark_model = benchmark.get("model")
    benchmark_model = benchmark_model if isinstance(benchmark_model, Mapping) else {}
    benchmark_config = benchmark.get("production_config")
    benchmark_config = benchmark_config if isinstance(benchmark_config, Mapping) else {}
    model_sha = str(replay_model.get("sha256") or "")
    config_sha = str(replay_config.get("sha256") or "")
    if not model_sha or model_sha != str(benchmark_model.get("sha256") or ""):
        raise RuntimeError("replay and Jetson benchmark PersonViT model hashes differ")
    if not config_sha or config_sha != str(benchmark_config.get("sha256") or ""):
        raise RuntimeError("replay and Jetson benchmark production config hashes differ")

    implementation = replay_inputs.get("implementation")
    if not isinstance(implementation, Mapping):
        raise RuntimeError("replay has no exact scheduler implementation binding")
    runtime_sha = _sha256(runtime_source_path)
    probe_sha = _sha256(probe_source_path)
    if _source_hash_from_replay(implementation, "runtime_source") != runtime_sha:
        raise RuntimeError("replay did not execute the current V30 runtime scheduler source")
    if _source_hash_from_replay(implementation, "probe_source") != probe_sha:
        raise RuntimeError("replay was not generated by the current scheduler probe source")
    runtime_contract = implementation.get("runtime_schedule_contract")
    if not isinstance(runtime_contract, Mapping):
        raise RuntimeError("replay is missing the instantiated runtime schedule contract")
    _verify_engine_integration(engine_source_path)

    service = benchmark.get("engine_service")
    service = service if isinstance(service, Mapping) else {}
    if service.get("active_before") is not True or service.get("active_after") is not True:
        raise RuntimeError("Jetson engine service was not active before and after benchmark")
    if int(service.get("nrestarts_delta") or 0) != 0:
        raise RuntimeError("Jetson engine restart count changed during benchmark")

    baseline = _schedule_result(replay, EXPECTED_BASELINE)
    candidate = _schedule_result(replay, EXPECTED_CANDIDATE)
    baseline_schedule = baseline.get("schedule")
    candidate_schedule = candidate.get("schedule")
    if not isinstance(baseline_schedule, Mapping) or not isinstance(candidate_schedule, Mapping):
        raise RuntimeError("replay schedules are malformed")
    maximum_batch = int(candidate_schedule.get("maximum_batch") or 0)
    if maximum_batch <= 0 or int(baseline_schedule.get("maximum_batch") or 0) != maximum_batch:
        raise RuntimeError("baseline and candidate maximum PersonViT batch do not match")
    schedule_contract = _verify_design_schedule(design, candidate_schedule, runtime_contract)

    design_inputs = design.get("frozen_inputs")
    design_inputs = design_inputs if isinstance(design_inputs, Mapping) else {}
    design_model_sha = str(design_inputs.get("personvit_model_sha256") or "")
    design_config = design_inputs.get("production_config")
    design_config = design_config if isinstance(design_config, Mapping) else {}
    if design_model_sha != model_sha:
        raise RuntimeError("frozen scheduler design and replay use different PersonViT models")
    if str(design_config.get("sha256") or "") != config_sha:
        raise RuntimeError("frozen scheduler design and replay use different production configs")

    unit_count = int(candidate.get("unit_count") or 0)
    if unit_count <= 0 or int(candidate.get("semantic_event_units") or 0) != unit_count:
        raise RuntimeError("candidate does not have full event-semantic parity on the replay corpus")
    if list(candidate.get("semantic_mismatches") or []):
        raise RuntimeError("candidate replay contains semantic mismatches")
    baseline_score = baseline.get("score")
    candidate_score = candidate.get("score")
    if not isinstance(baseline_score, Mapping) or not isinstance(candidate_score, Mapping):
        raise RuntimeError("replay score payload is missing")
    semantic_score_keys = (
        "truth_crossings",
        "true_positive",
        "false_events",
        "wrong_direction_events",
        "negative_target_false_events",
    )
    score_differences = {
        key: {"baseline": baseline_score.get(key), "candidate": candidate_score.get(key)}
        for key in semantic_score_keys
        if baseline_score.get(key) != candidate_score.get(key)
    }
    if score_differences:
        raise RuntimeError(f"candidate replay score differs from baseline: {score_differences}")

    baseline_histogram = _batch_histogram(baseline, maximum_batch)
    candidate_histogram = _batch_histogram(candidate, maximum_batch)
    costs = _benchmark_costs(benchmark, maximum_batch)
    metric_names = (
        "crop_mean_ms",
        "tensorrt_stream_mean_ms",
        "crop_plus_embed_wall_mean_ms",
    )
    weighted: dict[str, Any] = {}
    for metric in metric_names:
        before = _weighted_cost(baseline_histogram, costs, metric)
        after = _weighted_cost(candidate_histogram, costs, metric)
        weighted[metric] = {
            "baseline_total_ms": round(before, 3),
            "candidate_total_ms": round(after, 3),
            "reduction_fraction": round(_reduction(before, after), 9),
        }

    baseline_compute = baseline["compute"]
    candidate_compute = candidate["compute"]
    selected_reduction = _reduction(
        float(baseline_compute["selected"]), float(candidate_compute["selected"])
    )
    call_reduction = _reduction(
        float(baseline_compute["batch_calls"]), float(candidate_compute["batch_calls"])
    )

    policy_ref: dict[str, Any] | None = None
    if prospective_policy_path is not None:
        policy = _read_json(prospective_policy_path)
        rule = policy.get("inclusion_rule")
        if not isinstance(rule, Mapping) or not bool(rule.get("include_every_later_completed_audit")):
            raise RuntimeError("prospective policy does not define an active all-later-audits cohort")
        policy_ref = {
            "path": str(prospective_policy_path),
            "sha256": _sha256(prospective_policy_path),
            "boundary": (policy.get("prospective_boundary") or {}).get("last_pre_policy_session_id"),
        }

    result = {
        "schema_version": 1,
        "qualification_id": "v30_endpoint_demand_personvit_schedule_jetson_weighted_v1",
        "evidence_class": "spent-development replay plus isolated production-runner Jetson compute qualification",
        "acceptance_eligible": False,
        "detector_semantics_changed": False,
        "production_deploy_allowed": False,
        "production_deploy_blocker": (
            "preserve the active prospective V30 evidence boundary; deploy only after an explicit clean "
            "post-cohort runtime boundary and then run integrated live hardware validation"
        ),
        "inputs": {
            "frozen_design": {"path": str(design_path), "sha256": _sha256(design_path)},
            "replay": {"path": str(replay_path), "sha256": _sha256(replay_path)},
            "jetson_benchmark": {"path": str(benchmark_path), "sha256": _sha256(benchmark_path)},
            "prospective_policy": policy_ref,
            "personvit_model_sha256": model_sha,
            "production_config_sha256": config_sha,
        },
        "implementation_binding": {
            "runtime_source": {"path": str(runtime_source_path), "sha256": runtime_sha},
            "engine_source": {"path": str(engine_source_path), "sha256": _sha256(engine_source_path)},
            "probe_source": {"path": str(probe_source_path), "sha256": probe_sha},
            "runtime_schedule_contract": schedule_contract,
            "engine_shared_scheduler_static_guard": True,
            "integrated_live_runtime_still_required": True,
        },
        "replay_guard": {
            "dataset": "spent Sep-4 development recordings only",
            "unit_count": unit_count,
            "semantic_event_units_equal_to_baseline": int(candidate.get("semantic_event_units") or 0),
            "semantic_mismatch_count": len(candidate.get("semantic_mismatches") or []),
            "truth_crossings": int(candidate_score.get("truth_crossings") or 0),
            "true_positive": int(candidate_score.get("true_positive") or 0),
            "false_events": int(candidate_score.get("false_events") or 0),
        },
        "work": {
            "baseline": {
                "selected_crops": int(baseline_compute["selected"]),
                "batch_calls": int(baseline_compute["batch_calls"]),
                "batch_histogram": {str(k): v for k, v in baseline_histogram.items()},
            },
            "candidate": {
                "selected_crops": int(candidate_compute["selected"]),
                "batch_calls": int(candidate_compute["batch_calls"]),
                "batch_histogram": {str(k): v for k, v in candidate_histogram.items()},
            },
            "selected_crop_reduction_fraction": round(selected_reduction, 9),
            "batch_call_reduction_fraction": round(call_reduction, 9),
        },
        "jetson_runner": {
            "runtime_name": ((benchmark.get("runner") or {}).get("runtime_name")),
            "engine_artifact": benchmark.get("engine_artifact"),
            "engine_service": dict(service),
            "batch_costs_mean_ms": {
                str(batch_size): values for batch_size, values in costs.items()
            },
        },
        "hardware_weighted_replay": weighted,
        "decision": (
            "endpoint-demand scheduling is compute-qualified for a future post-cohort integrated Jetson run; "
            "it is not detector acceptance and is not authorized for mid-cohort production deployment"
        ),
        "next_gate": (
            "after an explicit prospective evidence boundary, deploy the exact shared scheduler and compare "
            "integrated live PersonViT work rate, passage latency, engine health, and event semantics"
        ),
    }
    if output_path is not None:
        if output_path.exists():
            raise RuntimeError(f"refusing to rewrite qualification artifact: {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--jetson-benchmark", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--runtime-source", type=Path, default=DEFAULT_RUNTIME_SOURCE)
    parser.add_argument("--engine-source", type=Path, default=DEFAULT_ENGINE_SOURCE)
    parser.add_argument("--probe-source", type=Path, default=DEFAULT_PROBE_SOURCE)
    parser.add_argument("--prospective-policy", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = qualify(
        args.replay,
        args.jetson_benchmark,
        design_path=args.design,
        runtime_source_path=args.runtime_source,
        engine_source_path=args.engine_source,
        probe_source_path=args.probe_source,
        output_path=args.output,
        prospective_policy_path=args.prospective_policy,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
