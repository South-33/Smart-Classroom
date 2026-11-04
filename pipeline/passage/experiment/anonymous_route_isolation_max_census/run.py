"""Test anonymous per-route isolation/max as a frozen-P065 exit readout.

This is a synthetic-only information gate. Camera-local tracker IDs are used
only to route already-built runtime person tokens. Each inside route is replayed
alone through frozen P065 while the outside view and non-person metadata remain
unchanged. Exit logits are max-merged with baseline; entry logits, thresholds,
prominence and settlement are unchanged. No actor identity, learned selector,
cross-camera identity, threshold search, or reviewed-real value is used.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.burst_residual_complete_route_owner_census import run as route_owner
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
ISOLATION_RESULT = ROOT / "pipeline/passage/benchmark/receipts/close-actor-isolation-census-v1-20261104.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/anonymous-route-isolation-max-census-v1-smoke-20261104.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/anonymous-route-isolation-max-census-v1-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/anonymous-route-isolation-max-census-v1-20261104.json"

TECHNICAL_SEED = 2026119820
SCIENTIFIC_SEED = 2026119830
SOURCE_COUNTS = {
    "multi_crossing": 72,
    "continuous_stream": 24,
    "local_multiplicity": 72,
    "handoff_robustness": 8,
    "dense_crowd": 64,
    "tangential_edge_transfer": 16,
}
SMOKE_COUNTS = {
    "multi_crossing": 12,
    "continuous_stream": 4,
    "local_multiplicity": 12,
    "handoff_robustness": 4,
    "dense_crowd": 8,
    "tangential_edge_transfer": 4,
}
PROTOCOL = {
    "technical_seed": TECHNICAL_SEED,
    "scientific_seed": SCIENTIFIC_SEED,
    "source_counts": SOURCE_COUNTS,
    "source_fps": [15.0, 20.0, 30.0],
    "route_role": "inside",
    "merge_direction": "exit",
    "merge_operation": "elementwise_logit_max_with_baseline",
    "entry_logits": "baseline_exact",
    "decoder": "installed_P065_thresholds_prominence_and_settlement",
}
GATE = {
    "worlds_min": 120,
    "overall_tp_gain_min": 4,
    "overall_fp_delta_max": 0,
    "overall_fn_delta_max": -4,
    "duplicate_delta_max": 0,
    "wrong_direction_delta_max": 0,
    "multi_tp_gain_min": 3,
    "dense_error_delta_max": 0,
    "continuous_error_delta_max": 0,
    "local_error_delta_max": 0,
    "handoff_error_delta_max": 0,
    "tangential_error_delta_max": 0,
    "route_count_p95_max": 16,
}


def _isolated(example: training.SceneCrossingExample, world: route_owner.RoutedWorld, route: int) -> training.SceneCrossingExample:
    inside = live.CAMERA_ROLES.index("inside")
    mask = example.people_mask.clone()
    keep = world.routes[:, inside] == int(route)
    mask[:, inside] &= keep
    people = example.people.clone()
    people[:, inside] = torch.where(
        mask[:, inside].unsqueeze(-1),
        people[:, inside],
        torch.zeros_like(people[:, inside]),
    )
    return replace(example, people=people, people_mask=mask)


def _exit_events(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[Any]:
    return training._events_for_logits(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )


@torch.inference_mode()
def _candidate_logits(
    model: live.SceneCrossingDirectionalModel,
    example: training.SceneCrossingExample,
    world: route_owner.RoutedWorld,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    baseline = training._logits_for_examples(model, [example], device=torch.device("cpu"))[0]
    inside = live.CAMERA_ROLES.index("inside")
    values = world.routes[:, inside]
    routes = sorted(int(value) for value in torch.unique(values[values >= 0]).tolist())
    candidate = baseline.clone()
    variants = [_isolated(example, world, route) for route in routes]
    if variants:
        isolated_logits = training._logits_for_examples(model, variants, device=torch.device("cpu"))
        for logits in isolated_logits:
            candidate[:, 1, :] = torch.maximum(candidate[:, 1, :], logits[:, 1, :])
    if not torch.equal(candidate[:, 0, :], baseline[:, 0, :]):
        raise AssertionError("route isolation changed entry logits")
    if bool((candidate[:, 1, :] + 1e-12 < baseline[:, 1, :]).any()):
        raise AssertionError("route isolation decreased an exit logit")
    return baseline, candidate, len(routes)


def _slim(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "confusion": dict(report["confusion"]),
        "duplicates": int(report["duplicates"]),
        "wrong_direction": int(report["wrong_direction"]),
        "precision": float(report["precision"]),
        "recall": float(report["recall"]),
        "observable_recall": float(report["observable_recall"]),
        "f1": float(report["f1"]),
        "by_family": {key: dict(value) for key, value in report["by_family"].items()},
    }


def _quantile(values: Sequence[int], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(int(value) for value in values)
    index = int(round((len(ordered) - 1) * float(fraction)))
    return float(ordered[max(0, min(index, len(ordered) - 1))])


def _run_population(*, seed: int, counts: Mapping[str, int], prove_feature_parity: bool) -> dict[str, Any]:
    model, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != sha256_file(SOURCE):
        raise RuntimeError("loaded P065 hash changed")
    thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    items, patterns = route_owner._selected_items(seed=seed, counts=counts)

    baseline_events: list[Any] = []
    candidate_events: list[Any] = []
    truths: list[Any] = []
    observable: set[Any] = set()
    family_by_stream: dict[str, str] = {}
    route_counts: list[int] = []
    for index, item in enumerate(items):
        world = route_owner._routed_world_for_item(item, prove_feature_parity=prove_feature_parity and index == 0)
        example = route_owner._example(world)
        base_logits, candidate_logits, route_count = _candidate_logits(model, example, world)
        baseline_events.extend(
            _exit_events(example, base_logits, thresholds=thresholds, peak_prominence=prominence)
        )
        candidate_events.extend(
            _exit_events(example, candidate_logits, thresholds=thresholds, peak_prominence=prominence)
        )
        truths.extend(example.truth_events)
        observable.update(example.observable_event_keys)
        family_by_stream[example.world_id] = example.family
        route_counts.append(route_count)

    baseline = training._score_settled_events(
        baseline_events,
        truth_events=truths,
        observable_event_keys=observable,
        family_by_stream=family_by_stream,
    )
    candidate = training._score_settled_events(
        candidate_events,
        truth_events=truths,
        observable_event_keys=observable,
        family_by_stream=family_by_stream,
    )
    return {
        "worlds": len(items),
        "patterns": patterns,
        "route_counts": {
            "median": _quantile(route_counts, 0.5),
            "p95": _quantile(route_counts, 0.95),
            "max": max(route_counts) if route_counts else 0,
        },
        "baseline": _slim(baseline),
        "candidate": _slim(candidate),
    }


def _family_error(report: Mapping[str, Any], family: str) -> int:
    row = report["by_family"].get(family, {})
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


def _gate(result: Mapping[str, Any]) -> dict[str, Any]:
    baseline = result["baseline"]
    candidate = result["candidate"]
    bc = baseline["confusion"]
    cc = candidate["confusion"]
    multi_base = baseline["by_family"].get("multi_crossing", {})
    multi_candidate = candidate["by_family"].get("multi_crossing", {})
    checks = {
        "worlds": int(result["worlds"]) >= int(GATE["worlds_min"]),
        "overall_tp_gain": int(cc["tp"]) - int(bc["tp"]) >= int(GATE["overall_tp_gain_min"]),
        "overall_fp": int(cc["fp"]) - int(bc["fp"]) <= int(GATE["overall_fp_delta_max"]),
        "overall_fn": int(cc["fn"]) - int(bc["fn"]) <= int(GATE["overall_fn_delta_max"]),
        "duplicates": int(candidate["duplicates"]) - int(baseline["duplicates"]) <= int(GATE["duplicate_delta_max"]),
        "wrong_direction": int(candidate["wrong_direction"]) - int(baseline["wrong_direction"]) <= int(GATE["wrong_direction_delta_max"]),
        "multi_tp_gain": int(multi_candidate.get("tp", 0)) - int(multi_base.get("tp", 0)) >= int(GATE["multi_tp_gain_min"]),
        "dense_error": _family_error(candidate, "dense_crowd") - _family_error(baseline, "dense_crowd") <= int(GATE["dense_error_delta_max"]),
        "continuous_error": _family_error(candidate, "continuous_stream") - _family_error(baseline, "continuous_stream") <= int(GATE["continuous_error_delta_max"]),
        "local_error": _family_error(candidate, "local_multiplicity") - _family_error(baseline, "local_multiplicity") <= int(GATE["local_error_delta_max"]),
        "handoff_error": _family_error(candidate, "handoff_robustness") - _family_error(baseline, "handoff_robustness") <= int(GATE["handoff_error_delta_max"]),
        "tangential_error": _family_error(candidate, "tangential_edge_transfer") - _family_error(baseline, "tangential_edge_transfer") <= int(GATE["tangential_error_delta_max"]),
        "route_count_p95": float(result["route_counts"]["p95"] or 0.0) <= float(GATE["route_count_p95_max"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "route_owner_helper_sha256": sha256_file(Path(route_owner.__file__)),
        "training_source_sha256": sha256_file(ROOT / "pipeline/passage/training/train.py"),
        "source_p065_sha256": sha256_file(SOURCE),
        "actor_isolation_result_sha256": sha256_file(ISOLATION_RESULT),
    }


def _antecedents() -> dict[str, Any]:
    isolation = json.loads(ISOLATION_RESULT.read_text(encoding="utf-8"))
    if isolation.get("decision") != "inconclusive_population":
        raise RuntimeError("actor-isolation diagnosis changed")
    return {
        "actor_isolation_decision": isolation["decision"],
        "actor_isolation_missed_inside_support": int(isolation["summary"]["overall"]["missed_inside_support"]),
        "actor_isolation_inside_recovered": int(isolation["summary"]["overall"]["inside_isolation_recovered_misses"]),
    }


def _freeze_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "passage_anonymous_route_isolation_max_census_v1_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_anonymous_route_isolation_dev",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": (
            "Can frozen P065 recover close/multiple exits by evaluating each camera-local "
            "inside route anonymously in isolation and max-merging only exit logits, while "
            "preserving broad precision, duplicates and direction behavior?"
        ),
        "protocol": PROTOCOL,
        "gate": GATE,
        "antecedents": _antecedents(),
        "bindings": _bindings(),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "interpretation": (
            "Deterministic synthetic information gate only. Passing authorizes an identical "
            "separately frozen fresh synthetic holdout; failing closes route-isolation max "
            "without threshold, route-window, family-count or post-filter tuning."
        ),
    }


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="anonymous-route-isolation-max-smoke"):
        result = _run_population(seed=TECHNICAL_SEED, counts=SMOKE_COUNTS, prove_feature_parity=True)
    require_stable_source_binding(owners, scored_runtime_only=True)
    payload = {
        "schema_version": 1,
        "kind": "passage_anonymous_route_isolation_max_census_v1_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "feature_parity": True,
        "result": result,
        "bindings": _bindings(),
        "owner_sources": owners,
        "pass": int(result["worlds"]) > 0,
        "policy": "Technical mechanics only; acceptance is not decided from this smoke.",
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(FREEZE)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = json.loads(json.dumps(_freeze_payload()))
    for key in ("protocol", "gate", "antecedents", "bindings", "owner_sources"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"anonymous route-isolation freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if not smoke.get("pass") or smoke.get("bindings") != expected["bindings"] or smoke.get("owner_sources") != expected["owner_sources"]:
        raise RuntimeError("anonymous route-isolation smoke is not bound")
    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="anonymous-route-isolation-max-census"):
        result = _run_population(seed=SCIENTIFIC_SEED, counts=SOURCE_COUNTS, prove_feature_parity=False)
    require_stable_source_binding(owners, scored_runtime_only=True)
    gate = _gate(result)
    payload = {
        "schema_version": 1,
        "kind": "passage_anonymous_route_isolation_max_census_v1",
        "date": "2026-11-04",
        "decision": "route_isolation_max_dev_pass" if gate["pass"] else "route_isolation_max_dev_reject",
        "seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "gate": gate,
        "result": result,
        "bindings": _bindings(),
        "owner_sources": owners,
        "policy": (
            "Frozen synthetic development gate. Numeric tracker IDs are routing keys only. "
            "No learning, threshold search, post-filter, holdout, reviewed-real selection, "
            "or production change."
        ),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.technical_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(json.dumps({"decision": result["decision"], "gate": result["gate"], "result": result["result"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
