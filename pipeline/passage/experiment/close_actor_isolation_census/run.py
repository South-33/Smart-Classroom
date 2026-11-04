"""Causal diagnosis of close-exit person-set competition in frozen P065.

This synthetic-only census does not train a model or emit candidate events. It
uses scorer actor identity only after the normal runtime feature stream and
camera-local routes exist. For each close observable exit, it removes other
runtime person tokens from one camera role (or both) and replays frozen P065.
The question is whether a P065-missed target becomes detectable when anonymous
person-set competition is removed. Numeric tracker IDs remain routing keys only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.burst_residual_complete_route_owner_census import run as route_owner
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
CLOSE_CENSUS = ROOT / "pipeline/passage/benchmark/receipts/close-family-projectable-p065-census-20261104.json"
JOINT_TRANSPORT = ROOT / "pipeline/passage/benchmark/receipts/burst-joint-transport-census-v3-20261104.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/close-actor-isolation-census-v1-freeze-20261104.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/close-actor-isolation-census-v1-smoke-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/close-actor-isolation-census-v1-20261104.json"

TECHNICAL_SEED = 2026119740
SCIENTIFIC_SEED = 2026119750
PROTOCOL = {
    "scientific_seed": SCIENTIFIC_SEED,
    "technical_seed": TECHNICAL_SEED,
    "source_counts": {
        "multi_crossing": 96,
        "continuous_stream": 0,
        "local_multiplicity": 120,
        "handoff_robustness": 0,
        "dense_crowd": 0,
        "tangential_edge_transfer": 0,
    },
    "source_fps": [15.0, 20.0, 30.0],
    "close_gap_ms": 750.0,
    "route_truth_support_ms": 1500.0,
}
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit",),
}
GATE = {
    "close_truths_min": 48,
    "baseline_missed_min": 12,
    "multi_missed_min": 8,
    "local_missed_min": 2,
    "matched_controls_min": 24,
    "missed_inside_support_min": 0.80,
    "matched_inside_support_min": 0.90,
    "strong_inside_recovery_min": 0.50,
    "strong_matched_retention_min": 0.90,
    "weak_inside_recovery_max": 0.20,
}


@dataclass(slots=True)
class ActorRoutedWorld:
    base: route_owner.RoutedWorld
    route_actor_ids_by_role: dict[str, dict[int, frozenset[str]]]


def _actor_ids(label: Mapping[str, Any]) -> set[str]:
    values = label.get("actor_ids")
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return {str(value) for value in values if value is not None}
    actor = label.get("actor_id")
    return set() if actor is None else {str(actor)}


def _world_for_item(item: Any, *, prove_feature_parity: bool = False) -> ActorRoutedWorld:
    build = training.samples_for_world(item, start_observe_seconds=1.0, retain_scorer_labels=True)
    if build.tape is None:
        raise RuntimeError("actor-isolation world did not retain runtime tape")
    collector = route_owner.RoutedCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("actor-isolation feature clock emitted no frames")
    if prove_feature_parity:
        reference = training._FeatureCollector()
        replay_runtime_tape(reference, build.tape, flush_ms=0.0)
        if len(reference.frames) != len(collector.frames):
            raise AssertionError("routing sidecar changed feature frame count")
        for left, right in zip(reference.frames, collector.frames, strict=True):
            if not torch.equal(left.people, right.people):
                raise AssertionError("routing sidecar changed person tensor")
            if not torch.equal(left.people_mask, right.people_mask):
                raise AssertionError("routing sidecar changed person mask")
            if not torch.equal(left.camera_meta, right.camera_meta):
                raise AssertionError("routing sidecar changed camera metadata")
    if len(build.scorer_labels) != len(build.tape.observations):
        raise RuntimeError("complete scorer ledger does not align with runtime tape")

    route_actor: dict[str, dict[int, set[str]]] = {
        role: defaultdict(set) for role in live.CAMERA_ROLES
    }
    for observation, label in zip(build.tape.observations, build.scorer_labels, strict=True):
        observation_key = (
            str(observation["slot_id"]),
            str(observation["camera_role"]),
            int(observation["local_track_id"]),
            int(observation["frame_index"]),
            float(observation["timestamp_ms"]),
        )
        label_key = (
            str(label["slot_id"]),
            str(label["camera_role"]),
            int(label["local_track_id"]),
            int(label["frame_index"]),
            float(label["timestamp_ms"]),
        )
        if observation_key != label_key:
            raise RuntimeError("complete scorer ledger key diverged from runtime tape")
        role = str(label["camera_role"])
        route = collector.route_labels.get((role, str(label["slot_id"]), int(label["local_track_id"])))
        if route is not None:
            route_actor[role][int(route)].update(_actor_ids(label))

    inside_actor_map = {
        route: frozenset(actors) for route, actors in route_actor["inside"].items()
    }
    base = route_owner.RoutedWorld(
        world_id=str(item.world.world_id),
        family=str(item.family),
        pattern=str(getattr(item.world, "pattern", "unknown")),
        timestamps_ms=torch.tensor(
            [float(frame.timestamp_ms) for frame in collector.frames], dtype=torch.float64
        ),
        people=torch.stack([frame.people for frame in collector.frames]),
        people_mask=torch.stack([frame.people_mask for frame in collector.frames]),
        camera_meta=torch.stack([frame.camera_meta for frame in collector.frames]),
        lifecycle_events=torch.stack(
            [
                frame.lifecycle_events
                if frame.lifecycle_events is not None
                else torch.zeros(live.LIFECYCLE_EVENT_DIM)
                for frame in collector.frames
            ]
        ),
        endpoint_edges=tuple(collector.endpoint_edges),
        truth_events=training._truth_events(item),
        observable_event_keys=frozenset(build.observable_event_keys),
        routes=torch.stack(collector.routes),
        route_actor_ids=inside_actor_map,
    )
    return ActorRoutedWorld(
        base=base,
        route_actor_ids_by_role={
            role: {route: frozenset(actors) for route, actors in role_map.items()}
            for role, role_map in route_actor.items()
        },
    )


def _selected_items(*, seed: int, counts: Mapping[str, int]) -> tuple[tuple[Any, ...], dict[str, int]]:
    items = build_curriculum(
        split="close-actor-isolation-census",
        counts=route_owner._counts(counts),
        base_seed=int(seed),
    )
    selected = []
    population = Counter()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        allowed = PATTERN_SELECTION.get(family)
        if allowed is None or pattern not in allowed:
            continue
        population[(family, pattern)] += 1
        selected.append(training._apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"]))
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(population.items())
    }


def _clean_target_routes(
    world: ActorRoutedWorld,
    *,
    role: str,
    actor: str,
    truth_ms: float,
) -> tuple[int, ...]:
    role_index = live.CAMERA_ROLES.index(role)
    support_ms = float(PROTOCOL["route_truth_support_ms"])
    time_mask = (
        (world.base.timestamps_ms >= truth_ms - support_ms - 1e-9)
        & (world.base.timestamps_ms <= truth_ms + support_ms + 1e-9)
    )
    routes = world.base.routes[time_mask, role_index]
    observed = {int(value) for value in torch.unique(routes[routes >= 0]).tolist()}
    actor_map = world.route_actor_ids_by_role[role]
    return tuple(
        sorted(
            route
            for route in observed
            if actor_map.get(route, frozenset()) == frozenset((actor,))
        )
    )


def _masked_example(
    example: training.SceneCrossingExample,
    world: ActorRoutedWorld,
    *,
    keep_routes_by_role: Mapping[str, Sequence[int]],
) -> training.SceneCrossingExample:
    people = example.people.clone()
    mask = example.people_mask.clone()
    for role, routes in keep_routes_by_role.items():
        role_index = live.CAMERA_ROLES.index(role)
        keep = torch.zeros_like(mask[:, role_index])
        for route in routes:
            keep |= world.base.routes[:, role_index] == int(route)
        mask[:, role_index] &= keep
        people[:, role_index] = torch.where(
            mask[:, role_index].unsqueeze(-1),
            people[:, role_index],
            torch.zeros_like(people[:, role_index]),
        )
    return replace(example, people=people, people_mask=mask)


def _close_exit_truths(example: training.SceneCrossingExample) -> list[Any]:
    exits = sorted(
        [
            truth
            for truth in example.truth_events
            if truth.direction == "exit" and truth.key in example.observable_event_keys
        ],
        key=lambda truth: float(truth.timestamp_ms),
    )
    gap = float(PROTOCOL["close_gap_ms"])
    return [
        truth
        for truth in exits
        if any(
            other.key != truth.key
            and abs(float(other.timestamp_ms) - float(truth.timestamp_ms)) <= gap + 1e-9
            for other in exits
        )
    ]


def _exit_events(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[Any]:
    return [
        event
        for event in training._events_for_logits(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
        if event.direction == "exit"
    ]


def _target_hit(events: Sequence[Any], truth: Any) -> bool:
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        events,
        [truth],
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    return 0 in matched_truth


@torch.inference_mode()
def _world_rows(
    model: live.SceneCrossingDirectionalModel,
    world: ActorRoutedWorld,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, Any]]:
    example = route_owner._example(world.base)
    baseline_logits = training._logits_for_examples(model, [example], device=torch.device("cpu"))[0]
    baseline_events = _exit_events(
        example, baseline_logits, thresholds=thresholds, peak_prominence=peak_prominence
    )
    observable_exits = [
        truth
        for truth in example.truth_events
        if truth.direction == "exit" and truth.key in example.observable_event_keys
    ]
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        baseline_events,
        observable_exits,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    matched_keys = frozenset(observable_exits[index].key for index in matched_truth)

    rows: list[dict[str, Any]] = []
    for truth in _close_exit_truths(example):
        actor = str(truth.actor_id)
        inside_routes = _clean_target_routes(
            world, role="inside", actor=actor, truth_ms=float(truth.timestamp_ms)
        )
        outside_routes = _clean_target_routes(
            world, role="outside", actor=actor, truth_ms=float(truth.timestamp_ms)
        )
        row: dict[str, Any] = {
            "world_id": world.base.world_id,
            "family": world.base.family,
            "pattern": world.base.pattern,
            "actor_id": actor,
            "truth_ms": float(truth.timestamp_ms),
            "baseline_matched": truth.key in matched_keys,
            "inside_support": bool(inside_routes),
            "outside_support": bool(outside_routes),
            "both_support": bool(inside_routes and outside_routes),
            "inside_target_routes": len(inside_routes),
            "outside_target_routes": len(outside_routes),
            "inside_isolated_hit": None,
            "outside_isolated_hit": None,
            "both_isolated_hit": None,
        }
        variants: list[tuple[str, training.SceneCrossingExample]] = []
        if inside_routes:
            variants.append(
                (
                    "inside_isolated_hit",
                    _masked_example(
                        example, world, keep_routes_by_role={"inside": inside_routes}
                    ),
                )
            )
        if outside_routes:
            variants.append(
                (
                    "outside_isolated_hit",
                    _masked_example(
                        example, world, keep_routes_by_role={"outside": outside_routes}
                    ),
                )
            )
        if inside_routes and outside_routes:
            variants.append(
                (
                    "both_isolated_hit",
                    _masked_example(
                        example,
                        world,
                        keep_routes_by_role={"inside": inside_routes, "outside": outside_routes},
                    ),
                )
            )
        for key, variant in variants:
            logits = training._logits_for_examples(model, [variant], device=torch.device("cpu"))[0]
            events = _exit_events(
                variant, logits, thresholds=thresholds, peak_prominence=peak_prominence
            )
            row[key] = _target_hit(events, truth)
        rows.append(row)
    return rows


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    missed = [row for row in rows if not bool(row["baseline_matched"])]
    matched = [row for row in rows if bool(row["baseline_matched"])]

    def supported(selected: Sequence[Mapping[str, Any]], role: str) -> list[Mapping[str, Any]]:
        return [row for row in selected if bool(row[f"{role}_support"])]

    def hits(selected: Sequence[Mapping[str, Any]], key: str) -> int:
        return sum(int(row.get(key) is True) for row in selected)

    missed_inside = supported(missed, "inside")
    matched_inside = supported(matched, "inside")
    missed_outside = supported(missed, "outside")
    matched_outside = supported(matched, "outside")
    missed_both = supported(missed, "both")
    matched_both = supported(matched, "both")
    return {
        "close_truths": len(rows),
        "baseline_matched": len(matched),
        "baseline_missed": len(missed),
        "baseline_miss_fraction": _fraction(len(missed), len(rows)),
        "missed_inside_support": len(missed_inside),
        "missed_inside_support_fraction": _fraction(len(missed_inside), len(missed)),
        "missed_outside_support": len(missed_outside),
        "missed_outside_support_fraction": _fraction(len(missed_outside), len(missed)),
        "missed_both_support": len(missed_both),
        "missed_both_support_fraction": _fraction(len(missed_both), len(missed)),
        "matched_inside_support": len(matched_inside),
        "matched_inside_support_fraction": _fraction(len(matched_inside), len(matched)),
        "inside_isolation_recovered_misses": hits(missed_inside, "inside_isolated_hit"),
        "inside_isolation_recovery": _fraction(
            hits(missed_inside, "inside_isolated_hit"), len(missed_inside)
        ),
        "inside_isolation_retained_matches": hits(matched_inside, "inside_isolated_hit"),
        "inside_isolation_matched_retention": _fraction(
            hits(matched_inside, "inside_isolated_hit"), len(matched_inside)
        ),
        "outside_isolation_recovered_misses": hits(missed_outside, "outside_isolated_hit"),
        "outside_isolation_recovery": _fraction(
            hits(missed_outside, "outside_isolated_hit"), len(missed_outside)
        ),
        "outside_isolation_matched_retention": _fraction(
            hits(matched_outside, "outside_isolated_hit"), len(matched_outside)
        ),
        "both_isolation_recovered_misses": hits(missed_both, "both_isolated_hit"),
        "both_isolation_recovery": _fraction(
            hits(missed_both, "both_isolated_hit"), len(missed_both)
        ),
        "both_isolation_matched_retention": _fraction(
            hits(matched_both, "both_isolated_hit"), len(matched_both)
        ),
    }


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_family: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_pattern: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[str(row["family"])].append(row)
        by_pattern[str(row["pattern"])].append(row)
    return {
        "overall": _group(rows),
        "by_family": {key: _group(value) for key, value in sorted(by_family.items())},
        "by_pattern": {key: _group(value) for key, value in sorted(by_pattern.items())},
    }


def _decision(summary: Mapping[str, Any]) -> dict[str, Any]:
    overall = summary["overall"]
    multi = summary["by_family"].get("multi_crossing", {})
    local = summary["by_family"].get("local_multiplicity", {})
    population_checks = {
        "close_truths": int(overall["close_truths"]) >= int(GATE["close_truths_min"]),
        "baseline_missed": int(overall["baseline_missed"]) >= int(GATE["baseline_missed_min"]),
        "multi_missed": int(multi.get("baseline_missed", 0)) >= int(GATE["multi_missed_min"]),
        "local_missed": int(local.get("baseline_missed", 0)) >= int(GATE["local_missed_min"]),
        "matched_controls": int(overall["baseline_matched"]) >= int(GATE["matched_controls_min"]),
        "missed_inside_support": float(overall.get("missed_inside_support_fraction") or 0.0)
        >= float(GATE["missed_inside_support_min"]),
        "matched_inside_support": float(overall.get("matched_inside_support_fraction") or 0.0)
        >= float(GATE["matched_inside_support_min"]),
    }
    if not all(population_checks.values()):
        return {
            "decision": "inconclusive_population",
            "population_pass": False,
            "population_checks": population_checks,
        }
    recovery = float(overall.get("inside_isolation_recovery") or 0.0)
    retention = float(overall.get("inside_isolation_matched_retention") or 0.0)
    if (
        recovery >= float(GATE["strong_inside_recovery_min"])
        and retention >= float(GATE["strong_matched_retention_min"])
    ):
        decision = "source_person_competition_signal"
    elif recovery <= float(GATE["weak_inside_recovery_max"]):
        decision = "source_person_competition_not_primary"
    else:
        decision = "source_person_competition_mixed"
    return {
        "decision": decision,
        "population_pass": True,
        "population_checks": population_checks,
    }


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "route_owner_helper_sha256": sha256_file(Path(route_owner.__file__)),
        "training_source_sha256": sha256_file(ROOT / "pipeline/passage/training/train.py"),
        "source_p065_sha256": sha256_file(SOURCE),
        "close_census_sha256": sha256_file(CLOSE_CENSUS),
        "joint_transport_result_sha256": sha256_file(JOINT_TRANSPORT),
    }


def _antecedents() -> dict[str, Any]:
    close = json.loads(CLOSE_CENSUS.read_text(encoding="utf-8"))
    joint = json.loads(JOINT_TRANSPORT.read_text(encoding="utf-8"))
    if close.get("decision") != "close_projectable_failure_reproduced":
        raise RuntimeError("qualified close-family target changed")
    if joint.get("decision") != "joint_transport_representation_reject":
        raise RuntimeError("joint-transport rejection changed")
    return {
        "close_family_decision": close["decision"],
        "close_family_seed": int(close["seed"]),
        "joint_transport_decision": joint["decision"],
        "joint_transport_seed": int(joint["seed"]),
    }


def _freeze_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "passage_close_actor_isolation_census_v1_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_causal_competition_census",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": (
            "On fresh close-family synthetic exits, does removing non-target runtime person "
            "tokens from frozen P065 recover missed exits while retaining already-matched exits, "
            "indicating that source person-set competition is a primary causal bottleneck?"
        ),
        "protocol": PROTOCOL,
        "gate": GATE,
        "antecedents": _antecedents(),
        "bindings": _bindings(),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "interpretation": (
            "Diagnosis only. A strong source-competition result authorizes only a separately "
            "frozen representation experiment that changes person competition before scene "
            "pooling. A weak result closes target-isolation as the primary explanation. No "
            "threshold, event emission, holdout, reviewed-real selection, or production change."
        ),
    }


def _run_population(*, seed: int, counts: Mapping[str, int], prove_feature_parity: bool) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    model, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != sha256_file(SOURCE):
        raise RuntimeError("loaded P065 hash changed")
    thresholds = tuple(tuple(float(value) for value in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    items, population = _selected_items(seed=seed, counts=counts)
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        world = _world_for_item(item, prove_feature_parity=prove_feature_parity and index == 0)
        rows.extend(
            _world_rows(
                model,
                world,
                thresholds=thresholds,
                peak_prominence=prominence,
            )
        )
    return rows, len(items), population


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    counts = dict(PROTOCOL["source_counts"])
    counts["multi_crossing"] = 12
    counts["local_multiplicity"] = 12
    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="close-actor-isolation-census-smoke"):
        rows, worlds, population = _run_population(
            seed=TECHNICAL_SEED,
            counts=counts,
            prove_feature_parity=True,
        )
    require_stable_source_binding(owners, scored_runtime_only=True)
    summary = _summary(rows)
    result = {
        "schema_version": 1,
        "kind": "passage_close_actor_isolation_census_v1_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "worlds": worlds,
        "pattern_population": population,
        "summary": summary,
        "feature_parity": True,
        "bindings": _bindings(),
        "owner_sources": owners,
        "pass": worlds > 0 and int(summary["overall"]["close_truths"]) > 0,
        "policy": "Technical mechanics and feature-parity smoke only; no scientific interpretation.",
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(FREEZE)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in ("protocol", "gate", "antecedents", "bindings", "owner_sources"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"actor-isolation freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        not smoke.get("pass")
        or smoke.get("bindings") != expected["bindings"]
        or smoke.get("owner_sources") != expected["owner_sources"]
    ):
        raise RuntimeError("actor-isolation technical smoke is not bound")

    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="close-actor-isolation-census"):
        rows, worlds, population = _run_population(
            seed=SCIENTIFIC_SEED,
            counts=PROTOCOL["source_counts"],
            prove_feature_parity=False,
        )
    require_stable_source_binding(owners, scored_runtime_only=True)
    summary = _summary(rows)
    decision = _decision(summary)
    result = {
        "schema_version": 1,
        "kind": "passage_close_actor_isolation_census_v1",
        "date": "2026-11-04",
        "decision": decision["decision"],
        "population_pass": decision["population_pass"],
        "population_checks": decision["population_checks"],
        "seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "gate": GATE,
        "worlds": worlds,
        "pattern_population": population,
        "summary": summary,
        "rows": rows,
        "bindings": _bindings(),
        "owner_sources": owners,
        "policy": (
            "Counterfactual diagnosis only. Synthetic actor identity selects which already-"
            "constructed camera-local routes to retain after runtime features exist; IDs are "
            "not model inputs. No threshold, event candidate, holdout, reviewed-real selection, "
            "or production change."
        ),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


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
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "population_pass": result["population_pass"],
                "summary": result["summary"]["overall"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
