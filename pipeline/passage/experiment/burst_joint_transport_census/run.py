"""Structural preflight for joint anonymous source/destination transport.

The qualified pre-settlement P065 burst owner is unchanged.  This census adds
only a scorer-side diagnostic ledger for both camera-local source and
destination routes.  It asks whether P065-missed observable exits inside those
bursts are jointly represented by at least one clean inside route and at least
one clean outside route, while the anonymous candidate sets stay bounded.

Tracker IDs are camera-local routing keys only.  Numeric ID values and
synthetic actor identity are never model inputs.  Actor identity is read only
after runtime-visible routes are built, to measure structural representability.
No model is trained and no candidate event is emitted.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.burst_residual_complete_route_owner_census import run as route_owner
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    _match_events_to_truth,
)


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
QUALIFIED_BURST = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "pre-settlement-burst-stratified-census-20261104.json"
)
QUALIFIED_ROUTE_OWNER = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-complete-route-owner-census-v4-20261104.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-joint-transport-census-v3-freeze-20261104.json"
)
SMOKE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-joint-transport-census-v3-smoke-20261104.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-joint-transport-census-v3-20261104.json"
)
V1_TRUTH_LOCALITY_CORRECTION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-joint-transport-census-v1-truth-locality-correction-20261104.json"
)
V1_SCIENTIFIC_ABORT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-joint-transport-census-v1-scientific-source-race-abort-20261104.json"
)
V2_PREFREEZE_TECHNICAL_ABORT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-joint-transport-census-v2-prefreeze-technical-source-race-abort-20261104.json"
)
V2_MISSING_ANTECEDENT_TECHNICAL_ABORT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-joint-transport-census-v2-technical-source-race-abort-20261104.json"
)

TECHNICAL_SEED = 2026119640
SCIENTIFIC_SEED = 2026119620
SOURCE_COUNTS = {
    "multi_crossing": 72,
    "continuous_stream": 24,
    "local_multiplicity": 72,
    "handoff_robustness": 8,
    "dense_crowd": 64,
    "tangential_edge_transfer": 16,
}
SMOKE_COUNTS = {
    "multi_crossing": 8,
    "continuous_stream": 4,
    "local_multiplicity": 8,
    "handoff_robustness": 4,
    "dense_crowd": 8,
    "tangential_edge_transfer": 4,
}
PROTOCOL = {
    "scientific_seed": SCIENTIFIC_SEED,
    "technical_seed": TECHNICAL_SEED,
    "source_counts": SOURCE_COUNTS,
    "source_fps": [15.0, 20.0, 30.0],
    "history_ms": 1500.0,
    "wait_ms": 1500.0,
    "route_truth_support_ms": 1500.0,
    "close_gap_ms": 750.0,
    "max_residual_events_per_burst": 2,
    "candidate_role_p95_max": 12,
}
GATE = {
    "supervised_bursts_min": 90,
    "zero_residual_bursts_min": 40,
    "positive_residual_bursts_min": 20,
    "residual_truth_events_min": 24,
    "local_residual_truth_events_min": 4,
    "multi_residual_truth_events_min": 12,
    "triple_close_residual_truth_events_min": 8,
    "count2_bursts_min": 2,
    "paired_route_coverage_min": 0.80,
    "local_paired_route_coverage_min": 0.80,
    "multi_paired_route_coverage_min": 0.80,
    "triple_close_paired_route_coverage_min": 0.80,
    "count2_complete_paired_burst_coverage_min": 0.75,
    "source_candidate_p95_max": 12,
    "destination_candidate_p95_max": 12,
    "overflow_bursts_max": 0,
}


@dataclass(slots=True)
class JointWorld:
    base: route_owner.RoutedWorld
    route_actor_ids_by_role: dict[str, dict[int, frozenset[str]]]


def _actor_ids(label: Mapping[str, Any]) -> set[str]:
    sources = label.get("actor_ids")
    if isinstance(sources, Sequence) and not isinstance(sources, (str, bytes)):
        return {str(value) for value in sources if value is not None}
    actor = label.get("actor_id")
    return set() if actor is None else {str(actor)}


def _joint_world_for_item(
    item: Any,
    *,
    prove_feature_parity: bool = False,
) -> JointWorld:
    build = training.samples_for_world(
        item,
        start_observe_seconds=1.0,
        retain_scorer_labels=True,
    )
    if build.tape is None:
        raise RuntimeError("joint-transport world did not retain runtime tape")
    collector = route_owner.RoutedCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("joint-transport feature clock emitted no frames")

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
    for observation, label in zip(
        build.tape.observations,
        build.scorer_labels,
        strict=True,
    ):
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
        route = collector.route_labels.get(
            (role, str(label["slot_id"]), int(label["local_track_id"]))
        )
        if route is not None:
            route_actor[role][int(route)].update(_actor_ids(label))

    inside_actor_map = {
        route: frozenset(actors)
        for route, actors in route_actor["inside"].items()
    }
    base = route_owner.RoutedWorld(
        world_id=str(item.world.world_id),
        family=str(item.family),
        pattern=str(getattr(item.world, "pattern", "unknown")),
        timestamps_ms=torch.tensor(
            [float(frame.timestamp_ms) for frame in collector.frames],
            dtype=torch.float64,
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
    return JointWorld(
        base=base,
        route_actor_ids_by_role={
            role: {
                route: frozenset(actors)
                for route, actors in role_map.items()
            }
            for role, role_map in route_actor.items()
        },
    )


def _route_times(
    world: JointWorld,
    *,
    role: str,
    route: int,
    start_ms: float,
    readout_ms: float,
) -> list[float]:
    role_index = live.CAMERA_ROLES.index(role)
    coordinates = (
        world.base.routes[:, role_index] == int(route)
    ).nonzero(as_tuple=False)
    output: list[float] = []
    for t, _person in coordinates.tolist():
        timestamp = float(world.base.timestamps_ms[int(t)])
        if start_ms - 1e-9 <= timestamp <= readout_ms + 1e-9:
            output.append(timestamp)
    return output


def _candidate_routes(
    world: JointWorld,
    *,
    role: str,
    start_ms: float,
    readout_ms: float,
) -> list[int]:
    role_index = live.CAMERA_ROLES.index(role)
    time_mask = (
        (world.base.timestamps_ms >= start_ms - 1e-9)
        & (world.base.timestamps_ms <= readout_ms + 1e-9)
    )
    values = world.base.routes[time_mask, role_index]
    return sorted(
        int(value)
        for value in torch.unique(values[values >= 0]).tolist()
    )


def _clean_actor_routes(
    world: JointWorld,
    *,
    role: str,
    candidate_routes: Sequence[int],
) -> dict[str, list[int]]:
    output: dict[str, list[int]] = defaultdict(list)
    actor_map = world.route_actor_ids_by_role[role]
    for route in candidate_routes:
        actors = actor_map.get(int(route), frozenset())
        if len(actors) == 1:
            output[next(iter(actors))].append(int(route))
    return output


def _truth_local_routes(
    world: JointWorld,
    *,
    role: str,
    routes: Sequence[int],
    truth_ms: float,
    start_ms: float,
    readout_ms: float,
) -> list[int]:
    """Keep only routes observed near this specific truth event."""
    support_ms = float(PROTOCOL["route_truth_support_ms"])
    output: list[int] = []
    for route in routes:
        times = _route_times(
            world,
            role=role,
            route=int(route),
            start_ms=start_ms,
            readout_ms=readout_ms,
        )
        if any(
            abs(float(timestamp) - float(truth_ms)) <= support_ms + 1e-9
            for timestamp in times
        ):
            output.append(int(route))
    return output


def _pair_labels(
    world: JointWorld,
    source_routes: Sequence[int],
    destination_routes: Sequence[int],
) -> tuple[int, int]:
    """Return clean same-actor edges and all anonymous candidate edges."""
    source_map = world.route_actor_ids_by_role["inside"]
    destination_map = world.route_actor_ids_by_role["outside"]
    positives = 0
    for source in source_routes:
        left = source_map.get(int(source), frozenset())
        if len(left) != 1:
            continue
        for destination in destination_routes:
            right = destination_map.get(int(destination), frozenset())
            if len(right) == 1 and left == right:
                positives += 1
    return positives, len(source_routes) * len(destination_routes)


@torch.inference_mode()
def _world_bursts(
    model: live.SceneCrossingDirectionalModel,
    world: JointWorld,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> tuple[list[dict[str, Any]], int]:
    example = route_owner._example(world.base)
    logits = training._logits_for_examples(
        model,
        [example],
        device=torch.device("cpu"),
    )[0]
    baseline_events = training._events_for_logits(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )
    exit_truths = [
        truth for truth in example.truth_events if truth.direction == "exit"
    ]
    observable = [
        truth
        for truth in exit_truths
        if truth.key in example.observable_event_keys
    ]
    exit_events = [
        event for event in baseline_events if event.direction == "exit"
    ]
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        exit_events,
        observable,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    matched_keys = frozenset(observable[index].key for index in matched_truth)
    peaks = route_owner._decoded_exit_peaks(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )

    output: list[dict[str, Any]] = []
    excluded_unobservable = 0
    for burst in route_owner._bursts(peaks):
        interval_start = float(burst["left_ms"])
        interval_end = float(burst["right_ms"])
        readout = float(burst["readout_ms"])
        physical = [
            truth
            for truth in exit_truths
            if interval_start
            < float(truth.timestamp_ms)
            <= interval_end + 1e-9
        ]
        if not all(truth.key in example.observable_event_keys for truth in physical):
            excluded_unobservable += 1
            continue
        residual = [
            truth
            for truth in physical
            if truth.key in example.observable_event_keys
            and truth.key not in matched_keys
        ]
        source_routes = _candidate_routes(
            world,
            role="inside",
            start_ms=interval_start,
            readout_ms=readout,
        )
        destination_routes = _candidate_routes(
            world,
            role="outside",
            start_ms=interval_start,
            readout_ms=readout,
        )
        source_by_actor = _clean_actor_routes(
            world,
            role="inside",
            candidate_routes=source_routes,
        )
        destination_by_actor = _clean_actor_routes(
            world,
            role="outside",
            candidate_routes=destination_routes,
        )
        same_actor_edges, candidate_edges = _pair_labels(
            world,
            source_routes,
            destination_routes,
        )

        source_represented = 0
        destination_represented = 0
        paired_represented = 0
        unique_paired = 0
        paired_actor_ids: list[str] = []
        paired_handoff_gaps_ms: list[float] = []
        for truth in residual:
            actor = str(truth.actor_id)
            truth_ms = float(truth.timestamp_ms)
            sources = _truth_local_routes(
                world,
                role="inside",
                routes=source_by_actor.get(actor, []),
                truth_ms=truth_ms,
                start_ms=interval_start,
                readout_ms=readout,
            )
            destinations = _truth_local_routes(
                world,
                role="outside",
                routes=destination_by_actor.get(actor, []),
                truth_ms=truth_ms,
                start_ms=interval_start,
                readout_ms=readout,
            )
            source_represented += int(bool(sources))
            destination_represented += int(bool(destinations))
            if not sources or not destinations:
                continue
            paired_represented += 1
            paired_actor_ids.append(actor)
            unique_paired += int(len(sources) == 1 and len(destinations) == 1)
            source_times = [
                timestamp
                for route in sources
                for timestamp in _route_times(
                    world,
                    role="inside",
                    route=route,
                    start_ms=interval_start,
                    readout_ms=readout,
                )
            ]
            destination_times = [
                timestamp
                for route in destinations
                for timestamp in _route_times(
                    world,
                    role="outside",
                    route=route,
                    start_ms=interval_start,
                    readout_ms=readout,
                )
            ]
            if source_times and destination_times:
                paired_handoff_gaps_ms.append(
                    min(destination_times) - max(source_times)
                )

        output.append(
            {
                "world_id": world.base.world_id,
                "family": world.base.family,
                "pattern": world.base.pattern,
                "residual_count": len(residual),
                "source_represented_truths": source_represented,
                "destination_represented_truths": destination_represented,
                "paired_represented_truths": paired_represented,
                "unique_paired_truths": unique_paired,
                "complete_paired_coverage": (
                    bool(residual) and paired_represented == len(residual)
                ),
                "complete_unique_paired_coverage": (
                    bool(residual) and unique_paired == len(residual)
                ),
                "source_candidate_routes": len(source_routes),
                "destination_candidate_routes": len(destination_routes),
                "candidate_pair_edges": candidate_edges,
                "clean_same_actor_pair_edges": same_actor_edges,
                "paired_actor_ids": paired_actor_ids,
                "paired_handoff_gaps_ms": paired_handoff_gaps_ms,
            }
        )
    return output, excluded_unobservable


def _quantile(values: Sequence[float | int], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = min(
        len(ordered) - 1,
        int(round(float(fraction) * (len(ordered) - 1))),
    )
    return ordered[index]


def _group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    residual = sum(int(row["residual_count"]) for row in rows)
    source = sum(int(row["source_represented_truths"]) for row in rows)
    destination = sum(
        int(row["destination_represented_truths"]) for row in rows
    )
    paired = sum(int(row["paired_represented_truths"]) for row in rows)
    unique = sum(int(row["unique_paired_truths"]) for row in rows)
    count2 = [row for row in rows if int(row["residual_count"]) == 2]
    positive = [row for row in rows if int(row["residual_count"]) > 0]
    source_sizes = [int(row["source_candidate_routes"]) for row in rows]
    destination_sizes = [int(row["destination_candidate_routes"]) for row in rows]
    pair_sizes = [int(row["candidate_pair_edges"]) for row in rows]
    handoff = [
        float(value)
        for row in rows
        for value in row["paired_handoff_gaps_ms"]
    ]
    return {
        "supervised_bursts": len(rows),
        "zero_residual_bursts": sum(
            int(int(row["residual_count"]) == 0) for row in rows
        ),
        "positive_residual_bursts": len(positive),
        "residual_truth_events": residual,
        "source_represented_truth_events": source,
        "source_route_coverage": source / residual if residual else None,
        "destination_represented_truth_events": destination,
        "destination_route_coverage": destination / residual if residual else None,
        "paired_represented_truth_events": paired,
        "paired_route_coverage": paired / residual if residual else None,
        "unique_paired_truth_events": unique,
        "unique_paired_route_fraction": unique / residual if residual else None,
        "count2_bursts": len(count2),
        "count2_complete_paired_bursts": sum(
            int(bool(row["complete_paired_coverage"])) for row in count2
        ),
        "count2_complete_paired_burst_coverage": (
            sum(int(bool(row["complete_paired_coverage"])) for row in count2)
            / len(count2)
            if count2
            else None
        ),
        "source_candidate_routes": {
            "median": _quantile(source_sizes, 0.5),
            "p95": _quantile(source_sizes, 0.95),
            "max": max(source_sizes) if source_sizes else 0,
        },
        "destination_candidate_routes": {
            "median": _quantile(destination_sizes, 0.5),
            "p95": _quantile(destination_sizes, 0.95),
            "max": max(destination_sizes) if destination_sizes else 0,
        },
        "candidate_pair_edges": {
            "median": _quantile(pair_sizes, 0.5),
            "p95": _quantile(pair_sizes, 0.95),
            "max": max(pair_sizes) if pair_sizes else 0,
        },
        "clean_same_actor_pair_edges": sum(
            int(row["clean_same_actor_pair_edges"]) for row in rows
        ),
        "paired_handoff_gap_ms": {
            "median": _quantile(handoff, 0.5),
            "p05": _quantile(handoff, 0.05),
            "p95": _quantile(handoff, 0.95),
        },
    }


def _summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    worlds: int,
    excluded_unobservable: int,
) -> dict[str, Any]:
    by_family: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_pattern: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[str(row["family"])].append(row)
        by_pattern[str(row["pattern"])].append(row)
    return {
        "worlds": int(worlds),
        "excluded_unobservable_bursts": int(excluded_unobservable),
        "overall": _group(rows),
        "by_family": {
            key: _group(value) for key, value in sorted(by_family.items())
        },
        "by_pattern": {
            key: _group(value) for key, value in sorted(by_pattern.items())
        },
    }


def _value(summary: Mapping[str, Any], family: str, key: str) -> float:
    value = summary["by_family"].get(family, {}).get(key)
    return 0.0 if value is None else float(value)


def _gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    overall = summary["overall"]
    local = summary["by_family"].get("local_multiplicity", {})
    multi = summary["by_family"].get("multi_crossing", {})
    triple = summary["by_pattern"].get("triple_exit_close", {})
    checks = {
        "supervised_bursts": int(overall["supervised_bursts"])
        >= int(GATE["supervised_bursts_min"]),
        "zero_residual_bursts": int(overall["zero_residual_bursts"])
        >= int(GATE["zero_residual_bursts_min"]),
        "positive_residual_bursts": int(overall["positive_residual_bursts"])
        >= int(GATE["positive_residual_bursts_min"]),
        "residual_truth_events": int(overall["residual_truth_events"])
        >= int(GATE["residual_truth_events_min"]),
        "local_residual_truth_events": int(
            local.get("residual_truth_events", 0)
        ) >= int(GATE["local_residual_truth_events_min"]),
        "multi_residual_truth_events": int(
            multi.get("residual_truth_events", 0)
        ) >= int(GATE["multi_residual_truth_events_min"]),
        "triple_close_residual_truth_events": int(
            triple.get("residual_truth_events", 0)
        ) >= int(GATE["triple_close_residual_truth_events_min"]),
        "count2_bursts": int(overall.get("count2_bursts", 0))
        >= int(GATE["count2_bursts_min"]),
        "overall_paired_route_coverage": float(
            overall.get("paired_route_coverage") or 0.0
        ) >= float(GATE["paired_route_coverage_min"]),
        "local_paired_route_coverage": _value(
            summary, "local_multiplicity", "paired_route_coverage"
        ) >= float(GATE["local_paired_route_coverage_min"]),
        "multi_paired_route_coverage": _value(
            summary, "multi_crossing", "paired_route_coverage"
        ) >= float(GATE["multi_paired_route_coverage_min"]),
        "triple_close_paired_route_coverage": float(
            triple.get("paired_route_coverage") or 0.0
        ) >= float(GATE["triple_close_paired_route_coverage_min"]),
        "count2_complete_paired_coverage": float(
            overall.get("count2_complete_paired_burst_coverage") or 0.0
        ) >= float(GATE["count2_complete_paired_burst_coverage_min"]),
        "source_candidate_p95": float(
            overall["source_candidate_routes"].get("p95") or 0.0
        ) <= float(GATE["source_candidate_p95_max"]),
        "destination_candidate_p95": float(
            overall["destination_candidate_routes"].get("p95") or 0.0
        ) <= float(GATE["destination_candidate_p95_max"]),
        "overflow": int(overall.get("overflow_bursts", 0))
        <= int(GATE["overflow_bursts_max"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _with_overflow(summary: dict[str, Any], rows: Sequence[Mapping[str, Any]]) -> None:
    def inject(group: dict[str, Any], selected: Sequence[Mapping[str, Any]]) -> None:
        group["overflow_bursts"] = sum(
            int(int(row["residual_count"]) > int(PROTOCOL["max_residual_events_per_burst"]))
            for row in selected
        )

    inject(summary["overall"], rows)
    for family, group in summary["by_family"].items():
        inject(group, [row for row in rows if str(row["family"]) == family])
    for pattern, group in summary["by_pattern"].items():
        inject(group, [row for row in rows if str(row["pattern"]) == pattern])


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "route_owner_helper_sha256": sha256_file(Path(route_owner.__file__)),
        "qualified_burst_sha256": sha256_file(QUALIFIED_BURST),
        "qualified_route_owner_sha256": sha256_file(QUALIFIED_ROUTE_OWNER),
        "training_source_sha256": sha256_file(
            ROOT / "pipeline/passage/training/train.py"
        ),
        "source_p065_sha256": sha256_file(SOURCE),
        "v1_truth_locality_correction_sha256": sha256_file(
            V1_TRUTH_LOCALITY_CORRECTION
        ),
        "v1_scientific_abort_sha256": sha256_file(V1_SCIENTIFIC_ABORT),
        "v2_prefreeze_technical_abort_sha256": sha256_file(
            V2_PREFREEZE_TECHNICAL_ABORT
        ),
        "v2_missing_antecedent_technical_abort_sha256": sha256_file(
            V2_MISSING_ANTECEDENT_TECHNICAL_ABORT
        ),
    }


def _antecedents() -> dict[str, Any]:
    burst = json.loads(QUALIFIED_BURST.read_text(encoding="utf-8"))
    route = json.loads(QUALIFIED_ROUTE_OWNER.read_text(encoding="utf-8"))
    correction = json.loads(
        V1_TRUTH_LOCALITY_CORRECTION.read_text(encoding="utf-8")
    )
    abort = json.loads(V1_SCIENTIFIC_ABORT.read_text(encoding="utf-8"))
    technical_abort = json.loads(
        V2_PREFREEZE_TECHNICAL_ABORT.read_text(encoding="utf-8")
    )
    missing_antecedent_abort = json.loads(
        V2_MISSING_ANTECEDENT_TECHNICAL_ABORT.read_text(encoding="utf-8")
    )
    if burst.get("decision") != "burst_anchor_information_pass":
        raise RuntimeError("qualified burst owner changed")
    if route.get("decision") != "unique_route_ownership_pass":
        raise RuntimeError("qualified route-owner census changed")
    if correction.get("decision") != "retire_pre_truth_locality_technical_smoke":
        raise RuntimeError("V1 truth-locality correction changed")
    if abort.get("decision") != "abort_inflight_science_after_truth_locality_source_change":
        raise RuntimeError("V1 scientific abort changed")
    if technical_abort.get("decision") != "abort_prefreeze_smoke_after_source_race":
        raise RuntimeError("V2 pre-freeze technical abort changed")
    if missing_antecedent_abort.get("decision") != "abort_technical_smoke_missing_bound_antecedent":
        raise RuntimeError("V2 missing-antecedent technical abort changed")
    if float(route_owner.PROTOCOL["history_ms"]) != float(PROTOCOL["history_ms"]):
        raise RuntimeError("qualified burst history changed")
    if float(route_owner.PROTOCOL["wait_ms"]) != float(PROTOCOL["wait_ms"]):
        raise RuntimeError("qualified burst wait changed")
    if [float(value) for value in route_owner.PROTOCOL["source_fps"]] != [
        float(value) for value in PROTOCOL["source_fps"]
    ]:
        raise RuntimeError("qualified source cadence changed")
    return {
        "qualified_burst_decision": burst["decision"],
        "qualified_route_owner_decision": route["decision"],
        "qualified_route_owner_overall": route["summary"]["overall"],
        "v1_truth_locality_correction": correction["decision"],
        "v1_consumed_technical_seed": int(correction["consumed_technical_seed"]),
        "v1_scientific_abort": abort["decision"],
        "v1_consumed_scientific_seed": int(abort["consumed_scientific_seed"]),
        "v2_prefreeze_technical_abort": technical_abort["decision"],
        "v2_consumed_prefreeze_technical_seed": int(
            technical_abort["consumed_technical_seed"]
        ),
        "v2_missing_antecedent_technical_abort": missing_antecedent_abort["decision"],
        "v2_consumed_missing_antecedent_technical_seed": int(
            missing_antecedent_abort["consumed_technical_seed"]
        ),
    }


def _freeze_payload() -> dict[str, Any]:
    owners = source_bindings(scored_runtime_only=True)
    return {
        "schema_version": 1,
        "kind": "passage_burst_joint_transport_census_v3_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_truth_local_joint_transport_structural_census",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": (
            "Inside the already-qualified pre-settlement P065 burst owner, do fresh "
            "P065-missed observable exits have both a clean camera-local inside/source "
            "route and a clean outside/destination route in bounded anonymous candidate "
            "sets, enough to justify a learned one-to-one transport model with dustbins?"
        ),
        "protocol": PROTOCOL,
        "gate": GATE,
        "antecedents": _antecedents(),
        "bindings": _bindings(),
        "owner_sources": owners,
        "interpretation": (
            "Structural information gate only. Passing authorizes only a separately frozen "
            "joint transport information model. Failing closes one-to-one transport before "
            "training. Dense crowd is reported as confuser/precision context but its positive "
            "paired coverage is not a gate because dense physical destination support is known "
            "to be incomplete. No threshold, event emission, holdout or reviewed-real replay."
        ),
    }


def _run_population(
    *,
    seed: int,
    counts: Mapping[str, int],
    prove_feature_parity: bool,
) -> tuple[list[dict[str, Any]], int, int, dict[str, int]]:
    model, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != sha256_file(SOURCE):
        raise RuntimeError("loaded P065 hash changed")
    thresholds = tuple(
        tuple(float(value) for value in row) for row in metadata["thresholds"]
    )
    prominence = float(metadata["architecture"]["peak_prominence"])
    items, pattern_population = route_owner._selected_items(
        seed=seed,
        counts=counts,
    )
    rows: list[dict[str, Any]] = []
    excluded = 0
    for index, item in enumerate(items):
        world = _joint_world_for_item(
            item,
            prove_feature_parity=prove_feature_parity and index == 0,
        )
        local, local_excluded = _world_bursts(
            model,
            world,
            thresholds=thresholds,
            peak_prominence=prominence,
        )
        rows.extend(local)
        excluded += local_excluded
    return rows, excluded, len(items), pattern_population


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="burst-joint-transport-census-smoke"):
        rows, excluded, worlds, population = _run_population(
            seed=TECHNICAL_SEED,
            counts=SMOKE_COUNTS,
            prove_feature_parity=True,
        )
    require_stable_source_binding(owners, scored_runtime_only=True)
    summary = _summary(rows, worlds=worlds, excluded_unobservable=excluded)
    _with_overflow(summary, rows)
    result = {
        "schema_version": 1,
        "kind": "passage_burst_joint_transport_census_v3_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "feature_parity": True,
        "worlds": worlds,
        "pattern_population": population,
        "summary": summary,
        "bindings": _bindings(),
        "owner_sources": owners,
        "pass": worlds > 0 and int(summary["overall"]["supervised_bursts"]) > 0,
        "policy": "Technical mechanics only; not structural qualification evidence.",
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
    for key in ("protocol", "gate", "bindings", "owner_sources", "antecedents"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"joint transport freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        not smoke.get("pass")
        or smoke.get("bindings") != expected["bindings"]
        or smoke.get("owner_sources") != expected["owner_sources"]
    ):
        raise RuntimeError("joint transport technical smoke is not bound")

    owners = source_bindings(scored_runtime_only=True)
    started = time.perf_counter()
    with exclusive_heavy_job(ROOT, action="burst-joint-transport-census"):
        rows, excluded, worlds, population = _run_population(
            seed=SCIENTIFIC_SEED,
            counts=SOURCE_COUNTS,
            prove_feature_parity=False,
        )
    require_stable_source_binding(owners, scored_runtime_only=True)
    summary = _summary(rows, worlds=worlds, excluded_unobservable=excluded)
    _with_overflow(summary, rows)
    gate = _gate(summary)
    result = {
        "schema_version": 1,
        "kind": "passage_burst_joint_transport_census_v3",
        "date": "2026-11-04",
        "decision": (
            "joint_transport_representation_pass"
            if gate["pass"]
            else "joint_transport_representation_reject"
        ),
        "seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "gate": gate,
        "pattern_population": population,
        "summary": summary,
        "rows": rows,
        "bindings": _bindings(),
        "owner_sources": owners,
        "seconds": time.perf_counter() - started,
        "policy": (
            "Structural census only. Camera-local IDs are routing metadata; numeric IDs and "
            "synthetic actor identity are not runtime/model inputs. Actor identity labels route "
            "representability only after runtime-visible routes exist. No learned model, event "
            "candidate, threshold, holdout or reviewed-real replay."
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
                "gate": result["gate"],
                "summary": result["summary"]["overall"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
