"""Fresh structural census for route-local exit support at the causal decision tick.

This helper does not train a model or emit candidate events. It asks whether each
observable physical exit has a clean anonymous inside-camera route present at the
first production feature tick at or after exit time plus the fixed production
decision delay. Numeric tracker IDs are equality/routing keys only. Synthetic actor
identity is attached offline from the complete scorer ledger after runtime-visible
routes are built and is never a runtime/model input.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import sha256_file, source_bindings

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/route-local-exit-support-census-v1-freeze-20261105.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/route-local-exit-support-census-v1-smoke-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/route-local-exit-support-census-v1-result-20261105.json"

TECHNICAL_SEED = 2026121011
SCIENTIFIC_SEED = 2026121012
PROTOCOL = {
    "seed": SCIENTIFIC_SEED,
    "source_counts": {
        "multi_crossing": 72,
        "continuous_stream": 24,
        "local_multiplicity": 72,
        "handoff_robustness": 8,
        "dense_crowd": 64,
        "tangential_edge_transfer": 16,
    },
    "source_fps": [15.0, 20.0, 30.0],
    "event_clock_delay_ms": float(live.DECISION_DELAY_MS),
    "camera_role": "inside",
    "support_tick": "first production feature tick at or after physical exit + DECISION_DELAY_MS",
}
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit", "local_exit_single_confuser"),
}
POPULATION_GATE = {
    "source_worlds": 160,
    "eligible_worlds_min": 115,
    "exit_events_min": 80,
    "no_exit_worlds_min": 4,
    "multi_exit_worlds_min": 15,
    "triple_exit_close_exit_events_min": 27,
    "local_double_exit_exit_events_min": 18,
}
FAMILY_SUPPORT_MIN = {
    "multi_crossing": 0.95,
    "local_multiplicity": 0.95,
    "dense_crowd": 0.90,
    "continuous_stream": 0.90,
    "handoff_robustness": 0.90,
    "tangential_edge_transfer": 0.90,
}
PATTERN_SUPPORT_MIN = {
    "triple_exit_close": 0.95,
    "local_double_exit": 0.95,
}
OVERALL_SUPPORT_MIN = 0.95


@dataclass(slots=True)
class RoutedWorld:
    world_id: str
    family: str
    pattern: str
    timestamps_ms: torch.Tensor
    people: torch.Tensor
    people_mask: torch.Tensor
    camera_meta: torch.Tensor
    lifecycle_events: torch.Tensor
    endpoint_edges: tuple[tuple[Any, ...], ...]
    truth_events: tuple[Any, ...]
    observable_event_keys: frozenset[Any]
    routes: torch.Tensor
    route_actor_ids: dict[int, frozenset[str]]


class RoutedCollector:
    """Exact P065 feature stream plus a non-feature camera-local route sidecar."""

    settle_ms = 0.0

    def __init__(self) -> None:
        self.features = live.SceneCrossingFeatureStream(capture_endpoint_lifecycle=True)
        self.frames: list[live.SceneCrossingFrame] = []
        self.routes: list[torch.Tensor] = []
        self.endpoint_edges: list[tuple[Any, ...]] = []
        self._pending_edges: list[Any] = []
        self._latest_routes: dict[str, tuple[float, torch.Tensor]] = {}
        self.route_labels: dict[tuple[str, str, int], int] = {}
        self._next_route = 0

    def _label(self, role: str, slot_id: str, track_id: int) -> int:
        key = (str(role), str(slot_id), int(track_id))
        value = self.route_labels.get(key)
        if value is None:
            value = self._next_route
            self._next_route += 1
            self.route_labels[key] = value
        return value

    def _route_row(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        person_tracks: Sequence[Any],
        tracker_lifecycle: Mapping[str, Any],
    ) -> torch.Tensor:
        ranked = sorted(
            person_tracks,
            key=lambda track: (
                -float(track.confidence),
                -float(
                    max(0, track.bbox[2] - track.bbox[0])
                    * max(0, track.bbox[3] - track.bbox[1])
                ),
            ),
        )[: live.MAX_PEOPLE]
        keys = [(str(slot_id), int(track.track_id)) for track in ranked]
        if self.features.retain_lost_tracklets and len(keys) < live.MAX_PEOPLE:
            lost: list[tuple[float, tuple[str, int]]] = []
            for track_id in tracker_lifecycle.get("lost_track_ids") or ():
                key = (str(slot_id), int(track_id))
                history = self.features._track_motion.get(key)
                if not history or key not in self.features._track_last_token:
                    continue
                age_ms = max(0.0, float(timestamp_ms) - history[-1].timestamp_ms)
                if age_ms <= self.features.lost_tracklet_max_age_ms + 1e-9:
                    lost.append((age_ms, key))
            lost.sort(key=lambda row: (row[0], row[1][1]))
            keys.extend(
                key for _age, key in lost[: live.MAX_PEOPLE - len(keys)]
            )
        route = torch.full((live.MAX_PEOPLE,), -1, dtype=torch.long)
        for index, (slot, track_id) in enumerate(keys):
            route[index] = self._label(camera_role, slot, track_id)
        return route

    def observe_stream(
        self,
        *,
        slot_id,
        camera_role,
        timestamp_ms,
        frame_index,
        frame_size,
        person_tracks,
        tracker_lifecycle,
    ) -> None:
        del frame_index
        self._pending_edges.extend(
            self.features.observe_stream(
                slot_id=slot_id,
                camera_role=camera_role,
                timestamp_ms=timestamp_ms,
                frame_size=frame_size,
                person_tracks=person_tracks,
                tracker_lifecycle=tracker_lifecycle,
            )
        )
        self._latest_routes[str(camera_role)] = (
            float(timestamp_ms),
            self._route_row(
                slot_id=slot_id,
                camera_role=camera_role,
                timestamp_ms=timestamp_ms,
                person_tracks=person_tracks,
                tracker_lifecycle=tracker_lifecycle,
            ),
        )

    def advance(self, timestamp_ms: float) -> None:
        frame = self.features.advance(timestamp_ms)
        if frame is None:
            return
        routes = torch.full(
            (len(live.CAMERA_ROLES), live.MAX_PEOPLE),
            -1,
            dtype=torch.long,
        )
        for role_index, role in enumerate(live.CAMERA_ROLES):
            latest = self.features._latest.get(role)
            routed = self._latest_routes.get(role)
            if latest is None or routed is None:
                continue
            age_ms = max(0.0, float(timestamp_ms) - float(latest.timestamp_ms))
            if age_ms > live.MAX_CAMERA_AGE_MS + 1e-9:
                continue
            if abs(float(routed[0]) - float(latest.timestamp_ms)) > 1e-6:
                raise AssertionError("routing sidecar source timestamp diverged")
            routes[role_index] = routed[1]
            expected = int(frame.people_mask[role_index].sum().item())
            actual = int((routes[role_index] >= 0).sum().item())
            if expected != actual:
                raise AssertionError(
                    f"route/token count mismatch role={role}: {actual} != {expected}"
                )
        self.frames.append(frame)
        self.routes.append(routes)
        self.endpoint_edges.append(tuple(self._pending_edges))
        self._pending_edges.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


def _routed_world_for_item(
    item,
    *,
    prove_feature_parity: bool = False,
) -> RoutedWorld:
    build = training.samples_for_world(
        item,
        start_observe_seconds=1.0,
        retain_scorer_labels=True,
    )
    if build.tape is None:
        raise RuntimeError("route-owner world did not retain runtime tape")
    collector = RoutedCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("route-owner feature clock emitted no frames")
    if prove_feature_parity:
        reference = training._FeatureCollector()
        replay_runtime_tape(reference, build.tape, flush_ms=0.0)
        if len(reference.frames) != len(collector.frames):
            raise AssertionError("routing sidecar changed feature frame count")
        for left, right in zip(reference.frames, collector.frames, strict=True):
            if not torch.equal(left.people, right.people):
                raise AssertionError("routing sidecar changed production person tensor")
            if not torch.equal(left.people_mask, right.people_mask):
                raise AssertionError("routing sidecar changed production person mask")
            if not torch.equal(left.camera_meta, right.camera_meta):
                raise AssertionError("routing sidecar changed production camera metadata")
    if len(build.scorer_labels) != len(build.tape.observations):
        raise RuntimeError("complete scorer ledger does not align with runtime tape")
    route_actor: dict[int, set[str]] = defaultdict(set)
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
        if str(label["camera_role"]) != "inside":
            continue
        route = collector.route_labels.get(
            (
                "inside",
                str(label["slot_id"]),
                int(label["local_track_id"]),
            )
        )
        if route is None:
            continue
        sources = label.get("actor_ids")
        if isinstance(sources, Sequence) and not isinstance(sources, (str, bytes)):
            actor_ids = {str(value) for value in sources if value is not None}
        else:
            actor = label.get("actor_id")
            actor_ids = set() if actor is None else {str(actor)}
        route_actor[int(route)].update(actor_ids)
    return RoutedWorld(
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
        route_actor_ids={
            route: frozenset(actors) for route, actors in route_actor.items()
        },
    )


def _example(world: RoutedWorld) -> training.SceneCrossingExample:
    labels, supervision = training._supervision_for(
        world.timestamps_ms,
        world.camera_meta,
        world.truth_events,
        policy=training.DEFAULT_SUPERVISION_POLICY,
    )
    return training.SceneCrossingExample(
        world_id=world.world_id,
        family=world.family,
        timestamps_ms=world.timestamps_ms,
        people=world.people,
        people_mask=world.people_mask,
        camera_meta=world.camera_meta,
        lifecycle_events=world.lifecycle_events,
        endpoint_edges=world.endpoint_edges,
        event_labels=labels,
        event_supervision_mask=supervision,
        truth_events=world.truth_events,
        observable_event_keys=world.observable_event_keys,
    )


def _counts(values: Mapping[str, int]) -> CurriculumCounts:
    return CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        multi_crossing=int(values["multi_crossing"]),
        continuous_stream=int(values["continuous_stream"]),
        local_multiplicity=int(values["local_multiplicity"]),
        handoff_robustness=int(values["handoff_robustness"]),
        dense_crowd=int(values["dense_crowd"]),
        tangential_edge_transfer=int(values["tangential_edge_transfer"]),
    )


def _selected_items(
    *,
    seed: int,
    counts: Mapping[str, int],
) -> tuple[tuple[Any, ...], dict[str, int]]:
    items = build_curriculum(
        split="route-local-exit-support-census",
        counts=_counts(counts),
        base_seed=int(seed),
    )
    selected = []
    pattern_counts = Counter()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        patterns = PATTERN_SELECTION.get(family)
        if patterns is not None and pattern not in patterns:
            continue
        pattern_counts[(family, pattern)] += 1
        selected.append(
            training._apply_source_fps_domain_randomization(
                item,
                PROTOCOL["source_fps"],
            )
        )
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(pattern_counts.items())
    }



def _exit_truths(world: RoutedWorld) -> list[Any]:
    return sorted(
        (truth for truth in world.truth_events if str(truth.direction) == "exit"),
        key=lambda truth: float(truth.timestamp_ms),
    )


def _target_index(world: RoutedWorld, truth: Any) -> int | None:
    target_ms = float(truth.timestamp_ms) + float(PROTOCOL["event_clock_delay_ms"])
    for index, timestamp in enumerate(world.timestamps_ms.tolist()):
        if index >= 1 and float(timestamp) >= target_ms - 1e-9:
            return int(index)
    return None


def _eligibility(world: RoutedWorld) -> tuple[bool, str | None]:
    for truth in _exit_truths(world):
        if truth.key not in world.observable_event_keys:
            return False, "unobservable_exit"
        if _target_index(world, truth) is None:
            return False, "untargetable_exit"
    return True, None


def _contiguous_history_ms(world: RoutedWorld, route: int, target_index: int) -> float:
    inside = live.CAMERA_ROLES.index(str(PROTOCOL["camera_role"]))
    start = int(target_index)
    while start > 0 and bool((world.routes[start - 1, inside] == int(route)).any().item()):
        start -= 1
    return float(world.timestamps_ms[target_index] - world.timestamps_ms[start])


def _event_rows(world: RoutedWorld) -> list[dict[str, Any]]:
    eligible, reason = _eligibility(world)
    if not eligible:
        raise RuntimeError(f"event rows requested for ineligible world {world.world_id}: {reason}")
    inside = live.CAMERA_ROLES.index(str(PROTOCOL["camera_role"]))
    rows = []
    for truth in _exit_truths(world):
        target = _target_index(world, truth)
        if target is None:
            raise RuntimeError("eligible exit lost target index")
        route_values = world.routes[target, inside]
        routes = sorted(int(value) for value in torch.unique(route_values[route_values >= 0]).tolist())
        actor = str(truth.actor_id)
        actor_routes = [route for route in routes if actor in world.route_actor_ids.get(route, frozenset())]
        clean_routes = [route for route in actor_routes if world.route_actor_ids.get(route, frozenset()) == frozenset((actor,))]
        histories = [_contiguous_history_ms(world, route, target) for route in clean_routes]
        rows.append(
            {
                "world_id": world.world_id,
                "family": world.family,
                "pattern": world.pattern,
                "truth_timestamp_ms": float(truth.timestamp_ms),
                "target_timestamp_ms": float(world.timestamps_ms[target]),
                "target_delay_error_ms": float(world.timestamps_ms[target]) - (float(truth.timestamp_ms) + float(PROTOCOL["event_clock_delay_ms"])),
                "route_count": len(routes),
                "actor_route_count": len(actor_routes),
                "clean_route_count": len(clean_routes),
                "clean_support": bool(clean_routes),
                "unique_clean_support": len(clean_routes) == 1,
                "max_clean_contiguous_history_ms": max(histories) if histories else None,
            }
        )
    return rows


def _renumber_world(world: RoutedWorld) -> RoutedWorld:
    values = sorted(int(value) for value in torch.unique(world.routes[world.routes >= 0]).tolist())
    mapping = {value: 1009 + index * 37 for index, value in enumerate(values)}
    routes = world.routes.clone()
    for old, new in mapping.items():
        routes[world.routes == old] = new
    return replace(
        world,
        routes=routes,
        route_actor_ids={mapping.get(route, route): actors for route, actors in world.route_actor_ids.items()},
    )


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, int(round(float(fraction) * (len(ordered) - 1))))
    return float(ordered[index])


def _group_summary(worlds: Sequence[RoutedWorld], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    clean = sum(bool(row["clean_support"]) for row in rows)
    unique = sum(bool(row["unique_clean_support"]) for row in rows)
    route_counts = [float(row["route_count"]) for row in rows]
    histories = [float(row["max_clean_contiguous_history_ms"]) for row in rows if row["max_clean_contiguous_history_ms"] is not None]
    delay_errors = [float(row["target_delay_error_ms"]) for row in rows]
    exit_counts = [len(_exit_truths(world)) for world in worlds]
    return {
        "worlds": len(worlds),
        "exit_events": len(rows),
        "no_exit_worlds": sum(count == 0 for count in exit_counts),
        "multi_exit_worlds": sum(count >= 2 for count in exit_counts),
        "clean_target_support_events": clean,
        "unique_clean_target_support_events": unique,
        "clean_target_support_fraction": clean / len(rows) if rows else None,
        "unique_clean_target_support_fraction": unique / len(rows) if rows else None,
        "target_route_count": {"p50": _quantile(route_counts, 0.50), "p95": _quantile(route_counts, 0.95), "max": max(route_counts) if route_counts else None},
        "clean_contiguous_history_ms": {"p50": _quantile(histories, 0.50), "p95": _quantile(histories, 0.95), "min": min(histories) if histories else None},
        "target_delay_error_ms": {"p50": _quantile(delay_errors, 0.50), "p95": _quantile(delay_errors, 0.95), "max": max(delay_errors) if delay_errors else None},
    }


def _summary(worlds: Sequence[RoutedWorld]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    eligible: list[RoutedWorld] = []
    reasons: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for world in worlds:
        ok, reason = _eligibility(world)
        if not ok:
            reasons[str(reason)] += 1
            continue
        eligible.append(world)
        rows.extend(_event_rows(world))
    by_family = {}
    for family in sorted({world.family for world in eligible}):
        selected_worlds = [world for world in eligible if world.family == family]
        selected_rows = [row for row in rows if row["family"] == family]
        by_family[family] = _group_summary(selected_worlds, selected_rows)
    by_pattern = {}
    for pattern in sorted({world.pattern for world in eligible}):
        selected_worlds = [world for world in eligible if world.pattern == pattern]
        selected_rows = [row for row in rows if row["pattern"] == pattern]
        by_pattern[pattern] = _group_summary(selected_worlds, selected_rows)
    result = _group_summary(eligible, rows)
    result.update(
        {
            "source_worlds": len(worlds),
            "eligible_worlds": len(eligible),
            "ineligible_worlds": len(worlds) - len(eligible),
            "ineligible_reasons": dict(sorted(reasons.items())),
            "by_family": by_family,
            "by_pattern": by_pattern,
        }
    )
    return result, rows


def _support_fraction(summary: Mapping[str, Any]) -> float:
    value = summary.get("clean_target_support_fraction")
    return 0.0 if value is None else float(value)


def _gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    checks: dict[str, bool] = {
        "source_worlds": int(summary["source_worlds"]) == int(POPULATION_GATE["source_worlds"]),
        "eligible_worlds": int(summary["eligible_worlds"]) >= int(POPULATION_GATE["eligible_worlds_min"]),
        "exit_events": int(summary["exit_events"]) >= int(POPULATION_GATE["exit_events_min"]),
        "no_exit_worlds": int(summary["no_exit_worlds"]) >= int(POPULATION_GATE["no_exit_worlds_min"]),
        "multi_exit_worlds": int(summary["multi_exit_worlds"]) >= int(POPULATION_GATE["multi_exit_worlds_min"]),
        "overall_clean_support": _support_fraction(summary) >= float(OVERALL_SUPPORT_MIN),
    }
    triple = summary["by_pattern"].get("triple_exit_close", {})
    local_double = summary["by_pattern"].get("local_double_exit", {})
    checks["triple_exit_close_exit_events"] = int(triple.get("exit_events", 0)) >= int(POPULATION_GATE["triple_exit_close_exit_events_min"])
    checks["local_double_exit_exit_events"] = int(local_double.get("exit_events", 0)) >= int(POPULATION_GATE["local_double_exit_exit_events_min"])
    for family, minimum in FAMILY_SUPPORT_MIN.items():
        checks[f"{family}_clean_support"] = _support_fraction(summary["by_family"].get(family, {})) >= float(minimum)
    for pattern, minimum in PATTERN_SUPPORT_MIN.items():
        checks[f"{pattern}_clean_support"] = _support_fraction(summary["by_pattern"].get(pattern, {})) >= float(minimum)
    return {"pass": all(checks.values()), "checks": checks}


def _freeze_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "passage_route_local_exit_support_census_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_fresh_scientific_generation",
        "question": "At the fixed causal exit decision tick, is the correct clean anonymous inside-camera route present often enough across every critical family to justify a route-local authoritative exit process?",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "production_baseline": {"path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256_file(SOURCE)},
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "family_support_min": FAMILY_SUPPORT_MIN,
        "pattern_support_min": PATTERN_SUPPORT_MIN,
        "overall_support_min": OVERALL_SUPPORT_MIN,
        "technical_seed": TECHNICAL_SEED,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "technical_smoke_sha256": sha256_file(SMOKE) if SMOKE.is_file() else None,
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "identity_policy": "Numeric tracker IDs are camera-local equality/routing keys only and never learned inputs. Synthetic actor identity is read only from the complete aligned scorer ledger after runtime-visible routes are built, solely for offline support measurement. No cross-camera identity or recognition is used.",
        "measurement": "For each fully observable physical exit, shift only by fixed production DECISION_DELAY_MS and inspect the first production feature tick at or after that time. A support hit requires at least one active inside-camera route whose complete scorer ledger contains exactly that actor and no other actor.",
        "if_passes": "A separate fresh route-local renewal experiment may be frozen. This census does not authorize a model, holdout, reviewed-real replay, or production change.",
        "if_fails": "Close route-local authoritative exit ownership at this representation/timing. Do not tune the causal tick, family mix, support thresholds, or consumed seed.",
    }


def _representative_items() -> tuple[Any, ...]:
    counts = {"multi_crossing": 12, "continuous_stream": 4, "local_multiplicity": 12, "handoff_robustness": 8, "dense_crowd": 8, "tangential_edge_transfer": 4}
    items, _ = _selected_items(seed=TECHNICAL_SEED, counts=counts)
    wanted_patterns = {("multi_crossing", "triple_exit_close"), ("multi_crossing", "triple_exit_staggered"), ("local_multiplicity", "local_double_exit"), ("local_multiplicity", "local_exit_single_confuser")}
    wanted_context = {"continuous_stream", "dense_crowd", "handoff_robustness", "tangential_edge_transfer"}
    selected = []
    seen_patterns = set()
    seen_context = set()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        key = (family, pattern)
        if key in wanted_patterns and key not in seen_patterns:
            selected.append(item); seen_patterns.add(key)
        elif family in wanted_context and family not in seen_context:
            selected.append(item); seen_context.add(family)
    if seen_patterns != wanted_patterns or seen_context != wanted_context:
        raise RuntimeError("technical smoke did not find every retained pattern/context")
    return tuple(selected)


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    _base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    original = []
    renumbered = []
    items = _representative_items()
    for index, item in enumerate(items):
        world = _routed_world_for_item(item, prove_feature_parity=(index == 0))
        original.append(world)
        renumbered.append(_renumber_world(world))
    left, _ = _summary(original)
    right, _ = _summary(renumbered)
    if left != right:
        raise AssertionError("numeric route renumbering changed route-support census")
    result = {
        "schema_version": 1,
        "kind": "passage_route_local_exit_support_census_v1_smoke",
        "date": "2026-11-05",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "worlds": len(items),
        "feature_parity": True,
        "route_renumber_invariant": True,
        "source_p065_sha256": source_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "summary": left,
        "policy": "Technical-only smoke. No scientific population inference, model fitting, event emission, threshold selection, holdout, reviewed-real use, or production change.",
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing freeze: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in ("protocol", "population_gate", "family_support_min", "pattern_support_min", "overall_support_min", "helper_sha256", "owner_sources"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"route-support census freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if smoke.get("seed") != TECHNICAL_SEED or smoke.get("helper_sha256") != expected["helper_sha256"]:
        raise RuntimeError("route-support technical smoke does not match helper")
    if freeze.get("technical_smoke_sha256") != sha256_file(SMOKE):
        raise RuntimeError("route-support smoke hash changed after freeze")
    _base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after route-support census freeze")
    items, pattern_population = _selected_items(seed=SCIENTIFIC_SEED, counts=PROTOCOL["source_counts"])
    worlds = []
    started = time.perf_counter()
    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="route-local-exit-support-census-v1"):
        for index, item in enumerate(items, start=1):
            worlds.append(_routed_world_for_item(item))
            if index % 8 == 0 or index == len(items):
                print(json.dumps({"phase": "route_local_exit_support_census", "completed": index, "total": len(items), "seconds": round(time.perf_counter() - started, 3)}), flush=True)
    if source_bindings(scored_runtime_only=True) != owners:
        raise RuntimeError("Passage scored sources changed during route-support census")
    summary, rows = _summary(worlds)
    gate = _gate(summary)
    result = {
        "schema_version": 1,
        "kind": "passage_route_local_exit_support_census_v1_result",
        "date": "2026-11-05",
        "decision": "route_local_support_pass" if gate["pass"] else "route_local_support_reject",
        "seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_p065_sha256": source_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "gate": gate,
        "pattern_population": pattern_population,
        "summary": summary,
        "failure_preview": [row for row in rows if not row["clean_support"]][:40],
        "policy": "Structural census only. No learned model, threshold, event emission, runtime candidate, holdout, reviewed-real evidence, or production change. Synthetic actor identity is scorer-only after runtime-visible route construction.",
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.technical_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True)); return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True)); return
    result = _run()
    print(json.dumps({"decision": result["decision"], "gate": result["gate"], "summary": result["summary"], "result": str(RESULT)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
