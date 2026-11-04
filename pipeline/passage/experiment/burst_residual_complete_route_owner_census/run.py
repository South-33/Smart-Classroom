"""Fresh structural census for complete observation-labeled residual routes.

This helper does not train a model or emit candidate events. Frozen P065 exit
peaks define the qualified burst owner. Canonical P065 event/truth matching
labels only observable exits that P065 missed. Camera-local tracker IDs route an
anonymous sidecar only; numeric ID values never enter a learned tensor.
Synthetic actor identity comes from the scorer-only label ledger aligned to every
runtime observation. It is attached only after runtime-visible routes are built
and is used only to measure structural coverage and route-local timing.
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
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    _match_events_to_truth,
)

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
TRAINING_SOURCE = ROOT / "pipeline/passage/training/train.py"
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-complete-route-owner-census-v4-freeze-20261104.json"
)
SMOKE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-complete-route-owner-census-v4-smoke-20261104.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-complete-route-owner-census-v4-20261104.json"
)

TECHNICAL_SEED = 2026118920
SCIENTIFIC_SEED = 2026118930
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
    "history_ms": 1500.0,
    "wait_ms": 1500.0,
    "close_gap_ms": 750.0,
    "max_residual_events_per_burst": 2,
}
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit", "local_exit_single_confuser"),
}
GATE = {
    "supervised_bursts_min": 90,
    "zero_residual_bursts_min": 40,
    "positive_residual_bursts_min": 20,
    "residual_truth_events_min": 24,
    "triple_exit_close_positive_bursts_min": 6,
    "handoff_zero_residual_bursts_min": 4,
    "count2_bursts_min": 2,
    "residual_truth_route_coverage_min": 0.85,
    "unique_route_owner_fraction_min": 0.80,
    "multi_crossing_route_coverage_min": 0.80,
    "multi_crossing_unique_route_owner_fraction_min": 0.80,
    "local_multiplicity_route_coverage_min": 0.80,
    "local_multiplicity_unique_route_owner_fraction_min": 0.80,
    "triple_exit_close_route_coverage_min": 0.80,
    "triple_exit_close_unique_route_owner_fraction_min": 0.80,
    "count2_complete_route_coverage_min": 0.75,
    "count2_complete_unique_route_coverage_min": 0.75,
    "candidate_set_p95_max": 12,
    "route_last_canonical_association_coverage_min": 0.90,
    "overflow_bursts_max": 0,
}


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
        split="burst-residual-route-owner-census",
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


def _decoded_exit_peaks(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, Any]]:
    probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
    decoders = tuple(
        live.SceneCrossingDecoder(
            thresholds[lane],
            peak_prominence=peak_prominence,
        )
        for lane in range(len(thresholds))
    )
    peaks: list[dict[str, Any]] = []
    for timestamp_ms, scores in zip(
        example.timestamps_ms.tolist(),
        probabilities,
        strict=True,
    ):
        for lane_index, decoder in enumerate(decoders):
            lane_scores = tuple(float(row[lane_index]) for row in scores)
            for decoded in decoder.observe_probabilities(timestamp_ms, lane_scores):
                if decoded.direction != "exit":
                    continue
                peaks.append(
                    {
                        "lane": int(lane_index),
                        "evidence_ms": float(decoded.evidence_timestamp_ms),
                        "decision_ms": float(decoded.decision_timestamp_ms),
                    }
                )
    return sorted(
        peaks,
        key=lambda row: (
            float(row["decision_ms"]),
            float(row["evidence_ms"]),
            int(row["lane"]),
        ),
    )


def _bursts(peaks: Sequence[Mapping[str, Any]]) -> list[dict[str, float]]:
    bursts: list[dict[str, float]] = []
    index = 0
    previous_right = -float("inf")
    while index < len(peaks):
        anchor = peaks[index]
        decision_ms = float(anchor["decision_ms"])
        evidence_ms = float(anchor["evidence_ms"])
        deadline_ms = decision_ms + float(PROTOCOL["wait_ms"])
        while (
            index < len(peaks)
            and float(peaks[index]["decision_ms"]) <= deadline_ms + 1e-9
        ):
            index += 1
        left_ms = max(
            previous_right,
            evidence_ms - float(PROTOCOL["history_ms"]),
        )
        right_ms = evidence_ms + float(PROTOCOL["wait_ms"])
        bursts.append(
            {
                "readout_ms": deadline_ms,
                "left_ms": left_ms,
                "right_ms": right_ms,
            }
        )
        previous_right = right_ms
    return bursts


def _route_times(
    world: RoutedWorld,
    route: int,
    start_ms: float,
    readout_ms: float,
) -> list[float]:
    inside_index = live.CAMERA_ROLES.index("inside")
    coordinates = (world.routes[:, inside_index] == int(route)).nonzero(
        as_tuple=False
    )
    output = []
    for t, _person in coordinates.tolist():
        timestamp = float(world.timestamps_ms[int(t)])
        if start_ms - 1e-9 <= timestamp <= readout_ms + 1e-9:
            output.append(timestamp)
    return output


def _renumber_world(world: RoutedWorld) -> RoutedWorld:
    values = sorted(
        int(value)
        for value in torch.unique(world.routes[world.routes >= 0]).tolist()
    )
    mapping = {value: 1009 + index * 37 for index, value in enumerate(values)}
    routes = world.routes.clone()
    for old, new in mapping.items():
        routes[world.routes == old] = new
    return replace(
        world,
        routes=routes,
        route_actor_ids={
            mapping.get(route, route): actors
            for route, actors in world.route_actor_ids.items()
        },
    )


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = min(
        len(ordered) - 1,
        int(round(float(fraction) * (len(ordered) - 1))),
    )
    return float(ordered[index])


def _new_group() -> dict[str, Any]:
    return {
        "supervised_bursts": 0,
        "zero_residual_bursts": 0,
        "positive_residual_bursts": 0,
        "residual_truth_events": 0,
        "represented_residual_truth_events": 0,
        "uniquely_owned_residual_truth_events": 0,
        "count2_bursts": 0,
        "count2_complete_route_bursts": 0,
        "count2_complete_unique_route_bursts": 0,
        "overflow_bursts": 0,
        "candidate_set_sizes": [],
        "nearest_route_observation_abs_ms": [],
        "best_route_last_observation_abs_ms": [],
        "route_last_canonical_association_hits": 0,
        "route_last_canonical_association_total": 0,
    }


def _add_burst(group: dict[str, Any], burst: Mapping[str, Any]) -> None:
    group["supervised_bursts"] += 1
    residual_count = int(burst["residual_count"])
    group["zero_residual_bursts"] += int(residual_count == 0)
    group["positive_residual_bursts"] += int(residual_count > 0)
    group["residual_truth_events"] += residual_count
    group["represented_residual_truth_events"] += int(
        burst["represented_truths"]
    )
    group["uniquely_owned_residual_truth_events"] += int(
        burst["unique_truths"]
    )
    group["count2_bursts"] += int(residual_count == 2)
    group["count2_complete_route_bursts"] += int(
        residual_count == 2 and burst["complete_route_coverage"]
    )
    group["count2_complete_unique_route_bursts"] += int(
        residual_count == 2 and burst["complete_unique_route_coverage"]
    )
    group["overflow_bursts"] += int(
        residual_count > int(PROTOCOL["max_residual_events_per_burst"])
    )
    group["candidate_set_sizes"].append(int(burst["candidate_set_size"]))
    group["nearest_route_observation_abs_ms"].extend(
        float(value) for value in burst["nearest_errors"]
    )
    group["best_route_last_observation_abs_ms"].extend(
        float(value) for value in burst["last_errors"]
    )
    group["route_last_canonical_association_hits"] += int(
        burst["canonical_hits"]
    )
    group["route_last_canonical_association_total"] += int(
        burst["canonical_total"]
    )


def _finalize_group(group: Mapping[str, Any]) -> dict[str, Any]:
    residual = int(group["residual_truth_events"])
    count2 = int(group["count2_bursts"])
    canonical_total = int(group["route_last_canonical_association_total"])
    candidate_sizes = [
        float(value) for value in group["candidate_set_sizes"]
    ]
    nearest = [
        float(value) for value in group["nearest_route_observation_abs_ms"]
    ]
    last = [
        float(value)
        for value in group["best_route_last_observation_abs_ms"]
    ]
    return {
        "supervised_bursts": int(group["supervised_bursts"]),
        "zero_residual_bursts": int(group["zero_residual_bursts"]),
        "positive_residual_bursts": int(group["positive_residual_bursts"]),
        "residual_truth_events": residual,
        "represented_residual_truth_events": int(
            group["represented_residual_truth_events"]
        ),
        "uniquely_owned_residual_truth_events": int(
            group["uniquely_owned_residual_truth_events"]
        ),
        "residual_truth_route_coverage": (
            int(group["represented_residual_truth_events"]) / residual
            if residual
            else None
        ),
        "unique_route_owner_fraction": (
            int(group["uniquely_owned_residual_truth_events"]) / residual
            if residual
            else None
        ),
        "count2_bursts": count2,
        "count2_complete_route_bursts": int(
            group["count2_complete_route_bursts"]
        ),
        "count2_complete_route_coverage": (
            int(group["count2_complete_route_bursts"]) / count2
            if count2
            else None
        ),
        "count2_complete_unique_route_bursts": int(
            group["count2_complete_unique_route_bursts"]
        ),
        "count2_complete_unique_route_coverage": (
            int(group["count2_complete_unique_route_bursts"]) / count2
            if count2
            else None
        ),
        "overflow_bursts": int(group["overflow_bursts"]),
        "candidate_set_size": {
            "min": int(min(candidate_sizes)) if candidate_sizes else 0,
            "median": _quantile(candidate_sizes, 0.5),
            "p95": _quantile(candidate_sizes, 0.95),
            "max": int(max(candidate_sizes)) if candidate_sizes else 0,
        },
        "nearest_route_observation_abs_ms": {
            "median": _quantile(nearest, 0.5),
            "p95": _quantile(nearest, 0.95),
            "max": max(nearest) if nearest else None,
        },
        "best_route_last_observation_abs_ms": {
            "median": _quantile(last, 0.5),
            "p95": _quantile(last, 0.95),
            "max": max(last) if last else None,
        },
        "route_last_canonical_association_coverage": (
            int(group["route_last_canonical_association_hits"])
            / canonical_total
            if canonical_total
            else None
        ),
    }


@torch.inference_mode()
def _world_bursts(
    base: live.SceneCrossingDirectionalModel,
    world: RoutedWorld,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> tuple[list[dict[str, Any]], int]:
    example = _example(world)
    logits = training._logits_for_examples(
        base,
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
    observable_exit_truths = [
        truth
        for truth in exit_truths
        if truth.key in example.observable_event_keys
    ]
    exit_events = [
        event for event in baseline_events if event.direction == "exit"
    ]
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        exit_events,
        observable_exit_truths,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    matched_exit_keys = frozenset(
        observable_exit_truths[index].key for index in matched_truth
    )
    inside_index = live.CAMERA_ROLES.index("inside")
    output: list[dict[str, Any]] = []
    excluded_unobservable = 0
    peaks = _decoded_exit_peaks(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )
    for burst in _bursts(peaks):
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
        if not all(
            truth.key in example.observable_event_keys for truth in physical
        ):
            excluded_unobservable += 1
            continue
        residual = [
            truth
            for truth in physical
            if truth.key in example.observable_event_keys
            and truth.key not in matched_exit_keys
        ]
        time_mask = (
            (world.timestamps_ms >= interval_start - 1e-9)
            & (world.timestamps_ms <= readout + 1e-9)
        )
        route_values = world.routes[time_mask, inside_index]
        candidate_routes = sorted(
            int(value)
            for value in torch.unique(
                route_values[route_values >= 0]
            ).tolist()
        )
        actor_to_routes: dict[str, list[int]] = defaultdict(list)
        for route in candidate_routes:
            actors = world.route_actor_ids.get(route, frozenset())
            if len(actors) == 1:
                actor_to_routes[next(iter(actors))].append(route)
        represented = 0
        unique = 0
        nearest_errors: list[float] = []
        last_errors: list[float] = []
        canonical_hits = 0
        canonical_total = 0
        residual_actors: list[str] = []
        for truth in residual:
            actor = str(truth.actor_id)
            residual_actors.append(actor)
            owned_routes = actor_to_routes.get(actor, [])
            if not owned_routes:
                continue
            represented += 1
            unique += int(len(owned_routes) == 1)
            route_times = [
                _route_times(
                    world,
                    route,
                    interval_start,
                    readout,
                )
                for route in owned_routes
            ]
            observations = [
                timestamp
                for times in route_times
                for timestamp in times
            ]
            if observations:
                nearest_errors.append(
                    min(
                        abs(timestamp - float(truth.timestamp_ms))
                        for timestamp in observations
                    )
                )
            route_last = [max(times) for times in route_times if times]
            if route_last:
                best_last_error = min(
                    abs(timestamp - float(truth.timestamp_ms))
                    for timestamp in route_last
                )
                last_errors.append(best_last_error)
                canonical_total += 1
                canonical_hits += int(
                    best_last_error
                    <= float(DEFAULT_EVENT_ASSOCIATION_MS) + 1e-9
                )
        output.append(
            {
                "world_id": world.world_id,
                "family": world.family,
                "pattern": world.pattern,
                "residual_count": len(residual),
                "residual_actor_count": len(set(residual_actors)),
                "represented_truths": represented,
                "unique_truths": unique,
                "complete_route_coverage": (
                    bool(residual) and represented == len(residual)
                ),
                "complete_unique_route_coverage": (
                    bool(residual) and unique == len(residual)
                ),
                "candidate_set_size": len(candidate_routes),
                "nearest_errors": nearest_errors,
                "last_errors": last_errors,
                "canonical_hits": canonical_hits,
                "canonical_total": canonical_total,
            }
        )
    return output, excluded_unobservable


def _summarize(
    rows: Sequence[Mapping[str, Any]],
    *,
    worlds: int,
    excluded_unobservable: int,
) -> dict[str, Any]:
    overall = _new_group()
    by_family: dict[str, dict[str, Any]] = defaultdict(_new_group)
    by_pattern: dict[str, dict[str, Any]] = defaultdict(_new_group)
    for row in rows:
        _add_burst(overall, row)
        _add_burst(by_family[str(row["family"])], row)
        _add_burst(by_pattern[str(row["pattern"])], row)
    return {
        "worlds": int(worlds),
        "excluded_unobservable_bursts": int(excluded_unobservable),
        "overall": _finalize_group(overall),
        "by_family": {
            key: _finalize_group(value)
            for key, value in sorted(by_family.items())
        },
        "by_pattern": {
            key: _finalize_group(value)
            for key, value in sorted(by_pattern.items())
        },
    }


def _gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    overall = summary["overall"]
    multi = summary["by_family"].get("multi_crossing", {})
    local = summary["by_family"].get("local_multiplicity", {})
    handoff = summary["by_family"].get("handoff_robustness", {})
    triple = summary["by_pattern"].get("triple_exit_close", {})
    checks = {
        "supervised_bursts": int(overall.get("supervised_bursts", 0))
        >= int(GATE["supervised_bursts_min"]),
        "zero_residual_bursts": int(
            overall.get("zero_residual_bursts", 0)
        )
        >= int(GATE["zero_residual_bursts_min"]),
        "positive_residual_bursts": int(
            overall.get("positive_residual_bursts", 0)
        )
        >= int(GATE["positive_residual_bursts_min"]),
        "residual_truth_events": int(overall.get("residual_truth_events", 0))
        >= int(GATE["residual_truth_events_min"]),
        "triple_exit_close_positive_bursts": int(
            triple.get("positive_residual_bursts", 0)
        )
        >= int(GATE["triple_exit_close_positive_bursts_min"]),
        "handoff_zero_residual_bursts": int(
            handoff.get("zero_residual_bursts", 0)
        )
        >= int(GATE["handoff_zero_residual_bursts_min"]),
        "count2_bursts": int(overall.get("count2_bursts", 0))
        >= int(GATE["count2_bursts_min"]),
        "overall_route_coverage": float(
            overall.get("residual_truth_route_coverage") or 0.0
        )
        >= float(GATE["residual_truth_route_coverage_min"]),
        "overall_unique_route_ownership": float(
            overall.get("unique_route_owner_fraction") or 0.0
        )
        >= float(GATE["unique_route_owner_fraction_min"]),
        "multi_route_coverage": float(
            multi.get("residual_truth_route_coverage") or 0.0
        )
        >= float(GATE["multi_crossing_route_coverage_min"]),
        "multi_unique_route_ownership": float(
            multi.get("unique_route_owner_fraction") or 0.0
        )
        >= float(GATE["multi_crossing_unique_route_owner_fraction_min"]),
        "local_route_coverage": float(
            local.get("residual_truth_route_coverage") or 0.0
        )
        >= float(GATE["local_multiplicity_route_coverage_min"]),
        "local_unique_route_ownership": float(
            local.get("unique_route_owner_fraction") or 0.0
        )
        >= float(GATE["local_multiplicity_unique_route_owner_fraction_min"]),
        "triple_route_coverage": float(
            triple.get("residual_truth_route_coverage") or 0.0
        )
        >= float(GATE["triple_exit_close_route_coverage_min"]),
        "triple_unique_route_ownership": float(
            triple.get("unique_route_owner_fraction") or 0.0
        )
        >= float(GATE["triple_exit_close_unique_route_owner_fraction_min"]),
        "count2_complete_route_coverage": float(
            overall.get("count2_complete_route_coverage") or 0.0
        )
        >= float(GATE["count2_complete_route_coverage_min"]),
        "count2_complete_unique_route_coverage": float(
            overall.get("count2_complete_unique_route_coverage") or 0.0
        )
        >= float(GATE["count2_complete_unique_route_coverage_min"]),
        "candidate_set_p95": float(
            overall.get("candidate_set_size", {}).get("p95") or math.inf
        )
        <= float(GATE["candidate_set_p95_max"]),
        "route_last_canonical_association": float(
            overall.get("route_last_canonical_association_coverage") or 0.0
        )
        >= float(GATE["route_last_canonical_association_coverage_min"]),
        "overflow": int(overall.get("overflow_bursts", 0))
        <= int(GATE["overflow_bursts_max"]),
    }
    unique_checks = {
        "overall_unique_route_ownership",
        "multi_unique_route_ownership",
        "local_unique_route_ownership",
        "triple_unique_route_ownership",
        "count2_complete_unique_route_coverage",
    }
    any_route_pass = all(
        passed for name, passed in checks.items() if name not in unique_checks
    )
    return {
        "pass": all(checks.values()),
        "any_route_pass": any_route_pass,
        "checks": checks,
    }


def _freeze_payload() -> dict[str, Any]:
    owners = source_bindings(scored_runtime_only=True)
    return {
        "schema_version": 1,
        "kind": "passage_burst_residual_complete_route_owner_census_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_scientific_generation",
        "question": (
            "When scorer identity is attached from every aligned synthetic "
            "runtime observation, do P065-missed observable exits regain stable "
            "camera-local route ownership, or are they still split across "
            "multiple fragments or absent from runtime-visible routes?"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SOURCE),
        },
        "protocol": PROTOCOL,
        "gate": GATE,
        "technical_seed": TECHNICAL_SEED,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "training_source": {
            "path": str(TRAINING_SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(TRAINING_SOURCE),
        },
        "qualified_burst_owner": {
            "result": (
                "pipeline/passage/benchmark/receipts/"
                "pre-settlement-burst-stratified-census-20261104.json"
            ),
            "seed": 2026118190,
            "decision": "burst_anchor_information_pass",
        },
        "capacity_evidence": {
            "freeze": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-target-shape-census-v2-freeze-20261104.json"
            ),
            "result": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-target-shape-census-v2-20261104.json"
            ),
            "seed": 2026118630,
            "max_residual_events_per_burst": 2,
        },
        "rejected_sparse_route_pointer": {
            "result": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-route-pointer-information-v4-result-20261104.json"
            ),
            "seed_chain": [2026118791, 2026118792, 2026118793],
            "lesson": (
                "The unique-route pointer stopped before independent-dev scoring "
                "because sparse lifecycle-window labels covered only 65.4% of "
                "fresh dev positives. This census changes only the offline label "
                "ledger and does not replay consumed dev."
            ),
        },
        "supersedes_pre_opt_in_smoke": {
            "receipt": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-complete-route-owner-census-opt-in-refreeze-"
                "20261104.json"
            ),
            "technical_smoke": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-complete-route-owner-census-smoke-"
                "20261104.json"
            ),
            "technical_seed": 2026118860,
            "retired_unused_scientific_seed": 2026118870,
            "reason": (
                "The first complete-ledger smoke ran before scorer-label retention "
                "was made opt-in. The final API keeps default training builds "
                "identity-free and retains scorer labels only for this diagnostic, "
                "so the earlier smoke cannot bind the final helper bytes."
            ),
        },
        "supersedes_unbound_training_dependency": {
            "receipt": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-complete-route-owner-census-v2-training-"
                "binding-abort-20261104.json"
            ),
            "technical_seed": 2026118880,
            "retired_unused_scientific_seed": 2026118890,
            "reason": (
                "The v2 helper and technical smoke used the final opt-in scorer-"
                "label API, but the freeze did not bind pipeline/passage/training/"
                "train.py. V3 binds that dependency explicitly and uses fresh seeds."
            ),
        },
        "supersedes_late_lock_collision": {
            "receipt": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-complete-route-owner-census-v3-lock-"
                "collision-abort-20261104.json"
            ),
            "technical_seed": 2026118900,
            "consumed_scientific_seed": 2026118910,
            "reason": (
                "V3 selected its fresh scientific items before acquiring the "
                "heavy Passage lock. A concurrently running older census caused "
                "the lock acquisition to fail after item generation. V4 acquires "
                "the lock before any scientific seed is used."
            ),
        },
        "prior_census_caveat": {
            "receipt": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-route-owner-census-scorer-alignment-caveat-"
                "20261104.json"
            ),
            "seed": 2026118710,
            "use": "design_motivation_only_not_scientific_authority",
        },
        "identity_policy": (
            "Camera-local tracker IDs are equality/routing keys only. Numeric "
            "values never enter learned tensors. Synthetic actor identity is "
            "scorer-only after runtime-visible routes are built and is read from "
            "the complete aligned synthetic observation ledger. No cross-camera "
            "recognition, re-ID, or persistent identity is used."
        ),
        "route_window": (
            "Candidate inside routes are those represented from the frozen burst "
            "interval start through its frozen causal readout. No boundary is "
            "selected from this census."
        ),
        "timing_measure": (
            "For each scorer-owned residual actor, measure nearest route token "
            "and the best owned route's last represented timestamp against "
            "physical truth. The only timing gate is the existing canonical "
            "Passage event-association window; tighter errors are descriptive only."
        ),
        "if_passes": (
            "If both any-route and unique-route gates pass, one separately frozen "
            "fresh route-pointer retry is justified. If any-route gates pass but "
            "unique-route gates fail, only a set-valued fragmented-route target is "
            "supported for further design. No outcome authorizes runtime or holdout."
        ),
        "if_fails": (
            "If any-route gates fail, close route-owned residuals. Do not tune the "
            "frozen burst window, candidate-set bound, or coverage thresholds on "
            "this seed."
        ),
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": owners,
    }


def _representative_items() -> tuple[Any, ...]:
    counts = {
        "multi_crossing": 12,
        "continuous_stream": 4,
        "local_multiplicity": 12,
        "handoff_robustness": 8,
        "dense_crowd": 8,
        "tangential_edge_transfer": 4,
    }
    items, _ = _selected_items(seed=TECHNICAL_SEED, counts=counts)
    wanted_patterns = {
        ("multi_crossing", "triple_exit_close"),
        ("multi_crossing", "triple_exit_staggered"),
        ("local_multiplicity", "local_double_exit"),
        ("local_multiplicity", "local_exit_single_confuser"),
    }
    wanted_context = {
        "continuous_stream",
        "dense_crowd",
        "handoff_robustness",
        "tangential_edge_transfer",
    }
    selected = []
    seen_patterns = set()
    seen_context = set()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        key = (family, pattern)
        if key in wanted_patterns and key not in seen_patterns:
            selected.append(item)
            seen_patterns.add(key)
        elif family in wanted_context and family not in seen_context:
            selected.append(item)
            seen_context.add(family)
    if seen_patterns != wanted_patterns or seen_context != wanted_context:
        raise RuntimeError(
            "technical smoke did not find every retained pattern/context"
        )
    return tuple(selected)


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    thresholds = tuple(
        tuple(float(value) for value in row)
        for row in metadata["thresholds"]
    )
    prominence = float(metadata["architecture"]["peak_prominence"])
    original_rows = []
    renumbered_rows = []
    original_excluded = 0
    renumbered_excluded = 0
    items = _representative_items()
    for index, item in enumerate(items):
        world = _routed_world_for_item(
            item,
            prove_feature_parity=(index == 0),
        )
        rows, excluded = _world_bursts(
            base,
            world,
            thresholds=thresholds,
            peak_prominence=prominence,
        )
        original_rows.extend(rows)
        original_excluded += excluded
        rows2, excluded2 = _world_bursts(
            base,
            _renumber_world(world),
            thresholds=thresholds,
            peak_prominence=prominence,
        )
        renumbered_rows.extend(rows2)
        renumbered_excluded += excluded2
    left = _summarize(
        original_rows,
        worlds=len(items),
        excluded_unobservable=original_excluded,
    )
    right = _summarize(
        renumbered_rows,
        worlds=len(items),
        excluded_unobservable=renumbered_excluded,
    )
    if left != right:
        raise AssertionError("numeric route renumbering changed structural census")
    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_complete_route_owner_census_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "worlds": len(items),
        "feature_parity": True,
        "route_renumber_invariant": True,
        "source_p065_sha256": source_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "training_source_sha256": sha256_file(TRAINING_SOURCE),
        "summary": left,
        "policy": (
            "Technical-only smoke. No scientific population inference, model "
            "fitting, threshold selection, candidate scoring, holdout, runtime "
            "change, or reviewed-real data."
        ),
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing freeze: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in (
        "protocol",
        "gate",
        "helper_sha256",
        "owner_sources",
        "training_source",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"route-owner census freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        smoke.get("seed") != TECHNICAL_SEED
        or smoke.get("helper_sha256") != expected["helper_sha256"]
        or smoke.get("training_source_sha256")
        != expected["training_source"]["sha256"]
    ):
        raise RuntimeError("route-owner technical smoke does not match helper")
    with exclusive_heavy_job(
        ROOT,
        action="burst-residual-complete-route-owner-census",
    ):
        base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
        if source_sha != freeze["production_baseline"]["sha256"]:
            raise RuntimeError("P065 changed after route-owner census freeze")
        thresholds = tuple(
            tuple(float(value) for value in row)
            for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        items, pattern_population = _selected_items(
            seed=SCIENTIFIC_SEED,
            counts=PROTOCOL["source_counts"],
        )
        rows = []
        excluded = 0
        started = time.perf_counter()
        owners = source_bindings(scored_runtime_only=True)
        for index, item in enumerate(items, start=1):
            world = _routed_world_for_item(item)
            burst_rows, row_excluded = _world_bursts(
                base,
                world,
                thresholds=thresholds,
                peak_prominence=prominence,
            )
            rows.extend(burst_rows)
            excluded += row_excluded
            if index % 8 == 0 or index == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "burst_residual_route_owner_census",
                            "completed": index,
                            "total": len(items),
                            "seconds": round(
                                time.perf_counter() - started,
                                3,
                            ),
                        }
                    ),
                    flush=True,
                )
        if source_bindings(scored_runtime_only=True) != owners:
            raise RuntimeError("Passage scored sources changed during census")
    summary = _summarize(
        rows,
        worlds=len(items),
        excluded_unobservable=excluded,
    )
    gate = _gate(summary)
    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_complete_route_owner_census",
        "date": "2026-11-04",
        "decision": (
            "unique_route_ownership_pass"
            if gate["pass"]
            else (
                "fragmented_route_set_signal"
                if gate["any_route_pass"]
                else "complete_route_ownership_reject"
            )
        ),
        "seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_p065_sha256": source_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "training_source_sha256": sha256_file(TRAINING_SOURCE),
        "protocol": PROTOCOL,
        "gate": gate,
        "pattern_population": pattern_population,
        "summary": summary,
        "policy": (
            "Structural census only. No learned model, probability threshold, "
            "event emission, runtime candidate, holdout, or reviewed-real "
            "evidence. Synthetic actor identity is scorer-only after "
            "runtime-visible route construction. The scorer ledger covers every "
            "aligned runtime observation and is never a runtime model input."
        ),
    }
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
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
                "summary": result["summary"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
