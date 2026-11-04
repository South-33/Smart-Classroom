"""Structural census for subtracting routes already explained by P065 events.

P065 remains exact. A diagnostic settlement subclass records the camera-local
endpoint track keys used by each confirmed P065 exit. Numeric tracker IDs are
used only as routing keys and never as learned values. Synthetic actor identity
is joined only after runtime-visible routes are built, solely to measure whether
an observable residual exit still has a distinct unclaimed source route.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.runtime_replay import replay_runtime_tape, settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-event-explained-route-census-v1-freeze-20261105.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/burst-event-explained-route-census-v1-smoke-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-event-explained-route-census-v1-20261105.json"

TECHNICAL_SEED = 2026120320
SCIENTIFIC_SEED = 2026120321
SOURCE_FPS = (15.0, 20.0, 30.0)
SOURCE_COUNTS = {
    "multi_crossing": 144,
    "continuous_stream": 24,
    "local_multiplicity": 144,
    "handoff_robustness": 8,
    "dense_crowd": 96,
    "tangential_edge_transfer": 16,
}
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit", "local_exit_single_confuser"),
}
HISTORY_MS = 1500.0
WAIT_MS = 1500.0
MAX_RESIDUAL_EVENTS = 2

GATE = {
    "supervised_bursts_min": 120,
    "positive_bursts_min": 24,
    "multi_positive_bursts_min": 10,
    "local_positive_bursts_min": 6,
    "positive_with_owner_event_min": 16,
    "positive_owner_source_complete_fraction_min": 0.80,
    "residual_truth_unclaimed_source_coverage_min": 0.80,
    "multi_residual_truth_unclaimed_source_coverage_min": 0.75,
    "count_two_positive_bursts_min": 3,
    "count_two_complete_unclaimed_fraction_min": 0.67,
    "unclaimed_route_count_p95_max": 16,
    "overflow_bursts_max": 0,
}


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
    route_labels: dict[tuple[str, str, int], int]
    route_actor_ids: dict[tuple[str, int], frozenset[str]]


class RoutedCollector:
    """Exact P065 feature stream plus camera-local route routing sidecar."""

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
            keys.extend(key for _age, key in lost[: live.MAX_PEOPLE - len(keys)])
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


def _routed_world_for_item(item, *, prove_feature_parity: bool = False) -> RoutedWorld:
    build = training.samples_for_world(
        item,
        start_observe_seconds=1.0,
        retain_scorer_labels=True,
    )
    if build.tape is None:
        raise RuntimeError("event-explained world did not retain runtime tape")
    collector = RoutedCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("event-explained feature clock emitted no frames")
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
        raise RuntimeError("scorer ledger does not align with runtime tape")
    route_actor: dict[tuple[str, int], set[str]] = defaultdict(set)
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
            raise RuntimeError("scorer ledger key diverged from runtime tape")
        role = str(label["camera_role"])
        route = collector.route_labels.get(
            (role, str(label["slot_id"]), int(label["local_track_id"]))
        )
        if route is None:
            continue
        sources = label.get("actor_ids")
        if isinstance(sources, Sequence) and not isinstance(sources, (str, bytes)):
            actor_ids = {str(value) for value in sources if value is not None}
        else:
            actor = label.get("actor_id")
            actor_ids = set() if actor is None else {str(actor)}
        route_actor[(role, int(route))].update(actor_ids)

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
        route_labels=dict(collector.route_labels),
        route_actor_ids={
            key: frozenset(values) for key, values in route_actor.items()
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


class OwnershipSettlement(live.SceneCrossingSettlement):
    """Production settlement plus diagnosis-only endpoint ownership capture."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.emissions: list[dict[str, Any]] = []

    def _emit_decoded(
        self,
        *,
        lane_index: int,
        decoded: live.DecodedCrossing,
        emitted_at_ms: float,
        event_timestamp_ms: float | None = None,
        support_pair: tuple[float, int, float, int] | None = None,
    ) -> None:
        source_key = destination_key = None
        if support_pair is not None:
            source_lifecycle = self._support_edge_lifecycle.get(int(support_pair[1]))
            destination_lifecycle = self._support_edge_lifecycle.get(int(support_pair[3]))
            if source_lifecycle is not None:
                source_key = (
                    str(source_lifecycle.camera_role),
                    str(source_lifecycle.slot_id),
                    int(source_lifecycle.local_track_id),
                )
            if destination_lifecycle is not None:
                destination_key = (
                    str(destination_lifecycle.camera_role),
                    str(destination_lifecycle.slot_id),
                    int(destination_lifecycle.local_track_id),
                )
        super()._emit_decoded(
            lane_index=lane_index,
            decoded=decoded,
            emitted_at_ms=emitted_at_ms,
            event_timestamp_ms=event_timestamp_ms,
            support_pair=support_pair,
        )
        self.emissions.append(
            {
                "lane": int(lane_index),
                "direction": str(decoded.direction),
                "evidence_ms": float(decoded.evidence_timestamp_ms),
                "decision_ms": float(decoded.decision_timestamp_ms),
                "source_key": source_key,
                "destination_key": destination_key,
            }
        )


@torch.inference_mode()
def _settlement_replay(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> tuple[tuple[Any, ...], list[dict[str, Any]]]:
    frames = training._calibration_frames(example)
    probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
    settlement = OwnershipSettlement(
        run_id=example.world_id,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )
    for index, (frame, scores) in enumerate(zip(frames, probabilities, strict=True)):
        if example.endpoint_edges:
            settlement._record_support_endpoint_lifecycle(example.endpoint_edges[index])
        settlement.settle_frame(frame, scores)
    if frames:
        settlement.flush(frames[-1].timestamp_ms + settlement.settle_ms)
    events = settled_events_from_snapshot(
        {"events": list(settlement._events)},
        stream_id=example.world_id,
    )
    return events, list(settlement.emissions)


def _decoded_exit_peaks(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, float]]:
    probabilities = torch.sigmoid(logits.detach().cpu()).tolist()
    decoders = tuple(
        live.SceneCrossingDecoder(thresholds[lane], peak_prominence=peak_prominence)
        for lane in range(len(thresholds))
    )
    peaks: list[dict[str, float]] = []
    for timestamp_ms, scores in zip(example.timestamps_ms.tolist(), probabilities, strict=True):
        for lane_index, decoder in enumerate(decoders):
            lane_scores = tuple(float(row[lane_index]) for row in scores)
            for decoded in decoder.observe_probabilities(timestamp_ms, lane_scores):
                if decoded.direction == "exit":
                    peaks.append(
                        {
                            "lane": float(lane_index),
                            "evidence_ms": float(decoded.evidence_timestamp_ms),
                            "decision_ms": float(decoded.decision_timestamp_ms),
                        }
                    )
    return sorted(peaks, key=lambda row: (row["decision_ms"], row["evidence_ms"], row["lane"]))


def _bursts(peaks: Sequence[Mapping[str, float]]) -> list[dict[str, float]]:
    output: list[dict[str, float]] = []
    index = 0
    previous_right = -float("inf")
    while index < len(peaks):
        anchor = peaks[index]
        decision_ms = float(anchor["decision_ms"])
        evidence_ms = float(anchor["evidence_ms"])
        deadline_ms = decision_ms + WAIT_MS
        while index < len(peaks) and float(peaks[index]["decision_ms"]) <= deadline_ms + 1e-9:
            index += 1
        left_ms = max(previous_right, evidence_ms - HISTORY_MS)
        right_ms = evidence_ms + WAIT_MS
        output.append(
            {
                "anchor_evidence_ms": evidence_ms,
                "readout_ms": deadline_ms,
                "left_ms": left_ms,
                "right_ms": right_ms,
            }
        )
        previous_right = right_ms
    return output


def _routes_in_interval(world: RoutedWorld, *, role: str, start: float, end: float) -> set[int]:
    camera = list(live.CAMERA_ROLES).index(role)
    indices = (
        (world.timestamps_ms >= start - 1e-9)
        & (world.timestamps_ms <= end + 1e-9)
    ).nonzero(as_tuple=False).flatten().tolist()
    output: set[int] = set()
    for time_index in indices:
        valid = world.people_mask[time_index, camera]
        routes = world.routes[time_index, camera]
        for slot in valid.nonzero(as_tuple=False).flatten().tolist():
            route = int(routes[slot].item())
            if route >= 0:
                output.add(route)
    return output


@torch.inference_mode()
def _world_rows(
    base: live.SceneCrossingDirectionalModel,
    world: RoutedWorld,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> tuple[list[dict[str, Any]], int]:
    example = _example(world)
    logits = training._logits_for_examples(base, [example], device=torch.device("cpu"))[0]
    events, emissions = _settlement_replay(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )
    exit_truths = [truth for truth in example.truth_events if truth.direction == "exit"]
    exit_events = [event for event in events if event.direction == "exit"]
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        exit_events,
        exit_truths,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    matched_keys = frozenset(exit_truths[index].key for index in matched_truth)
    physical = sorted(
        (
            float(truth.timestamp_ms),
            truth.key in example.observable_event_keys,
            truth.key not in matched_keys,
            str(truth.actor_id),
        )
        for truth in exit_truths
    )
    rows: list[dict[str, Any]] = []
    overflow = 0
    for burst_index, burst in enumerate(
        _bursts(
            _decoded_exit_peaks(
                example,
                logits,
                thresholds=thresholds,
                peak_prominence=peak_prominence,
            )
        )
    ):
        start = float(burst["left_ms"])
        end = float(burst["right_ms"])
        truths = [item for item in physical if start < item[0] <= end + 1e-9]
        supervised = all(item[1] for item in truths)
        residual = [item for item in truths if item[1] and item[2]]
        if not supervised:
            continue
        overflow += int(len(residual) > MAX_RESIDUAL_EVENTS)
        owner_emissions = [
            emission
            for emission in emissions
            if emission["direction"] == "exit"
            and start < float(emission["evidence_ms"]) <= end + 1e-9
        ]
        owner_source_routes: set[int] = set()
        owner_destination_routes: set[int] = set()
        for emission in owner_emissions:
            source_key = emission["source_key"]
            destination_key = emission["destination_key"]
            if source_key is not None:
                route = world.route_labels.get(source_key)
                if route is not None:
                    owner_source_routes.add(int(route))
            if destination_key is not None:
                route = world.route_labels.get(destination_key)
                if route is not None:
                    owner_destination_routes.add(int(route))

        inside_routes = _routes_in_interval(world, role="inside", start=start, end=end)
        outside_routes = _routes_in_interval(world, role="outside", start=start, end=end)
        unclaimed_inside = inside_routes - owner_source_routes
        unclaimed_outside = outside_routes - owner_destination_routes

        covered_routes: list[int] = []
        residual_actor_ids = [item[3] for item in residual]
        for actor_id in residual_actor_ids:
            candidates = [
                route
                for route in sorted(unclaimed_inside)
                if world.route_actor_ids.get(("inside", route), frozenset())
                == frozenset((actor_id,))
            ]
            if candidates:
                covered_routes.append(candidates[0])
        distinct_covered = len(set(covered_routes))
        rows.append(
            {
                "world_id": world.world_id,
                "family": world.family,
                "pattern": world.pattern,
                "burst_index": int(burst_index),
                "residual_count": min(len(residual), MAX_RESIDUAL_EVENTS),
                "owner_event_count": len(owner_emissions),
                "owner_source_route_count": len(owner_source_routes),
                "owner_destination_route_count": len(owner_destination_routes),
                "owner_source_complete": bool(owner_emissions)
                and len(owner_source_routes) == len(owner_emissions),
                "owner_destination_complete": bool(owner_emissions)
                and len(owner_destination_routes) == len(owner_emissions),
                "inside_route_count": len(inside_routes),
                "outside_route_count": len(outside_routes),
                "unclaimed_inside_route_count": len(unclaimed_inside),
                "unclaimed_outside_route_count": len(unclaimed_outside),
                "residual_truth_count": len(residual),
                "residual_truth_unclaimed_source_covered": distinct_covered,
                "residual_complete_unclaimed_source": (
                    len(residual) > 0 and distinct_covered == len(residual)
                ),
            }
        )
    return rows, overflow


def _selected_items(seed: int, counts: Mapping[str, int]) -> tuple[tuple[Any, ...], dict[str, int]]:
    items = build_curriculum(
        split="burst-event-explained-route-census",
        counts=_counts(counts),
        base_seed=int(seed),
    )
    selected: list[Any] = []
    patterns: Counter[tuple[str, str]] = Counter()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        allowed = PATTERN_SELECTION.get(family)
        if allowed is not None and pattern not in allowed:
            continue
        patterns[(family, pattern)] += 1
        selected.append(training._apply_source_fps_domain_randomization(item, SOURCE_FPS))
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(patterns.items())
    }


def _quantile(values: Sequence[int], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * q))))
    return ordered[index]


def _summary(rows: Sequence[Mapping[str, Any]], overflow: int) -> dict[str, Any]:
    supervised = len(rows)
    positive = [row for row in rows if int(row["residual_count"]) > 0]
    positive_with_owner = [row for row in positive if int(row["owner_event_count"]) > 0]
    owner_source_complete = [row for row in positive_with_owner if row["owner_source_complete"]]
    residual_truths = sum(int(row["residual_truth_count"]) for row in owner_source_complete)
    residual_covered = sum(
        int(row["residual_truth_unclaimed_source_covered"])
        for row in owner_source_complete
    )
    count_two = [row for row in owner_source_complete if int(row["residual_count"]) == 2]

    by_family: dict[str, Any] = {}
    for family in sorted({str(row["family"]) for row in rows}):
        family_rows = [row for row in rows if row["family"] == family]
        family_positive = [row for row in family_rows if int(row["residual_count"]) > 0]
        family_owner = [
            row
            for row in family_positive
            if int(row["owner_event_count"]) > 0 and row["owner_source_complete"]
        ]
        truths = sum(int(row["residual_truth_count"]) for row in family_owner)
        covered = sum(
            int(row["residual_truth_unclaimed_source_covered"])
            for row in family_owner
        )
        by_family[family] = {
            "supervised_bursts": len(family_rows),
            "positive_bursts": len(family_positive),
            "positive_owner_source_complete": len(family_owner),
            "residual_truths_under_complete_owner": truths,
            "residual_truth_unclaimed_source_covered": covered,
            "residual_truth_unclaimed_source_coverage": (
                None if truths == 0 else covered / truths
            ),
        }

    return {
        "supervised_bursts": supervised,
        "positive_bursts": len(positive),
        "negative_bursts": supervised - len(positive),
        "positive_with_owner_event": len(positive_with_owner),
        "positive_owner_source_complete": len(owner_source_complete),
        "positive_owner_source_complete_fraction": (
            0.0
            if not positive_with_owner
            else len(owner_source_complete) / len(positive_with_owner)
        ),
        "residual_truths_under_complete_owner": residual_truths,
        "residual_truth_unclaimed_source_covered": residual_covered,
        "residual_truth_unclaimed_source_coverage": (
            0.0 if residual_truths == 0 else residual_covered / residual_truths
        ),
        "count_two_positive_bursts": len(count_two),
        "count_two_complete_unclaimed": sum(
            int(bool(row["residual_complete_unclaimed_source"])) for row in count_two
        ),
        "count_two_complete_unclaimed_fraction": (
            0.0
            if not count_two
            else sum(int(bool(row["residual_complete_unclaimed_source"])) for row in count_two)
            / len(count_two)
        ),
        "unclaimed_route_count_p95": _quantile(
            [int(row["unclaimed_inside_route_count"]) for row in rows],
            0.95,
        ),
        "overflow_bursts": int(overflow),
        "by_family": by_family,
    }


def _gate(summary: Mapping[str, Any]) -> dict[str, bool]:
    multi = summary["by_family"].get("multi_crossing", {})
    local = summary["by_family"].get("local_multiplicity", {})
    checks = {
        "supervised_bursts": int(summary["supervised_bursts"]) >= int(GATE["supervised_bursts_min"]),
        "positive_bursts": int(summary["positive_bursts"]) >= int(GATE["positive_bursts_min"]),
        "multi_positive_bursts": int(multi.get("positive_bursts", 0)) >= int(GATE["multi_positive_bursts_min"]),
        "local_positive_bursts": int(local.get("positive_bursts", 0)) >= int(GATE["local_positive_bursts_min"]),
        "positive_with_owner_event": int(summary["positive_with_owner_event"]) >= int(GATE["positive_with_owner_event_min"]),
        "positive_owner_source_complete_fraction": float(summary["positive_owner_source_complete_fraction"])
        >= float(GATE["positive_owner_source_complete_fraction_min"]),
        "residual_truth_unclaimed_source_coverage": float(summary["residual_truth_unclaimed_source_coverage"])
        >= float(GATE["residual_truth_unclaimed_source_coverage_min"]),
        "multi_residual_truth_unclaimed_source_coverage": (
            multi.get("residual_truth_unclaimed_source_coverage") is not None
            and float(multi["residual_truth_unclaimed_source_coverage"])
            >= float(GATE["multi_residual_truth_unclaimed_source_coverage_min"])
        ),
        "count_two_positive_bursts": int(summary["count_two_positive_bursts"])
        >= int(GATE["count_two_positive_bursts_min"]),
        "count_two_complete_unclaimed_fraction": float(summary["count_two_complete_unclaimed_fraction"])
        >= float(GATE["count_two_complete_unclaimed_fraction_min"]),
        "unclaimed_route_count_p95": summary["unclaimed_route_count_p95"] is not None
        and float(summary["unclaimed_route_count_p95"]) <= float(GATE["unclaimed_route_count_p95_max"]),
        "overflow_bursts": int(summary["overflow_bursts"]) <= int(GATE["overflow_bursts_max"]),
    }
    return checks


def _build(seed: int, counts: Mapping[str, int], *, prove_feature_parity: bool) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    base, _metadata, _source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    thresholds, peak_prominence = training._decoder_settings_from_checkpoint(SOURCE)
    items, patterns = _selected_items(seed, counts)
    rows: list[dict[str, Any]] = []
    overflow = 0
    started = time.perf_counter()
    for index, item in enumerate(items, start=1):
        world = _routed_world_for_item(
            item,
            prove_feature_parity=(prove_feature_parity and index == 1),
        )
        world_rows, extra = _world_rows(
            base,
            world,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
        rows.extend(world_rows)
        overflow += extra
        if index % 16 == 0 or index == len(items):
            print(
                json.dumps(
                    {
                        "phase": "event_explained_route_census_build",
                        "completed": index,
                        "total": len(items),
                        "seconds": round(time.perf_counter() - started, 3),
                    }
                ),
                flush=True,
            )
    return rows, overflow, patterns


def _technical_smoke() -> dict[str, Any]:
    counts = {
        "multi_crossing": 12,
        "continuous_stream": 4,
        "local_multiplicity": 12,
        "handoff_robustness": 2,
        "dense_crowd": 8,
        "tangential_edge_transfer": 4,
    }
    rows, overflow, patterns = _build(
        TECHNICAL_SEED,
        counts,
        prove_feature_parity=True,
    )
    result = {
        "schema_version": 1,
        "kind": "passage_burst_event_explained_route_census_v1_smoke",
        "date": "2026-11-05",
        "seed": TECHNICAL_SEED,
        "rows": len(rows),
        "overflow_bursts": overflow,
        "pattern_population": patterns,
        "helper_sha256": sha256_file(Path(__file__)),
        "source_p065_sha256": sha256_file(SOURCE),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "policy": "Technical only. Verifies exact production feature parity and event-support route plumbing; no scientific conclusion.",
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _freeze_payload() -> dict[str, Any]:
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    helper_sha = sha256_file(Path(__file__))
    if smoke.get("helper_sha256") != helper_sha:
        raise RuntimeError("event-explained smoke does not bind current helper")
    return {
        "schema_version": 1,
        "kind": "passage_burst_event_explained_route_census_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_fresh_structural_census",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": "Can confirmed P065 exits identify their own camera-local source route often enough that subtracting explained routes leaves residual close crossers represented by distinct unclaimed source routes?",
        "protocol": {
            "technical_seed": TECHNICAL_SEED,
            "scientific_seed": SCIENTIFIC_SEED,
            "source_counts": SOURCE_COUNTS,
            "source_fps": SOURCE_FPS,
            "history_ms": HISTORY_MS,
            "wait_ms": WAIT_MS,
            "max_residual_events_per_burst": MAX_RESIDUAL_EVENTS,
            "owner": "installed_P065_confirmed_exit_support_endpoint",
            "subtraction": "remove_only_camera_local_inside_routes explicitly used by confirmed P065 exit support when endpoint ownership is runtime-unambiguous",
            "residual_coverage_truth": "synthetic actor identity used scorer-side only after runtime route construction",
        },
        "gate": GATE,
        "helper_sha256": helper_sha,
        "technical_smoke_sha256": sha256_file(SMOKE),
        "source_p065_sha256": sha256_file(SOURCE),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "identity_policy": "Tracker IDs are routing keys only. Numeric ID values never enter a learned feature. No cross-camera identity or Recognition identity is used.",
        "if_passes": "Authorize one separately frozen fresh synthetic explained-versus-unexplained relation representation experiment. Do not emit events, run holdout, or inspect reviewed-real candidate behavior from this census alone.",
        "if_fails": "Close owner-route subtraction as the next representation base. Do not lower endpoint-resolution, residual-coverage, count-two, candidate-scale, family-count, burst-window, or support rules on this consumed scientific seed.",
    }


def _run() -> dict[str, Any]:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    for key, value in {
        "helper_sha256": sha256_file(Path(__file__)),
        "source_p065_sha256": sha256_file(SOURCE),
        "owner_sources": source_bindings(scored_runtime_only=True),
    }.items():
        if freeze.get(key) != value:
            raise RuntimeError(f"event-explained freeze mismatch: {key}")
    with exclusive_heavy_job(ROOT, action="burst-event-explained-route-census-v1"):
        rows, overflow, patterns = _build(
            SCIENTIFIC_SEED,
            SOURCE_COUNTS,
            prove_feature_parity=True,
        )
        summary = _summary(rows, overflow)
        checks = _gate(summary)
        passed = all(checks.values())
    result = {
        "schema_version": 1,
        "kind": "passage_burst_event_explained_route_census_v1_result",
        "date": "2026-11-05",
        "decision": (
            "event_explained_route_subtraction_information_pass"
            if passed
            else "close_event_explained_route_subtraction"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "scientific_seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "protocol": freeze["protocol"],
        "gate": GATE,
        "gate_checks": checks,
        "pattern_population": patterns,
        "summary": summary,
        "rows": rows,
        "helper_sha256": sha256_file(Path(__file__)),
        "source_p065_sha256": sha256_file(SOURCE),
        "policy": "Fresh synthetic structural census only. P065, decoder, settlement, thresholds and production remain unchanged; scorer identity measures coverage only after runtime routing.",
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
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
                "gate_checks": result["gate_checks"],
                "summary": result["summary"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
