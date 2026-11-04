"""Fresh structural census for ambiguity-split camera-local Passage routes.

The experiment never changes P065 features, scores, settlement, or events. It
adds a routing sidecar only. A local tracker route starts a new anonymous
segment when the existing runtime continuity helper already says the tracker
association is ambiguous: non-reciprocal, or association margin <= 0. Numeric
tracker IDs are routing keys only. Synthetic actor identity is joined after
runtime replay solely to measure route purity and target coverage.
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
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth
from pipeline.runtime.types import PersonTrack, track_association_is_ambiguous


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/burst-ambiguous-route-segmentation-census-v1-smoke-20261105.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-ambiguous-route-segmentation-census-v1-freeze-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-ambiguous-route-segmentation-census-v1-result-20261105.json"

TECHNICAL_SEED = 2026120330
SCIENTIFIC_SEED = 2026120331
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

GATE = {
    "supervised_bursts_min": 120,
    "residual_truths_min": 24,
    "multi_residual_truths_min": 14,
    "baseline_mixed_only_truths_min": 4,
    "multi_baseline_mixed_only_truths_min": 3,
    "mixed_only_rescue_fraction_min": 0.60,
    "multi_mixed_only_rescue_fraction_min": 0.60,
    "segmented_clean_residual_coverage_min": 0.85,
    "multi_segmented_clean_residual_coverage_min": 0.80,
    "baseline_clean_retention_fraction_min": 1.0,
    "segmented_inside_route_count_p95_max": 16,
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
    route_actor_ids: dict[tuple[str, int], frozenset[str]]
    split_count: int = 0


class RoutedCollector:
    """Exact production feature stream plus a camera-local route sidecar."""

    settle_ms = 0.0

    def __init__(self) -> None:
        self.features = live.SceneCrossingFeatureStream(capture_endpoint_lifecycle=True)
        self.frames: list[live.SceneCrossingFrame] = []
        self.routes: list[torch.Tensor] = []
        self.endpoint_edges: list[tuple[Any, ...]] = []
        self._pending_edges: list[Any] = []
        self._latest_routes: dict[str, tuple[float, torch.Tensor]] = {}
        self.route_labels: dict[tuple[str, str, int], int] = {}
        self.observation_routes: dict[tuple[str, str, int, int, float], int] = {}
        self._next_route = 0
        self.split_count = 0

    def _route_key(self, role: str, slot_id: str, track_id: int) -> tuple[Any, ...]:
        return (str(role), str(slot_id), int(track_id))

    def _label(self, role: str, slot_id: str, track_id: int) -> int:
        key = self._route_key(role, slot_id, track_id)
        value = self.route_labels.get(key)  # type: ignore[arg-type]
        if value is None:
            value = self._next_route
            self._next_route += 1
            self.route_labels[key] = value  # type: ignore[index]
        return value

    def _before_live_tracks(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_index: int,
        person_tracks: Sequence[PersonTrack],
    ) -> None:
        for track in person_tracks:
            route = self._label(camera_role, slot_id, int(track.track_id))
            key = (
                str(slot_id),
                str(camera_role),
                int(track.track_id),
                int(frame_index),
                float(timestamp_ms),
            )
            self.observation_routes[key] = int(route)

    def _route_row(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        person_tracks: Sequence[PersonTrack],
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
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_index: int,
        frame_size: tuple[int, int],
        person_tracks: Sequence[PersonTrack],
        tracker_lifecycle: Mapping[str, Any],
    ) -> None:
        self._before_live_tracks(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            frame_index=frame_index,
            person_tracks=person_tracks,
        )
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
        routes = torch.full((len(live.CAMERA_ROLES), live.MAX_PEOPLE), -1, dtype=torch.long)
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
                raise AssertionError(f"route/token count mismatch role={role}: {actual} != {expected}")
        self.frames.append(frame)
        self.routes.append(routes)
        self.endpoint_edges.append(tuple(self._pending_edges))
        self._pending_edges.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


class AmbiguitySplitCollector(RoutedCollector):
    """Start a new route segment only at an existing unsafe-association signal."""

    def __init__(self) -> None:
        super().__init__()
        self._generations: dict[tuple[str, str, int], int] = defaultdict(int)
        self._seen: set[tuple[str, str, int]] = set()
        self.route_labels: dict[tuple[str, str, int, int], int] = {}

    def _route_key(self, role: str, slot_id: str, track_id: int) -> tuple[Any, ...]:
        base = (str(role), str(slot_id), int(track_id))
        return (*base, int(self._generations.get(base, 0)))

    def _before_live_tracks(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_index: int,
        person_tracks: Sequence[PersonTrack],
    ) -> None:
        for track in person_tracks:
            base = (str(camera_role), str(slot_id), int(track.track_id))
            if base in self._seen and track_association_is_ambiguous(track, minimum_margin=0.0):
                self._generations[base] += 1
                self.split_count += 1
            self._seen.add(base)
        super()._before_live_tracks(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            frame_index=frame_index,
            person_tracks=person_tracks,
        )


def _route_actor_ids(
    collector: RoutedCollector,
    observations: Sequence[Mapping[str, Any]],
    labels: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, int], frozenset[str]]:
    if len(observations) != len(labels):
        raise RuntimeError("scorer ledger does not align with runtime tape")
    route_actor: dict[tuple[str, int], set[str]] = defaultdict(set)
    for observation, label in zip(observations, labels, strict=True):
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
        route = collector.observation_routes.get(observation_key)
        if route is None:
            continue
        sources = label.get("actor_ids")
        if isinstance(sources, Sequence) and not isinstance(sources, (str, bytes)):
            actors = {str(value) for value in sources if value is not None}
        else:
            actor = label.get("actor_id")
            actors = set() if actor is None else {str(actor)}
        route_actor[(str(label["camera_role"]), int(route))].update(actors)
    return {key: frozenset(values) for key, values in route_actor.items()}


def _world_from_collector(item: Any, build: Any, collector: RoutedCollector) -> RoutedWorld:
    return RoutedWorld(
        world_id=str(item.world.world_id),
        family=str(item.family),
        pattern=str(getattr(item.world, "pattern", "unknown")),
        timestamps_ms=torch.tensor([float(frame.timestamp_ms) for frame in collector.frames], dtype=torch.float64),
        people=torch.stack([frame.people for frame in collector.frames]),
        people_mask=torch.stack([frame.people_mask for frame in collector.frames]),
        camera_meta=torch.stack([frame.camera_meta for frame in collector.frames]),
        lifecycle_events=torch.stack(
            [
                frame.lifecycle_events if frame.lifecycle_events is not None else torch.zeros(live.LIFECYCLE_EVENT_DIM)
                for frame in collector.frames
            ]
        ),
        endpoint_edges=tuple(collector.endpoint_edges),
        truth_events=training._truth_events(item),
        observable_event_keys=frozenset(build.observable_event_keys),
        routes=torch.stack(collector.routes),
        route_actor_ids=_route_actor_ids(collector, build.tape.observations, build.scorer_labels),
        split_count=int(collector.split_count),
    )


def _routed_world_pair(item: Any) -> tuple[RoutedWorld, RoutedWorld]:
    build = training.samples_for_world(item, start_observe_seconds=1.0, retain_scorer_labels=True)
    if build.tape is None:
        raise RuntimeError("route segmentation world did not retain runtime tape")
    baseline = RoutedCollector()
    segmented = AmbiguitySplitCollector()
    replay_runtime_tape(baseline, build.tape, flush_ms=0.0)
    replay_runtime_tape(segmented, build.tape, flush_ms=0.0)
    if not baseline.frames or len(baseline.frames) != len(segmented.frames):
        raise RuntimeError("route segmentation feature clock diverged")
    for left, right in zip(baseline.frames, segmented.frames, strict=True):
        if not torch.equal(left.people, right.people):
            raise AssertionError("route segmentation changed production person tensor")
        if not torch.equal(left.people_mask, right.people_mask):
            raise AssertionError("route segmentation changed production person mask")
        if not torch.equal(left.camera_meta, right.camera_meta):
            raise AssertionError("route segmentation changed production camera metadata")
        if not torch.equal(left.lifecycle_events, right.lifecycle_events):
            raise AssertionError("route segmentation changed production lifecycle tensor")
    return _world_from_collector(item, build, baseline), _world_from_collector(item, build, segmented)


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
        output.append({"left_ms": left_ms, "right_ms": right_ms})
        previous_right = right_ms
    return output


def _routes_in_interval(world: RoutedWorld, *, role: str, start: float, end: float) -> set[int]:
    camera = list(live.CAMERA_ROLES).index(role)
    indices = ((world.timestamps_ms >= start - 1e-9) & (world.timestamps_ms <= end + 1e-9)).nonzero(as_tuple=False).flatten().tolist()
    output: set[int] = set()
    for time_index in indices:
        valid = world.people_mask[time_index, camera]
        routes = world.routes[time_index, camera]
        for slot in valid.nonzero(as_tuple=False).flatten().tolist():
            route = int(routes[slot].item())
            if route >= 0:
                output.add(route)
    return output


def _support(world: RoutedWorld, actor_id: str, *, start: float, end: float) -> dict[str, Any]:
    routes = _routes_in_interval(world, role="inside", start=start, end=end)
    containing = [
        route for route in sorted(routes)
        if actor_id in world.route_actor_ids.get(("inside", int(route)), frozenset())
    ]
    clean = [
        route for route in containing
        if world.route_actor_ids.get(("inside", int(route)), frozenset()) == frozenset((actor_id,))
    ]
    return {
        "any": bool(containing),
        "clean": bool(clean),
        "mixed_only": bool(containing) and not bool(clean),
        "containing_routes": containing,
        "clean_routes": clean,
    }


@torch.inference_mode()
def _world_rows(
    base: live.SceneCrossingDirectionalModel,
    baseline: RoutedWorld,
    segmented: RoutedWorld,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[dict[str, Any]]:
    example = _example(baseline)
    logits = training._logits_for_examples(base, [example], device=torch.device("cpu"))[0]
    events = training._events_for_logits(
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
    for burst_index, burst in enumerate(
        _bursts(_decoded_exit_peaks(example, logits, thresholds=thresholds, peak_prominence=peak_prominence))
    ):
        start = float(burst["left_ms"])
        end = float(burst["right_ms"])
        truths = [row for row in physical if start < row[0] <= end + 1e-9]
        if not all(observable for _time, observable, _missed, _actor in truths):
            continue
        residual = [row for row in truths if row[1] and row[2]]
        baseline_routes = _routes_in_interval(baseline, role="inside", start=start, end=end)
        segmented_routes = _routes_in_interval(segmented, role="inside", start=start, end=end)
        actor_rows: list[dict[str, Any]] = []
        for _time, _observable, _missed, actor_id in residual:
            base_support = _support(baseline, actor_id, start=start, end=end)
            split_support = _support(segmented, actor_id, start=start, end=end)
            actor_rows.append(
                {
                    "actor_id": actor_id,
                    "baseline": base_support,
                    "segmented": split_support,
                    "mixed_only_rescued": bool(base_support["mixed_only"] and split_support["clean"]),
                    "baseline_clean_retained": bool((not base_support["clean"]) or split_support["clean"]),
                }
            )
        rows.append(
            {
                "world_id": baseline.world_id,
                "family": baseline.family,
                "pattern": baseline.pattern,
                "burst_index": int(burst_index),
                "residual_truths": len(residual),
                "baseline_inside_route_count": len(baseline_routes),
                "segmented_inside_route_count": len(segmented_routes),
                "world_ambiguity_splits": int(segmented.split_count),
                "actors": actor_rows,
            }
        )
    return rows


def _selected_items(seed: int, counts: Mapping[str, int]) -> tuple[Any, ...]:
    items = build_curriculum(split="burst-ambiguity-route-segmentation", counts=_counts(counts), base_seed=int(seed))
    selected = []
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        allowed = PATTERN_SELECTION.get(family)
        if allowed is not None and pattern not in allowed:
            continue
        selected.append(training._apply_source_fps_domain_randomization(item, SOURCE_FPS))
    return tuple(selected)


def _quantile(values: Sequence[int], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = max(0, min(len(ordered) - 1, int(round((len(ordered) - 1) * q))))
    return ordered[index]


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    actor_rows = [actor for row in rows for actor in row["actors"]]
    residual = len(actor_rows)
    baseline_clean = [actor for actor in actor_rows if bool(actor["baseline"]["clean"])]
    segmented_clean = [actor for actor in actor_rows if bool(actor["segmented"]["clean"])]
    mixed_only = [actor for actor in actor_rows if bool(actor["baseline"]["mixed_only"])]
    rescued = [actor for actor in mixed_only if bool(actor["segmented"]["clean"])]
    multi_rows = [row for row in rows if str(row["family"]) == "multi_crossing"]
    multi_actors = [actor for row in multi_rows for actor in row["actors"]]
    multi_mixed = [actor for actor in multi_actors if bool(actor["baseline"]["mixed_only"])]
    multi_rescued = [actor for actor in multi_mixed if bool(actor["segmented"]["clean"])]
    world_splits: dict[str, int] = {}
    for row in rows:
        world_splits[str(row["world_id"])] = max(
            int(row["world_ambiguity_splits"]),
            int(world_splits.get(str(row["world_id"]), 0)),
        )
    return {
        "supervised_bursts": len(rows),
        "residual_truths": residual,
        "multi_residual_truths": len(multi_actors),
        "baseline_clean_residual_truths": len(baseline_clean),
        "segmented_clean_residual_truths": len(segmented_clean),
        "segmented_clean_residual_coverage": None if not actor_rows else len(segmented_clean) / len(actor_rows),
        "baseline_mixed_only_truths": len(mixed_only),
        "mixed_only_rescued": len(rescued),
        "mixed_only_rescue_fraction": None if not mixed_only else len(rescued) / len(mixed_only),
        "multi_baseline_mixed_only_truths": len(multi_mixed),
        "multi_mixed_only_rescued": len(multi_rescued),
        "multi_mixed_only_rescue_fraction": None if not multi_mixed else len(multi_rescued) / len(multi_mixed),
        "multi_segmented_clean_residual_coverage": None if not multi_actors else sum(bool(actor["segmented"]["clean"]) for actor in multi_actors) / len(multi_actors),
        "baseline_clean_retained": sum(bool(actor["baseline_clean_retained"]) for actor in baseline_clean),
        "baseline_clean_retention_fraction": None if not baseline_clean else sum(bool(actor["baseline_clean_retained"]) for actor in baseline_clean) / len(baseline_clean),
        "baseline_inside_route_count_p95": _quantile([int(row["baseline_inside_route_count"]) for row in rows], 0.95),
        "segmented_inside_route_count_p95": _quantile([int(row["segmented_inside_route_count"]) for row in rows], 0.95),
        "ambiguity_splits_total": sum(world_splits.values()),
        "worlds_with_ambiguity_split": sum(value > 0 for value in world_splits.values()),
    }


def _checks(summary: Mapping[str, Any]) -> dict[str, bool]:
    return {
        "supervised_bursts": int(summary["supervised_bursts"]) >= int(GATE["supervised_bursts_min"]),
        "residual_truths": int(summary["residual_truths"]) >= int(GATE["residual_truths_min"]),
        "multi_residual_truths": int(summary["multi_residual_truths"]) >= int(GATE["multi_residual_truths_min"]),
        "baseline_mixed_only_truths": int(summary["baseline_mixed_only_truths"]) >= int(GATE["baseline_mixed_only_truths_min"]),
        "multi_baseline_mixed_only_truths": int(summary["multi_baseline_mixed_only_truths"]) >= int(GATE["multi_baseline_mixed_only_truths_min"]),
        "mixed_only_rescue_fraction": summary["mixed_only_rescue_fraction"] is not None and float(summary["mixed_only_rescue_fraction"]) >= float(GATE["mixed_only_rescue_fraction_min"]),
        "multi_mixed_only_rescue_fraction": summary["multi_mixed_only_rescue_fraction"] is not None and float(summary["multi_mixed_only_rescue_fraction"]) >= float(GATE["multi_mixed_only_rescue_fraction_min"]),
        "segmented_clean_residual_coverage": summary["segmented_clean_residual_coverage"] is not None and float(summary["segmented_clean_residual_coverage"]) >= float(GATE["segmented_clean_residual_coverage_min"]),
        "multi_segmented_clean_residual_coverage": summary["multi_segmented_clean_residual_coverage"] is not None and float(summary["multi_segmented_clean_residual_coverage"]) >= float(GATE["multi_segmented_clean_residual_coverage_min"]),
        "baseline_clean_retention_fraction": summary["baseline_clean_retention_fraction"] is not None and float(summary["baseline_clean_retention_fraction"]) >= float(GATE["baseline_clean_retention_fraction_min"]),
        "segmented_inside_route_count_p95": summary["segmented_inside_route_count_p95"] is not None and float(summary["segmented_inside_route_count_p95"]) <= float(GATE["segmented_inside_route_count_p95_max"]),
    }


def _technical_smoke() -> dict[str, Any]:
    mechanics = AmbiguitySplitCollector()
    safe = PersonTrack(
        track_id=7,
        bbox=(100, 100, 200, 300),
        confidence=0.9,
        association_stage="high",
        association_margin=0.25,
        association_reciprocal=True,
    )
    ambiguous = PersonTrack(
        track_id=7,
        bbox=(105, 100, 205, 300),
        confidence=0.9,
        association_stage="high",
        association_margin=-0.01,
        association_reciprocal=True,
    )
    mechanics._before_live_tracks(
        slot_id="inside",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_index=0,
        person_tracks=(safe,),
    )
    first_route = mechanics.observation_routes[("inside", "inside", 7, 0, 0.0)]
    mechanics._before_live_tracks(
        slot_id="inside",
        camera_role="inside",
        timestamp_ms=50.0,
        frame_index=1,
        person_tracks=(ambiguous,),
    )
    second_route = mechanics.observation_routes[("inside", "inside", 7, 1, 50.0)]
    if mechanics.split_count != 1 or first_route == second_route:
        raise RuntimeError("ambiguity split mechanics did not create exactly one new route")

    items = _selected_items(TECHNICAL_SEED, {
        "multi_crossing": 12,
        "continuous_stream": 4,
        "local_multiplicity": 12,
        "handoff_robustness": 2,
        "dense_crowd": 8,
        "tangential_edge_transfer": 4,
    })
    checks = []
    for item in items[:3]:
        baseline, segmented = _routed_world_pair(item)
        checks.append(
            {
                "world_id": baseline.world_id,
                "frames": int(len(baseline.timestamps_ms)),
                "ambiguity_splits": int(segmented.split_count),
                "exact_feature_parity": True,
            }
        )
    result = {
        "schema_version": 1,
        "kind": "passage_burst_ambiguous_route_segmentation_census_v1_smoke",
        "date": "2026-11-05",
        "seed": TECHNICAL_SEED,
        "helper_sha256": sha256_file(Path(__file__)),
        "source_p065_sha256": sha256_file(SOURCE),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "ambiguity_mechanics": {
            "safe_route": int(first_route),
            "ambiguous_route": int(second_route),
            "split_count": int(mechanics.split_count),
            "existing_boundary": "track_association_is_ambiguous(..., minimum_margin=0.0)",
        },
        "checks": checks,
        "policy": "Technical only. Proves routing-sidecar feature parity. No scientific conclusion or setting selection.",
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _freeze_payload() -> dict[str, Any]:
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    helper_sha = sha256_file(Path(__file__))
    if smoke.get("helper_sha256") != helper_sha:
        raise RuntimeError("route segmentation smoke does not bind current helper")
    return {
        "schema_version": 1,
        "kind": "passage_burst_ambiguous_route_segmentation_census_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_fresh_structural_census",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": "Does splitting camera-local routes only at the existing unsafe tracker-association signal convert mixed-only P065-missed close exits into clean anonymous route hypotheses without route-count explosion?",
        "protocol": {
            "technical_seed": TECHNICAL_SEED,
            "scientific_seed": SCIENTIFIC_SEED,
            "source_counts": SOURCE_COUNTS,
            "source_fps": SOURCE_FPS,
            "history_ms": HISTORY_MS,
            "wait_ms": WAIT_MS,
            "split_rule": "track_association_is_ambiguous(track, minimum_margin=0.0): association_reciprocal is false OR non-new association_margin <= 0",
            "selection": "No learned model, threshold search, event emission, or decoder change. Compare baseline and segmented route purity on the same fresh worlds.",
        },
        "gate": GATE,
        "helper_sha256": helper_sha,
        "technical_smoke_sha256": sha256_file(SMOKE),
        "source_p065_sha256": sha256_file(SOURCE),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "identity_policy": "Local tracker IDs route observations only. Numeric IDs never enter a learned feature. Synthetic actor identity is joined only after runtime routing to score route purity.",
        "interpretation": {
            "pass": "Authorize a separately frozen fresh multi-hypothesis event-formation experiment that can use ambiguity-split anonymous source routes. Do not run holdout or reviewed-real from this census alone.",
            "fail": "Close route-purity segmentation as the next Passage path. Do not tune the ambiguity boundary or add geometry thresholds on this seed; pivot to a base event-set/counting-process objective.",
        },
    }


def _run() -> dict[str, Any]:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    for key, value in {
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": source_bindings(scored_runtime_only=True),
    }.items():
        if freeze.get(key) != value:
            raise RuntimeError(f"route segmentation freeze mismatch: {key}")
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    thresholds, peak_prominence = training._decoder_settings_from_checkpoint(SOURCE)
    items = _selected_items(SCIENTIFIC_SEED, SOURCE_COUNTS)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    with exclusive_heavy_job(ROOT, action="burst-ambiguous-route-segmentation-census-v1"):
        for index, item in enumerate(items, start=1):
            baseline, segmented = _routed_world_pair(item)
            rows.extend(
                _world_rows(
                    base,
                    baseline,
                    segmented,
                    thresholds=thresholds,
                    peak_prominence=peak_prominence,
                )
            )
            if index % 16 == 0 or index == len(items):
                print(json.dumps({"phase": "route_segmentation_census", "completed": index, "total": len(items), "seconds": round(time.perf_counter() - started, 3)}), flush=True)
    summary = _summary(rows)
    checks = _checks(summary)
    passed = all(checks.values())
    result = {
        "schema_version": 1,
        "kind": "passage_burst_ambiguous_route_segmentation_census_v1_result",
        "date": "2026-11-05",
        "decision": "authorize_fresh_segmented_multi_hypothesis_event_experiment" if passed else "close_route_segmentation_direction",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_p065_sha256": source_sha,
        "protocol": freeze["protocol"],
        "gate": GATE,
        "summary": summary,
        "acceptance": {"pass": passed, "checks": checks},
        "rows": rows,
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "policy": "Fresh structural census only. No model fitting, route-threshold tuning, event emission, holdout, reviewed-real selection, or production change.",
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
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(json.dumps({"decision": result["decision"], "summary": result["summary"], "acceptance": result["acceptance"], "result": str(RESULT)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
