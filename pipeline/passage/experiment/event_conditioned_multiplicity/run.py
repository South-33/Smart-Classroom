"""Synthetic-only event-conditioned close-exit multiplicity information probe.

The probe never creates a free-standing crossing hypothesis.  It starts from a
settled frozen-P065 exit event and asks one binary question: does this already
existing event represent at least one additional observable exit within the
frozen close-event window?

Nearby inside-camera track ends are kept as an anonymous candidate set. Local
tracker IDs only route temporary per-track state; their numeric values never
enter learned tensors. Synthetic actor identity is used only after runtime
features are built to assign scorer truth. A pass only authorizes a separately
frozen runtime split experiment on fresh seeds.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch
from torch import nn

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import build_curriculum
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    initialize_cpu_worker,
    lower_current_process_priority,
)
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.train import _match_events_to_truth


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/event-conditioned-multiplicity-information-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/event-conditioned-multiplicity-information-result-20261104.json"

DEBUG_SEED = 2026112593
TECHNICAL_SEED = 2026112591
PROTOCOL = {
    "train_seed": 2026112501,
    "dev_seed": 2026112502,
    "model_seed": 2026112503,
    "train_scale": 0.001,
    "dev_scale": 0.001,
    "train_counts": {
        "multi_crossing": 64,
        "continuous_stream": 24,
        "local_multiplicity": 128,
        "handoff_robustness": 16,
        "dense_crowd": 64,
        "tangential_edge_transfer": 24,
    },
    "dev_counts": {
        "multi_crossing": 32,
        "continuous_stream": 12,
        "local_multiplicity": 64,
        "handoff_robustness": 8,
        "dense_crowd": 40,
        "tangential_edge_transfer": 16,
    },
    "source_fps": (15.0, 20.0, 30.0),
    "multiplicity_window_ms": 1500.0,
    "candidate_window_ms": 1800.0,
    "source_end_token_slack_ms": live.MAX_CAMERA_AGE_MS + live.SAMPLE_PERIOD_MS,
    "track_dilations": (1, 2, 4, 8),
    "candidate_hidden_dim": 64,
    "event_hidden_dim": 64,
    "epochs": 10,
    "batch_size": 32,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "validation_modulus": 5,
    "min_train_positive_events": 12,
    "min_dev_positive_events": 6,
    "min_positive_source_coverage": 0.80,
    "dataset_workers": 2,
}

ACCEPTANCE = {
    "overall_ap_min": 0.80,
    "overall_auc_min": 0.95,
    "fixed_boundary_dev_fp_max": 0,
    "fixed_boundary_dev_tp_min": 3,
    "close_family_dev_tp_min": 2,
    "dense_crowd_dev_fp_max": 0,
    "failure": "Reject before runtime splitting. Do not retune these dev seeds or the fixed 0.5 boundary.",
}


@dataclass(frozen=True, slots=True)
class SourceEnd:
    route: int
    evidence_timestamp_ms: float
    decision_timestamp_ms: float
    event_key: tuple[str, str, str, float] | None


@dataclass(slots=True)
class RoutedWorld:
    world_id: str
    family: str
    people: torch.Tensor
    people_mask: torch.Tensor
    camera_meta: torch.Tensor
    timestamps_ms: torch.Tensor
    endpoint_edges: tuple[tuple[Any, ...], ...]
    truth_events: tuple[Any, ...]
    observable_event_keys: frozenset[tuple[str, str, str, float]]
    routes: torch.Tensor
    source_ends: tuple[SourceEnd, ...]


@dataclass(slots=True)
class EventCandidate:
    world_id: str
    family: str
    tracks: tuple[torch.Tensor, ...]
    candidate_meta: torch.Tensor  # [N,2], event-relative runtime timing only
    event_context: torch.Tensor  # frozen P065 scene state + exit scores + timing
    baseline_score: float
    label: int
    assigned_extra_count: int
    relevant_extra_represented: bool
    p065_truth_matched: bool


class RoutedCollector:
    """Exact P065 feature stream plus a non-feature local-route sidecar."""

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
        self, *, slot_id: str, camera_role: str, timestamp_ms: float,
        person_tracks: Sequence[Any], tracker_lifecycle: Mapping[str, Any],
    ) -> torch.Tensor:
        ranked = sorted(
            person_tracks,
            key=lambda track: (
                -float(track.confidence),
                -float(max(0, track.bbox[2] - track.bbox[0]) * max(0, track.bbox[3] - track.bbox[1])),
            ),
        )[: live.MAX_PEOPLE]
        keys: list[tuple[str, int]] = [(str(slot_id), int(track.track_id)) for track in ranked]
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
        self, *, slot_id, camera_role, timestamp_ms, frame_index, frame_size,
        person_tracks, tracker_lifecycle,
    ) -> None:
        del frame_index
        self._pending_edges.extend(self.features.observe_stream(
            slot_id=slot_id, camera_role=camera_role, timestamp_ms=timestamp_ms,
            frame_size=frame_size, person_tracks=person_tracks,
            tracker_lifecycle=tracker_lifecycle,
        ))
        self._latest_routes[str(camera_role)] = (
            float(timestamp_ms),
            self._route_row(
                slot_id=slot_id, camera_role=camera_role, timestamp_ms=timestamp_ms,
                person_tracks=person_tracks, tracker_lifecycle=tracker_lifecycle,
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
            if int((routes[role_index] >= 0).sum()) != int(frame.people_mask[role_index].sum()):
                raise AssertionError("routing sidecar changed P065 packed population")
        self.frames.append(frame)
        self.routes.append(routes)
        self.endpoint_edges.append(tuple(self._pending_edges))
        self._pending_edges.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


def _routed_world_for_item(item) -> RoutedWorld:
    build = training.samples_for_world(item, start_observe_seconds=1.0)
    if build.tape is None:
        raise RuntimeError("multiplicity world did not retain runtime tape")
    collector = RoutedCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("multiplicity feature clock emitted no frames")

    truth = training._truth_events(item)
    observable = frozenset(build.observable_event_keys)
    source_ends: list[SourceEnd] = []
    seen_routes: set[int] = set()
    for sample in build.samples:
        if sample.camera_role != "inside" or sample.boundary != "end":
            continue
        matches = [
            route for (role, _slot, track_id), route in collector.route_labels.items()
            if role == "inside" and track_id == int(sample.local_track_id)
        ]
        if len(matches) != 1:
            continue
        route = int(matches[0])
        if route in seen_routes:
            continue
        seen_routes.add(route)
        event_key = None
        if sample.label == 1 and sample.crossing_direction == "exit" and sample.crossing_event_ms is not None:
            key = (
                str(item.world.world_id), str(sample.actor_id), "exit",
                round(float(sample.crossing_event_ms), 6),
            )
            if key in observable:
                event_key = key
        source_ends.append(SourceEnd(
            route=route,
            evidence_timestamp_ms=float(sample.evidence_timestamp_ms),
            decision_timestamp_ms=float(sample.decision_timestamp_ms),
            event_key=event_key,
        ))

    return RoutedWorld(
        world_id=str(item.world.world_id), family=str(item.family),
        people=torch.stack([frame.people for frame in collector.frames]),
        people_mask=torch.stack([frame.people_mask for frame in collector.frames]),
        camera_meta=torch.stack([frame.camera_meta for frame in collector.frames]),
        timestamps_ms=torch.tensor([float(frame.timestamp_ms) for frame in collector.frames], dtype=torch.float64),
        endpoint_edges=tuple(collector.endpoint_edges), truth_events=truth,
        observable_event_keys=observable, routes=torch.stack(collector.routes),
        source_ends=tuple(source_ends),
    )


def _items(split: str, *, seed: int, scale: float, counts: Mapping[str, int]):
    resolved = training.DEFAULT_COUNTS.scaled(float(scale))
    resolved = replace(resolved, **{key: int(value) for key, value in counts.items()})
    items = build_curriculum(split=split, counts=resolved, base_seed=int(seed))
    return [training._apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"]) for item in items]


def _build(prefix: str) -> list[RoutedWorld]:
    items = _items(
        split=f"event-conditioned-multiplicity-{prefix}",
        seed=int(PROTOCOL[f"{prefix}_seed"]), scale=float(PROTOCOL[f"{prefix}_scale"]),
        counts=PROTOCOL[f"{prefix}_counts"],
    )
    workers = int(PROTOCOL["dataset_workers"])
    if workers <= 1:
        return [_routed_world_for_item(item) for item in items]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker) as pool:
        return list(pool.map(_routed_world_for_item, items, chunksize=1))


def _last_contiguous_segment(coordinates: torch.Tensor) -> torch.Tensor:
    if not len(coordinates):
        return coordinates
    start = len(coordinates) - 1
    while start > 0 and int(coordinates[start, 0]) == int(coordinates[start - 1, 0]) + 1:
        start -= 1
    return coordinates[start:]


def _truth_by_key(world: RoutedWorld) -> dict[tuple[str, str, str, float], Any]:
    return {truth.key: truth for truth in world.truth_events if truth.key in world.observable_event_keys}


def _assign_extra_truth(
    matched: Sequence[tuple[int, Any]], residual_truth: Sequence[Any],
) -> dict[int, list[Any]]:
    """Assign each unmatched close exit to at most one already-matched P065 event."""
    assigned: dict[int, list[Any]] = defaultdict(list)
    window_ms = float(PROTOCOL["multiplicity_window_ms"])
    for truth in residual_truth:
        eligible = [
            (abs(float(truth.timestamp_ms) - float(base.timestamp_ms)), event_index)
            for event_index, base in matched
            if abs(float(truth.timestamp_ms) - float(base.timestamp_ms)) <= window_ms + 1e-9
        ]
        if not eligible:
            continue
        _distance, event_index = min(eligible, key=lambda row: (row[0], row[1]))
        assigned[int(event_index)].append(truth)
    return assigned


@torch.inference_mode()
def _prepare_candidates(
    base: live.SceneCrossingDirectionalModel,
    worlds: Sequence[RoutedWorld], *, device: torch.device,
    thresholds: tuple[tuple[float, float], ...], peak_prominence: float,
) -> tuple[list[EventCandidate], dict[str, Any]]:
    base = base.to(device).eval()
    inside_index = live.CAMERA_ROLES.index("inside")
    output: list[EventCandidate] = []
    total_exit_events = matched_exit_events = residual_exit_truth = assigned_extra_truth = 0
    positive_events = positive_with_extra_source = incomplete_decisions = 0
    set_sizes: list[int] = []

    for world in worlds:
        people = world.people.unsqueeze(0).to(device)
        mask = world.people_mask.unsqueeze(0).to(device)
        meta = world.camera_meta.unsqueeze(0).to(device)
        encoded = base.exit_expert.person(people)[0].cpu()
        hidden = base.exit_expert._forward_hidden(people, mask, meta)[0].cpu()
        logits = base(people, mask, meta)[0].cpu()
        labels, supervision = training._supervision_for(
            world.timestamps_ms, world.camera_meta, world.truth_events,
            policy=training.DEFAULT_SUPERVISION_POLICY,
        )
        example = training.SceneCrossingExample(
            world_id=world.world_id, family=world.family,
            timestamps_ms=world.timestamps_ms, people=world.people,
            people_mask=world.people_mask, camera_meta=world.camera_meta,
            event_labels=labels, event_supervision_mask=supervision,
            truth_events=world.truth_events, observable_event_keys=world.observable_event_keys,
            endpoint_edges=world.endpoint_edges,
        )
        events = tuple(
            event for event in training._events_for_logits(
                example, logits, thresholds=thresholds, peak_prominence=peak_prominence,
            )
            if event.direction == "exit"
        )
        exit_truth = tuple(
            truth for truth in world.truth_events
            if truth.direction == "exit" and truth.key in world.observable_event_keys
        )
        pairs, matched_event_indices, matched_truth_indices = _match_events_to_truth(
            events, exit_truth, event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
        )
        matched_by_event = {event_index: exit_truth[truth_index] for event_index, truth_index in pairs}
        residual = [truth for index, truth in enumerate(exit_truth) if index not in matched_truth_indices]
        extra_by_event = _assign_extra_truth(tuple(matched_by_event.items()), residual)
        total_exit_events += len(events)
        matched_exit_events += len(matched_by_event)
        residual_exit_truth += len(residual)
        assigned_extra_truth += sum(len(rows) for rows in extra_by_event.values())

        last_timestamp = float(world.timestamps_ms[-1])
        for event_index, event in enumerate(events):
            evidence_times = tuple(float(value) for value in event.evidence_timestamps_ms)
            if not evidence_times:
                continue
            anchor_ms = 0.5 * (min(evidence_times) + max(evidence_times))
            decision_ms = max(float(event.emitted_at_ms), anchor_ms + float(PROTOCOL["multiplicity_window_ms"]))
            if decision_ms > last_timestamp + 1e-9:
                incomplete_decisions += 1
                continue
            eligible_indices = (world.timestamps_ms <= decision_ms + 1e-9).nonzero(as_tuple=False).flatten()
            if not len(eligible_indices):
                continue
            context_index = int(eligible_indices[-1])
            tracks: list[torch.Tensor] = []
            timing: list[tuple[float, float]] = []
            represented_keys: set[tuple[str, str, str, float]] = set()
            for source_end in world.source_ends:
                distance_ms = min(abs(source_end.evidence_timestamp_ms - value) for value in evidence_times)
                if distance_ms > float(PROTOCOL["candidate_window_ms"]) + 1e-9:
                    continue
                # A source retirement is not runtime-visible until its lifecycle
                # decision timestamp. Never let a later retirement or a retained
                # lost-track token leak across this multiplicity decision.
                if source_end.decision_timestamp_ms > decision_ms + 1e-9:
                    continue
                coordinates = (world.routes[:, inside_index] == int(source_end.route)).nonzero(as_tuple=False)
                route_cutoff_ms = min(source_end.decision_timestamp_ms, decision_ms)
                coordinates = coordinates[
                    world.timestamps_ms[coordinates[:, 0]] <= route_cutoff_ms + 1e-9
                ]
                segment = _last_contiguous_segment(coordinates)
                if not len(segment):
                    continue
                track = torch.stack([
                    encoded[int(t), inside_index, int(person)] for t, person in segment.tolist()
                ])
                tracks.append(track)
                timing.append((
                    (source_end.evidence_timestamp_ms - anchor_ms) / float(PROTOCOL["candidate_window_ms"]),
                    (decision_ms - source_end.decision_timestamp_ms) / float(PROTOCOL["candidate_window_ms"]),
                ))
                if source_end.event_key is not None:
                    represented_keys.add(source_end.event_key)

            extras = extra_by_event.get(event_index, [])
            extra_keys = {truth.key for truth in extras}
            label = int(bool(extras))
            relevant_represented = bool(extra_keys) and extra_keys.issubset(represented_keys)
            if label:
                positive_events += 1
                positive_with_extra_source += int(relevant_represented)
            set_sizes.append(len(tracks))
            probs = torch.sigmoid(logits[context_index, 1])
            event_context = torch.cat((
                hidden[context_index], probs,
                torch.tensor([
                    (float(event.emitted_at_ms) - anchor_ms) / live.EVENT_SUPPORT_MAX_DELAY_MS,
                    (decision_ms - anchor_ms) / float(PROTOCOL["multiplicity_window_ms"]),
                    min(2.0, len(evidence_times) / 2.0),
                ], dtype=hidden.dtype),
            ))
            output.append(EventCandidate(
                world_id=world.world_id, family=world.family,
                tracks=tuple(tracks),
                candidate_meta=(
                    torch.tensor(timing, dtype=torch.float32)
                    if timing else torch.zeros((0, 2), dtype=torch.float32)
                ),
                event_context=event_context,
                baseline_score=float(probs[1]),
                label=label,
                assigned_extra_count=len(extras),
                relevant_extra_represented=relevant_represented,
                p065_truth_matched=event_index in matched_event_indices,
            ))

    ordered_sizes = sorted(set_sizes)
    def quantile(fraction: float) -> int:
        if not ordered_sizes:
            return 0
        return int(ordered_sizes[min(len(ordered_sizes) - 1, int(round(fraction * (len(ordered_sizes) - 1))))])

    summary = {
        "p065_exit_events": int(total_exit_events),
        "p065_truth_matched_exit_events": int(matched_exit_events),
        "residual_exit_truth_events": int(residual_exit_truth),
        "assigned_close_extra_truth_events": int(assigned_extra_truth),
        "positive_split_events": int(positive_events),
        "positive_split_events_with_all_extra_source_ends": int(positive_with_extra_source),
        "positive_source_coverage": (
            positive_with_extra_source / positive_events if positive_events else 0.0
        ),
        "incomplete_split_decisions": int(incomplete_decisions),
        "candidate_set_size": {
            "min": min(ordered_sizes) if ordered_sizes else 0,
            "median": quantile(0.5), "p95": quantile(0.95),
            "max": max(ordered_sizes) if ordered_sizes else 0,
        },
    }
    return output, summary


class EventMultiplicityHead(nn.Module):
    EVENT_CONTEXT_DIM = live.JOINT_DIM + len(live.EVENT_LANES) + 3

    def __init__(self) -> None:
        super().__init__()
        self.track_temporal = nn.ModuleList(
            live.CausalConvBlock(live.PERSON_EMBED_DIM, dilation)
            for dilation in PROTOCOL["track_dilations"]
        )
        hidden = int(PROTOCOL["candidate_hidden_dim"])
        self.candidate = nn.Sequential(
            nn.Linear(live.PERSON_EMBED_DIM + 2, hidden), nn.ReLU(),
        )
        event_hidden = int(PROTOCOL["event_hidden_dim"])
        self.head = nn.Sequential(
            nn.Linear(hidden * 3 + self.EVENT_CONTEXT_DIM + 1, event_hidden),
            nn.ReLU(), nn.Linear(event_hidden, 1),
        )

    def _track_state(self, track: torch.Tensor) -> torch.Tensor:
        value = track.transpose(0, 1).unsqueeze(0)
        for block in self.track_temporal:
            value = block(value)
        return value[0, :, -1]

    def forward_one(self, candidate: EventCandidate, device: torch.device) -> torch.Tensor:
        hidden_dim = int(PROTOCOL["candidate_hidden_dim"])
        if candidate.tracks:
            values = torch.stack([
                self.candidate(torch.cat((
                    self._track_state(track.to(device)), candidate.candidate_meta[index].to(device),
                )))
                for index, track in enumerate(candidate.tracks)
            ])
            pooled = torch.cat((values.sum(dim=0), values.mean(dim=0), values.max(dim=0).values))
        else:
            pooled = torch.zeros(hidden_dim * 3, device=device, dtype=candidate.event_context.dtype)
        count = torch.tensor([min(1.0, len(candidate.tracks) / 8.0)], device=device, dtype=pooled.dtype)
        return self.head(torch.cat((pooled, candidate.event_context.to(device), count))).squeeze(-1)

    def forward_batch(self, candidates: Sequence[EventCandidate], device: torch.device) -> torch.Tensor:
        return torch.stack([self.forward_one(candidate, device) for candidate in candidates])


def _split_train(candidates: Sequence[EventCandidate]) -> tuple[list[EventCandidate], list[EventCandidate]]:
    by_world: dict[str, list[EventCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_world[candidate.world_id].append(candidate)
    validation_worlds = {
        world_id for world_id in by_world
        if int(hashlib.sha256(world_id.encode()).hexdigest()[:8], 16) % int(PROTOCOL["validation_modulus"]) == 0
    }
    if not validation_worlds:
        validation_worlds.add(sorted(by_world)[0])
    fit = [row for row in candidates if row.world_id not in validation_worlds]
    validation = [row for row in candidates if row.world_id in validation_worlds]
    if not fit or not validation:
        raise RuntimeError("event multiplicity fit/validation split is empty")
    return fit, validation


def _auc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    labels = labels.bool(); positives = int(labels.sum()); negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return None
    order = torch.argsort(scores, descending=False, stable=True)
    sorted_scores = scores[order]; sorted_labels = labels[order].to(torch.float64)
    _unique, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    ends = torch.cumsum(counts, dim=0).to(torch.float64); starts = ends - counts.to(torch.float64) + 1.0
    ranks = (starts + ends) * 0.5; groups = torch.repeat_interleave(torch.arange(len(counts)), counts)
    positives_per_group = torch.zeros(len(counts), dtype=torch.float64)
    positives_per_group.scatter_add_(0, groups, sorted_labels)
    rank_sum = float((ranks * positives_per_group).sum())
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def _ap(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    labels = labels.bool(); positives = int(labels.sum())
    if positives == 0:
        return None
    order = torch.argsort(scores, descending=True, stable=True)
    sorted_scores = scores[order]; sorted_labels = labels[order].to(torch.float64)
    _unique, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    groups = torch.repeat_interleave(torch.arange(len(counts)), counts)
    positives_per_group = torch.zeros(len(counts), dtype=torch.float64)
    positives_per_group.scatter_add_(0, groups, sorted_labels)
    cumulative_positive = torch.cumsum(positives_per_group, dim=0)
    precision = cumulative_positive / torch.cumsum(counts, dim=0).to(torch.float64)
    return float((precision * positives_per_group).sum() / positives)


def _metrics(candidates: Sequence[EventCandidate], scores: torch.Tensor, threshold: float | None = None) -> dict[str, Any]:
    labels = torch.tensor([candidate.label for candidate in candidates], dtype=torch.bool)
    families = sorted({candidate.family for candidate in candidates})

    def summary(indices: list[int]) -> dict[str, Any]:
        local_scores = scores[indices]; local_labels = labels[indices]
        row: dict[str, Any] = {
            "events": len(indices), "positives": int(local_labels.sum()),
            "auc": _auc(local_scores, local_labels), "ap": _ap(local_scores, local_labels),
        }
        if threshold is not None:
            predicted = local_scores >= float(threshold)
            tp = int((predicted & local_labels).sum()); fp = int((predicted & ~local_labels).sum())
            fn = int((~predicted & local_labels).sum())
            row.update(tp=tp, fp=fp, fn=fn,
                       precision=(tp / (tp + fp) if tp + fp else 0.0),
                       recall=(tp / (tp + fn) if tp + fn else 0.0))
        return row

    result = {"overall": summary(list(range(len(candidates)))), "by_family": {}}
    for family in families:
        indices = [index for index, row in enumerate(candidates) if row.family == family]
        result["by_family"][family] = summary(indices)
    return result


def _train(candidates: Sequence[EventCandidate], *, device: torch.device):
    fit, validation = _split_train(candidates)
    positives = sum(row.label for row in fit); negatives = len(fit) - positives
    if positives < 2 or negatives < 2:
        raise RuntimeError(f"insufficient event multiplicity train population: {positives=} {negatives=}")
    pos_weight = float(negatives / positives)
    torch.manual_seed(int(PROTOCOL["model_seed"])); random.seed(int(PROTOCOL["model_seed"]))
    if device.type == "cuda": torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
    head = EventMultiplicityHead().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=float(PROTOCOL["learning_rate"]), weight_decay=float(PROTOCOL["weight_decay"]))
    history = []; best_epoch = 0; best_loss = float("inf"); best_state = deepcopy(head.state_dict())
    rng = random.Random(int(PROTOCOL["model_seed"]))
    for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
        order = list(range(len(fit))); rng.shuffle(order); head.train(); total = 0.0; batches = 0
        for start in range(0, len(order), int(PROTOCOL["batch_size"])):
            batch = [fit[index] for index in order[start:start + int(PROTOCOL["batch_size"])]]
            logits = head.forward_batch(batch, device)
            labels = torch.tensor([row.label for row in batch], dtype=torch.float32, device=device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device),
            )
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0); optimizer.step()
            total += float(loss.detach()); batches += 1
        head.eval()
        with torch.inference_mode():
            val_logits = head.forward_batch(validation, device)
            val_labels = torch.tensor([row.label for row in validation], dtype=torch.float32, device=device)
            val_loss = float(torch.nn.functional.binary_cross_entropy_with_logits(
                val_logits, val_labels,
                pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device),
            ))
        history.append({"epoch": epoch, "train_loss": total / max(1, batches), "validation_loss": val_loss})
        print(json.dumps({"phase": "event_conditioned_multiplicity_train", **history[-1]}), flush=True)
        if val_loss < best_loss - 1e-12:
            best_loss = val_loss; best_epoch = epoch; best_state = deepcopy(head.state_dict())
    head.load_state_dict(best_state); head.eval()
    with torch.inference_mode():
        validation_scores = torch.sigmoid(head.forward_batch(validation, device)).cpu()
    return head, best_epoch, history, _metrics(validation, validation_scores, 0.5), pos_weight


@torch.inference_mode()
def _scores(head: EventMultiplicityHead, candidates: Sequence[EventCandidate], device: torch.device) -> torch.Tensor:
    head.eval(); return torch.sigmoid(head.forward_batch(candidates, device)).cpu()


def _accept(candidate: Mapping[str, Any]) -> dict[str, Any]:
    overall = candidate["overall"]
    local = candidate["by_family"].get("local_multiplicity", {})
    multi = candidate["by_family"].get("multi_crossing", {})
    dense = candidate["by_family"].get("dense_crowd", {})
    close_positives = int(local.get("positives", 0)) + int(multi.get("positives", 0))
    close_required = min(int(ACCEPTANCE["close_family_dev_tp_min"]), close_positives)
    checks = {
        "overall_ap": (overall.get("ap") or 0.0) >= ACCEPTANCE["overall_ap_min"],
        "overall_auc": (overall.get("auc") or 0.0) >= ACCEPTANCE["overall_auc_min"],
        "fixed_boundary_dev_fp": int(overall.get("fp", 10**9)) <= ACCEPTANCE["fixed_boundary_dev_fp_max"],
        "fixed_boundary_dev_tp": int(overall.get("tp", 0)) >= ACCEPTANCE["fixed_boundary_dev_tp_min"],
        "close_family_dev_tp": int(local.get("tp", 0)) + int(multi.get("tp", 0)) >= close_required,
        "dense_crowd_dev_fp": int(dense.get("fp", 0)) <= ACCEPTANCE["dense_crowd_dev_fp_max"],
    }
    return {"pass": all(checks.values()), "checks": checks, "required_close_recoveries": close_required}


def _candidate_summary(candidates: Sequence[EventCandidate]) -> dict[str, Any]:
    families: dict[str, dict[str, int]] = defaultdict(lambda: {"events": 0, "positives": 0, "false_p065_events": 0})
    for row in candidates:
        families[row.family]["events"] += 1
        families[row.family]["positives"] += int(row.label)
        families[row.family]["false_p065_events"] += int(not row.p065_truth_matched)
    return {
        "events": len(candidates), "positives": sum(row.label for row in candidates),
        "false_p065_events": sum(int(not row.p065_truth_matched) for row in candidates),
        "by_family": dict(sorted(families.items())),
    }


def _canonical_sha(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _freeze_payload(debug_census: Mapping[str, Any] | None = None) -> dict[str, Any]:
    owners = source_bindings(scored_runtime_only=True)
    payload = {
        "schema_version": 1,
        "kind": "passage_event_conditioned_multiplicity_information_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_synthetic_train_or_dev_generation",
        "question": "Given one already-settled P065 exit, can an anonymous set of nearby inside source-track ends identify when that event represents at least one additional close exit without creating independent event clusters?",
        "production_baseline": {"changed": False, "path": str(SOURCE.relative_to(ROOT)), "sha256": sha256_file(SOURCE)},
        "representation": {
            "event_owner": "Only an already-settled frozen-P065 exit can be considered. This probe cannot create a crossing cluster from no P065 event.",
            "label": "A matched P065 exit is positive only when an otherwise-unmatched observable exit lies within 1500 ms of its matched truth. Each residual truth is assigned to at most one nearest matched P065 event. False P065 exit events are negatives.",
            "candidate_set": "Nearby inside source-track ends within 1800 ms of runtime-visible P065 event evidence. A route is eligible only after its causal lifecycle retirement decision, and its frozen P065 32-D history is truncated no later than the multiplicity decision. Two normalized relative-time scalars encode evidence offset and retirement-decision age.",
            "event_context": "Frozen P065 96-D exit hidden state and two exit probabilities at max(event emission, evidence midpoint + 1500 ms), plus runtime event timing. Candidate pooling is sum/mean/max and therefore order-invariant.",
            "routing_policy": "Camera-local tracker IDs only select ephemeral route histories; numeric values never enter learned tensors and are never linked across cameras.",
            "truth_policy": "Synthetic actor ownership is used only after runtime-visible tensors and P065 events are built, for scorer labels. It is never an inference input.",
        },
        "distinction": {
            "source_end_residual_2401": "Independent source-end residual classification recalled 26/28 represented misses but fired on 112 negatives. This probe only splits an existing P065 event and makes nearby source ends compete as one set.",
            "global_count_1601": "The pooled global count head had multiplicity signal but failed dense-crowd precision. This probe binds multiplicity to one settled P065 event and an anonymous local source-end set.",
            "continuous_overflow_2201": "Continuous route scores persisted across ticks and doubled duplicates. This probe makes exactly one binary decision per existing P065 event.",
        },
        "selection": {
            "epoch": "Minimum balanced BCE on deterministic train-world internal validation; independent dev is not used for epoch selection.",
            "boundary": "Fixed probability 0.5 / logit 0 from exact class-balanced event BCE. No validation or dev threshold search.",
            "dev": "One-way information gate only. A pass authorizes a separately frozen runtime split experiment with new seeds.",
        },
        "protocol": json.loads(json.dumps(PROTOCOL)),
        "acceptance": ACCEPTANCE,
        "data_policy": {"synthetic_only": True, "reviewed_real_used": False, "no_rescue_tuning_after_failed_dev": True},
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": owners,
        "owner_sources_sha256": _canonical_sha(owners),
    }
    if debug_census is not None:
        payload["pre_freeze_debug_census"] = dict(debug_census)
    return payload


def _require_population(candidates: Sequence[EventCandidate], summary: Mapping[str, Any], *, split: str) -> None:
    positives = sum(row.label for row in candidates)
    minimum = int(PROTOCOL[f"min_{split}_positive_events"])
    if positives < minimum:
        raise RuntimeError(f"{split} event-conditioned multiplicity population has {positives} positives; frozen minimum is {minimum}")
    coverage = float(summary.get("positive_source_coverage", 0.0))
    if coverage + 1e-12 < float(PROTOCOL["min_positive_source_coverage"]):
        raise RuntimeError(f"{split} positive source coverage {coverage:.3f} is below frozen minimum {PROTOCOL['min_positive_source_coverage']:.3f}")


def _debug_census() -> dict[str, Any]:
    counts = {
        "multi_crossing": 24, "continuous_stream": 8, "local_multiplicity": 48,
        "handoff_robustness": 4, "dense_crowd": 24, "tangential_edge_transfer": 8,
    }
    items = _items("event-conditioned-multiplicity-debug", seed=DEBUG_SEED, scale=0.001, counts=counts)
    worlds = [_routed_world_for_item(item) for item in items]
    base, metadata, _sha = live.load_scene_crossing_checkpoint(SOURCE)
    thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    candidates, summary = _prepare_candidates(
        base, worlds, device=torch.device("cpu"), thresholds=thresholds, peak_prominence=prominence,
    )
    invariance = {"candidate_order_max_abs_error": None}
    if candidates:
        torch.manual_seed(2026112599)
        head = EventMultiplicityHead().eval()
        row = candidates[0]
        with torch.inference_mode():
            original = head.forward_one(row, torch.device("cpu"))
            reversed_row = replace(
                row, tracks=tuple(reversed(row.tracks)),
                candidate_meta=torch.flip(row.candidate_meta, dims=(0,)),
            )
            changed = head.forward_one(reversed_row, torch.device("cpu"))
        invariance["candidate_order_max_abs_error"] = float((original - changed).abs())
    return {
        "debug_seed": DEBUG_SEED, "worlds": len(worlds), "counts": counts,
        **_candidate_summary(candidates), "population": summary, "invariance": invariance,
        "policy": "Population/causality/invariance smoke only. Debug seed is never used for epoch, class weight, boundary or acceptance selection.",
    }


def _renumber_world(world: RoutedWorld) -> RoutedWorld:
    values = sorted(int(value) for value in torch.unique(world.routes[world.routes >= 0]).tolist())
    mapping = {value: 1009 + index * 37 for index, value in enumerate(values)}
    routes = world.routes.clone()
    for old, new in mapping.items():
        routes[world.routes == old] = new
    return replace(
        world,
        routes=routes,
        source_ends=tuple(replace(row, route=mapping[row.route]) for row in world.source_ends),
    )


def _routing_smoke() -> dict[str, Any]:
    counts = {
        "multi_crossing": 3, "continuous_stream": 1, "local_multiplicity": 6,
        "handoff_robustness": 1, "dense_crowd": 4, "tangential_edge_transfer": 2,
    }
    items = _items("event-conditioned-multiplicity-routing-smoke", seed=TECHNICAL_SEED, scale=0.001, counts=counts)
    worlds = [_routed_world_for_item(item) for item in items]
    base, metadata, _sha = live.load_scene_crossing_checkpoint(SOURCE)
    thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    original, _summary = _prepare_candidates(
        base, worlds, device=torch.device("cpu"), thresholds=thresholds, peak_prominence=prominence,
    )
    renumbered, _renumbered_summary = _prepare_candidates(
        base, [_renumber_world(world) for world in worlds], device=torch.device("cpu"),
        thresholds=thresholds, peak_prominence=prominence,
    )
    if len(original) != len(renumbered):
        raise AssertionError("route renumbering changed event-candidate count")
    max_feature_error = 0.0
    for left, right in zip(original, renumbered, strict=True):
        if len(left.tracks) != len(right.tracks) or left.label != right.label:
            raise AssertionError("route renumbering changed candidate membership or truth")
        max_feature_error = max(max_feature_error, float((left.event_context - right.event_context).abs().max()))
        max_feature_error = max(max_feature_error, float((left.candidate_meta - right.candidate_meta).abs().max()) if left.candidate_meta.numel() else 0.0)
        for left_track, right_track in zip(left.tracks, right.tracks, strict=True):
            max_feature_error = max(max_feature_error, float((left_track - right_track).abs().max()))

    multi = next((row for row in original if len(row.tracks) >= 2), None)
    if multi is None:
        raise RuntimeError("technical population produced no multi-candidate event")
    torch.manual_seed(2026112592)
    head = EventMultiplicityHead().eval()
    with torch.inference_mode():
        left_score = head.forward_one(multi, torch.device("cpu"))
        reversed_row = replace(
            multi, tracks=tuple(reversed(multi.tracks)),
            candidate_meta=torch.flip(multi.candidate_meta, dims=(0,)),
        )
        right_score = head.forward_one(reversed_row, torch.device("cpu"))
    return {
        "technical_seed": TECHNICAL_SEED,
        "worlds": len(worlds), "events": len(original),
        "route_renumber_feature_max_abs_error": max_feature_error,
        "candidate_order_score_max_abs_error": float((left_score - right_score).abs()),
        "identity_policy": "Numeric local route values are used only for equality/grouping. Renumbering them changes no learned tensor; candidate-set order is permutation invariant.",
    }


def _run() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing frozen protocol: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8")); expected = _freeze_payload()
    for key in ("protocol", "acceptance", "helper_sha256", "owner_sources", "owner_sources_sha256"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"event-conditioned multiplicity freeze mismatch: {key}")
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after event-conditioned multiplicity freeze")
    thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
    with exclusive_heavy_job(ROOT, action="event-conditioned-multiplicity-information"):
        train_worlds = _build("train"); dev_worlds = _build("dev")
        if source_bindings(scored_runtime_only=True) != freeze["owner_sources"]:
            raise RuntimeError("Passage scored sources changed during multiplicity build")
        train_candidates, train_population = _prepare_candidates(
            base, train_worlds, device=device, thresholds=thresholds, peak_prominence=prominence,
        )
        dev_candidates, dev_population = _prepare_candidates(
            base, dev_worlds, device=device, thresholds=thresholds, peak_prominence=prominence,
        )
        _require_population(train_candidates, train_population, split="train")
        _require_population(dev_candidates, dev_population, split="dev")
        head, epoch, history, validation_metrics, pos_weight = _train(train_candidates, device=device)
        dev_scores = _scores(head, dev_candidates, device)
        baseline_scores = torch.tensor([row.baseline_score for row in dev_candidates])
        candidate_metrics = _metrics(dev_candidates, dev_scores, 0.5)
        baseline_metrics = _metrics(dev_candidates, baseline_scores)
        acceptance = _accept(candidate_metrics)
    result = {
        "schema_version": 1, "kind": "passage_event_conditioned_multiplicity_information_result", "date": "2026-11-04",
        "decision": "eligible_for_fresh_runtime_split_experiment" if acceptance["pass"] else "reject_before_runtime_split",
        "synthetic_only": True, "reviewed_real_used": False, "production_action": "none_P065_retained",
        "source_model_sha256": source_sha, "protocol": PROTOCOL,
        "train_summary": _candidate_summary(train_candidates), "dev_summary": _candidate_summary(dev_candidates),
        "train_population": train_population, "dev_population": dev_population,
        "pos_weight": pos_weight, "selected_epoch": epoch, "history": history,
        "fixed_probability_boundary": 0.5, "validation_metrics": validation_metrics,
        "baseline_dev": baseline_metrics, "candidate_dev": candidate_metrics, "acceptance": acceptance,
        "helper_sha256": sha256_file(Path(__file__)),
        "policy": "Synthetic-only information gate. One split decision per already-settled P065 exit. No independent event emission, no cross-camera identity, no threshold tuning, no reviewed-real replay.",
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug-census", action="store_true")
    parser.add_argument("--routing-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv); lower_current_process_priority()
    if args.debug_census:
        print(json.dumps(_debug_census(), indent=2, sort_keys=True)); return
    if args.routing_smoke:
        print(json.dumps(_routing_smoke(), indent=2, sort_keys=True)); return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True)); return
    result = _run()
    print(json.dumps({
        "decision": result["decision"], "selected_epoch": result["selected_epoch"],
        "acceptance": result["acceptance"], "candidate": result["candidate_dev"],
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
