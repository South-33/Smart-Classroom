"""Information gate for selectively replacing undercounted P065 exit bursts.

Camera-local tracker IDs are equality/routing keys only. Their numeric values
never enter learned tensors and no route is linked across cameras. Frozen P065
decoded exit peaks create the already-qualified bounded burst owners. This gate
predicts only whether observable exit truth count exceeds P065's decoded peak
count. It emits no events and changes no runtime behavior.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch
from torch import nn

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
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-selective-replacement-gate-v2-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-selective-replacement-gate-v2-result-20261104.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/burst-selective-replacement-gate-v2-smoke-20261104.json"
HISTORICAL_ABORT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-selective-replacement-gate-v1-branch-switch-abort-20261104.json"
)

TECHNICAL_SEED = 2026119705
PROTOCOL = {
    "train_seed": 2026119701,
    "dev_seed": 2026119702,
    "model_seed": 2026119703,
    "train_source_counts": {
        "multi_crossing": 144,
        "continuous_stream": 24,
        "local_multiplicity": 144,
        "handoff_robustness": 8,
        "dense_crowd": 96,
        "tangential_edge_transfer": 16,
    },
    "dev_source_counts": {
        "multi_crossing": 72,
        "continuous_stream": 24,
        "local_multiplicity": 72,
        "handoff_robustness": 8,
        "dense_crowd": 64,
        "tangential_edge_transfer": 16,
    },
    "source_fps": (15.0, 20.0, 30.0),
    "close_gap_ms": 750.0,
    "history_ms": 1500.0,
    "wait_ms": 1500.0,
    "max_events_per_burst": 3,
    "track_dilations": (1, 2, 4, 8),
    "burst_dilations": (1, 2, 4, 8, 16),
    "hidden_dim": 64,
    "epochs": 10,
    "batch_size": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "fit_fraction": 0.8,
    "validation_false_positive_max": 0,
    "validation_true_positive_min": 2,
}

PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit", "local_exit_single_confuser"),
}

POPULATION_GATE = {
    "train_supervised_min": 120,
    "dev_supervised_min": 80,
    "train_positive_min": 24,
    "dev_positive_min": 12,
    "fit_positive_min": 16,
    "validation_positive_min": 4,
    "fit_negative_min": 60,
    "validation_negative_min": 12,
    "dev_triple_close_positive_min": 6,
    "dev_multi_positive_min": 10,
    "overflow_bursts_max": 0,
}

ACCEPTANCE = {
    "overall_precision_min": 0.95,
    "overall_false_positive_max": 1,
    "overall_recall_min": 0.40,
    "multi_recall_min": 0.45,
    "triple_close_recall_min": 0.50,
    "dense_false_positive_max": 0,
    "continuous_false_positive_max": 0,
    "local_false_positive_max": 0,
    "handoff_false_positive_max": 0,
    "tangential_false_positive_max": 0,
    "failure": "Reject selective replacement before runtime integration. Do not tune threshold, loss, burst owner, family counts, or consumed seeds on independent dev.",
}
@dataclass(slots=True)
class RoutedExample:
    example: training.SceneCrossingExample
    pattern: str
    route_ids: torch.Tensor  # [T,C,P], arbitrary per-example routing labels; -1 means no token


class RoutedCollector:
    """Production feature stream plus a non-feature local-track routing sidecar."""
    settle_ms = 0.0

    def __init__(self) -> None:
        self.features = live.SceneCrossingFeatureStream(capture_endpoint_lifecycle=True)
        self.frames: list[live.SceneCrossingFrame] = []
        self.routes: list[torch.Tensor] = []
        self.endpoint_edges: list[tuple[Any, ...]] = []
        self._pending_edges: list[Any] = []
        self._latest_routes: dict[str, tuple[float, torch.Tensor]] = {}
        self._route_labels: dict[tuple[str, str, int], int] = {}
        self._next_route = 0

    def _label(self, role: str, slot_id: str, track_id: int) -> int:
        key = (str(role), str(slot_id), int(track_id))
        value = self._route_labels.get(key)
        if value is None:
            value = self._next_route
            self._next_route += 1
            self._route_labels[key] = value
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
                -float(max(0, track.bbox[2] - track.bbox[0]) * max(0, track.bbox[3] - track.bbox[1])),
            ),
        )[:live.MAX_PEOPLE]
        keys: list[tuple[str, int]] = [(str(slot_id), int(track.track_id)) for track in ranked]
        if self.features.retain_lost_tracklets and len(keys) < live.MAX_PEOPLE:
            values = tracker_lifecycle.get('lost_track_ids') or ()
            lost_candidates: list[tuple[float, tuple[str, int]]] = []
            for track_id in values:
                key = (str(slot_id), int(track_id))
                history = self.features._track_motion.get(key)
                if not history or key not in self.features._track_last_token:
                    continue
                missing_age_ms = max(0.0, float(timestamp_ms) - history[-1].timestamp_ms)
                if missing_age_ms <= self.features.lost_tracklet_max_age_ms + 1e-9:
                    lost_candidates.append((missing_age_ms, key))
            lost_candidates.sort(key=lambda row: (row[0], row[1][1]))
            keys.extend(key for _age, key in lost_candidates[: live.MAX_PEOPLE - len(keys)])
        route = torch.full((live.MAX_PEOPLE,), -1, dtype=torch.long)
        for index, (slot, track_id) in enumerate(keys):
            route[index] = self._label(camera_role, slot, track_id)
        return route

    def observe_stream(self, *, slot_id, camera_role, timestamp_ms, frame_index, frame_size, person_tracks, tracker_lifecycle) -> None:
        del frame_index
        self._pending_edges.extend(self.features.observe_stream(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            frame_size=frame_size,
            person_tracks=person_tracks,
            tracker_lifecycle=tracker_lifecycle,
        ))
        route = self._route_row(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            person_tracks=person_tracks,
            tracker_lifecycle=tracker_lifecycle,
        )
        self._latest_routes[str(camera_role)] = (float(timestamp_ms), route)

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
                raise AssertionError('routing sidecar is not aligned to feature source timestamp')
            routes[role_index] = routed[1]
            expected = int(frame.people_mask[role_index].sum().item())
            actual = int((routes[role_index] >= 0).sum().item())
            if expected != actual:
                raise AssertionError(f'route/token count mismatch role={role}: {actual} != {expected}')
        self.frames.append(frame)
        self.routes.append(routes)
        self.endpoint_edges.append(tuple(self._pending_edges))
        self._pending_edges.clear()

    def snapshot(self) -> dict[str, Any]:
        return {'events': []}


def _routed_example_for_item(item, *, prove_feature_parity: bool = False) -> RoutedExample:
    build = training.samples_for_world(item, start_observe_seconds=1.0)
    if build.tape is None:
        raise RuntimeError('routed training world did not retain runtime tape')
    collector = RoutedCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError('routed feature clock emitted no frames')
    if prove_feature_parity:
        reference = training._FeatureCollector()
        replay_runtime_tape(reference, build.tape, flush_ms=0.0)
        if len(reference.frames) != len(collector.frames):
            raise AssertionError('routed collector changed feature frame count')
        for left, right in zip(reference.frames, collector.frames, strict=True):
            if not torch.equal(left.people, right.people):
                raise AssertionError('routing sidecar changed production person tensor')
            if not torch.equal(left.people_mask, right.people_mask):
                raise AssertionError('routing sidecar changed production person mask')
            if not torch.equal(left.camera_meta, right.camera_meta):
                raise AssertionError('routing sidecar changed production camera metadata')
    timestamps = torch.tensor([float(frame.timestamp_ms) for frame in collector.frames], dtype=torch.float64)
    people = torch.stack([frame.people for frame in collector.frames])
    people_mask = torch.stack([frame.people_mask for frame in collector.frames])
    camera_meta = torch.stack([frame.camera_meta for frame in collector.frames])
    lifecycle_events = torch.stack([
        frame.lifecycle_events if frame.lifecycle_events is not None else torch.zeros(live.LIFECYCLE_EVENT_DIM)
        for frame in collector.frames
    ])
    truth = training._truth_events(item)
    labels, supervision = training._supervision_for(
        timestamps, camera_meta, truth, policy=training.DEFAULT_SUPERVISION_POLICY
    )
    example = training.SceneCrossingExample(
        world_id=str(item.world.world_id), family=str(item.family),
        timestamps_ms=timestamps, people=people, people_mask=people_mask,
        camera_meta=camera_meta, lifecycle_events=lifecycle_events,
        endpoint_edges=tuple(collector.endpoint_edges), event_labels=labels,
        event_supervision_mask=supervision, truth_events=truth,
        observable_event_keys=frozenset(build.observable_event_keys),
    )
    return RoutedExample(
        example=example,
        pattern=str(getattr(item.world, "pattern", "unknown")),
        route_ids=torch.stack(collector.routes),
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


def _selected_items(prefix: str, *, seed: int) -> tuple[tuple[Any, ...], dict[str, int]]:
    source_counts = PROTOCOL[f"{prefix}_source_counts"]
    items = build_curriculum(
        split=f"burst-event-set-{prefix}",
        counts=_counts(source_counts),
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

    multiplier = 2 if prefix == "train" else 1
    expected = {
        ("multi_crossing", "triple_exit_close"): 12 * multiplier,
        ("multi_crossing", "triple_exit_staggered"): 12 * multiplier,
        ("local_multiplicity", "local_double_exit"): 12 * multiplier,
        ("local_multiplicity", "local_exit_single_confuser"): 12 * multiplier,
    }
    for key, count in expected.items():
        if int(pattern_counts.get(key, 0)) != count:
            raise RuntimeError(
                f"burst event-set source pattern count changed: {key}="
                f"{pattern_counts.get(key, 0)} expected={count}"
            )
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(pattern_counts.items())
    }


def _build(prefix: str, *, prove_feature_parity: bool = False) -> tuple[list[RoutedExample], dict[str, int]]:
    items, pattern_population = _selected_items(
        prefix,
        seed=int(PROTOCOL[f"{prefix}_seed"]),
    )
    started = time.perf_counter()
    rows = []
    for index, item in enumerate(items, start=1):
        rows.append(
            _routed_example_for_item(
                item,
                prove_feature_parity=prove_feature_parity,
            )
        )
        if index % 8 == 0 or index == len(items):
            print(
                json.dumps(
                    {
                        "phase": f"burst_event_set_{prefix}_build",
                        "completed": index,
                        "total": len(items),
                        "seconds": round(time.perf_counter() - started, 3),
                    }
                ),
                flush=True,
            )
    return rows, pattern_population


class TrackRoutedBranch(nn.Module):
    """Shared causal encoder grouped by ephemeral camera-local route keys."""
    def __init__(self, exit_expert: live.SceneCrossingModel) -> None:
        super().__init__()
        self.person = deepcopy(exit_expert.person).requires_grad_(False)
        self.person_set = deepcopy(exit_expert.person_set).requires_grad_(False)
        self.camera = deepcopy(exit_expert.camera).requires_grad_(False)
        self.joint = deepcopy(exit_expert.joint).requires_grad_(False)
        self.exit_temporal = deepcopy(exit_expert.temporal).requires_grad_(False)
        self.exit_head = deepcopy(exit_expert.head).requires_grad_(False)
        self.track_temporal = nn.ModuleList(
            live.CausalConvBlock(live.PERSON_EMBED_DIM, dilation)
            for dilation in PROTOCOL['track_dilations']
        )
        self.track_project = nn.Linear(live.PERSON_EMBED_DIM, live.PERSON_EMBED_DIM)
        nn.init.zeros_(self.track_project.weight)
        nn.init.zeros_(self.track_project.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        for module in (self.person, self.person_set, self.camera, self.joint, self.exit_temporal, self.exit_head):
            module.eval()
        return self

    def _temporalized(self, encoded: torch.Tensor, routes: torch.Tensor) -> torch.Tensor:
        output = encoded.clone()
        for batch_index in range(encoded.shape[0]):
            route = routes[batch_index]
            route_values = torch.unique(route[route >= 0], sorted=True)
            for route_value in route_values.tolist():
                coordinates = (route == int(route_value)).nonzero(as_tuple=False)
                if not len(coordinates):
                    continue
                # A local route has state only while it is represented by the
                # unchanged P065 feature stream. Split gaps so a missing track
                # cannot accumulate learned "phantom" history from zero rows.
                starts = [0]
                for index in range(1, len(coordinates)):
                    if int(coordinates[index, 0]) != int(coordinates[index - 1, 0]) + 1:
                        starts.append(index)
                starts.append(len(coordinates))
                for start, end in zip(starts[:-1], starts[1:], strict=True):
                    segment = coordinates[start:end]
                    values = torch.stack([
                        encoded[batch_index, int(t), int(c), int(p)]
                        for t, c, p in segment.tolist()
                    ])
                    trace = values.transpose(0, 1).unsqueeze(0)
                    for block in self.track_temporal:
                        trace = block(trace)
                    residual = self.track_project(trace.squeeze(0).transpose(0, 1))
                    for row, (t, c, p) in enumerate(segment.tolist()):
                        output[batch_index, int(t), int(c), int(p)] = values[row] + residual[row]
        return output

    def forward_encoded(self, encoded, people_mask, camera_meta, route_ids):
        encoded = self._temporalized(encoded, route_ids)
        mask = people_mask.unsqueeze(-1)
        masked = encoded * mask
        count = people_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(encoded.dtype)
        summed = masked.sum(dim=-2)
        mean = summed / count
        maximum = encoded.masked_fill(~mask, -1e4).max(dim=-2).values
        maximum = torch.where(people_mask.any(dim=-1, keepdim=True), maximum, torch.zeros_like(maximum))
        slots = self.person_set(encoded, people_mask).flatten(start_dim=-2)
        camera = self.camera(torch.cat((summed, mean, maximum, slots, camera_meta), dim=-1))
        frame = self.joint(camera.flatten(start_dim=-2))
        hidden = frame.transpose(1, 2)
        for block in self.exit_temporal:
            hidden = block(hidden)
        hidden = hidden.transpose(1, 2)
        return self.exit_head(hidden).reshape(*hidden.shape[:-1], len(live.DIRECTIONS), len(live.EVENT_LANES))[..., 1, :]

    def forward(self, people, people_mask, camera_meta, route_ids):
        with torch.no_grad():
            encoded = self.person(people)
        return self.forward_encoded(encoded, people_mask, camera_meta, route_ids)


@dataclass(slots=True)
class BurstRow:
    world_id: str
    family: str
    pattern: str
    encoded: torch.Tensor
    mask: torch.Tensor
    meta: torch.Tensor
    routes: torch.Tensor
    anchor_indices: torch.Tensor
    interval_starts_ms: torch.Tensor
    interval_ends_ms: torch.Tensor
    readout_ms: torch.Tensor
    owner_meta: torch.Tensor
    count_targets: torch.Tensor
    time_targets: torch.Tensor
    supervision: torch.Tensor
    example: training.SceneCrossingExample | None


def _frame_hidden(branch: TrackRoutedBranch, encoded, people_mask, camera_meta, route_ids):
    encoded = branch._temporalized(encoded, route_ids)
    mask = people_mask.unsqueeze(-1)
    masked = encoded * mask
    count = people_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(encoded.dtype)
    summed = masked.sum(dim=-2)
    mean = summed / count
    maximum = encoded.masked_fill(~mask, -1e4).max(dim=-2).values
    maximum = torch.where(
        people_mask.any(dim=-1, keepdim=True), maximum, torch.zeros_like(maximum)
    )
    slots = branch.person_set(encoded, people_mask).flatten(start_dim=-2)
    camera = branch.camera(
        torch.cat((summed, mean, maximum, slots, camera_meta), dim=-1)
    )
    return branch.joint(camera.flatten(start_dim=-2))


class BurstEventSetModel(nn.Module):
    """Route-aware causal encoder with one count/time set per P065 burst."""

    def __init__(self, exit_expert: live.SceneCrossingModel) -> None:
        super().__init__()
        self.routed = TrackRoutedBranch(exit_expert)
        self.burst_temporal = nn.ModuleList(
            live.CausalConvBlock(live.JOINT_DIM, int(dilation))
            for dilation in PROTOCOL["burst_dilations"]
        )
        hidden = int(PROTOCOL["hidden_dim"])
        head_input = live.JOINT_DIM + 3
        self.count_head = nn.Sequential(
            nn.Linear(head_input, hidden),
            nn.ReLU(),
            nn.Linear(hidden, int(PROTOCOL["max_events_per_burst"]) + 1),
        )
        self.time_head = nn.Sequential(
            nn.Linear(head_input, hidden),
            nn.ReLU(),
            nn.Linear(hidden, int(PROTOCOL["max_events_per_burst"])),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        for module in (
            self.routed.person,
            self.routed.person_set,
            self.routed.camera,
            self.routed.joint,
            self.routed.exit_temporal,
            self.routed.exit_head,
        ):
            module.eval()
        return self

    def hidden(self, encoded, mask, meta, routes):
        frame = _frame_hidden(self.routed, encoded, mask, meta, routes)
        value = frame.transpose(1, 2)
        for block in self.burst_temporal:
            value = block(value)
        return value.transpose(1, 2)

    def heads(self, hidden: torch.Tensor, owner_meta: torch.Tensor):
        value = torch.cat((hidden, owner_meta), dim=-1)
        return self.count_head(value), self.time_head(value)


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
        example.timestamps_ms.tolist(), probabilities, strict=True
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
                        "confidence": float(decoded.confidence),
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


def _bursts(peaks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    bursts: list[dict[str, Any]] = []
    index = 0
    previous_right = -float("inf")
    while index < len(peaks):
        anchor = peaks[index]
        decision_ms = float(anchor["decision_ms"])
        evidence_ms = float(anchor["evidence_ms"])
        deadline_ms = decision_ms + float(PROTOCOL["wait_ms"])
        grouped = []
        while (
            index < len(peaks)
            and float(peaks[index]["decision_ms"]) <= deadline_ms + 1e-9
        ):
            grouped.append(dict(peaks[index]))
            index += 1
        left_ms = max(
            previous_right,
            evidence_ms - float(PROTOCOL["history_ms"]),
        )
        right_ms = evidence_ms + float(PROTOCOL["wait_ms"])
        bursts.append(
            {
                "anchor_evidence_ms": evidence_ms,
                "anchor_decision_ms": decision_ms,
                "readout_ms": deadline_ms,
                "left_ms": left_ms,
                "right_ms": right_ms,
                "decoded_peak_count": len(grouped),
            }
        )
        previous_right = right_ms
    return bursts


def _burst_schedule(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
):
    timestamps = [float(value) for value in example.timestamps_ms.tolist()]
    if len(timestamps) < 2:
        raise RuntimeError("burst event-set example has fewer than two feature ticks")
    peaks = _decoded_exit_peaks(
        example,
        logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )
    bursts = _bursts(peaks)
    physical_exits = sorted(
        (float(truth.timestamp_ms), truth.key in example.observable_event_keys)
        for truth in example.truth_events
        if truth.direction == "exit"
    )
    anchors: list[int] = []
    starts: list[float] = []
    ends: list[float] = []
    readouts: list[float] = []
    owner_meta: list[list[float]] = []
    counts: list[int] = []
    fractions: list[list[float]] = []
    supervision: list[bool] = []
    overflow = 0
    max_events = int(PROTOCOL["max_events_per_burst"])
    normalizer = float(PROTOCOL["history_ms"]) + float(PROTOCOL["wait_ms"])
    for burst in bursts:
        interval_start = float(burst["left_ms"])
        interval_end = float(burst["right_ms"])
        readout = float(burst["readout_ms"])
        anchor = max(
            index
            for index, timestamp in enumerate(timestamps)
            if timestamp <= readout + 1e-9
        )
        physical = [
            (value, observable)
            for value, observable in physical_exits
            if interval_start < value <= interval_end + 1e-9
        ]
        burst_supervised = all(observable for _value, observable in physical)
        events = [value for value, observable in physical if observable]
        overflow += int(burst_supervised and len(events) > max_events)
        clipped = events[:max_events]
        width = max(1e-6, interval_end - interval_start)
        target = [(value - interval_start) / width for value in clipped]
        target += [0.0] * (max_events - len(target))
        anchors.append(anchor)
        starts.append(interval_start)
        ends.append(interval_end)
        readouts.append(readout)
        owner_meta.append(
            [
                (readout - float(burst["anchor_evidence_ms"])) / normalizer,
                width / normalizer,
                float(burst["decoded_peak_count"]) / max_events,
            ]
        )
        counts.append(min(len(events), max_events))
        fractions.append(target)
        supervision.append(burst_supervised)
    return (
        torch.tensor(anchors, dtype=torch.long),
        torch.tensor(starts, dtype=torch.float64),
        torch.tensor(ends, dtype=torch.float64),
        torch.tensor(readouts, dtype=torch.float64),
        torch.tensor(owner_meta, dtype=torch.float32).reshape(-1, 3),
        torch.tensor(counts, dtype=torch.long),
        torch.tensor(fractions, dtype=torch.float32).reshape(-1, max_events),
        torch.tensor(supervision, dtype=torch.bool),
        overflow,
    )


@torch.inference_mode()
def _prepare_rows(
    base: live.SceneCrossingDirectionalModel,
    rows: Sequence[RoutedExample],
    *,
    retain_example: bool = True,
) -> tuple[list[BurstRow], int]:
    examples = [row.example for row in rows]
    base = base.cpu().eval()
    logits_rows = training._logits_for_examples(
        base,
        examples,
        device=torch.device("cpu"),
    )
    thresholds, peak_prominence = training._decoder_settings_from_checkpoint(SOURCE)
    expert = base.exit_expert.cpu().eval()
    output: list[BurstRow] = []
    overflow = 0
    for index, (routed, logits) in enumerate(zip(rows, logits_rows, strict=True)):
        example = routed.example
        encoded = expert.person(example.people.unsqueeze(0))[0].cpu()
        (
            anchors,
            starts,
            ends,
            readouts,
            owner_meta,
            counts,
            times,
            supervision,
            row_overflow,
        ) = _burst_schedule(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
        overflow += int(row_overflow)
        output.append(
            BurstRow(
                world_id=example.world_id,
                family=example.family,
                pattern=routed.pattern,
                encoded=encoded,
                mask=example.people_mask.cpu(),
                meta=example.camera_meta.cpu(),
                routes=routed.route_ids.cpu(),
                anchor_indices=anchors,
                interval_starts_ms=starts,
                interval_ends_ms=ends,
                readout_ms=readouts,
                owner_meta=owner_meta,
                count_targets=counts,
                time_targets=times,
                supervision=supervision,
                example=example if retain_example else None,
            )
        )
        if (index + 1) % 32 == 0 or index + 1 == len(rows):
            print(
                json.dumps(
                    {
                        "phase": "burst_event_set_encode",
                        "completed": index + 1,
                        "total": len(rows),
                    }
                ),
                flush=True,
            )
    return output, overflow


def _split_fit_validation(rows: Sequence[BurstRow]):
    eligible = [row for row in rows if bool(row.supervision.any())]
    if len(eligible) < 2:
        raise RuntimeError("burst event-set train population has fewer than two supervised worlds")
    groups: dict[tuple[str, str], list[BurstRow]] = defaultdict(list)
    for row in eligible:
        groups[(row.family, row.pattern)].append(row)
    fit: list[BurstRow] = []
    validation: list[BurstRow] = []
    validation_fraction = 1.0 - float(PROTOCOL["fit_fraction"])
    for key in sorted(groups):
        ordered = sorted(
            groups[key],
            key=lambda row: hashlib.sha256(row.world_id.encode()).hexdigest(),
        )
        if len(ordered) == 1:
            fit.extend(ordered)
            continue
        validation_count = max(
            1,
            min(
                len(ordered) - 1,
                int(round(len(ordered) * validation_fraction)),
            ),
        )
        validation.extend(ordered[:validation_count])
        fit.extend(ordered[validation_count:])
    validation_zero = sum(
        int(((row.count_targets == 0) & row.supervision).sum().item())
        for row in validation
    )
    required_validation_zero = int(POPULATION_GATE["validation_zero_bursts_min"])
    if validation_zero < required_validation_zero:
        fit_zero = sum(
            int(((row.count_targets == 0) & row.supervision).sum().item())
            for row in fit
        )
        required_fit_zero = int(POPULATION_GATE["fit_zero_bursts_min"])
        candidates = []
        for fit_index, row in enumerate(fit):
            zero_count = int(
                ((row.count_targets == 0) & row.supervision).sum().item()
            )
            if zero_count <= 0 or fit_zero - zero_count < required_fit_zero:
                continue
            positive_multi = int(
                ((row.count_targets >= 2) & row.supervision).sum().item()
            )
            candidates.append(
                (
                    positive_multi > 0,
                    zero_count,
                    hashlib.sha256(row.world_id.encode()).hexdigest(),
                    fit_index,
                )
            )
        if candidates:
            moved_index = min(candidates, key=lambda item: item[:3])[3]
            moved = fit.pop(moved_index)
            validation.append(moved)
    if not fit or not validation:
        raise RuntimeError("burst event-set train split produced an empty partition")
    return fit, validation


def _population(rows: Sequence[BurstRow], overflow: int) -> dict[str, Any]:
    counts = Counter(
        int(value)
        for row in rows
        for value, supervised in zip(
            row.count_targets.tolist(), row.supervision.tolist(), strict=True
        )
        if supervised
    )
    by_family: dict[str, dict[str, int]] = {}
    for family in sorted({row.family for row in rows}):
        family_counts = Counter(
            int(value)
            for row in rows
            if row.family == family
            for value, supervised in zip(
                row.count_targets.tolist(), row.supervision.tolist(), strict=True
            )
            if supervised
        )
        by_family[family] = {
            "zero": int(family_counts.get(0, 0)),
            "one": int(family_counts.get(1, 0)),
            "two": int(family_counts.get(2, 0)),
            "three": int(family_counts.get(3, 0)),
            "multi": int(sum(value for key, value in family_counts.items() if key >= 2)),
        }
    by_pattern: dict[str, dict[str, int]] = {}
    for pattern in sorted({row.pattern for row in rows}):
        pattern_counts = Counter(
            int(value)
            for row in rows
            if row.pattern == pattern
            for value, supervised in zip(
                row.count_targets.tolist(), row.supervision.tolist(), strict=True
            )
            if supervised
        )
        by_pattern[pattern] = {
            "zero": int(pattern_counts.get(0, 0)),
            "one": int(pattern_counts.get(1, 0)),
            "two": int(pattern_counts.get(2, 0)),
            "three": int(pattern_counts.get(3, 0)),
            "multi": int(
                sum(value for key, value in pattern_counts.items() if key >= 2)
            ),
        }
    return {
        "worlds": len(rows),
        "bursts": int(sum(counts.values())),
        "zero": int(counts.get(0, 0)),
        "one": int(counts.get(1, 0)),
        "two": int(counts.get(2, 0)),
        "three": int(counts.get(3, 0)),
        "multi": int(sum(value for key, value in counts.items() if key >= 2)),
        "overflow_bursts": int(overflow),
        "excluded_unobservable_bursts": int(
            sum((~row.supervision).sum().item() for row in rows)
        ),
        "by_family": by_family,
        "by_pattern": by_pattern,
    }


def _require_population(train: Mapping[str, Any], dev: Mapping[str, Any]) -> None:
    checks = {
        "train_zero": int(train["zero"])
        >= int(POPULATION_GATE["train_zero_bursts_min"]),
        "dev_zero": int(dev["zero"])
        >= int(POPULATION_GATE["dev_zero_bursts_min"]),
        "train_single": int(train["one"])
        >= int(POPULATION_GATE["train_single_bursts_min"]),
        "dev_single": int(dev["one"])
        >= int(POPULATION_GATE["dev_single_bursts_min"]),
        "train_multi": int(train["multi"])
        >= int(POPULATION_GATE["train_multi_bursts_min"]),
        "dev_multi": int(dev["multi"])
        >= int(POPULATION_GATE["dev_multi_bursts_min"]),
        "train_three": int(train["three"])
        >= int(POPULATION_GATE["train_count3_bursts_min"]),
        "dev_three": int(dev["three"])
        >= int(POPULATION_GATE["dev_count3_bursts_min"]),
        "train_triple_close_three": int(
            train["by_pattern"].get("triple_exit_close", {}).get("three", 0)
        ) >= int(POPULATION_GATE["train_triple_close_count3_min"]),
        "dev_triple_close_three": int(
            dev["by_pattern"].get("triple_exit_close", {}).get("three", 0)
        ) >= int(POPULATION_GATE["dev_triple_close_count3_min"]),
        "train_local_double_two": int(
            train["by_pattern"].get("local_double_exit", {}).get("two", 0)
        ) >= int(POPULATION_GATE["train_local_double_count2_min"]),
        "dev_local_double_two": int(
            dev["by_pattern"].get("local_double_exit", {}).get("two", 0)
        ) >= int(POPULATION_GATE["dev_local_double_count2_min"]),
        "overflow": int(train["overflow_bursts"]) + int(dev["overflow_bursts"])
        <= int(POPULATION_GATE["overflow_bursts_max"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"burst event-set frozen population gate failed: {failed}; "
            f"train={dict(train)} dev={dict(dev)}"
        )


def _require_train_population(train: Mapping[str, Any]) -> None:
    checks = {
        "train_zero": int(train["zero"])
        >= int(POPULATION_GATE["train_zero_bursts_min"]),
        "train_single": int(train["one"])
        >= int(POPULATION_GATE["train_single_bursts_min"]),
        "train_multi": int(train["multi"])
        >= int(POPULATION_GATE["train_multi_bursts_min"]),
        "train_three": int(train["three"])
        >= int(POPULATION_GATE["train_count3_bursts_min"]),
        "train_triple_close_three": int(
            train["by_pattern"].get("triple_exit_close", {}).get("three", 0)
        ) >= int(POPULATION_GATE["train_triple_close_count3_min"]),
        "train_local_double_two": int(
            train["by_pattern"].get("local_double_exit", {}).get("two", 0)
        ) >= int(POPULATION_GATE["train_local_double_count2_min"]),
        "overflow": int(train["overflow_bursts"])
        <= int(POPULATION_GATE["overflow_bursts_max"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"burst event-set train population failed frozen minimums: {failed}; "
            f"train={dict(train)}"
        )


def _require_fit_validation_population(
    fit: Mapping[str, Any],
    validation: Mapping[str, Any],
) -> None:
    checks = {
        "fit_zero": int(fit["zero"]) >= int(POPULATION_GATE["fit_zero_bursts_min"]),
        "validation_zero": int(validation["zero"])
        >= int(POPULATION_GATE["validation_zero_bursts_min"]),
        "fit_multi": int(fit["multi"])
        >= int(POPULATION_GATE["fit_multi_bursts_min"]),
        "validation_multi": int(validation["multi"])
        >= int(POPULATION_GATE["validation_multi_bursts_min"]),
        "fit_three": int(fit["three"])
        >= int(POPULATION_GATE["fit_count3_bursts_min"]),
        "validation_three": int(validation["three"])
        >= int(POPULATION_GATE["validation_count3_bursts_min"]),
        "fit_triple_close_three": int(
            fit["by_pattern"].get("triple_exit_close", {}).get("three", 0)
        ) >= int(POPULATION_GATE["fit_triple_close_count3_min"]),
        "validation_triple_close_three": int(
            validation["by_pattern"].get("triple_exit_close", {}).get("three", 0)
        ) >= int(POPULATION_GATE["validation_triple_close_count3_min"]),
        "fit_local_double_two": int(
            fit["by_pattern"].get("local_double_exit", {}).get("two", 0)
        ) >= int(POPULATION_GATE["fit_local_double_count2_min"]),
        "validation_local_double_two": int(
            validation["by_pattern"].get("local_double_exit", {}).get("two", 0)
        ) >= int(POPULATION_GATE["validation_local_double_count2_min"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"burst event-set fit/validation population failed frozen minimums: {failed}; "
            f"fit={dict(fit)} validation={dict(validation)}"
        )


def _class_weights(rows: Sequence[BurstRow]) -> torch.Tensor:
    counts = torch.bincount(
        torch.cat([row.count_targets[row.supervision] for row in rows]),
        minlength=int(PROTOCOL["max_events_per_burst"]) + 1,
    ).to(torch.float64)
    # A rare count class can land entirely in the deterministic validation
    # worlds even when the frozen train population gate passes. Missing fit
    # examples contribute no loss, so avoid a technical divide-by-zero and let
    # independent dev expose the resulting weakness rather than crashing.
    weights = torch.sqrt(counts.sum() / counts.clamp(min=1))
    return (weights / weights.mean()).to(torch.float32)


def _burst_loss(
    model: BurstEventSetModel,
    rows: Sequence[BurstRow],
    *,
    class_weights: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, float, float]:
    lengths = [len(row.encoded) for row in rows]
    steps = max(lengths)
    batch = len(rows)
    encoded = torch.zeros(
        (batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_EMBED_DIM)
    )
    mask = torch.zeros(
        (batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE), dtype=torch.bool
    )
    meta = torch.zeros(
        (batch, steps, len(live.CAMERA_ROLES), live.CAMERA_META_DIM)
    )
    routes = torch.full(
        (batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE),
        -1,
        dtype=torch.long,
    )
    for index, row in enumerate(rows):
        n = lengths[index]
        encoded[index, :n] = row.encoded
        mask[index, :n] = row.mask
        meta[index, :n] = row.meta
        routes[index, :n] = row.routes
    hidden = model.hidden(
        encoded.to(device), mask.to(device), meta.to(device), routes.to(device)
    )
    selected_hidden = []
    selected_owner_meta = []
    target_counts = []
    target_times = []
    for index, row in enumerate(rows):
        supervised = row.supervision.to(device)
        anchors = row.anchor_indices.to(device)[supervised]
        if not bool(supervised.any()):
            continue
        selected_hidden.append(hidden[index, anchors])
        selected_owner_meta.append(row.owner_meta.to(device)[supervised])
        target_counts.append(row.count_targets.to(device)[supervised])
        target_times.append(row.time_targets.to(device)[supervised])
    if not selected_hidden:
        raise RuntimeError("burst event-set batch contains no supervised bursts")
    count_logits_flat, time_logits_flat = model.heads(
        torch.cat(selected_hidden),
        torch.cat(selected_owner_meta),
    )
    counts_flat = torch.cat(target_counts)
    times_flat = torch.cat(target_times)
    count_loss = torch.nn.functional.cross_entropy(
        count_logits_flat,
        counts_flat,
        weight=class_weights.to(device),
    )
    predicted = torch.sort(torch.sigmoid(time_logits_flat), dim=-1).values
    time_total = predicted.new_zeros(())
    time_n = 0
    for count in range(1, int(PROTOCOL["max_events_per_burst"]) + 1):
        active = counts_flat == count
        if not bool(active.any()):
            continue
        target = torch.sort(times_flat[active, :count], dim=-1).values
        time_total = time_total + torch.nn.functional.smooth_l1_loss(
            predicted[active, :count], target, reduction="sum"
        )
        time_n += int(active.sum().item()) * count
    time_loss = time_total / max(1, time_n)
    total = count_loss + float(PROTOCOL["time_loss_weight"]) * time_loss
    return total, float(count_loss.detach()), float(time_loss.detach())


@torch.inference_mode()
def _predict_exit_rows(
    model: BurstEventSetModel,
    rows: Sequence[BurstRow],
    *,
    device: torch.device,
) -> dict[str, list[Any]]:
    from pipeline.passage.settlement import SettledEvent

    output: dict[str, list[Any]] = {}
    model.eval()
    for row in rows:
        hidden = model.hidden(
            row.encoded.unsqueeze(0).to(device),
            row.mask.unsqueeze(0).to(device),
            row.meta.unsqueeze(0).to(device),
            row.routes.unsqueeze(0).to(device),
        )
        if not len(row.anchor_indices):
            output[row.world_id] = []
            continue
        anchors = row.anchor_indices.to(device)
        count_logits, time_logits = model.heads(
            hidden[0, anchors],
            row.owner_meta.to(device),
        )
        counts = count_logits.argmax(dim=-1).cpu()
        fractions = torch.sort(
            torch.sigmoid(time_logits), dim=-1
        ).values.cpu()
        events = []
        for burst_index, count in enumerate(counts.tolist()):
            start_ms = float(row.interval_starts_ms[burst_index])
            end_ms = float(row.interval_ends_ms[burst_index])
            width = max(1e-6, end_ms - start_ms)
            for slot in range(int(count)):
                evidence_ms = start_ms + float(fractions[burst_index, slot]) * width
                events.append(
                    SettledEvent(
                        stream_id=row.world_id,
                        direction="exit",
                        emitted_at_ms=float(row.readout_ms[burst_index]),
                        evidence_ids=(f"burst:{burst_index}:slot:{slot}",),
                        evidence_timestamps_ms=(evidence_ms,),
                        settlement="single",
                    )
                )
        output[row.world_id] = events
    return output


@torch.inference_mode()
def _baseline_events(
    base: live.SceneCrossingDirectionalModel,
    rows: Sequence[BurstRow],
    *,
    device: torch.device,
) -> dict[str, list[Any]]:
    base = base.to(device).eval()
    thresholds, prominence = training._decoder_settings_from_checkpoint(SOURCE)
    output: dict[str, list[Any]] = {}
    for row in rows:
        if row.example is None:
            raise RuntimeError("baseline scoring requires retained Passage examples")
        example = row.example
        logits = base(
            example.people.unsqueeze(0).to(device),
            example.people_mask.unsqueeze(0).to(device),
            example.camera_meta.unsqueeze(0).to(device),
        )[0].cpu()
        events = training._events_for_logits(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=prominence,
        )
        output[row.world_id] = list(events)
    return output


def _candidate_events(
    predicted_exits: Mapping[str, Sequence[Any]],
    baseline: Mapping[str, Sequence[Any]],
) -> dict[str, list[Any]]:
    output: dict[str, list[Any]] = {}
    for world_id, baseline_events in baseline.items():
        combined = [
            event for event in baseline_events if event.direction == "entry"
        ] + list(predicted_exits.get(world_id, ()))
        output[world_id] = sorted(
            combined,
            key=lambda event: (
                float(event.emitted_at_ms),
                str(event.direction),
                tuple(event.evidence_ids),
            ),
        )
    return output


def _score(
    rows: Sequence[BurstRow],
    events_by_world: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    events = []
    truth = []
    observable = set()
    family_by_stream = {}
    for row in rows:
        if row.example is None:
            raise RuntimeError("Passage scoring requires retained examples")
        events.extend(events_by_world.get(row.world_id, ()))
        truth.extend(row.example.truth_events)
        observable.update(row.example.observable_event_keys)
        family_by_stream[row.world_id] = row.family
    return training._score_settled_events(
        events,
        truth_events=truth,
        observable_event_keys=observable,
        family_by_stream=family_by_stream,
        event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
    )


def _score_groups(
    rows: Sequence[BurstRow],
    events_by_world: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    result = {
        "overall": _score(rows, events_by_world),
        "by_family": {},
        "by_pattern": {},
    }
    for family in sorted({row.family for row in rows}):
        selected = [row for row in rows if row.family == family]
        result["by_family"][family] = _score(selected, events_by_world)
    for pattern in sorted({row.pattern for row in rows}):
        selected = [row for row in rows if row.pattern == pattern]
        result["by_pattern"][pattern] = _score(selected, events_by_world)
    return result


def _fp_fn(metric: Mapping[str, Any]) -> int:
    confusion = metric["confusion"]
    return int(confusion["fp"]) + int(confusion["fn"])


def _accept(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    candidate_overall = candidate["overall"]
    baseline_overall = baseline["overall"]
    c_local = candidate["by_family"]["local_multiplicity"]
    b_local = baseline["by_family"]["local_multiplicity"]
    c_multi = candidate["by_family"]["multi_crossing"]
    b_multi = baseline["by_family"]["multi_crossing"]
    c_triple = candidate["by_pattern"]["triple_exit_close"]
    b_triple = baseline["by_pattern"]["triple_exit_close"]
    c_local_double = candidate["by_pattern"]["local_double_exit"]
    b_local_double = baseline["by_pattern"]["local_double_exit"]
    triple_tp_gain = int(c_triple["confusion"]["tp"]) - int(
        b_triple["confusion"]["tp"]
    )
    multi_tp_gain = int(c_multi["confusion"]["tp"]) - int(
        b_multi["confusion"]["tp"]
    )
    checks = {
        "triple_exit_close_tp_gain": triple_tp_gain
        >= int(ACCEPTANCE["triple_exit_close_tp_gain_min"]),
        "triple_exit_close_fp": int(c_triple["confusion"]["fp"])
        <= int(b_triple["confusion"]["fp"]),
        "triple_exit_close_duplicates": int(c_triple["duplicates"])
        <= int(b_triple["duplicates"]),
        "triple_exit_close_wrong_direction": int(c_triple["wrong_direction"])
        <= int(b_triple["wrong_direction"]),
        "local_double_exit_fp": int(c_local_double["confusion"]["fp"])
        <= int(b_local_double["confusion"]["fp"]),
        "local_double_exit_fn": int(c_local_double["confusion"]["fn"])
        <= int(b_local_double["confusion"]["fn"]),
        "local_double_exit_duplicates": int(c_local_double["duplicates"])
        <= int(b_local_double["duplicates"]),
        "local_double_exit_wrong_direction": int(c_local_double["wrong_direction"])
        <= int(b_local_double["wrong_direction"]),
        "multi_crossing_tp_gain": multi_tp_gain
        >= int(ACCEPTANCE["multi_crossing_tp_gain_min"]),
        "multi_crossing_fp": int(c_multi["confusion"]["fp"])
        <= int(b_multi["confusion"]["fp"]),
        "multi_crossing_duplicates": int(c_multi["duplicates"])
        <= int(b_multi["duplicates"]),
        "multi_crossing_wrong_direction": int(c_multi["wrong_direction"])
        <= int(b_multi["wrong_direction"]),
        "local_multiplicity_fp": int(c_local["confusion"]["fp"])
        <= int(b_local["confusion"]["fp"]),
        "local_multiplicity_fn": int(c_local["confusion"]["fn"])
        <= int(b_local["confusion"]["fn"]),
        "local_multiplicity_duplicates": int(c_local["duplicates"])
        <= int(b_local["duplicates"]),
        "local_multiplicity_wrong_direction": int(c_local["wrong_direction"])
        <= int(b_local["wrong_direction"]),
        "overall_fp": int(candidate_overall["confusion"]["fp"])
        <= int(baseline_overall["confusion"]["fp"]),
        "overall_duplicates": int(candidate_overall["duplicates"])
        <= int(baseline_overall["duplicates"]),
        "overall_wrong_direction": int(candidate_overall["wrong_direction"])
        <= int(baseline_overall["wrong_direction"]),
        "overall_tp": int(candidate_overall["confusion"]["tp"])
        >= int(baseline_overall["confusion"]["tp"]),
    }
    for family, key in (
        ("continuous_stream", "continuous"),
        ("handoff_robustness", "handoff"),
        ("tangential_edge_transfer", "tangential"),
    ):
        checks[f"{key}_fp_fn"] = _fp_fn(candidate["by_family"][family]) <= _fp_fn(
            baseline["by_family"][family]
        )
        checks[f"{key}_duplicates"] = int(
            candidate["by_family"][family]["duplicates"]
        ) <= int(baseline["by_family"][family]["duplicates"])
        checks[f"{key}_wrong_direction"] = int(
            candidate["by_family"][family]["wrong_direction"]
        ) <= int(baseline["by_family"][family]["wrong_direction"])
    c_dense = candidate["by_family"]["dense_crowd"]
    b_dense = baseline["by_family"]["dense_crowd"]
    checks["dense_fp"] = int(c_dense["confusion"]["fp"]) <= int(
        b_dense["confusion"]["fp"]
    )
    checks["dense_fn"] = int(c_dense["confusion"]["fn"]) <= int(
        b_dense["confusion"]["fn"]
    )
    checks["dense_duplicates"] = int(c_dense["duplicates"]) <= int(
        b_dense["duplicates"]
    )
    checks["dense_wrong_direction"] = int(c_dense["wrong_direction"]) <= int(
        b_dense["wrong_direction"]
    )
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "triple_exit_close_tp_gain": triple_tp_gain,
        "multi_crossing_tp_gain": multi_tp_gain,
    }


def _freeze_payload() -> dict[str, Any]:
    owners = source_bindings(scored_runtime_only=True)
    return {
        "schema_version": 1,
        "kind": "passage_burst_event_set_information_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_train_or_dev_generation",
        "question": (
            "Can the qualified frozen-P065 pre-settlement burst owner plus camera-local "
            "routed history support one authoritative 0/1/2/3 exit event set per burst, "
            "improving triple-close multiplicity without adding false events, duplicates, "
            "or direction errors?"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SOURCE),
        },
        "distinction": {
            "fixed_tile_20261104": (
                "The rejected wall-clock event set produced only 18 multi-event train tiles "
                "and no three-event tile. This gate keeps the qualified runtime-visible P065 "
                "burst owner instead of imposing a global tile phase."
            ),
            "continuous_heads": (
                "Earlier route-aware residual heads emitted reusable per-tick peaks and gained "
                "true positives at the cost of false events and duplicates. This gate emits "
                "only one bounded set at each frozen burst readout."
            ),
            "peak_count_shortcut": (
                "On fresh qualification seed 8190, frozen-P065 peak count matched only 19/30 "
                "multi-crossing burst truth counts and produced three peaks for only one of "
                "ten three-exit bursts. This gate must read routed history rather than count "
                "decoded peaks."
            ),
        },
        "identity_policy": (
            "Tracker IDs are camera-local equality/routing keys only. Numeric values never "
            "enter learned tensors; no route is linked across cameras and no Recognition or "
            "synthetic actor identity is a runtime/model input."
        ),
        "target": (
            "At each frozen P065 burst readout, predict count 0/1/2/3 plus an unordered set "
            "of normalized event times for observable physical exits owned by the same "
            "conservative qualification interval. Burst ownership, 750 ms close gap, 1.5 s "
            "history and 1.5 s wait are fixed before train/dev generation. The close gap "
            "defines the qualified target family and is not a learned runtime feature. "
            "Argmax count has no tuned probability threshold."
        ),
        "selection": (
            "Minimum count CE + fixed 2x timing SmoothL1 on a deterministic pattern-stratified "
            "80/20 split of fresh train worlds. Frozen fit/validation population minimums must "
            "pass before optimization. If the initial split has no zero-truth validation burst, "
            "one deterministic zero-containing fit world is moved to validation only when the "
            "frozen fit zero minimum remains satisfied. Independent dev remains untouched until "
            "epoch selection. "
            "P065 entries remain exact; only exit predictions are replaced for scoring."
        ),
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "technical_seed": TECHNICAL_SEED,
        "technical_seed_status": (
            "must already be consumed only by routing/feature-parity smoke"
        ),
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "qualified_owner_evidence": {
            "freeze": (
                "pipeline/passage/benchmark/receipts/"
                "pre-settlement-burst-stratified-census-serial-freeze-20261104.json"
            ),
            "result": (
                "pipeline/passage/benchmark/receipts/"
                "pre-settlement-burst-stratified-census-20261104.json"
            ),
            "seed": 2026118190,
            "decision": "burst_anchor_information_pass",
        },
        "supersedes_train_split_rejection": {
            "freeze": (
                "pipeline/passage/benchmark/receipts/"
                "burst-event-set-information-freeze-20261104.json"
            ),
            "result": (
                "pipeline/passage/benchmark/receipts/"
                "burst-event-set-information-result-20261104.json"
            ),
            "seed_chain": [2026118301, 2026118302, 2026118303],
            "reason": (
                "The first fresh train population passed every full-train minimum, but its "
                "pattern-stratified validation partition contained no zero-truth burst. No "
                "optimizer step or independent dev generation occurred. This retry changes "
                "only deterministic train-label partitioning and uses fresh seeds."
            ),
        },
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": owners,
        "if_passes": (
            "Only authorizes a separately frozen fresh synthetic runtime replacement "
            "experiment for the exit decoder. P065 entry remains exact; no reviewed-real "
            "replay yet."
        ),
    }


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(f"refusing to overwrite {SMOKE}")
    counts = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        multi_crossing=12,
        continuous_stream=4,
        local_multiplicity=12,
        handoff_robustness=8,
        dense_crowd=8,
        tangential_edge_transfer=4,
    )
    items = build_curriculum(
        split="burst-event-set-routing-smoke",
        counts=counts,
        base_seed=TECHNICAL_SEED,
    )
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
        raise RuntimeError("technical smoke did not find every retained pattern/context family")
    items = [
        training._apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"])
        for item in selected
    ]
    rows = [
        _routed_example_for_item(item, prove_feature_parity=(index == 0))
        for index, item in enumerate(items)
    ]
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    prepared, _overflow = _prepare_rows(base, rows)
    usable = [row for row in prepared if bool(row.supervision.any())]
    if not usable:
        raise RuntimeError("technical smoke produced no supervised P065 burst")
    torch.manual_seed(TECHNICAL_SEED)
    model = BurstEventSetModel(base.exit_expert).eval()
    first = usable[0]
    with torch.inference_mode():
        original_hidden = model.hidden(
            first.encoded.unsqueeze(0),
            first.mask.unsqueeze(0),
            first.meta.unsqueeze(0),
            first.routes.unsqueeze(0),
        )
        anchors = first.anchor_indices
        original = model.heads(
            original_hidden[0, anchors],
            first.owner_meta,
        )
        routes = first.routes.clone()
        values = torch.unique(routes[routes >= 0], sorted=True).tolist()
        for index, value in enumerate(values):
            routes[first.routes == int(value)] = 1009 + index * 37
        changed_hidden = model.hidden(
            first.encoded.unsqueeze(0),
            first.mask.unsqueeze(0),
            first.meta.unsqueeze(0),
            routes.unsqueeze(0),
        )
        changed = model.heads(
            changed_hidden[0, anchors],
            first.owner_meta,
        )
        weights = torch.ones(
            int(PROTOCOL["max_events_per_burst"]) + 1,
            dtype=torch.float32,
        )
        loss, count_loss, time_loss = _burst_loss(
            model,
            usable[: min(2, len(usable))],
            class_weights=weights,
            device=torch.device("cpu"),
        )
        forced_counts = first.count_targets.clone()
        forced_times = first.time_targets.clone()
        forced_supervision = torch.zeros_like(first.supervision)
        target_index = int(first.supervision.nonzero(as_tuple=False)[0].item())
        max_count = int(PROTOCOL["max_events_per_burst"])
        forced_counts[target_index] = max_count
        forced_times[target_index] = torch.tensor((0.2, 0.5, 0.8))
        forced_supervision[target_index] = True
        forced = replace(
            first,
            count_targets=forced_counts,
            time_targets=forced_times,
            supervision=forced_supervision,
        )
        forced_loss, _forced_count_loss, max_count_time_loss = _burst_loss(
            model,
            [forced],
            class_weights=weights,
            device=torch.device("cpu"),
        )
    count_error = float(
        (original[0] - changed[0]).abs().max()
    )
    time_error = float(
        (original[1] - changed[1]).abs().max()
    )
    if max(count_error, time_error) > 1e-7:
        raise AssertionError(
            "numeric route labels changed burst event-set output: "
            f"{count_error=} {time_error=}"
        )
    result = {
        "schema_version": 1,
        "kind": "passage_burst_event_set_routing_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "source_p065_sha256": source_sha,
        "worlds": len(rows),
        "feature_parity": True,
        "route_numeric_renumber_count_max_error": count_error,
        "route_numeric_renumber_time_max_error": time_error,
        "finite_loss": bool(torch.isfinite(loss)),
        "max_count_finite_loss": bool(torch.isfinite(forced_loss)),
        "max_count_time_loss": max_count_time_loss,
        "count_loss": count_loss,
        "time_loss": time_loss,
        "helper_sha256": sha256_file(Path(__file__)),
        "policy": (
            "Technical-only smoke. No population result, epoch selection, independent-dev "
            "scoring, threshold selection, runtime candidate, or reviewed-real data."
        ),
    }
    if not result["finite_loss"] or not result["max_count_finite_loss"]:
        raise RuntimeError("burst event-set technical loss is not finite")
    if result["max_count_time_loss"] <= 0.0:
        raise RuntimeError("burst event-set max-count timing path was not exercised")
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def _write_rejection(
    *,
    stage: str,
    error: Exception,
    train_population: Mapping[str, Any] | None = None,
    dev_population: Mapping[str, Any] | None = None,
    fit_population: Mapping[str, Any] | None = None,
    validation_population: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    result = {
        "schema_version": 1,
        "kind": "passage_burst_event_set_information_result",
        "date": "2026-11-04",
        "decision": "reject_before_runtime_integration",
        "failure_stage": stage,
        "failure": {"type": type(error).__name__, "message": str(error)},
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "train_population": train_population,
        "dev_population": dev_population,
        "fit_population": fit_population,
        "validation_population": validation_population,
        "seed_disposition": {
            f"train_seed_{PROTOCOL['train_seed']}": "consumed_if_generation_started_do_not_reuse",
            f"dev_seed_{PROTOCOL['dev_seed']}": "consumed_if_generation_started_otherwise_retired_do_not_reuse",
            f"model_seed_{PROTOCOL['model_seed']}": "consumed_if_training_started_otherwise_retired_do_not_reuse",
        },
        "helper_sha256": sha256_file(Path(__file__)),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing freeze: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    # The freeze is JSON, so tuple-valued protocol fields are stored as lists.
    # Normalize the in-memory payload through the same JSON representation
    # before comparing bindings. This changes no experiment setting.
    expected = json.loads(json.dumps(_freeze_payload()))
    for key in (
        "protocol",
        "population_gate",
        "acceptance",
        "helper_sha256",
        "owner_sources",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"burst event-set freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if smoke.get("seed") != TECHNICAL_SEED:
        raise RuntimeError("routing smoke seed mismatch")
    if smoke.get("helper_sha256") != freeze["helper_sha256"]:
        raise RuntimeError("routing smoke was not run with the frozen helper")
    if max(
        float(smoke.get("route_numeric_renumber_count_max_error", 1.0)),
        float(smoke.get("route_numeric_renumber_time_max_error", 1.0)),
    ) > 1e-7:
        raise RuntimeError("routing numeric-ID invariance smoke failed")
    if (
        not bool(smoke.get("finite_loss"))
        or not bool(smoke.get("max_count_finite_loss"))
        or float(smoke.get("max_count_time_loss", 0.0)) <= 0.0
    ):
        raise RuntimeError("burst event-set technical loss smoke failed")

    base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after event-set freeze")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    random.seed(int(PROTOCOL["model_seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))

    train_population = None
    dev_population = None
    fit_population = None
    validation_population = None
    stage = "train_generation"
    train_pattern_population = None
    dev_pattern_population = None
    with exclusive_heavy_job(ROOT, action="burst-event-set-information"):
        try:
            train_raw, train_pattern_population = _build("train")
            train_rows, train_overflow = _prepare_rows(
                base,
                train_raw,
                retain_example=False,
            )
            del train_raw
            train_population = _population(train_rows, train_overflow)
            _require_train_population(train_population)

            stage = "training"
            fit_rows, validation_rows = _split_fit_validation(train_rows)
            fit_population = _population(fit_rows, 0)
            validation_population = _population(validation_rows, 0)
            _require_fit_validation_population(fit_population, validation_population)
            weights = _class_weights(fit_rows)
            model = BurstEventSetModel(base.exit_expert).to(device)
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=float(PROTOCOL["learning_rate"]),
                weight_decay=float(PROTOCOL["weight_decay"]),
            )
            rng = random.Random(int(PROTOCOL["model_seed"]))
            history = []
            best_loss = float("inf")
            best_epoch = 0
            best_state = deepcopy(model.state_dict())
            for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
                order = list(range(len(fit_rows)))
                rng.shuffle(order)
                model.train()
                total = 0.0
                batches = 0
                for start in range(0, len(order), int(PROTOCOL["batch_size"])):
                    batch = [
                        fit_rows[index]
                        for index in order[start : start + int(PROTOCOL["batch_size"])]
                    ]
                    loss, _count_loss, _time_loss = _burst_loss(
                        model,
                        batch,
                        class_weights=weights,
                        device=device,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                    total += float(loss.detach())
                    batches += 1
                model.eval()
                validation_total = 0.0
                count_total = 0.0
                time_total = 0.0
                validation_batches = 0
                with torch.inference_mode():
                    for start in range(
                        0, len(validation_rows), int(PROTOCOL["batch_size"])
                    ):
                        batch = validation_rows[
                            start : start + int(PROTOCOL["batch_size"])
                        ]
                        value, count_value, time_value = _burst_loss(
                            model,
                            batch,
                            class_weights=weights,
                            device=device,
                        )
                        validation_total += float(value)
                        count_total += count_value
                        time_total += time_value
                        validation_batches += 1
                validation_loss = validation_total / max(1, validation_batches)
                row = {
                    "epoch": epoch,
                    "train_loss": total / max(1, batches),
                    "validation_loss": validation_loss,
                    "validation_count_loss": count_total
                    / max(1, validation_batches),
                    "validation_time_loss": time_total
                    / max(1, validation_batches),
                }
                history.append(row)
                print(
                    json.dumps({"phase": "burst_event_set_train", **row}),
                    flush=True,
                )
                if validation_loss < best_loss - 1e-12:
                    best_loss = validation_loss
                    best_epoch = epoch
                    best_state = deepcopy(
                        {
                            key: value.detach().cpu()
                            for key, value in model.state_dict().items()
                        }
                    )

            model.load_state_dict(best_state)
            model.to(device).eval()
            stage = "dev_generation"
            dev_raw, dev_pattern_population = _build("dev")
            dev_rows, dev_overflow = _prepare_rows(base, dev_raw)
            del dev_raw
            dev_population = _population(dev_rows, dev_overflow)
            _require_population(train_population, dev_population)
            if source_bindings(scored_runtime_only=True) != freeze["owner_sources"]:
                raise RuntimeError("Passage scored sources changed during burst event-set run")

            stage = "independent_dev_scoring"
            predicted_exits = _predict_exit_rows(model, dev_rows, device=device)
            baseline_events = _baseline_events(base, dev_rows, device=device)
            candidate_events = _candidate_events(predicted_exits, baseline_events)
            candidate = _score_groups(dev_rows, candidate_events)
            baseline = _score_groups(dev_rows, baseline_events)
            acceptance = _accept(candidate, baseline)
        except Exception as error:
            return _write_rejection(
                stage=stage,
                error=error,
                train_population=train_population,
                dev_population=dev_population,
                fit_population=fit_population,
                validation_population=validation_population,
            )

    result = {
        "schema_version": 1,
        "kind": "passage_burst_event_set_information_result",
        "date": "2026-11-04",
        "decision": (
            "eligible_for_fresh_runtime_replacement_experiment"
            if acceptance["pass"]
            else "reject_before_runtime_integration"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_model_sha256": source_sha,
        "thresholds_unchanged": metadata["thresholds"],
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": acceptance,
        "train_population": train_population,
        "dev_population": dev_population,
        "fit_population": fit_population,
        "validation_population": validation_population,
        "train_pattern_population": train_pattern_population,
        "dev_pattern_population": dev_pattern_population,
        "selected_epoch": best_epoch,
        "selected_validation_loss": best_loss,
        "history": history,
        "class_weights": [float(value) for value in weights.tolist()],
        "baseline_dev": baseline,
        "candidate_dev": candidate,
        "helper_sha256": sha256_file(Path(__file__)),
        "seed_disposition": {
            f"train_seed_{PROTOCOL['train_seed']}": "consumed_do_not_reuse",
            f"dev_seed_{PROTOCOL['dev_seed']}": "consumed_do_not_reuse",
            f"model_seed_{PROTOCOL['model_seed']}": "consumed_do_not_reuse",
        },
        "policy": (
            "Synthetic-only information gate. Frozen P065 decoded exit peaks own bounded "
            "bursts; route IDs are routing-only; P065 entries remain exact. No threshold "
            "search, P065 production change, runtime merge, holdout, or reviewed-real replay."
        ),
    }
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


class BurstUndercountModel(nn.Module):
    """Predict whether P065 decoded fewer exits than its owned burst contains."""

    def __init__(self, exit_expert: live.SceneCrossingModel) -> None:
        super().__init__()
        self.routed = TrackRoutedBranch(exit_expert)
        self.burst_temporal = nn.ModuleList(
            live.CausalConvBlock(live.JOINT_DIM, int(dilation))
            for dilation in PROTOCOL["burst_dilations"]
        )
        hidden = int(PROTOCOL["hidden_dim"])
        self.head = nn.Sequential(
            nn.Linear(live.JOINT_DIM + 3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        for module in (
            self.routed.person,
            self.routed.person_set,
            self.routed.camera,
            self.routed.joint,
            self.routed.exit_temporal,
            self.routed.exit_head,
        ):
            module.eval()
        return self

    def hidden(self, encoded, mask, meta, routes):
        frame = _frame_hidden(self.routed, encoded, mask, meta, routes)
        value = frame.transpose(1, 2)
        for block in self.burst_temporal:
            value = block(value)
        return value.transpose(1, 2)

    def logits(self, row: BurstRow, *, device: torch.device) -> torch.Tensor:
        # ``_prepare_rows`` is intentionally inference-only because P065 and
        # its person encoder are frozen. Convert its cached outputs back to
        # ordinary detached tensors before feeding the trainable routed/burst
        # layers; inference tensors cannot be saved for autograd backward.
        encoded = row.encoded.clone().detach().to(device)
        mask = row.mask.clone().detach().to(device)
        meta = row.meta.clone().detach().to(device)
        routes = row.routes.clone().detach().to(device)
        anchors = row.anchor_indices.clone().detach().to(device)
        owner_meta = row.owner_meta.clone().detach().to(device)
        hidden = self.hidden(
            encoded.unsqueeze(0),
            mask.unsqueeze(0),
            meta.unsqueeze(0),
            routes.unsqueeze(0),
        )[0, anchors]
        value = torch.cat((hidden, owner_meta), dim=-1)
        return self.head(value).squeeze(-1)


def _decoded_counts(row: BurstRow) -> torch.Tensor:
    values = row.owner_meta[:, 2] * float(PROTOCOL["max_events_per_burst"])
    return values.round().to(torch.long)


def _undercount_targets(row: BurstRow) -> torch.Tensor:
    return (row.count_targets > _decoded_counts(row)).to(torch.float32)


def _gate_population(rows: Sequence[BurstRow], overflow: int = 0) -> dict[str, Any]:
    output: dict[str, Any] = {
        "worlds": len(rows),
        "supervised": 0,
        "positive": 0,
        "negative": 0,
        "overflow_bursts": int(overflow),
        "by_family": {},
        "by_pattern": {},
    }
    for group_name, accessor in (
        ("by_family", lambda row: row.family),
        ("by_pattern", lambda row: row.pattern),
    ):
        names = sorted({accessor(row) for row in rows})
        for name in names:
            selected = [row for row in rows if accessor(row) == name]
            supervised = 0
            positive = 0
            for row in selected:
                mask = row.supervision
                target = _undercount_targets(row)
                supervised += int(mask.sum().item())
                positive += int(((target > 0.5) & mask).sum().item())
            output[group_name][name] = {
                "supervised": supervised,
                "positive": positive,
                "negative": supervised - positive,
            }
    for row in rows:
        mask = row.supervision
        target = _undercount_targets(row)
        output["supervised"] += int(mask.sum().item())
        output["positive"] += int(((target > 0.5) & mask).sum().item())
    output["negative"] = int(output["supervised"]) - int(output["positive"])
    return output


def _gate_split(rows: Sequence[BurstRow]) -> tuple[list[BurstRow], list[BurstRow]]:
    groups: dict[tuple[str, str], list[BurstRow]] = defaultdict(list)
    for row in rows:
        if bool(row.supervision.any()):
            groups[(row.family, row.pattern)].append(row)
    fit: list[BurstRow] = []
    validation: list[BurstRow] = []
    fraction = 1.0 - float(PROTOCOL["fit_fraction"])
    for key in sorted(groups):
        ordered = sorted(
            groups[key],
            key=lambda row: hashlib.sha256(row.world_id.encode()).hexdigest(),
        )
        if len(ordered) == 1:
            fit.extend(ordered)
            continue
        count = max(1, min(len(ordered) - 1, int(round(len(ordered) * fraction))))
        validation.extend(ordered[:count])
        fit.extend(ordered[count:])
    if not fit or not validation:
        raise RuntimeError("selective replacement split produced an empty partition")
    return fit, validation


def _require_gate_population(
    *,
    train: Mapping[str, Any],
    dev: Mapping[str, Any] | None = None,
    fit: Mapping[str, Any] | None = None,
    validation: Mapping[str, Any] | None = None,
) -> None:
    checks = {
        "train_supervised": int(train["supervised"]) >= int(POPULATION_GATE["train_supervised_min"]),
        "train_positive": int(train["positive"]) >= int(POPULATION_GATE["train_positive_min"]),
        "overflow": int(train["overflow_bursts"]) <= int(POPULATION_GATE["overflow_bursts_max"]),
    }
    if fit is not None and validation is not None:
        checks.update(
            {
                "fit_positive": int(fit["positive"]) >= int(POPULATION_GATE["fit_positive_min"]),
                "validation_positive": int(validation["positive"]) >= int(POPULATION_GATE["validation_positive_min"]),
                "fit_negative": int(fit["negative"]) >= int(POPULATION_GATE["fit_negative_min"]),
                "validation_negative": int(validation["negative"]) >= int(POPULATION_GATE["validation_negative_min"]),
            }
        )
    if dev is not None:
        checks.update(
            {
                "dev_supervised": int(dev["supervised"]) >= int(POPULATION_GATE["dev_supervised_min"]),
                "dev_positive": int(dev["positive"]) >= int(POPULATION_GATE["dev_positive_min"]),
                "dev_triple_close_positive": int(dev["by_pattern"].get("triple_exit_close", {}).get("positive", 0)) >= int(POPULATION_GATE["dev_triple_close_positive_min"]),
                "dev_multi_positive": int(dev["by_family"].get("multi_crossing", {}).get("positive", 0)) >= int(POPULATION_GATE["dev_multi_positive_min"]),
                "dev_overflow": int(dev["overflow_bursts"]) <= int(POPULATION_GATE["overflow_bursts_max"]),
            }
        )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"selective replacement population gate failed: {failed}")


def _gate_loss(
    model: BurstUndercountModel,
    rows: Sequence[BurstRow],
    *,
    pos_weight: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    logits_rows = []
    target_rows = []
    for row in rows:
        logits = model.logits(row, device=device)
        mask = row.supervision.clone().detach().to(device)
        if bool(mask.any()):
            logits_rows.append(logits[mask])
            target_rows.append(_undercount_targets(row).clone().detach().to(device)[mask])
    if not logits_rows:
        raise RuntimeError("selective replacement batch contains no supervised bursts")
    return torch.nn.functional.binary_cross_entropy_with_logits(
        torch.cat(logits_rows),
        torch.cat(target_rows),
        pos_weight=pos_weight,
    )


@torch.inference_mode()
def _gate_scores(
    model: BurstUndercountModel,
    rows: Sequence[BurstRow],
    *,
    device: torch.device,
) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        scores = torch.sigmoid(model.logits(row, device=device)).cpu()
        targets = _undercount_targets(row)
        decoded = _decoded_counts(row)
        for index, supervised in enumerate(row.supervision.tolist()):
            if not supervised:
                continue
            output.append(
                {
                    "world_id": row.world_id,
                    "family": row.family,
                    "pattern": row.pattern,
                    "burst_index": index,
                    "score": float(scores[index]),
                    "target": int(targets[index].item()),
                    "truth_count": int(row.count_targets[index].item()),
                    "decoded_peak_count": int(decoded[index].item()),
                }
            )
    return output


def _classification_metrics(rows: Sequence[Mapping[str, Any]], threshold: float) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for row in rows:
        predicted = float(row["score"]) >= float(threshold)
        target = bool(row["target"])
        if predicted and target:
            tp += 1
        elif predicted:
            fp += 1
        elif target:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "predicted_positive": tp + fp,
        "positive": tp + fn,
        "negative": fp + tn,
    }


def _select_validation_threshold(rows: Sequence[Mapping[str, Any]]) -> tuple[float, dict[str, Any]]:
    candidates = sorted({float(row["score"]) for row in rows}, reverse=True)
    valid = []
    for threshold in candidates:
        metrics = _classification_metrics(rows, threshold)
        if (
            int(metrics["fp"]) <= int(PROTOCOL["validation_false_positive_max"])
            and int(metrics["tp"]) >= int(PROTOCOL["validation_true_positive_min"])
        ):
            valid.append((float(metrics["recall"]), threshold, metrics))
    if not valid:
        raise RuntimeError("validation has no zero-FP threshold with required true positives")
    recall, threshold, metrics = max(valid, key=lambda row: (row[0], row[1]))
    del recall
    return threshold, metrics


def _group_metrics(rows: Sequence[Mapping[str, Any]], threshold: float) -> dict[str, Any]:
    result = {"overall": _classification_metrics(rows, threshold), "by_family": {}, "by_pattern": {}}
    for family in sorted({str(row["family"]) for row in rows}):
        result["by_family"][family] = _classification_metrics(
            [row for row in rows if str(row["family"]) == family], threshold
        )
    for pattern in sorted({str(row["pattern"]) for row in rows}):
        result["by_pattern"][pattern] = _classification_metrics(
            [row for row in rows if str(row["pattern"]) == pattern], threshold
        )
    return result


def _accept_gate(metrics: Mapping[str, Any]) -> dict[str, Any]:
    overall = metrics["overall"]
    multi = metrics["by_family"].get("multi_crossing", {})
    triple = metrics["by_pattern"].get("triple_exit_close", {})
    checks = {
        "overall_precision": float(overall.get("precision", 0.0)) >= float(ACCEPTANCE["overall_precision_min"]),
        "overall_false_positive": int(overall.get("fp", 0)) <= int(ACCEPTANCE["overall_false_positive_max"]),
        "overall_recall": float(overall.get("recall", 0.0)) >= float(ACCEPTANCE["overall_recall_min"]),
        "multi_recall": float(multi.get("recall", 0.0)) >= float(ACCEPTANCE["multi_recall_min"]),
        "triple_close_recall": float(triple.get("recall", 0.0)) >= float(ACCEPTANCE["triple_close_recall_min"]),
    }
    for family, key in (
        ("dense_crowd", "dense_false_positive_max"),
        ("continuous_stream", "continuous_false_positive_max"),
        ("local_multiplicity", "local_false_positive_max"),
        ("handoff_robustness", "handoff_false_positive_max"),
        ("tangential_edge_transfer", "tangential_false_positive_max"),
    ):
        checks[f"{family}_false_positive"] = int(
            metrics["by_family"].get(family, {}).get("fp", 0)
        ) <= int(ACCEPTANCE[key])
    return {"pass": all(checks.values()), "checks": checks}


def _freeze_payload() -> dict[str, Any]:
    historical_abort = json.loads(HISTORICAL_ABORT.read_text(encoding="utf-8"))
    if historical_abort.get("decision") != "invalid_long_run_stopped_after_source_branch_changed":
        raise RuntimeError("historical selective-replacement abort changed")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8")) if SMOKE.is_file() else None
    return {
        "schema_version": 1,
        "kind": "passage_burst_selective_replacement_gate_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_train_or_dev_generation",
        "question": (
            "Can the qualified P065 burst representation identify undercounted exit bursts "
            "at high precision, so exact P065 output could later be preserved everywhere else?"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "production_baseline": {"path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"), "sha256": sha256_file(SOURCE)},
        "distinction": {
            "full_replacement": "The prior event-set model recovered close exits but rewrote every burst and regressed broad precision.",
            "additive_residual": "Residual models preserved P065 but created timestamp/ownership conflicts and are closed.",
            "this_gate": "This gate emits no event or time. It predicts only whether P065 decoded fewer exits than the observable truth count inside its already-qualified burst owner.",
        },
        "identity_policy": "Tracker IDs are camera-local equality/routing keys only; numeric values never enter learned tensors and no route links cameras.",
        "selection": (
            "Train binary BCE on fresh synthetic train bursts. Select epoch by validation BCE. "
            "Then choose exactly one validation-only threshold with zero false positives and at "
            "least two true positives, maximizing validation recall. Independent dev is generated "
            "and scored only after epoch and threshold are frozen."
        ),
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "technical_seed": TECHNICAL_SEED,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "technical_smoke_bound": bool(smoke and smoke.get("helper_sha256") == sha256_file(Path(__file__))),
        "qualified_owner_evidence": {
            "freeze": "pipeline/passage/benchmark/receipts/pre-settlement-burst-stratified-census-serial-freeze-20261104.json",
            "result": "pipeline/passage/benchmark/receipts/pre-settlement-burst-stratified-census-20261104.json",
            "decision": "burst_anchor_information_pass",
        },
        "antecedents": {
            "historical_v1_abort": str(HISTORICAL_ABORT.relative_to(ROOT)).replace("\\", "/"),
            "historical_v1_abort_sha256": sha256_file(HISTORICAL_ABORT),
        },
        "prior_failures": {
            "full_event_set": "pipeline/passage/benchmark/receipts/burst-event-set-information-v2-result-20261104.json",
            "count_first_residual": "pipeline/passage/benchmark/receipts/burst-residual-count-time-pointer-information-v2-result-20261104.json",
        },
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "if_passes": "Authorize one separately frozen fresh selective burst-replacement experiment. No holdout or reviewed-real replay yet.",
        "if_fails": ACCEPTANCE["failure"],
    }


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    counts = CurriculumCounts(
        ordinary=0, crowded=0, mirrored_crowded=0, reverse_edge_negative=0,
        slow_out_and_back=0, archive_failure_per_pattern=0, multi_crossing=12,
        continuous_stream=4, local_multiplicity=12, handoff_robustness=8,
        dense_crowd=8, tangential_edge_transfer=4,
    )
    items = build_curriculum(split="burst-selective-gate-smoke", counts=counts, base_seed=TECHNICAL_SEED)
    items = [training._apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"]) for item in items[:12]]
    rows = [_routed_example_for_item(item, prove_feature_parity=(index == 0)) for index, item in enumerate(items)]
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    prepared, overflow = _prepare_rows(base, rows)
    usable = [row for row in prepared if bool(row.supervision.any())]
    if not usable:
        raise RuntimeError("technical smoke produced no supervised burst")
    torch.manual_seed(TECHNICAL_SEED)
    model = BurstUndercountModel(base.exit_expert).eval()
    first = usable[0]
    with torch.inference_mode():
        original = model.logits(first, device=torch.device("cpu"))
        routes = first.routes.clone()
        for index, value in enumerate(torch.unique(routes[routes >= 0], sorted=True).tolist()):
            routes[first.routes == int(value)] = 1009 + index * 37
        changed = model.logits(replace(first, routes=routes), device=torch.device("cpu"))
    route_error = float((original - changed).abs().max()) if original.numel() else 0.0
    population = _gate_population(prepared, overflow)
    positives = max(1, int(population["positive"]))
    negatives = max(1, int(population["negative"]))
    weight = torch.tensor(float(negatives) / float(positives))
    loss = _gate_loss(model, usable[: min(2, len(usable))], pos_weight=weight, device=torch.device("cpu"))
    result = {
        "schema_version": 1,
        "kind": "passage_burst_selective_replacement_gate_v2_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "source_p065_sha256": source_sha,
        "worlds": len(rows),
        "feature_parity": True,
        "route_numeric_renumber_max_error": route_error,
        "finite_binary_loss": bool(torch.isfinite(loss)),
        "population": population,
        "helper_sha256": sha256_file(Path(__file__)),
        "policy": "Technical-only feature/routing/loss smoke. No train/dev population, threshold selection, runtime candidate, holdout, or reviewed-real data.",
    }
    if route_error > 1e-7 or not result["finite_binary_loss"]:
        raise RuntimeError(f"selective replacement smoke failed: {result}")
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _write_rejection(
    *,
    stage: str,
    error: Exception,
    train_population: Mapping[str, Any] | None = None,
    dev_population: Mapping[str, Any] | None = None,
    fit_population: Mapping[str, Any] | None = None,
    validation_population: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    result = {
        "schema_version": 1,
        "kind": "passage_burst_selective_replacement_gate_v2_result",
        "date": "2026-11-04",
        "decision": "reject_before_runtime_integration",
        "failure_stage": stage,
        "failure": {"type": type(error).__name__, "message": str(error)},
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "train_population": train_population,
        "dev_population": dev_population,
        "fit_population": fit_population,
        "validation_population": validation_population,
        "seed_disposition": {
            f"train_seed_{PROTOCOL['train_seed']}": "consumed_if_generation_started_do_not_reuse",
            f"dev_seed_{PROTOCOL['dev_seed']}": "consumed_if_generation_started_otherwise_retired_do_not_reuse",
            f"model_seed_{PROTOCOL['model_seed']}": "consumed_if_training_started_otherwise_retired_do_not_reuse",
        },
        "helper_sha256": sha256_file(Path(__file__)),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(FREEZE)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = json.loads(json.dumps(_freeze_payload()))
    for key in ("protocol", "population_gate", "acceptance", "helper_sha256", "owner_sources"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"selective replacement freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if smoke.get("seed") != TECHNICAL_SEED or smoke.get("helper_sha256") != freeze["helper_sha256"]:
        raise RuntimeError("technical smoke does not bind frozen helper")
    if float(smoke.get("route_numeric_renumber_max_error", 1.0)) > 1e-7 or not bool(smoke.get("finite_binary_loss")):
        raise RuntimeError("technical smoke failed")

    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after selective replacement freeze")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    random.seed(int(PROTOCOL["model_seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))

    train_population = dev_population = fit_population = validation_population = None
    stage = "train_generation"
    with exclusive_heavy_job(ROOT, action="burst-selective-replacement-gate"):
        try:
            train_raw, train_pattern_population = _build("train")
            train_rows, train_overflow = _prepare_rows(base, train_raw, retain_example=False)
            del train_raw
            train_population = _gate_population(train_rows, train_overflow)
            fit_rows, validation_rows = _gate_split(train_rows)
            fit_population = _gate_population(fit_rows)
            validation_population = _gate_population(validation_rows)
            _require_gate_population(train=train_population, fit=fit_population, validation=validation_population)

            stage = "training"
            pos = max(1, int(fit_population["positive"]))
            neg = max(1, int(fit_population["negative"]))
            pos_weight = torch.tensor(float(neg) / float(pos), device=device)
            model = BurstUndercountModel(base.exit_expert).to(device)
            optimizer = torch.optim.AdamW(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                lr=float(PROTOCOL["learning_rate"]),
                weight_decay=float(PROTOCOL["weight_decay"]),
            )
            rng = random.Random(int(PROTOCOL["model_seed"]))
            history = []
            best_loss = float("inf")
            best_epoch = 0
            best_state = deepcopy(model.state_dict())
            for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
                order = list(range(len(fit_rows)))
                rng.shuffle(order)
                model.train()
                total = 0.0
                batches = 0
                for start in range(0, len(order), int(PROTOCOL["batch_size"])):
                    batch = [fit_rows[index] for index in order[start : start + int(PROTOCOL["batch_size"])]]
                    loss = _gate_loss(model, batch, pos_weight=pos_weight, device=device)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                    total += float(loss.detach())
                    batches += 1
                model.eval()
                with torch.inference_mode():
                    validation_loss = float(
                        _gate_loss(model, validation_rows, pos_weight=pos_weight, device=device)
                    )
                row = {"epoch": epoch, "train_loss": total / max(1, batches), "validation_loss": validation_loss}
                history.append(row)
                print(json.dumps({"phase": "burst_selective_gate_train", **row}), flush=True)
                if validation_loss < best_loss - 1e-12:
                    best_loss = validation_loss
                    best_epoch = epoch
                    best_state = deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})

            model.load_state_dict(best_state)
            model.to(device).eval()
            validation_scores = _gate_scores(model, validation_rows, device=device)
            threshold, validation_metrics = _select_validation_threshold(validation_scores)

            stage = "dev_generation"
            dev_raw, dev_pattern_population = _build("dev")
            dev_rows, dev_overflow = _prepare_rows(base, dev_raw, retain_example=False)
            del dev_raw
            dev_population = _gate_population(dev_rows, dev_overflow)
            _require_gate_population(train=train_population, dev=dev_population, fit=fit_population, validation=validation_population)
            if source_bindings(scored_runtime_only=True) != freeze["owner_sources"]:
                raise RuntimeError("Passage scored sources changed during selective replacement gate")

            stage = "independent_dev_scoring"
            dev_scores = _gate_scores(model, dev_rows, device=device)
            metrics = _group_metrics(dev_scores, threshold)
            acceptance = _accept_gate(metrics)
        except Exception as error:
            return _write_rejection(
                stage=stage,
                error=error,
                train_population=train_population,
                dev_population=dev_population,
                fit_population=fit_population,
                validation_population=validation_population,
            )

    result = {
        "schema_version": 1,
        "kind": "passage_burst_selective_replacement_gate_v2_result",
        "date": "2026-11-04",
        "decision": "selective_replacement_gate_pass" if acceptance["pass"] else "reject_before_runtime_integration",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_model_sha256": source_sha,
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance_gate": ACCEPTANCE,
        "train_population": train_population,
        "fit_population": fit_population,
        "validation_population": validation_population,
        "dev_population": dev_population,
        "train_pattern_population": train_pattern_population,
        "dev_pattern_population": dev_pattern_population,
        "selected_epoch": best_epoch,
        "selected_validation_loss": best_loss,
        "selected_threshold": threshold,
        "validation_metrics_at_threshold": validation_metrics,
        "history": history,
        "dev_metrics": metrics,
        "acceptance": acceptance,
        "seed_disposition": {
            f"train_seed_{PROTOCOL['train_seed']}": "consumed_do_not_reuse",
            f"dev_seed_{PROTOCOL['dev_seed']}": "consumed_do_not_reuse",
            f"model_seed_{PROTOCOL['model_seed']}": "consumed_do_not_reuse",
        },
        "helper_sha256": sha256_file(Path(__file__)),
        "policy": "Synthetic-only information gate. The classifier emits no events, event times, IDs, or runtime decisions. No holdout or reviewed-real replay.",
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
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
                "selected_epoch": result.get("selected_epoch"),
                "acceptance": result.get("acceptance"),
                "train_population": result.get("train_population"),
                "dev_population": result.get("dev_population"),
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()


