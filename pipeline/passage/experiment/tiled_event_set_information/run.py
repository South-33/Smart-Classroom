"""Synthetic information gate for a causal tiled Passage exit event set.

Camera-local tracker IDs are equality/routing keys only. Their numeric values
never enter learned tensors and no route is linked across cameras. Each physical
exit is owned by one non-overlapping causal tile; the model predicts tile count
and relative event times instead of reusable per-tick heatmap lanes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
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
from pipeline.passage.training.curriculum import build_curriculum
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    initialize_cpu_worker,
    lower_current_process_priority,
)
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import sha256_file, source_bindings

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/tiled-event-set-information-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/tiled-event-set-information-result-20261104.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/tiled-event-set-routing-smoke-v5-20261104.json"
PRIOR_SMOKE = ROOT / "pipeline/passage/benchmark/receipts/tiled-event-set-routing-smoke-v4-20261104.json"

TECHNICAL_SEED = 2026117090
PROTOCOL = {
    "train_seed": 2026117001,
    "dev_seed": 2026117002,
    "model_seed": 2026117003,
    "train_scale": 0.001,
    "dev_scale": 0.001,
    "train_counts": {
        "multi_crossing": 64,
        "continuous_stream": 24,
        "local_multiplicity": 128,
        "handoff_robustness": 16,
        "dense_crowd": 96,
        "tangential_edge_transfer": 32,
    },
    "dev_counts": {
        "multi_crossing": 32,
        "continuous_stream": 12,
        "local_multiplicity": 64,
        "handoff_robustness": 8,
        "dense_crowd": 48,
        "tangential_edge_transfer": 24,
    },
    "source_fps": (15.0, 20.0, 30.0),
    "tile_ms": 750.0,
    "max_events_per_tile": 3,
    "track_dilations": (1, 2, 4, 8),
    "tile_dilations": (1, 2, 4, 8, 16),
    "hidden_dim": 64,
    "time_loss_weight": 2.0,
    "epochs": 10,
    "batch_size": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "dataset_workers": 2,
    "fit_fraction": 0.8,
}

POPULATION_GATE = {
    "train_multi_event_tiles_min": 32,
    "dev_multi_event_tiles_min": 16,
    "train_three_event_tiles_min": 1,
    "train_zero_event_tiles_min": 80,
    "dev_zero_event_tiles_min": 40,
    "overflow_tiles_max": 0,
}

ACCEPTANCE = {
    "multi_crossing_tp_gain_min": 3,
    "multi_crossing_fp_nonincrease": True,
    "multi_crossing_duplicates_nonincrease": True,
    "local_multiplicity_fp_nonincrease": True,
    "local_multiplicity_fn_nonincrease": True,
    "local_multiplicity_duplicates_nonincrease": True,
    "overall_fp_nonincrease": True,
    "overall_duplicates_nonincrease": True,
    "overall_tp_nondecrease": True,
    "dense_fp_nonincrease": True,
    "dense_fn_nonincrease": True,
    "dense_duplicates_nonincrease": True,
    "continuous_fp_fn_nonincrease": True,
    "handoff_fp_fn_nonincrease": True,
    "tangential_fp_fn_nonincrease": True,
    "failure": "Reject before runtime integration or holdout. Do not tune tile width, event count, loss weights, argmax count, family counts, or consumed seeds on independent dev.",
}
@dataclass(slots=True)
class RoutedExample:
    example: training.SceneCrossingExample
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
    return RoutedExample(example=example, route_ids=torch.stack(collector.routes))


def _items(split: str, *, seed: int, scale: float, counts: Mapping[str, int]):
    resolved = training.DEFAULT_COUNTS.scaled(float(scale))
    resolved = replace(resolved, **{key: int(value) for key, value in counts.items()})
    items = build_curriculum(split=split, counts=resolved, base_seed=int(seed))
    return [training._apply_source_fps_domain_randomization(item, PROTOCOL['source_fps']) for item in items]


def _build(split: str, *, train: bool) -> list[RoutedExample]:
    prefix = 'train' if train else 'dev'
    items = _items(
        split=f'tiled-event-set-{prefix}', seed=int(PROTOCOL[f'{prefix}_seed']),
        scale=float(PROTOCOL[f'{prefix}_scale']), counts=PROTOCOL[f'{prefix}_counts'],
    )
    workers = int(PROTOCOL['dataset_workers'])
    if workers <= 1:
        return [_routed_example_for_item(item) for item in items]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker) as pool:
        return list(pool.map(_routed_example_for_item, items, chunksize=1))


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
class TileRow:
    world_id: str
    family: str
    encoded: torch.Tensor
    mask: torch.Tensor
    meta: torch.Tensor
    routes: torch.Tensor
    anchor_indices: torch.Tensor
    interval_starts_ms: torch.Tensor
    interval_ends_ms: torch.Tensor
    count_targets: torch.Tensor
    time_targets: torch.Tensor
    supervision: torch.Tensor
    example: training.SceneCrossingExample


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


class TiledEventSetModel(nn.Module):
    """Route-aware causal encoder with one count/time set per ownership tile."""

    def __init__(self, exit_expert: live.SceneCrossingModel) -> None:
        super().__init__()
        self.routed = TrackRoutedBranch(exit_expert)
        self.tile_temporal = nn.ModuleList(
            live.CausalConvBlock(live.JOINT_DIM, int(dilation))
            for dilation in PROTOCOL["tile_dilations"]
        )
        hidden = int(PROTOCOL["hidden_dim"])
        self.count_head = nn.Sequential(
            nn.Linear(live.JOINT_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, int(PROTOCOL["max_events_per_tile"]) + 1),
        )
        self.time_head = nn.Sequential(
            nn.Linear(live.JOINT_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, int(PROTOCOL["max_events_per_tile"])),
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
        for block in self.tile_temporal:
            value = block(value)
        return value.transpose(1, 2)

    def forward(self, encoded, mask, meta, routes):
        hidden = self.hidden(encoded, mask, meta, routes)
        return self.count_head(hidden), self.time_head(hidden)


def _tile_schedule(example: training.SceneCrossingExample):
    timestamps = [float(value) for value in example.timestamps_ms.tolist()]
    if len(timestamps) < 2:
        raise RuntimeError("event-set example has fewer than two feature ticks")
    anchors: list[int] = []
    previous_index = 0
    previous_time = timestamps[0]
    tile_ms = float(PROTOCOL["tile_ms"])
    for index in range(1, len(timestamps)):
        if timestamps[index] - previous_time + 1e-9 >= tile_ms:
            anchors.append(index)
            previous_index = index
            previous_time = timestamps[index]
    if previous_index != len(timestamps) - 1:
        anchors.append(len(timestamps) - 1)

    physical_exits = sorted(
        (
            float(truth.timestamp_ms),
            truth.key in example.observable_event_keys,
        )
        for truth in example.truth_events
        if truth.direction == "exit"
    )
    starts: list[float] = []
    ends: list[float] = []
    counts: list[int] = []
    fractions: list[list[float]] = []
    supervision: list[bool] = []
    overflow = 0
    interval_start = timestamps[0]
    max_events = int(PROTOCOL["max_events_per_tile"])
    for anchor in anchors:
        interval_end = timestamps[anchor]
        physical = [
            (value, observable)
            for value, observable in physical_exits
            if interval_start < value <= interval_end + 1e-9
        ]
        # Missing camera evidence is not a negative multiplicity label. If any
        # physical exit in the tile is not observable through the normal
        # synthetic runtime boundary, exclude the whole tile from count/time
        # supervision rather than teaching a smaller event count.
        tile_supervised = all(observable for _value, observable in physical)
        events = [value for value, observable in physical if observable]
        overflow += int(tile_supervised and len(events) > max_events)
        clipped = events[:max_events]
        width = max(1e-6, interval_end - interval_start)
        target = [(value - interval_start) / width for value in clipped]
        target += [0.0] * (max_events - len(target))
        starts.append(interval_start)
        ends.append(interval_end)
        counts.append(min(len(events), max_events))
        fractions.append(target)
        supervision.append(tile_supervised)
        interval_start = interval_end
    return (
        torch.tensor(anchors, dtype=torch.long),
        torch.tensor(starts, dtype=torch.float64),
        torch.tensor(ends, dtype=torch.float64),
        torch.tensor(counts, dtype=torch.long),
        torch.tensor(fractions, dtype=torch.float32),
        torch.tensor(supervision, dtype=torch.bool),
        overflow,
    )


@torch.inference_mode()
def _prepare_rows(
    base: live.SceneCrossingDirectionalModel,
    rows: Sequence[RoutedExample],
) -> tuple[list[TileRow], int]:
    expert = base.exit_expert.cpu().eval()
    output: list[TileRow] = []
    overflow = 0
    for index, routed in enumerate(rows):
        example = routed.example
        encoded = expert.person(example.people.unsqueeze(0))[0].cpu()
        anchors, starts, ends, counts, times, supervision, row_overflow = _tile_schedule(example)
        overflow += int(row_overflow)
        output.append(
            TileRow(
                world_id=example.world_id,
                family=example.family,
                encoded=encoded,
                mask=example.people_mask.cpu(),
                meta=example.camera_meta.cpu(),
                routes=routed.route_ids.cpu(),
                anchor_indices=anchors,
                interval_starts_ms=starts,
                interval_ends_ms=ends,
                count_targets=counts,
                time_targets=times,
                supervision=supervision,
                example=example,
            )
        )
        if (index + 1) % 32 == 0 or index + 1 == len(rows):
            print(
                json.dumps(
                    {
                        "phase": "event_set_encode",
                        "completed": index + 1,
                        "total": len(rows),
                    }
                ),
                flush=True,
            )
    return output, overflow


def _split_fit_validation(rows: Sequence[TileRow]):
    ordered = sorted(
        rows,
        key=lambda row: hashlib.sha256(row.world_id.encode()).hexdigest(),
    )
    cut = max(
        1,
        min(
            len(ordered) - 1,
            int(round(len(ordered) * float(PROTOCOL["fit_fraction"]))),
        ),
    )
    return ordered[:cut], ordered[cut:]


def _population(rows: Sequence[TileRow], overflow: int) -> dict[str, Any]:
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
    return {
        "worlds": len(rows),
        "tiles": int(sum(counts.values())),
        "zero": int(counts.get(0, 0)),
        "one": int(counts.get(1, 0)),
        "two": int(counts.get(2, 0)),
        "three": int(counts.get(3, 0)),
        "multi": int(sum(value for key, value in counts.items() if key >= 2)),
        "overflow_tiles": int(overflow),
        "excluded_unobservable_tiles": int(
            sum((~row.supervision).sum().item() for row in rows)
        ),
        "by_family": by_family,
    }


def _require_population(train: Mapping[str, Any], dev: Mapping[str, Any]) -> None:
    checks = {
        "train_multi": int(train["multi"])
        >= int(POPULATION_GATE["train_multi_event_tiles_min"]),
        "dev_multi": int(dev["multi"])
        >= int(POPULATION_GATE["dev_multi_event_tiles_min"]),
        "train_three": int(train["three"])
        >= int(POPULATION_GATE["train_three_event_tiles_min"]),
        "train_zero": int(train["zero"])
        >= int(POPULATION_GATE["train_zero_event_tiles_min"]),
        "dev_zero": int(dev["zero"])
        >= int(POPULATION_GATE["dev_zero_event_tiles_min"]),
        "overflow": int(train["overflow_tiles"]) + int(dev["overflow_tiles"])
        <= int(POPULATION_GATE["overflow_tiles_max"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"event-set frozen population gate failed: {failed}; "
            f"train={dict(train)} dev={dict(dev)}"
        )


def _class_weights(rows: Sequence[TileRow]) -> torch.Tensor:
    counts = torch.bincount(
        torch.cat([row.count_targets[row.supervision] for row in rows]),
        minlength=int(PROTOCOL["max_events_per_tile"]) + 1,
    ).to(torch.float64)
    # A rare count class can land entirely in the deterministic validation
    # worlds even when the frozen train population gate passes. Missing fit
    # examples contribute no loss, so avoid a technical divide-by-zero and let
    # independent dev expose the resulting weakness rather than crashing.
    weights = torch.sqrt(counts.sum() / counts.clamp(min=1))
    return (weights / weights.mean()).to(torch.float32)


def _tile_loss(
    model: TiledEventSetModel,
    rows: Sequence[TileRow],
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
    count_logits, time_logits = model(
        encoded.to(device), mask.to(device), meta.to(device), routes.to(device)
    )
    selected_counts = []
    selected_times = []
    target_counts = []
    target_times = []
    for index, row in enumerate(rows):
        supervised = row.supervision.to(device)
        anchors = row.anchor_indices.to(device)[supervised]
        if not bool(supervised.any()):
            continue
        selected_counts.append(count_logits[index, anchors])
        selected_times.append(time_logits[index, anchors])
        target_counts.append(row.count_targets.to(device)[supervised])
        target_times.append(row.time_targets.to(device)[supervised])
    if not selected_counts:
        raise RuntimeError("event-set batch contains no supervised tiles")
    count_logits_flat = torch.cat(selected_counts)
    time_logits_flat = torch.cat(selected_times)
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
    for count in range(1, int(PROTOCOL["max_events_per_tile"]) + 1):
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
def _predict_rows(
    model: TiledEventSetModel,
    rows: Sequence[TileRow],
    *,
    device: torch.device,
) -> dict[str, list[Any]]:
    from pipeline.passage.settlement import SettledEvent

    output: dict[str, list[Any]] = {}
    model.eval()
    for row in rows:
        count_logits, time_logits = model(
            row.encoded.unsqueeze(0).to(device),
            row.mask.unsqueeze(0).to(device),
            row.meta.unsqueeze(0).to(device),
            row.routes.unsqueeze(0).to(device),
        )
        anchors = row.anchor_indices.to(device)
        counts = count_logits[0, anchors].argmax(dim=-1).cpu()
        fractions = torch.sort(
            torch.sigmoid(time_logits[0, anchors]), dim=-1
        ).values.cpu()
        events = []
        for tile_index, count in enumerate(counts.tolist()):
            start_ms = float(row.interval_starts_ms[tile_index])
            end_ms = float(row.interval_ends_ms[tile_index])
            width = max(1e-6, end_ms - start_ms)
            for slot in range(int(count)):
                evidence_ms = start_ms + float(fractions[tile_index, slot]) * width
                events.append(
                    SettledEvent(
                        stream_id=row.world_id,
                        direction="exit",
                        emitted_at_ms=end_ms,
                        evidence_ids=(f"tile:{tile_index}:slot:{slot}",),
                        evidence_timestamps_ms=(evidence_ms,),
                        settlement="single",
                    )
                )
        output[row.world_id] = events
    return output


@torch.inference_mode()
def _baseline_events(
    base: live.SceneCrossingDirectionalModel,
    rows: Sequence[TileRow],
    *,
    device: torch.device,
) -> dict[str, list[Any]]:
    base = base.to(device).eval()
    thresholds, prominence = training._decoder_settings_from_checkpoint(SOURCE)
    output: dict[str, list[Any]] = {}
    for row in rows:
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
        output[row.world_id] = [
            event for event in events if event.direction == "exit"
        ]
    return output


def _score(
    rows: Sequence[TileRow],
    events_by_world: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    events = []
    truth = []
    observable = set()
    family_by_stream = {}
    for row in rows:
        events.extend(events_by_world.get(row.world_id, ()))
        exit_truths = [
            event for event in row.example.truth_events if event.direction == "exit"
        ]
        truth.extend(exit_truths)
        exit_keys = {event.key for event in exit_truths}
        observable.update(
            key for key in row.example.observable_event_keys if key in exit_keys
        )
        family_by_stream[row.world_id] = row.family
    return training._score_settled_events(
        events,
        truth_events=truth,
        observable_event_keys=observable,
        family_by_stream=family_by_stream,
        event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
    )


def _score_families(
    rows: Sequence[TileRow],
    events_by_world: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    result = {"overall": _score(rows, events_by_world), "by_family": {}}
    for family in sorted({row.family for row in rows}):
        selected = [row for row in rows if row.family == family]
        result["by_family"][family] = _score(selected, events_by_world)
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
    multi_tp_gain = int(c_multi["confusion"]["tp"]) - int(
        b_multi["confusion"]["tp"]
    )
    checks = {
        "multi_crossing_tp_gain": multi_tp_gain
        >= int(ACCEPTANCE["multi_crossing_tp_gain_min"]),
        "multi_crossing_fp": int(c_multi["confusion"]["fp"])
        <= int(b_multi["confusion"]["fp"]),
        "multi_crossing_duplicates": int(c_multi["duplicates"])
        <= int(b_multi["duplicates"]),
        "local_multiplicity_fp": int(c_local["confusion"]["fp"])
        <= int(b_local["confusion"]["fp"]),
        "local_multiplicity_fn": int(c_local["confusion"]["fn"])
        <= int(b_local["confusion"]["fn"]),
        "local_multiplicity_duplicates": int(c_local["duplicates"])
        <= int(b_local["duplicates"]),
        "overall_fp": int(candidate_overall["confusion"]["fp"])
        <= int(baseline_overall["confusion"]["fp"]),
        "overall_duplicates": int(candidate_overall["duplicates"])
        <= int(baseline_overall["duplicates"]),
        "overall_tp": int(candidate_overall["confusion"]["tp"])
        >= int(baseline_overall["confusion"]["tp"]),
    }
    for family, key in (
        ("continuous_stream", "continuous_fp_fn"),
        ("handoff_robustness", "handoff_fp_fn"),
        ("tangential_edge_transfer", "tangential_fp_fn"),
    ):
        checks[key] = _fp_fn(candidate["by_family"][family]) <= _fp_fn(
            baseline["by_family"][family]
        )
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
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "multi_crossing_tp_gain": multi_tp_gain,
    }


def _freeze_payload() -> dict[str, Any]:
    owners = source_bindings(scored_runtime_only=True)
    return {
        "schema_version": 1,
        "kind": "passage_tiled_event_set_information_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_train_or_dev_generation",
        "question": (
            "Can camera-local routed continuity support one authoritative causal exit "
            "event set per non-overlapping ~750 ms tile, improving close multiplicity "
            "without the repeated peaks/false events of continuous heatmaps?"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SOURCE),
        },
        "distinction": {
            "ordinal_20260929": (
                "Old ordinal supervision asked same-tick one_or_more/two_or_more and "
                "had only nine 2+ train targets. This gate assigns every observable "
                "exit exactly once to a non-overlapping causal ownership tile."
            ),
            "setloss_20260929": (
                "Old permutation-invariant set loss still supervised reusable heatmap "
                "lanes at every tick. This gate has no per-tick event lane and emits "
                "one bounded set only at tile ownership boundaries."
            ),
            "window_count_20261104": (
                "Old count probe classified a sliding 1.5 s trailing count at every tick "
                "from frozen global P065 hidden state. This gate uses routed camera-local "
                "continuity, non-overlapping ownership, and relative event times."
            ),
            "transcript_20261006": (
                "Old transcript used blank/entry/exit token decoding. This gate is exit-only, "
                "set-valued, and has no blank/repeat token or CTC prefix decoder."
            ),
        },
        "identity_policy": (
            "Tracker IDs are camera-local equality/routing keys only. Numeric values never "
            "enter learned tensors; no route is linked across cameras and no Recognition or "
            "synthetic actor identity is a runtime/model input."
        ),
        "target": (
            "At each deterministic causal tile boundary, predict count 0/1/2/3 plus an "
            "unordered set of normalized event times for observable physical exits since "
            "the previous boundary. Adjacent tiles never own the same truth. Argmax count "
            "has no tuned probability threshold."
        ),
        "selection": (
            "Minimum count CE + fixed 2x timing SmoothL1 on a deterministic 80/20 split "
            "of fresh train worlds. Independent dev remains untouched until epoch selection."
        ),
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "technical_seed": TECHNICAL_SEED,
        "technical_seed_status": (
            "must already be consumed only by routing/feature-parity smoke"
        ),
        "prior_technical_smoke": {
            "path": str(PRIOR_SMOKE.relative_to(ROOT)).replace("\\", "/"),
            "seed": 2026116890,
            "disposition": (
                "consumed technical-only by the previous pre-generation helper; retained "
                "as provenance and not reused after the aborted selection launch forced "
                "fresh train/dev/model seeds"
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
    resolved = training.DEFAULT_COUNTS.scaled(0.001)
    resolved = replace(
        resolved,
        multi_crossing=2,
        local_multiplicity=3,
        dense_crowd=2,
        continuous_stream=1,
        handoff_robustness=0,
        tangential_edge_transfer=1,
    )
    items = build_curriculum(
        split="tiled-event-set-routing-smoke",
        counts=resolved,
        base_seed=TECHNICAL_SEED,
    )
    items = [
        training._apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"])
        for item in items
    ]
    rows = [
        _routed_example_for_item(item, prove_feature_parity=(index == 0))
        for index, item in enumerate(items)
    ]
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    prepared, _overflow = _prepare_rows(base, rows)
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    model = TiledEventSetModel(base.exit_expert).eval()
    first = prepared[0]
    with torch.inference_mode():
        original = model(
            first.encoded.unsqueeze(0),
            first.mask.unsqueeze(0),
            first.meta.unsqueeze(0),
            first.routes.unsqueeze(0),
        )
        routes = first.routes.clone()
        values = torch.unique(routes[routes >= 0], sorted=True).tolist()
        for index, value in enumerate(values):
            routes[first.routes == int(value)] = 1009 + index * 37
        changed = model(
            first.encoded.unsqueeze(0),
            first.mask.unsqueeze(0),
            first.meta.unsqueeze(0),
            routes.unsqueeze(0),
        )
        # Routing smoke validates mechanics only. It must not require the tiny
        # technical population to contain every 0/1/2/3 count class.
        weights = torch.ones(
            int(PROTOCOL["max_events_per_tile"]) + 1,
            dtype=torch.float32,
        )
        loss, count_loss, time_loss = _tile_loss(
            model,
            prepared[: min(2, len(prepared))],
            class_weights=weights,
            device=torch.device("cpu"),
        )
    anchors = first.anchor_indices
    count_error = float(
        (original[0][0, anchors] - changed[0][0, anchors]).abs().max()
    )
    time_error = float(
        (original[1][0, anchors] - changed[1][0, anchors]).abs().max()
    )
    if max(count_error, time_error) > 1e-7:
        raise AssertionError(
            "numeric route labels changed event-set output: "
            f"{count_error=} {time_error=}"
        )
    result = {
        "schema_version": 1,
        "kind": "passage_tiled_event_set_routing_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_do_not_reuse",
        "source_p065_sha256": source_sha,
        "worlds": len(rows),
        "feature_parity": True,
        "route_numeric_renumber_count_max_error": count_error,
        "route_numeric_renumber_time_max_error": time_error,
        "finite_loss": bool(torch.isfinite(loss)),
        "count_loss": count_loss,
        "time_loss": time_loss,
        "helper_sha256": sha256_file(Path(__file__)),
        "policy": (
            "Technical-only smoke. No population result, epoch selection, independent-dev "
            "scoring, threshold selection, runtime candidate, or reviewed-real data."
        ),
    }
    if not result["finite_loss"]:
        raise RuntimeError("event-set technical loss is not finite")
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
) -> dict[str, Any]:
    result = {
        "schema_version": 1,
        "kind": "passage_tiled_event_set_information_result",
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
            raise RuntimeError(f"tiled event-set freeze mismatch: {key}")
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
    stage = "train_generation"
    with exclusive_heavy_job(ROOT, action="tiled-event-set-information"):
        try:
            train_raw = _build("train", train=True)
            train_rows, train_overflow = _prepare_rows(base, train_raw)
            train_population = _population(train_rows, train_overflow)
            if (
                train_population["multi"]
                < int(POPULATION_GATE["train_multi_event_tiles_min"])
                or train_population["three"]
                < int(POPULATION_GATE["train_three_event_tiles_min"])
                or train_population["zero"]
                < int(POPULATION_GATE["train_zero_event_tiles_min"])
                or train_population["overflow_tiles"]
                > int(POPULATION_GATE["overflow_tiles_max"])
            ):
                raise RuntimeError(
                    "train event-set population failed frozen minimums: "
                    f"{train_population}"
                )

            stage = "training"
            fit_rows, validation_rows = _split_fit_validation(train_rows)
            weights = _class_weights(fit_rows)
            model = TiledEventSetModel(base.exit_expert).to(device)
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
                    loss, _count_loss, _time_loss = _tile_loss(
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
                        value, count_value, time_value = _tile_loss(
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
                    json.dumps({"phase": "tiled_event_set_train", **row}),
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
            dev_raw = _build("dev", train=False)
            dev_rows, dev_overflow = _prepare_rows(base, dev_raw)
            dev_population = _population(dev_rows, dev_overflow)
            _require_population(train_population, dev_population)
            if source_bindings(scored_runtime_only=True) != freeze["owner_sources"]:
                raise RuntimeError("Passage scored sources changed during event-set run")

            stage = "independent_dev_scoring"
            candidate_events = _predict_rows(model, dev_rows, device=device)
            baseline_events = _baseline_events(base, dev_rows, device=device)
            candidate = _score_families(dev_rows, candidate_events)
            baseline = _score_families(dev_rows, baseline_events)
            acceptance = _accept(candidate, baseline)
        except Exception as error:
            return _write_rejection(
                stage=stage,
                error=error,
                train_population=train_population,
                dev_population=dev_population,
            )

    result = {
        "schema_version": 1,
        "kind": "passage_tiled_event_set_information_result",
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
            "Synthetic-only information gate. One authoritative exit event set per "
            "non-overlapping causal tile; route IDs are routing-only. No threshold "
            "search, P065 change, runtime merge, holdout, or reviewed-real replay."
        ),
    }
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.routing_smoke:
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


