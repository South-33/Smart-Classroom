"""Primary-preserving route-balanced incremental-overflow probe.

Local tracker IDs route one shared causal track encoder but never enter learned
feature values; arbitrary route labels are used only for equality/grouping.
Synthetic actor identity is used only to assign source-track truth. A source
exit is positive only when another observable exit occurred in the preceding
1.5 seconds; isolated or first exits are supervised negatives. The strongest
anonymous source hypothesis may only raise P065's overflow exit lane. P065
primary, entry, frozen scene exit function, decoder, thresholds, prominence and
settlement stay fixed.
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
SOURCE = ROOT / 'pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt'
OUT = ROOT / 'pipeline/passage/output/tmp'
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/source-track-overflow-route-balanced-smoke-freeze-20261104.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/source-track-overflow-route-balanced-smoke-result-20261104.json'
CHECKPOINT = OUT / 'source-track-overflow-route-balanced-smoke-20261104.pt'

DEBUG_SEED = 2026112290
PROTOCOL = {
    'train_seed': 2026112201,
    'dev_seed': 2026112202,
    'model_seed': 2026112203,
    'train_scale': 0.001,
    'dev_scale': 0.001,
    'train_counts': {
        'multi_crossing': 48,
        'continuous_stream': 16,
        'local_multiplicity': 96,
        'handoff_robustness': 8,
        'dense_crowd': 64,
        'tangential_edge_transfer': 32,
    },
    'dev_counts': {
        'multi_crossing': 24,
        'continuous_stream': 12,
        'local_multiplicity': 48,
        'handoff_robustness': 8,
        'dense_crowd': 40,
        'tangential_edge_transfer': 24,
    },
    'source_fps': (15.0, 20.0, 30.0),
    'track_dilations': (1, 2, 4, 8),
    'epochs': 6,
    'batch_size': 4,
    'learning_rate': 3e-4,
    'weight_decay': 1e-4,
    'source_preservation_weight': 1.0,
    'route_supervision_weight': 0.5,
    'min_route_positive_center_coverage': 0.65,
    'multiplicity_window_ms': 1500.0,
    'dataset_workers': 2,
}


@dataclass(slots=True)
class RoutedExample:
    example: training.SceneCrossingExample
    route_ids: torch.Tensor  # [T,C,P], arbitrary per-example routing labels; -1 means no token
    route_targets: torch.Tensor  # [T,C,P], source-bound exit heatmap; scorer truth only
    route_supervision: torch.Tensor  # [T,C,P], true only for unambiguous inside end tracks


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


def _incremental_exit_keys(
    truth_events: Sequence[Any],
    observable_event_keys: frozenset[tuple[str, str, str, float]],
) -> frozenset[tuple[str, str, str, float]]:
    """Observable exits that are second-or-later within the frozen window."""
    exits = sorted(
        (
            truth for truth in truth_events
            if truth.direction == 'exit' and truth.key in observable_event_keys
        ),
        key=lambda truth: (float(truth.timestamp_ms), str(truth.actor_id)),
    )
    window_ms = float(PROTOCOL['multiplicity_window_ms'])
    result: set[tuple[str, str, str, float]] = set()
    for index, truth in enumerate(exits):
        timestamp_ms = float(truth.timestamp_ms)
        if any(
            0.0 <= timestamp_ms - float(previous.timestamp_ms) <= window_ms + 1e-9
            for previous in exits[:index]
        ):
            result.add(truth.key)
    return frozenset(result)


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
    incremental_exit_keys = _incremental_exit_keys(
        truth, frozenset(build.observable_event_keys)
    )
    route_ids = torch.stack(collector.routes)
    route_targets = torch.zeros_like(route_ids, dtype=torch.float32)
    route_supervision = torch.zeros_like(route_ids, dtype=torch.bool)
    route_key_by_label = {
        int(label): (str(role), int(track_id))
        for (role, _slot, track_id), label in collector._route_labels.items()
    }
    end_samples: dict[tuple[str, int], Any] = {}
    for sample in build.samples:
        if sample.camera_role != 'inside' or sample.boundary != 'end':
            continue
        end_samples[(sample.camera_role, int(sample.local_track_id))] = sample
    timestamps_list = [float(value) for value in timestamps.tolist()]
    for route_label, route_key in route_key_by_label.items():
        sample = end_samples.get(route_key)
        if sample is None:
            continue
        positions = route_ids == int(route_label)
        is_exit = sample.crossing_direction == 'exit' and sample.crossing_event_ms is not None
        if not is_exit:
            route_supervision[positions] = True
            continue
        event_key = (
            str(item.world.world_id), str(sample.actor_id), 'exit',
            round(float(sample.crossing_event_ms), 6),
        )
        if event_key not in build.observable_event_keys:
            continue
        if event_key not in incremental_exit_keys:
            route_supervision[positions] = True
            continue
        target_ms = float(sample.crossing_event_ms) + live.DECISION_DELAY_MS
        represented_indices = [
            index
            for index in range(len(timestamps_list))
            if bool(positions[index].any())
            and abs(timestamps_list[index] - target_ms) <= training.EVENT_HEATMAP_RADIUS_MS + 1e-9
        ]
        if not represented_indices:
            continue
        center_index = min(
            represented_indices,
            key=lambda index: (abs(timestamps_list[index] - target_ms), timestamps_list[index]),
        )
        center_ms = timestamps_list[center_index]
        positive_positions: list[tuple[int, torch.Tensor, float]] = []
        for time_index, timestamp in enumerate(timestamps_list):
            distance_ms = abs(timestamp - center_ms)
            if distance_ms > training.EVENT_HEATMAP_RADIUS_MS + 1e-9:
                continue
            value = math.exp(-0.5 * (distance_ms / training.EVENT_HEATMAP_SIGMA_MS) ** 2)
            at_time = positions[time_index]
            if bool(at_time.any()):
                positive_positions.append((time_index, at_time, float(value)))
        # A physical exit whose source token does not survive into its causal
        # target window has no valid source-slot teaching signal. Do not turn
        # that missing representation into a negative label.
        if not positive_positions:
            continue
        route_supervision[positions] = True
        for time_index, at_time, value in positive_positions:
            route_targets[time_index][at_time] = value
        at_center = positions[center_index]
        if bool(at_center.any()):
            route_targets[center_index][at_center] = 1.0
    return RoutedExample(
        example=example,
        route_ids=route_ids,
        route_targets=route_targets,
        route_supervision=route_supervision,
    )


def _items(split: str, *, seed: int, scale: float, counts: Mapping[str, int]):
    resolved = training.DEFAULT_COUNTS.scaled(float(scale))
    resolved = replace(resolved, **{key: int(value) for key, value in counts.items()})
    items = build_curriculum(split=split, counts=resolved, base_seed=int(seed))
    return [training._apply_source_fps_domain_randomization(item, PROTOCOL['source_fps']) for item in items]


def _build(split: str, *, train: bool) -> list[RoutedExample]:
    prefix = 'train' if train else 'dev'
    items = _items(
        split=f'source-track-overflow-route-balanced-{prefix}', seed=int(PROTOCOL[f'{prefix}_seed']),
        scale=float(PROTOCOL[f'{prefix}_scale']), counts=PROTOCOL[f'{prefix}_counts'],
    )
    workers = int(PROTOCOL['dataset_workers'])
    if workers <= 1:
        return [_routed_example_for_item(item) for item in items]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker) as pool:
        return list(pool.map(_routed_example_for_item, items, chunksize=1))


class SourceTrackOverflowBranch(nn.Module):
    """Use the strongest incremental source hypothesis for overflow only."""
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
        self.route_head = nn.Sequential(
            nn.Linear(live.PERSON_EMBED_DIM + live.JOINT_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.route_head[-1].weight)
        nn.init.zeros_(self.route_head[-1].bias)

    def train(self, mode: bool = True):
        super().train(mode)
        for module in (self.person, self.person_set, self.camera, self.joint, self.exit_temporal, self.exit_head):
            module.eval()
        return self

    def _track_scores(
        self, encoded: torch.Tensor, routes: torch.Tensor, global_hidden: torch.Tensor,
    ) -> torch.Tensor:
        scores = encoded.new_full(encoded.shape[:-1], -1e4)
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
                    trace_values = trace.squeeze(0).transpose(0, 1)
                    context = torch.stack([
                        global_hidden[batch_index, int(t)]
                        for t, _c, _p in segment.tolist()
                    ])
                    residual = self.route_head(torch.cat((trace_values, context), dim=-1)).squeeze(-1)
                    for row, (t, c, p) in enumerate(segment.tolist()):
                        scores[batch_index, int(t), int(c), int(p)] = residual[row]
        return scores

    def forward_encoded(
        self, encoded, people_mask, camera_meta, route_ids, *, return_route_scores: bool = False,
    ):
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
        base = self.exit_head(hidden).reshape(
            *hidden.shape[:-1], len(live.DIRECTIONS), len(live.EVENT_LANES)
        )[..., 1, :]
        route_scores = self._track_scores(encoded, route_ids, hidden)
        inside_mask = people_mask[:, :, 0, :]
        inside = route_scores[:, :, 0, :].masked_fill(~inside_mask, -1e4)
        top = inside.max(dim=-1).values
        # Incremental multiplicity is defined by the frozen training target,
        # not by requiring both close source routes to remain represented at
        # the same model tick. The strongest represented route can therefore
        # supply overflow evidence after it learns the incremental target.
        # torch.maximum retains gradient at the zero-initialized equality.
        positive_top = torch.maximum(top, torch.zeros_like(top))
        overflow_residual = torch.where(
            inside_mask.any(dim=-1), positive_top, torch.zeros_like(positive_top)
        )
        # Primary is byte-for-byte the frozen P065 lane. Only overflow can gain
        # evidence, and it can never be lower than the P065 overflow logit.
        output = torch.stack((base[..., 0], base[..., 1] + overflow_residual), dim=-1)
        if return_route_scores:
            return output, route_scores
        return output

    def forward(self, people, people_mask, camera_meta, route_ids):
        with torch.no_grad():
            encoded = self.person(people)
        return self.forward_encoded(encoded, people_mask, camera_meta, route_ids)


@dataclass(slots=True)
class PreparedRow:
    encoded: torch.Tensor
    mask: torch.Tensor
    meta: torch.Tensor
    routes: torch.Tensor
    teacher: torch.Tensor
    mode: torch.Tensor
    route_targets: torch.Tensor
    route_supervision: torch.Tensor


def _preservation_mode(row: RoutedExample) -> torch.Tensor:
    example = row.example
    mode = torch.full((len(example.timestamps_ms),), training.SOURCE_PRESERVATION_FULL, dtype=torch.uint8)
    # Divergence from P065 is permitted only on scorer-truth ticks for an
    # observable incremental-multiplicity exit. First/isolated exits remain
    # route negatives and P065 primary stays authoritative.
    editable = (row.route_targets[:, 0, :] > 0.0).any(dim=-1)
    mode[editable] = training.SOURCE_PRESERVATION_NONE
    return mode


@torch.inference_mode()
def _prepare_rows(base: live.SceneCrossingDirectionalModel, rows: Sequence[RoutedExample]) -> list[PreparedRow]:
    base = base.cpu().eval()
    expert = base.exit_expert
    prepared: list[PreparedRow] = []
    for index, row in enumerate(rows):
        ex = row.example
        people = ex.people.unsqueeze(0)
        mask = ex.people_mask.unsqueeze(0)
        meta = ex.camera_meta.unsqueeze(0)
        encoded = expert.person(people)[0].cpu()
        teacher = base(people, mask, meta)[0].cpu()
        prepared.append(PreparedRow(
            encoded=encoded, mask=ex.people_mask.cpu(), meta=ex.camera_meta.cpu(),
            routes=row.route_ids.cpu(), teacher=teacher,
            mode=_preservation_mode(row),
            route_targets=row.route_targets.cpu(),
            route_supervision=row.route_supervision.cpu(),
        ))
        if (index + 1) % 32 == 0 or index + 1 == len(rows):
            print(json.dumps({'phase':'track_route_encode','completed':index+1,'total':len(rows)}), flush=True)
    return prepared


def _batches(rows: Sequence[PreparedRow], order: Sequence[int], *, batch_size: int):
    for start in range(0, len(order), batch_size):
        selected = [rows[index] for index in order[start:start + batch_size]]
        lengths = [len(row.encoded) for row in selected]
        steps = max(lengths)
        batch = len(selected)
        encoded = torch.zeros((batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_EMBED_DIM))
        mask = torch.zeros((batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE), dtype=torch.bool)
        meta = torch.zeros((batch, steps, len(live.CAMERA_ROLES), live.CAMERA_META_DIM))
        routes = torch.full((batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE), -1, dtype=torch.long)
        teacher = torch.zeros((batch, steps, len(live.DIRECTIONS), len(live.EVENT_LANES)))
        mode = torch.zeros((batch, steps), dtype=torch.uint8)
        route_targets = torch.zeros((batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE))
        route_supervision = torch.zeros_like(route_targets, dtype=torch.bool)
        for i, row in enumerate(selected):
            n = lengths[i]
            encoded[i,:n]=row.encoded; mask[i,:n]=row.mask; meta[i,:n]=row.meta; routes[i,:n]=row.routes
            teacher[i,:n]=row.teacher; mode[i,:n]=row.mode
            route_targets[i,:n]=row.route_targets; route_supervision[i,:n]=row.route_supervision
        yield dict(encoded=encoded,mask=mask,meta=meta,routes=routes,teacher=teacher,mode=mode,
                   route_targets=route_targets,route_supervision=route_supervision)


def _route_decision_counts(rows: Sequence[PreparedRow]) -> tuple[int, int]:
    """Count one positive center and at most one hard negative per route."""
    positives = 0
    negatives = 0
    for row in rows:
        routes = row.routes[:, 0, :]
        targets = row.route_targets[:, 0, :]
        supervised = row.route_supervision[:, 0, :]
        values = torch.unique(routes[supervised & (routes >= 0)], sorted=True)
        for route_value in values.tolist():
            route_mask = supervised & (routes == int(route_value))
            center = route_mask & (targets >= 1.0 - 1e-6)
            off_target = route_mask & (targets <= 1e-6)
            positives += int(bool(center.any()))
            negatives += int(bool(off_target.any()))
    if positives < 1 or negatives < 1:
        raise RuntimeError(
            f'route-balanced supervision requires both decisions: {positives=} {negatives=}'
        )
    return positives, negatives


def _route_positive_weight(rows: Sequence[PreparedRow]) -> torch.Tensor:
    positives, negatives = _route_decision_counts(rows)
    # Exact route-decision balance. Unlike the rejected per-tick objective,
    # this ratio is based on at most one hard negative per route rather than
    # thousands of negative ticks per positive event center.
    return torch.tensor(float(negatives) / float(positives), dtype=torch.float32)


def _route_balanced_loss(
    scores: torch.Tensor,
    targets: torch.Tensor,
    supervision: torch.Tensor,
    routes: torch.Tensor,
    *,
    positive_weight: torch.Tensor,
) -> torch.Tensor:
    """Binary route decisions with one center and one hard negative per route.

    Incremental routes contribute their target-center score as the positive
    decision. Every supervised route contributes at most one negative decision:
    its highest score outside positive heatmap support. This gives logit zero a
    class-boundary meaning without selecting a runtime threshold on dev.
    """
    positive_terms: list[torch.Tensor] = []
    negative_terms: list[torch.Tensor] = []
    for batch_index in range(scores.shape[0]):
        route_row = routes[batch_index]
        target_row = targets[batch_index]
        supervision_row = supervision[batch_index]
        values = torch.unique(
            route_row[supervision_row & (route_row >= 0)], sorted=True
        )
        for route_value in values.tolist():
            route_mask = supervision_row & (route_row == int(route_value))
            center_mask = route_mask & (target_row >= 1.0 - 1e-6)
            if bool(center_mask.any()):
                center_score = scores[batch_index][center_mask].max()
                positive_terms.append(torch.nn.functional.softplus(-center_score))
            negative_mask = route_mask & (target_row <= 1e-6)
            if bool(negative_mask.any()):
                hard_negative = scores[batch_index][negative_mask].max()
                negative_terms.append(torch.nn.functional.softplus(hard_negative))
    if not positive_terms and not negative_terms:
        raise RuntimeError('route-balanced batch contains no supervised decisions')
    numerator = scores.new_zeros(())
    denominator = scores.new_zeros(())
    if positive_terms:
        numerator = numerator + positive_weight * torch.stack(positive_terms).sum()
        denominator = denominator + positive_weight * len(positive_terms)
    if negative_terms:
        numerator = numerator + torch.stack(negative_terms).sum()
        denominator = denominator + len(negative_terms)
    return numerator / denominator.clamp_min(1.0)


def _loss(
    branch: SourceTrackOverflowBranch,
    batch: Mapping[str, torch.Tensor],
    *,
    route_positive_weight: torch.Tensor,
    device: torch.device,
):
    encoded=batch['encoded'].to(device); mask=batch['mask'].to(device); meta=batch['meta'].to(device); routes=batch['routes'].to(device)
    mode=batch['mode'].to(device); teacher=batch['teacher'].to(device)[...,1,:]
    route_targets=batch['route_targets'].to(device); route_supervision=batch['route_supervision'].to(device)
    logits,route_scores=branch.forward_encoded(encoded,mask,meta,routes,return_route_scores=True)
    preservation=training._source_preservation_kl(
        logits.unsqueeze(-2), teacher.unsqueeze(-2), preservation_mode=mode,
    )
    route_decision=_route_balanced_loss(
        route_scores[:,:,0,:], route_targets[:,:,0,:], route_supervision[:,:,0,:],
        routes[:,:,0,:], positive_weight=route_positive_weight.to(device),
    )
    return preservation,route_decision


@torch.inference_mode()
def _dev_loss(branch, rows, *, route_positive_weight, device):
    branch.eval(); ps=rs=0.0; count=0
    for batch in _batches(rows,list(range(len(rows))),batch_size=int(PROTOCOL['batch_size'])):
        preservation,route_decision=_loss(
            branch,batch,route_positive_weight=route_positive_weight,device=device,
        )
        ps+=float(preservation); rs+=float(route_decision); count+=1
    preservation=ps/max(1,count); route_decision=rs/max(1,count)
    objective=(float(PROTOCOL['source_preservation_weight'])*preservation+
               float(PROTOCOL['route_supervision_weight'])*route_decision)
    return {'preservation':preservation,'route_decision':route_decision,'objective':objective}


@torch.inference_mode()
def _candidate_logits(branch: SourceTrackOverflowBranch, rows: Sequence[PreparedRow], *, device: torch.device):
    branch.eval(); output=[]
    for row in rows:
        exit_logits=branch.forward_encoded(
            row.encoded.unsqueeze(0).to(device),row.mask.unsqueeze(0).to(device),
            row.meta.unsqueeze(0).to(device),row.routes.unsqueeze(0).to(device),
        )[0].cpu()
        logits=row.teacher.clone(); logits[...,1,:]=exit_logits; output.append(logits)
    return output


def _compact(metrics: Mapping[str,Any]) -> dict[str,Any]:
    c=metrics['confusion']
    return {'tp':int(c['tp']),'fp':int(c['fp']),'fn':int(c['fn']),'duplicates':int(metrics['duplicates']),
            'wrong_direction':int(metrics['wrong_direction']),'f1':float(metrics['f1']),
            'by_family':{family:{k:int(v) for k,v in row.items() if k in {'tp','fp','fn'}} for family,row in metrics.get('by_family',{}).items()}}


def _family_error(summary: Mapping[str,Any], family: str) -> int:
    row=summary.get('by_family',{}).get(family,{})
    return int(row.get('fp',0))+int(row.get('fn',0))


def _acceptance(base: Mapping[str,Any], candidate: Mapping[str,Any]) -> dict[str,Any]:
    close_base=(base.get('by_family',{}).get('local_multiplicity',{}).get('tp',0)+
                base.get('by_family',{}).get('multi_crossing',{}).get('tp',0))
    close_candidate=(candidate.get('by_family',{}).get('local_multiplicity',{}).get('tp',0)+
                     candidate.get('by_family',{}).get('multi_crossing',{}).get('tp',0))
    tangential_base=base.get('by_family',{}).get('tangential_edge_transfer',{}).get('tp',0)
    tangential_candidate=candidate.get('by_family',{}).get('tangential_edge_transfer',{}).get('tp',0)
    checks={
        'overall_tp_nonregression':candidate['tp']>=base['tp'],
        'overall_fp_nonregression':candidate['fp']<=base['fp'],
        'overall_fn_nonregression':candidate['fn']<=base['fn'],
        'duplicates_nonregression':candidate['duplicates']<=base['duplicates'],
        'wrong_direction_nonregression':candidate['wrong_direction']<=base['wrong_direction'],
        'target_strict_gain':close_candidate>close_base,
    }
    for family in ('local_multiplicity','multi_crossing','dense_crowd','continuous_stream','tangential_edge_transfer','handoff_robustness'):
        checks[f'{family}_fp_plus_fn_nonregression']=_family_error(candidate,family)<=_family_error(base,family)
    return {'pass':all(checks.values()),'checks':checks}


def _renumber(routes: torch.Tensor, *, seed: int) -> torch.Tensor:
    result = routes.clone()
    generator = torch.Generator().manual_seed(seed)
    for batch_index in range(len(result)):
        valid = result[batch_index] >= 0
        if not bool(valid.any()):
            continue
        count = int(result[batch_index][valid].max().item()) + 1
        permutation = torch.randperm(count, generator=generator)
        result[batch_index][valid] = permutation[result[batch_index][valid]]
    return result


def _technical_smoke() -> dict[str, Any]:
    torch.manual_seed(DEBUG_SEED)
    counts = {'multi_crossing': 2, 'continuous_stream': 0, 'local_multiplicity': 4, 'handoff_robustness': 0, 'dense_crowd': 2, 'tangential_edge_transfer': 0}
    items = _items('source-track-overflow-route-balanced-routing-smoke', seed=DEBUG_SEED, scale=0.001, counts=counts)
    routed = [_routed_example_for_item(item, prove_feature_parity=True) for item in items]
    base, _meta, _sha = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(base, live.SceneCrossingDirectionalModel):
        raise TypeError('P065 directional source required')
    branch = SourceTrackOverflowBranch(base.exit_expert).eval()
    max_epoch0 = max_renumber = max_person_permutation = 0.0
    with torch.inference_mode():
        for index, row in enumerate(routed):
            ex = row.example
            people = ex.people.unsqueeze(0)
            mask = ex.people_mask.unsqueeze(0)
            meta = ex.camera_meta.unsqueeze(0)
            routes = row.route_ids.unsqueeze(0)
            reference = base(people, mask, meta)[0, :, 1, :]
            actual = branch(people, mask, meta, routes)[0]
            max_epoch0 = max(max_epoch0, float((reference - actual).abs().max()))
            changed_routes = _renumber(routes, seed=DEBUG_SEED + index)
            changed = branch(people, mask, meta, changed_routes)[0]
            max_renumber = max(max_renumber, float((actual - changed).abs().max()))
            permutation = torch.randperm(live.MAX_PEOPLE, generator=torch.Generator().manual_seed(DEBUG_SEED + 100 + index))
            permuted = branch(people[..., permutation, :], mask[..., permutation], meta, routes[..., permutation])[0]
            max_person_permutation = max(max_person_permutation, float((actual - permuted).abs().max()))

        # Expose the new path and prove routing-key value and row-order
        # invariance when source-slot residuals are nonzero.
        branch.route_head[-1].weight.normal_(std=0.01)
        branch.route_head[-1].bias.fill_(1.0)
        active_renumber = active_person_permutation = 0.0
        active_primary_max_abs_error = 0.0
        active_min_overflow_logit_delta = float('inf')
        active_max_overflow_logit_delta = 0.0
        for index, row in enumerate(routed):
            ex = row.example
            people = ex.people.unsqueeze(0)
            mask = ex.people_mask.unsqueeze(0)
            meta = ex.camera_meta.unsqueeze(0)
            routes = row.route_ids.unsqueeze(0)
            actual = branch(people, mask, meta, routes)[0]
            reference = base(people, mask, meta)[0, :, 1, :]
            active_primary_max_abs_error = max(
                active_primary_max_abs_error,
                float((actual[..., 0] - reference[..., 0]).abs().max()),
            )
            overflow_delta = actual[..., 1] - reference[..., 1]
            active_min_overflow_logit_delta = min(
                active_min_overflow_logit_delta,
                float(overflow_delta.min()),
            )
            active_max_overflow_logit_delta = max(
                active_max_overflow_logit_delta,
                float(overflow_delta.max()),
            )
            changed = branch(people, mask, meta, _renumber(routes, seed=DEBUG_SEED + 500 + index))[0]
            active_renumber = max(active_renumber, float((actual - changed).abs().max()))
            permutation = torch.randperm(live.MAX_PEOPLE, generator=torch.Generator().manual_seed(DEBUG_SEED + 700 + index))
            permuted = branch(people[..., permutation, :], mask[..., permutation], meta, routes[..., permutation])[0]
            active_person_permutation = max(active_person_permutation, float((actual - permuted).abs().max()))

        # Identical represented track content must not depend on absolute birth
        # time; route state resets across absence rather than evolving zeros.
        signal = torch.randn((1, 2, live.PERSON_EMBED_DIM))
        early = torch.full((1, 8, len(live.CAMERA_ROLES), live.MAX_PEOPLE), -1, dtype=torch.long)
        late = early.clone()
        early[:, :2, 0, 0] = 0
        late[:, 5:7, 0, 0] = 0
        early_encoded = torch.zeros((1, 8, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_EMBED_DIM))
        late_encoded = torch.zeros_like(early_encoded)
        early_encoded[:, :2, 0, 0] = signal
        late_encoded[:, 5:7, 0, 0] = signal
        context = torch.zeros((1, 8, live.JOINT_DIM))
        early_value = branch._track_scores(early_encoded, early, context)[:, :2, 0, 0]
        late_value = branch._track_scores(late_encoded, late, context)[:, 5:7, 0, 0]
        max_birth_shift = float((early_value - late_value).abs().max())

    # Exact epoch-zero parity is only useful if the monotone overflow merge can
    # still learn away from zero. A single represented route is sufficient.
    gradient_row = next(row for row in routed if bool((row.route_ids[:, 0, :] >= 0).any()))
    gradient_branch = SourceTrackOverflowBranch(base.exit_expert).train()
    gradient_example = gradient_row.example
    gradient_output = gradient_branch(
        gradient_example.people.unsqueeze(0),
        gradient_example.people_mask.unsqueeze(0),
        gradient_example.camera_meta.unsqueeze(0),
        gradient_row.route_ids.unsqueeze(0),
    )
    gradient_output.sum().backward()
    epoch0_route_head_grad_l1 = sum(
        float(parameter.grad.abs().sum())
        for parameter in gradient_branch.route_head.parameters()
        if parameter.grad is not None
    )

    observable_exit_events = sum(
        1
        for row in routed
        for truth in row.example.truth_events
        if truth.direction == 'exit' and truth.key in row.example.observable_event_keys
    )
    incremental_multiplicity_events = sum(
        len(_incremental_exit_keys(row.example.truth_events, row.example.observable_event_keys))
        for row in routed
    )
    positive_centers = sum(int((row.route_targets >= 1.0 - 1e-6).sum()) for row in routed)
    supervised_route_ticks = sum(int(row.route_supervision.sum()) for row in routed)
    return {
        'worlds': len(routed),
        'epoch0_max_abs_error_vs_p065_exit': max_epoch0,
        'route_renumber_max_abs_error': max_renumber,
        'person_permutation_max_abs_error': max_person_permutation,
        'active_route_renumber_max_abs_error': active_renumber,
        'active_person_permutation_max_abs_error': active_person_permutation,
        'active_primary_max_abs_error': active_primary_max_abs_error,
        'active_min_overflow_logit_delta': active_min_overflow_logit_delta,
        'active_max_overflow_logit_delta': active_max_overflow_logit_delta,
        'epoch0_route_head_grad_l1': epoch0_route_head_grad_l1,
        'track_birth_shift_max_abs_error': max_birth_shift,
        'feature_tensor_parity': True,
        'observable_exit_events': observable_exit_events,
        'incremental_multiplicity_events': incremental_multiplicity_events,
        'source_route_positive_centers': positive_centers,
        'source_route_supervised_ticks': supervised_route_ticks,
        'identity_policy': 'camera-local tracker IDs are converted to arbitrary routing labels used only for equality/grouping; label values are never learned features and are never linked across cameras',
    }


def _route_summary(rows: Sequence[RoutedExample]) -> dict[str, int]:
    return {
        'worlds': len(rows),
        'observable_exit_events': sum(
            1
            for row in rows
            for truth in row.example.truth_events
            if truth.direction == 'exit' and truth.key in row.example.observable_event_keys
        ),
        'incremental_multiplicity_events': sum(
            len(_incremental_exit_keys(row.example.truth_events, row.example.observable_event_keys))
            for row in rows
        ),
        'source_route_positive_centers': sum(
            int((row.route_targets >= 1.0 - 1e-6).sum()) for row in rows
        ),
        'source_route_supervised_ticks': sum(
            int(row.route_supervision.sum()) for row in rows
        ),
    }


def _require_route_coverage(summary: Mapping[str, int], *, split: str) -> None:
    incremental = int(summary['incremental_multiplicity_events'])
    centers = int(summary['source_route_positive_centers'])
    if incremental < 1:
        raise RuntimeError(f'{split} source-track population has no incremental multiplicity exits')
    coverage = min(1.0, centers / float(incremental))
    if coverage + 1e-12 < float(PROTOCOL['min_route_positive_center_coverage']):
        raise RuntimeError(
            f'{split} incremental source-track positive-center coverage {coverage:.3f} is below '
            f"frozen minimum {PROTOCOL['min_route_positive_center_coverage']:.3f}"
        )


def _run_smoke() -> dict[str,Any]:
    if not FREEZE.is_file(): raise FileNotFoundError(f'frozen protocol missing: {FREEZE}')
    freeze=json.loads(FREEZE.read_text(encoding='utf-8'))
    if freeze['helper_sha256']!=sha256_file(Path(__file__)):
        raise RuntimeError('overflow-slot source-track helper changed after protocol freeze')
    normalized_protocol=json.loads(json.dumps(PROTOCOL))
    if freeze.get('protocol')!=normalized_protocol:
        raise RuntimeError('overflow-slot source-track protocol changed after freeze')
    if RESULT.exists() or CHECKPOINT.exists():
        raise FileExistsError('refusing to overwrite overflow-slot source-track smoke artifacts')
    owners=source_bindings(scored_runtime_only=True)
    owner_digest=hashlib.sha256(
        json.dumps(owners,sort_keys=True,separators=(',',':')).encode()
    ).hexdigest()
    binding=freeze.get('source_binding') or {}
    if int(binding.get('owner_source_count',-1))!=len(owners) or binding.get('owner_sources_sha256')!=owner_digest:
        raise RuntimeError('Passage scored sources changed after overflow-slot protocol freeze')
    routing_proof=dict(freeze['pre_freeze_routing_smoke'])
    if routing_proof['epoch0_max_abs_error_vs_p065_exit']!=0.0:
        raise RuntimeError('overflow-slot source-track epoch-zero parity failed')
    if routing_proof['route_renumber_max_abs_error']!=0.0:
        raise RuntimeError('numeric route labels affect learned output')
    if routing_proof['person_permutation_max_abs_error']>2e-5:
        raise RuntimeError('overflow-slot source-track person permutation invariance failed')
    if routing_proof['active_route_renumber_max_abs_error']!=0.0:
        raise RuntimeError('active source-track slot depends on numeric route label')
    if routing_proof['active_person_permutation_max_abs_error']>2e-5:
        raise RuntimeError('active source-track slot changed under person permutation')
    if routing_proof['track_birth_shift_max_abs_error']>2e-6:
        raise RuntimeError('source-track state depends on absolute track birth time')
    if routing_proof['active_primary_max_abs_error'] > 2e-6:
        raise RuntimeError('overflow-slot source track changed frozen P065 primary')
    if routing_proof['active_min_overflow_logit_delta'] < -2e-6:
        raise RuntimeError('overflow-slot source track lowered frozen P065 overflow')
    if routing_proof['active_max_overflow_logit_delta'] <= 0.0:
        raise RuntimeError('overflow-slot source track cannot raise frozen P065 overflow')
    if routing_proof['epoch0_route_head_grad_l1'] <= 0.0:
        raise RuntimeError('overflow-slot source track has no epoch-zero route-head gradient')
    if routing_proof['source_route_positive_centers']<1:
        raise RuntimeError('source-route supervision produced no debug positives')
    if routing_proof['incremental_multiplicity_events']<1:
        raise RuntimeError('debug population produced no incremental multiplicity exits')
    if not routing_proof['feature_tensor_parity']:
        raise RuntimeError('routing sidecar changed production feature tensors')
    base,metadata,source_sha=live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(base,live.SceneCrossingDirectionalModel): raise TypeError('P065 directional source required')
    thresholds=tuple(tuple(float(v) for v in row) for row in metadata['thresholds'])
    prominence=float(metadata['architecture']['peak_prominence'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(int(PROTOCOL['model_seed'])); random.seed(int(PROTOCOL['model_seed']))
    if device.type=='cuda': torch.cuda.manual_seed_all(int(PROTOCOL['model_seed']))
    torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
    started=time.perf_counter()
    with exclusive_heavy_job(ROOT,action='source-track-overflow-route-balanced-smoke'):
        train=_build('train',train=True); dev=_build('dev',train=False)
        if owners!=source_bindings(scored_runtime_only=True): raise RuntimeError('scored source changed during routed dataset build')
        train_examples=[row.example for row in train]
        dev_examples=[row.example for row in dev]
        train_summary=training._summary(train_examples)
        dev_summary=training._summary(dev_examples)
        train_route_summary=_route_summary(train)
        dev_route_summary=_route_summary(dev)
        _require_route_coverage(train_route_summary, split='train')
        _require_route_coverage(dev_route_summary, split='dev')
        train_rows=_prepare_rows(base,train)
        del train, train_examples
        dev_rows=_prepare_rows(base,dev)
        del dev
        route_positive_weight=_route_positive_weight(train_rows).to(device)
        branch=SourceTrackOverflowBranch(base.exit_expert).to(device)
        trainable=[p for p in branch.parameters() if p.requires_grad]
        trainable_names=[name for name,p in branch.named_parameters() if p.requires_grad]
        prefixes=('track_temporal.','route_head.')
        if not trainable_names or any(not name.startswith(prefixes) for name in trainable_names):
            raise AssertionError(trainable_names)
        initial=_dev_loss(
            branch,dev_rows,route_positive_weight=route_positive_weight,device=device,
        )
        best_epoch=0; best_objective=initial['objective']; best_state=deepcopy({name:v.detach().cpu() for name,v in branch.state_dict().items() if name.startswith(prefixes)})
        history=[{'epoch':0,**initial}]; rng=random.Random(int(PROTOCOL['model_seed']))
        optimizer=torch.optim.AdamW(trainable,lr=float(PROTOCOL['learning_rate']),weight_decay=float(PROTOCOL['weight_decay']))
        for epoch in range(1,int(PROTOCOL['epochs'])+1):
            order=list(range(len(train_rows))); rng.shuffle(order); branch.train(); total=0.0; batches=0
            for batch in _batches(train_rows,order,batch_size=int(PROTOCOL['batch_size'])):
                preservation,route_decision=_loss(
                    branch,batch,route_positive_weight=route_positive_weight,device=device,
                )
                loss=(float(PROTOCOL['source_preservation_weight'])*preservation+
                      float(PROTOCOL['route_supervision_weight'])*route_decision)
                if not bool(torch.isfinite(loss)): raise FloatingPointError('non-finite routed loss')
                optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(trainable,2.0,error_if_nonfinite=True); optimizer.step()
                total+=float(loss.detach()); batches+=1
            current=_dev_loss(
                branch,dev_rows,route_positive_weight=route_positive_weight,device=device,
            )
            row={'epoch':epoch,'train_objective':total/max(1,batches),**current}; history.append(row)
            if current['objective']<best_objective-1e-12:
                best_epoch=epoch; best_objective=current['objective']; best_state=deepcopy({name:v.detach().cpu() for name,v in branch.state_dict().items() if name.startswith(prefixes)})
            print(json.dumps({'phase':'source_track_overflow_route_balanced_train','best_epoch':best_epoch,**row}),flush=True)
        state=branch.state_dict(); state.update(best_state); branch.load_state_dict(state); branch.eval()
        baseline_logits=[row.teacher for row in dev_rows]
        candidate_logits=_candidate_logits(branch,dev_rows,device=device)
        baseline=_compact(training._evaluate_logits(dev_examples,baseline_logits,thresholds=thresholds,peak_prominence=prominence))
        candidate=_compact(training._evaluate_logits(dev_examples,candidate_logits,thresholds=thresholds,peak_prominence=prominence))
        acceptance=_acceptance(baseline,candidate)
        torch.save({'schema_version':1,'kind':'passage_source_track_overflow_route_balanced_smoke_checkpoint','synthetic_only':True,
                    'source_model_sha256':source_sha,'protocol':PROTOCOL,'selected_epoch':best_epoch,'branch_state_dict':best_state},CHECKPOINT)
    if owners!=source_bindings(scored_runtime_only=True): raise RuntimeError('scored source changed during overflow-slot source-track smoke')
    result={'schema_version':1,'kind':'passage_source_track_overflow_route_balanced_smoke','date':'2026-11-04','synthetic_only':True,
            'reviewed_real_used':False,'production_action':'none_P065_retained','decision':'eligible_for_fresh_holdout' if acceptance['pass'] else 'reject_before_holdout',
            'source_model_sha256':source_sha,'helper_sha256':sha256_file(Path(__file__)),'device':str(device),'protocol':PROTOCOL,
            'routing_proof':routing_proof,'train_summary':train_summary,'dev_summary':dev_summary,
            'train_route_summary':train_route_summary,'dev_route_summary':dev_route_summary,
            'route_positive_weight':float(route_positive_weight.detach().cpu()),
            'selected_epoch':best_epoch,'selected_dev_objective':best_objective,'history':history,'baseline_dev':baseline,'candidate_dev':candidate,
            'acceptance':acceptance,'trainable_parameters':sum(p.numel() for p in trainable),'trainable_parameter_names':trainable_names,
            'checkpoint':str(CHECKPOINT.relative_to(ROOT)),'checkpoint_sha256':sha256_file(CHECKPOINT),'seconds':time.perf_counter()-started,
            'policy':'Fresh synthetic smoke only. P065 primary remains exact. Synthetic actor identity labels only incremental close-exit source truth and never enters model features. Local tracker IDs route state only and are never learned values. Route supervision uses one positive center and at most one hard negative per route; zero is the fixed classifier boundary. The strongest represented source hypothesis may only raise overflow. Installed decoder fixed. Reject without rescue tuning on any failed predeclared check.'}
    RESULT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    return result


def main(argv: list[str] | None = None) -> None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--routing-smoke',action='store_true'); parser.add_argument('--prepare-only',action='store_true'); args=parser.parse_args(argv)
    lower_current_process_priority()
    if args.routing_smoke:
        print(json.dumps(_technical_smoke(),indent=2,sort_keys=True)); return
    if args.prepare_only:
        print(json.dumps({'protocol':PROTOCOL,'helper_sha256':sha256_file(Path(__file__)),'routing_smoke_required':True},indent=2,sort_keys=True)); return
    result=_run_smoke()
    print(json.dumps({'decision':result['decision'],'selected_epoch':result['selected_epoch'],'baseline':result['baseline_dev'],'candidate':result['candidate_dev'],'acceptance':result['acceptance'],'result':str(RESULT)},indent=2,sort_keys=True))


if __name__ == '__main__':
    main()

