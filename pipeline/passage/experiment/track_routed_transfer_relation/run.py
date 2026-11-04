"""Synthetic-only causal anonymous transfer-relation supervision probe.

Camera-local tracker IDs are ephemeral routing keys only; their numeric values
never enter learned tensors and routes are never linked by ID across cameras.
Each camera-local route gets a causal temporal state. At each tick, current
outside-route states are related to a bounded cache of recent inside-route
states. Synthetic actor identity supplies same-actor pair labels only after all
runtime-visible tensors and routing state exist. The pair auxiliary head is
discarded at inference. A pooled anonymous relation feature is injected through
a zero-initialized residual before the frozen P065 exit temporal stack. P065
entry, thresholds, decoder and settlement remain unchanged.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
SOURCE = ROOT / 'pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt'
OUT = ROOT / 'pipeline/passage/output/tmp'
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/track-routed-transfer-relation-freeze-20261104.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/track-routed-transfer-relation-result-20261104.json'
CHECKPOINT = OUT / 'track-routed-transfer-relation-20261104.pt'

CENSUS_SEED = 2026113690
TECHNICAL_SEED = 2026113691
PROTOCOL = {
    'train_seed': 2026113401,
    'dev_seed': 2026113402,
    'model_seed': 2026113403,
    'train_scale': 0.001,
    'dev_scale': 0.001,
    'train_counts': {
        'multi_crossing': 64,
        'continuous_stream': 24,
        'local_multiplicity': 128,
        'handoff_robustness': 16,
        'dense_crowd': 96,
        'tangential_edge_transfer': 32,
    },
    'dev_counts': {
        'multi_crossing': 32,
        'continuous_stream': 12,
        'local_multiplicity': 64,
        'handoff_robustness': 8,
        'dense_crowd': 48,
        'tangential_edge_transfer': 24,
    },
    'source_fps': (15.0, 20.0, 30.0),
    'track_dilations': (1, 2, 4, 8),
    'source_memory_ticks': 30,
    'relation_dim': 32,
    'epochs': 8,
    'batch_size': 4,
    'learning_rate': 3e-4,
    'weight_decay': 1e-4,
    'source_preservation_weight': 1.0,
    'pair_aux_weight': 0.02,
    'validation_modulus': 5,
    'min_fit_pair_positive_segments': 12,
    'min_validation_pair_positive_segments': 3,
    'dataset_workers': 2,
}

ACCEPTANCE = {
    'overall_tp_nonregression': True,
    'overall_fp_nonregression': True,
    'overall_fn_nonregression': True,
    'duplicates_nonregression': True,
    'wrong_direction_nonregression': True,
    'local_multiplicity_strict_error_gain': True,
    'family_fp_plus_fn_nonregression': [
        'multi_crossing','dense_crowd','continuous_stream',
        'tangential_edge_transfer','handoff_robustness',
    ],
    'failure': 'Reject before holdout; do not retune train/dev seeds, relation memory, auxiliary weight, or installed decoder.',
}


@dataclass(slots=True)
class RoutedExample:
    example: training.SceneCrossingExample
    route_ids: torch.Tensor  # [T,C,P], arbitrary per-example routing labels; -1 means no token
    route_actor_labels: torch.Tensor  # [T,C,P], scorer-only synthetic actor class; -1 means ambiguous/unknown
    route_actor_ids: dict[int, frozenset[str]]  # scorer-only census/supervision ownership; never a model input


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
    observable = frozenset(build.observable_event_keys)
    example = training.SceneCrossingExample(
        world_id=str(item.world.world_id), family=str(item.family),
        timestamps_ms=timestamps, people=people, people_mask=people_mask,
        camera_meta=camera_meta, lifecycle_events=lifecycle_events,
        endpoint_edges=tuple(collector.endpoint_edges), event_labels=labels,
        event_supervision_mask=supervision, truth_events=truth,
        observable_event_keys=observable,
    )
    route_ids = torch.stack(collector.routes)
    # Training-only route ownership labels. Synthetic actor identity is attached
    # only after the runtime-visible feature tensors and camera-local route
    # sidecar already exist. Numeric actor classes are never model inputs.
    route_actors: dict[int, set[str]] = defaultdict(set)
    for sample in build.samples:
        matches = [
            route for (route_role, _slot, track_id), route in collector.route_labels.items()
            if route_role == str(sample.camera_role) and int(track_id) == int(sample.local_track_id)
        ]
        if len(matches) == 1:
            route_actors[int(matches[0])].add(str(sample.actor_id))
    actors = sorted({next(iter(values)) for values in route_actors.values() if len(values) == 1})
    actor_class = {actor: index for index, actor in enumerate(actors)}
    route_actor_labels = torch.full(route_ids.shape, -1, dtype=torch.int32)
    for route, actors in route_actors.items():
        if len(actors) != 1:
            continue
        actor = next(iter(actors))
        route_actor_labels[route_ids == int(route)] = int(actor_class[actor])
    return RoutedExample(
        example=example, route_ids=route_ids, route_actor_labels=route_actor_labels,
        route_actor_ids={route: frozenset(actors) for route, actors in route_actors.items()},
    )


def _items(split: str, *, seed: int, scale: float, counts: Mapping[str, int]):
    resolved = training.DEFAULT_COUNTS.scaled(float(scale))
    resolved = replace(resolved, **{key: int(value) for key, value in counts.items()})
    items = build_curriculum(split=split, counts=resolved, base_seed=int(seed))
    return [training._apply_source_fps_domain_randomization(item, PROTOCOL['source_fps']) for item in items]


def _build(split: str, *, train: bool) -> list[RoutedExample]:
    prefix = 'train' if train else 'dev'
    items = _items(
        split=f'track-routed-transfer-relation-{prefix}', seed=int(PROTOCOL[f'{prefix}_seed']),
        scale=float(PROTOCOL[f'{prefix}_scale']), counts=PROTOCOL[f'{prefix}_counts'],
    )
    workers = int(PROTOCOL['dataset_workers'])
    if workers <= 1:
        return [_routed_example_for_item(item) for item in items]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker) as pool:
        return list(pool.map(_routed_example_for_item, items, chunksize=1))


class TrackRoutedBranch(nn.Module):
    """Causal camera-local route states plus anonymous cross-camera relations."""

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
        relation_dim = int(PROTOCOL['relation_dim'])
        self.pair_encoder = nn.Sequential(
            nn.Linear(live.PERSON_EMBED_DIM * 4, 64),
            nn.ReLU(),
            nn.Linear(64, relation_dim),
            nn.ReLU(),
        )
        self.relation_project = nn.Linear(relation_dim * 2, live.JOINT_DIM)
        nn.init.zeros_(self.relation_project.weight)
        nn.init.zeros_(self.relation_project.bias)
        # Training-only same-actor readout. Runtime uses only the anonymous pair
        # embedding; this head and synthetic actor labels are discarded.
        self.pair_aux_head = nn.Linear(relation_dim, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        for module in (
            self.person, self.person_set, self.camera, self.joint,
            self.exit_temporal, self.exit_head,
        ):
            module.eval()
        return self

    def _route_states(self, encoded: torch.Tensor, routes: torch.Tensor) -> torch.Tensor:
        output = encoded.new_zeros(encoded.shape)
        for batch_index in range(encoded.shape[0]):
            route = routes[batch_index]
            route_values = torch.unique(route[route >= 0], sorted=True)
            for route_value in route_values.tolist():
                coordinates = (route == int(route_value)).nonzero(as_tuple=False)
                if not len(coordinates):
                    continue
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
                    states = trace.squeeze(0).transpose(0, 1)
                    for row, (t, c, p) in enumerate(segment.tolist()):
                        output[batch_index, int(t), int(c), int(p)] = states[row]
        return output

    def _relation_context(
        self,
        states: torch.Tensor,
        routes: torch.Tensor,
        actor_labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        relation_dim = int(PROTOCOL['relation_dim'])
        memory_ticks = int(PROTOCOL['source_memory_ticks'])
        contexts = states.new_zeros((states.shape[0], states.shape[1], relation_dim * 2))
        aux_logits: list[torch.Tensor] = []
        aux_labels: list[torch.Tensor] = []
        for batch_index in range(states.shape[0]):
            # route -> (last tick, state, scorer-only actor class)
            source_cache: dict[int, tuple[int, torch.Tensor, int]] = {}
            for tick in range(states.shape[1]):
                inside_routes = routes[batch_index, tick, 0]
                for person in (inside_routes >= 0).nonzero(as_tuple=False).flatten().tolist():
                    route = int(inside_routes[person].item())
                    label = -1 if actor_labels is None else int(actor_labels[batch_index, tick, 0, person].item())
                    source_cache[route] = (tick, states[batch_index, tick, 0, person], label)
                stale = [route for route, (last, _state, _label) in source_cache.items() if tick - last > memory_ticks]
                for route in stale:
                    del source_cache[route]

                outside_routes = routes[batch_index, tick, 1]
                destination_people = (outside_routes >= 0).nonzero(as_tuple=False).flatten()
                if not source_cache or not len(destination_people):
                    continue
                source_rows = list(source_cache.values())
                source_states = torch.stack([row[1] for row in source_rows])
                destination_states = states[batch_index, tick, 1, destination_people]
                source_grid = source_states[:, None, :].expand(-1, len(destination_people), -1)
                destination_grid = destination_states[None, :, :].expand(len(source_rows), -1, -1)
                pair_input = torch.cat((
                    source_grid,
                    destination_grid,
                    (source_grid - destination_grid).abs(),
                    source_grid * destination_grid,
                ), dim=-1)
                pair_embedding_grid = self.pair_encoder(pair_input)
                pair_embeddings = pair_embedding_grid.reshape(-1, relation_dim)
                contexts[batch_index, tick] = torch.cat((
                    pair_embeddings.mean(dim=0),
                    pair_embeddings.max(dim=0).values,
                ))

                if actor_labels is not None:
                    source_labels = torch.tensor(
                        [row[2] for row in source_rows], dtype=torch.long, device=states.device,
                    )[:, None].expand(-1, len(destination_people))
                    destination_labels = actor_labels[
                        batch_index, tick, 1, destination_people
                    ].to(dtype=torch.long)[None, :].expand(len(source_rows), -1)
                    supervised = (source_labels >= 0) & (destination_labels >= 0)
                    if bool(supervised.any()):
                        logits = self.pair_aux_head(pair_embedding_grid[supervised]).squeeze(-1)
                        labels = (source_labels[supervised] == destination_labels[supervised]).to(logits.dtype)
                        aux_logits.append(logits)
                        aux_labels.append(labels)
        if aux_logits:
            logits = torch.cat(aux_logits)
            labels = torch.cat(aux_labels)
        else:
            logits = states.new_empty((0,))
            labels = states.new_empty((0,))
        return contexts, logits, labels

    def forward_encoded(
        self, encoded, people_mask, camera_meta, route_ids,
        actor_labels: torch.Tensor | None = None, *, return_aux: bool = False,
    ):
        states = self._route_states(encoded, route_ids)
        relation, aux_logits, aux_labels = self._relation_context(states, route_ids, actor_labels)

        mask = people_mask.unsqueeze(-1)
        masked = encoded * mask
        count = people_mask.sum(dim=-1, keepdim=True).clamp(min=1).to(encoded.dtype)
        summed = masked.sum(dim=-2)
        mean = summed / count
        maximum = encoded.masked_fill(~mask, -1e4).max(dim=-2).values
        maximum = torch.where(
            people_mask.any(dim=-1, keepdim=True), maximum, torch.zeros_like(maximum)
        )
        slots = self.person_set(encoded, people_mask).flatten(start_dim=-2)
        camera = self.camera(torch.cat((summed, mean, maximum, slots, camera_meta), dim=-1))
        frame = self.joint(camera.flatten(start_dim=-2)) + self.relation_project(relation)
        hidden = frame.transpose(1, 2)
        for block in self.exit_temporal:
            hidden = block(hidden)
        hidden = hidden.transpose(1, 2)
        logits = self.exit_head(hidden).reshape(
            *hidden.shape[:-1], len(live.DIRECTIONS), len(live.EVENT_LANES)
        )[..., 1, :]
        if return_aux:
            return logits, aux_logits, aux_labels
        return logits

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
    actor_labels: torch.Tensor
    teacher: torch.Tensor
    targets: torch.Tensor
    supervision: torch.Tensor
    weights: torch.Tensor
    mode: torch.Tensor


def _preservation_mode(example: training.SceneCrossingExample) -> torch.Tensor:
    mode = torch.full((len(example.timestamps_ms),), training.SOURCE_PRESERVATION_FULL, dtype=torch.uint8)
    if example.family in {'local_multiplicity', 'multi_crossing'} and example.truth_events:
        editable = (
            (example.event_labels[:, 1, :] > 0.0)
            & (example.event_supervision_mask[:, 1, :] > 0.0)
        ).any(dim=-1)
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
        weights = torch.full(
            (len(ex.timestamps_ms),),
            training.HARD_NEGATIVE_SEQUENCE_WEIGHT if not ex.truth_events else 1.0,
            dtype=torch.float32,
        )
        prepared.append(PreparedRow(
            encoded=encoded, mask=ex.people_mask.cpu(), meta=ex.camera_meta.cpu(),
            routes=row.route_ids.cpu(), actor_labels=row.route_actor_labels.cpu(), teacher=teacher,
            targets=ex.event_labels[:, 1, :].cpu(),
            supervision=ex.event_supervision_mask[:, 1, :].cpu(),
            weights=weights, mode=_preservation_mode(ex),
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
        actor_labels = torch.full((batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE), -1, dtype=torch.int32)
        teacher = torch.zeros((batch, steps, len(live.DIRECTIONS), len(live.EVENT_LANES)))
        targets = torch.zeros((batch, steps, len(live.EVENT_LANES)))
        supervision = torch.zeros_like(targets)
        weights = torch.ones((batch, steps))
        mode = torch.zeros((batch, steps), dtype=torch.uint8)
        valid = torch.zeros((batch, steps), dtype=torch.bool)
        for i, row in enumerate(selected):
            n = lengths[i]
            encoded[i,:n]=row.encoded; mask[i,:n]=row.mask; meta[i,:n]=row.meta; routes[i,:n]=row.routes
            actor_labels[i,:n]=row.actor_labels
            teacher[i,:n]=row.teacher; targets[i,:n]=row.targets; supervision[i,:n]=row.supervision
            weights[i,:n]=row.weights; mode[i,:n]=row.mode; valid[i,:n]=True
        yield dict(encoded=encoded,mask=mask,meta=meta,routes=routes,actor_labels=actor_labels,teacher=teacher,targets=targets,
                   supervision=supervision,weights=weights,mode=mode,valid=valid)


def _loss(
    branch: TrackRoutedBranch, batch: Mapping[str, torch.Tensor], *,
    positive_weights: torch.Tensor, aux_pos_weight: float,
    device: torch.device, weighted: bool,
):
    encoded=batch['encoded'].to(device); mask=batch['mask'].to(device); meta=batch['meta'].to(device); routes=batch['routes'].to(device)
    actor_labels=batch['actor_labels'].to(device)
    valid=batch['valid'].to(device); targets=batch['targets'].to(device); supervision=batch['supervision'].to(device)
    weights=batch['weights'].to(device); mode=batch['mode'].to(device); teacher=batch['teacher'].to(device)[...,1,:]
    logits,aux_logits,aux_labels=branch.forward_encoded(
        encoded,mask,meta,routes,actor_labels,return_aux=True,
    )
    focal=training._event_focal_loss(
        logits[valid], targets[valid], positive_weights=positive_weights,
        sample_weights=(weights[valid,None] if weighted else None), supervision_mask=supervision[valid],
    )
    preservation=training._source_preservation_kl(
        logits.unsqueeze(-2), teacher.unsqueeze(-2), preservation_mode=mode,
    )
    if len(aux_logits):
        aux=torch.nn.functional.binary_cross_entropy_with_logits(
            aux_logits,aux_labels,
            pos_weight=torch.tensor(float(aux_pos_weight),dtype=aux_logits.dtype,device=device),
        )
    else:
        aux=logits.sum()*0.0
    return focal,preservation,aux


@torch.inference_mode()
def _validation_loss(branch, rows, *, positive_weights, aux_pos_weight, device):
    branch.eval(); fs=ps=aus=0.0; count=0
    for batch in _batches(rows,list(range(len(rows))),batch_size=int(PROTOCOL['batch_size'])):
        focal,preservation,aux=_loss(
            branch,batch,positive_weights=positive_weights,aux_pos_weight=aux_pos_weight,
            device=device,weighted=False,
        )
        fs+=float(focal); ps+=float(preservation); aus+=float(aux); count+=1
    focal=fs/max(1,count); preservation=ps/max(1,count); auxiliary=aus/max(1,count)
    return {
        'focal':focal,'preservation':preservation,'pair_aux':auxiliary,
        'objective':focal+float(PROTOCOL['source_preservation_weight'])*preservation+float(PROTOCOL['pair_aux_weight'])*auxiliary,
    }


@torch.inference_mode()
def _candidate_logits(branch: TrackRoutedBranch, rows: Sequence[PreparedRow], *, device: torch.device):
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
    checks={
        'overall_tp_nonregression':candidate['tp']>=base['tp'],
        'overall_fp_nonregression':candidate['fp']<=base['fp'],
        'overall_fn_nonregression':candidate['fn']<=base['fn'],
        'duplicates_nonregression':candidate['duplicates']<=base['duplicates'],
        'wrong_direction_nonregression':candidate['wrong_direction']<=base['wrong_direction'],
        'local_multiplicity_strict_error_gain':_family_error(candidate,'local_multiplicity')<_family_error(base,'local_multiplicity'),
    }
    for family in ('multi_crossing','dense_crowd','continuous_stream','tangential_edge_transfer','handoff_robustness'):
        checks[f'{family}_fp_plus_fn_nonregression']=_family_error(candidate,family)<=_family_error(base,family)
    return {'pass':all(checks.values()),'checks':checks}


def _split_train(rows: Sequence[RoutedExample]) -> tuple[list[RoutedExample], list[RoutedExample]]:
    validation_worlds = {
        row.example.world_id for row in rows
        if int(hashlib.sha256(row.example.world_id.encode()).hexdigest()[:8], 16)
        % int(PROTOCOL['validation_modulus']) == 0
    }
    if not validation_worlds:
        validation_worlds.add(sorted(row.example.world_id for row in rows)[0])
    fit = [row for row in rows if row.example.world_id not in validation_worlds]
    validation = [row for row in rows if row.example.world_id in validation_worlds]
    if not fit or not validation:
        raise RuntimeError('transfer-relation fit/validation split is empty')
    return fit, validation


def _pair_records(row: RoutedExample) -> list[tuple[int, int, int, int]]:
    memory_ticks = int(PROTOCOL['source_memory_ticks'])
    cache: dict[int, tuple[int, int]] = {}
    records: list[tuple[int, int, int, int]] = []
    for tick in range(len(row.example.timestamps_ms)):
        inside = row.route_ids[tick, 0]
        for person in (inside >= 0).nonzero(as_tuple=False).flatten().tolist():
            route = int(inside[person].item())
            label = int(row.route_actor_labels[tick, 0, person].item())
            cache[route] = (tick, label)
        stale = [route for route, (last, _label) in cache.items() if tick - last > memory_ticks]
        for route in stale:
            del cache[route]
        outside = row.route_ids[tick, 1]
        for person in (outside >= 0).nonzero(as_tuple=False).flatten().tolist():
            destination_route = int(outside[person].item())
            destination_label = int(row.route_actor_labels[tick, 1, person].item())
            if destination_label < 0:
                continue
            for source_route, (_last, source_label) in cache.items():
                if source_label < 0:
                    continue
                records.append((
                    tick, source_route, destination_route,
                    int(source_label == destination_label),
                ))
    return records


def _aux_population(rows: Sequence[RoutedExample]) -> dict[str, int]:
    positive_pairs = negative_pairs = positive_segments = negative_segments = 0
    positive_worlds = 0
    for row in rows:
        records = _pair_records(row)
        positive_pairs += sum(label for _tick, _source, _destination, label in records)
        negative_pairs += sum(1 - label for _tick, _source, _destination, label in records)
        positive_worlds += int(any(label for _tick, _source, _destination, label in records))
        previous: dict[tuple[int, int, int], int] = {}
        for tick, source, destination, label in records:
            key = (source, destination, label)
            if previous.get(key) != tick - 1:
                if label:
                    positive_segments += 1
                else:
                    negative_segments += 1
            previous[key] = tick
    return {
        'positive_pairs': positive_pairs,
        'negative_pairs': negative_pairs,
        'positive_segments': positive_segments,
        'negative_segments': negative_segments,
        'positive_worlds': positive_worlds,
    }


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
    counts = {'multi_crossing': 2, 'continuous_stream': 0, 'local_multiplicity': 3, 'handoff_robustness': 0, 'dense_crowd': 2, 'tangential_edge_transfer': 2}
    with exclusive_heavy_job(ROOT, action='track-routed-transfer-relation-smoke'):
        items = _items('track-routed-transfer-relation-smoke', seed=TECHNICAL_SEED, scale=0.001, counts=counts)
        routed = [_routed_example_for_item(item, prove_feature_parity=True) for item in items]
    base, _meta, _sha = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(base, live.SceneCrossingDirectionalModel):
        raise TypeError('P065 directional source required')
    branch = TrackRoutedBranch(base.exit_expert).eval()
    max_epoch0 = max_renumber = max_person_permutation = max_target_noninput = 0.0
    with torch.inference_mode():
        for row in routed:
            ex = row.example
            people = ex.people.unsqueeze(0)
            mask = ex.people_mask.unsqueeze(0)
            meta = ex.camera_meta.unsqueeze(0)
            routes = row.route_ids.unsqueeze(0)
            reference = base(people, mask, meta)[0, :, 1, :]
            actual = branch(people, mask, meta, routes)[0]
            max_epoch0 = max(max_epoch0, float((reference - actual).abs().max()))

        # Make the new runtime path visible, then prove that arbitrary route
        # numbers, person ordering and scorer-only labels do not affect it.
        branch.relation_project.weight.normal_(std=0.01)
        branch.relation_project.bias.normal_(std=0.01)
        for index, row in enumerate(routed):
            ex = row.example
            people = ex.people.unsqueeze(0)
            mask = ex.people_mask.unsqueeze(0)
            meta = ex.camera_meta.unsqueeze(0)
            routes = row.route_ids.unsqueeze(0)
            actor_labels = row.route_actor_labels.unsqueeze(0)
            encoded = branch.person(people)
            actual = branch.forward_encoded(encoded, mask, meta, routes)
            with_targets = branch.forward_encoded(
                encoded, mask, meta, routes, actor_labels, return_aux=True,
            )[0]
            max_target_noninput = max(max_target_noninput, float((actual - with_targets).abs().max()))
            changed_routes = _renumber(routes, seed=TECHNICAL_SEED + index)
            changed = branch.forward_encoded(encoded, mask, meta, changed_routes)
            max_renumber = max(max_renumber, float((actual - changed).abs().max()))
            permutation = torch.randperm(live.MAX_PEOPLE, generator=torch.Generator().manual_seed(TECHNICAL_SEED + 100 + index))
            permuted = branch.forward_encoded(
                encoded[..., permutation, :], mask[..., permutation], meta, routes[..., permutation]
            )
            max_person_permutation = max(max_person_permutation, float((actual - permuted).abs().max()))

    branch.zero_grad(set_to_none=True)
    pair_gradient_l1 = 0.0
    for row in routed:
        ex = row.example
        people = ex.people.unsqueeze(0)
        with torch.no_grad():
            encoded = branch.person(people)
        _logits, aux_logits, aux_labels = branch.forward_encoded(
            encoded, ex.people_mask.unsqueeze(0), ex.camera_meta.unsqueeze(0),
            row.route_ids.unsqueeze(0), row.route_actor_labels.unsqueeze(0), return_aux=True,
        )
        if len(aux_logits) and bool((aux_labels == 1).any()) and bool((aux_labels == 0).any()):
            torch.nn.functional.binary_cross_entropy_with_logits(aux_logits, aux_labels).backward()
            pair_gradient_l1 = sum(
                float(parameter.grad.abs().sum())
                for name, parameter in branch.named_parameters()
                if parameter.grad is not None and name.startswith(('track_temporal.', 'pair_encoder.'))
            )
            break
    return {
        'technical_seed': TECHNICAL_SEED,
        'worlds': len(routed),
        'epoch0_max_abs_error_vs_p065_exit': max_epoch0,
        'route_renumber_max_abs_error': max_renumber,
        'person_permutation_max_abs_error': max_person_permutation,
        'actor_label_noninput_max_abs_error': max_target_noninput,
        'pair_aux_route_encoder_gradient_l1': pair_gradient_l1,
        'feature_tensor_parity': True,
        'identity_policy': 'camera-local numeric track IDs are routing keys only; cross-camera relations use anonymous learned states, never ID equality; synthetic actor classes are training labels only',
    }


def _relation_census() -> dict[str, Any]:
    counts = {
        'multi_crossing': 32, 'continuous_stream': 12,
        'local_multiplicity': 64, 'handoff_robustness': 8,
        'dense_crowd': 48, 'tangential_edge_transfer': 24,
    }
    items = _items('track-routed-transfer-relation-census', seed=CENSUS_SEED, scale=0.001, counts=counts)
    workers = int(PROTOCOL['dataset_workers'])
    with exclusive_heavy_job(ROOT, action='track-routed-transfer-relation-census'):
        if workers <= 1:
            rows = [_routed_example_for_item(item) for item in items]
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker) as pool:
                rows = list(pool.map(_routed_example_for_item, items, chunksize=1))
    population = _aux_population(rows)
    family = defaultdict(lambda: {'observable_exit_truth': 0, 'covered_exit_truth': 0, 'positive_pairs': 0, 'negative_pairs': 0, 'positive_segments': 0})
    window_ms = float(PROTOCOL['source_memory_ticks']) * float(live.SAMPLE_PERIOD_MS)
    for row in rows:
        ex = row.example
        fam = family[ex.family]
        records = _pair_records(row)
        fam['positive_pairs'] += sum(label for _tick, _source, _destination, label in records)
        fam['negative_pairs'] += sum(1 - label for _tick, _source, _destination, label in records)
        previous: dict[tuple[int, int], int] = {}
        for tick, source, destination, label in records:
            if label and previous.get((source, destination)) != tick - 1:
                fam['positive_segments'] += 1
            if label:
                previous[(source, destination)] = tick
        for truth in ex.truth_events:
            if truth.direction != 'exit' or truth.key not in ex.observable_event_keys:
                continue
            fam['observable_exit_truth'] += 1
            target_ms = float(truth.timestamp_ms)
            actor = str(truth.actor_id)
            covered = False
            for tick, source, destination, label in records:
                if not label:
                    continue
                source_actor = row.route_actor_ids.get(source, frozenset())
                destination_actor = row.route_actor_ids.get(destination, frozenset())
                if source_actor != frozenset((actor,)) or destination_actor != frozenset((actor,)):
                    continue
                timestamp = float(ex.timestamps_ms[tick])
                if target_ms - window_ms - 1e-9 <= timestamp <= target_ms + window_ms + 1e-9:
                    covered = True
                    break
            fam['covered_exit_truth'] += int(covered)
    by_family = {}
    total_truth = total_covered = 0
    for name, values in sorted(family.items()):
        truth = int(values['observable_exit_truth']); covered = int(values['covered_exit_truth'])
        total_truth += truth; total_covered += covered
        by_family[name] = {
            **values,
            'coverage': covered / truth if truth else None,
        }
    return {
        'census_seed': CENSUS_SEED,
        'worlds': len(rows),
        'counts': counts,
        'source_memory_ticks': int(PROTOCOL['source_memory_ticks']),
        'coverage_window_ms': window_ms,
        'population': population,
        'observable_exit_truth': total_truth,
        'covered_exit_truth': total_covered,
        'overall_transfer_pair_coverage': total_covered / total_truth if total_truth else 0.0,
        'by_family': by_family,
        'policy': 'Structural synthetic-only census. Synthetic actor identity labels anonymous route pairs only after runtime-visible tensors and routing exist. No model, threshold, epoch, auxiliary weight, decoder setting or acceptance rule is selected from this census.',
    }

def _canonical_sha(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _freeze_payload(routing_proof: Mapping[str, Any] | None = None, relation_census: Mapping[str, Any] | None = None) -> dict[str, Any]:
    owners=source_bindings(scored_runtime_only=True)
    payload={
        'schema_version':1,
        'kind':'passage_track_routed_transfer_relation_freeze',
        'date':'2026-11-04',
        'status':'frozen_before_fresh_synthetic_train_or_dev_generation',
        'question':'Can synthetic same-actor transfer supervision teach a causal anonymous cross-camera relation inside the frozen P065 exit event path, recovering close/tangential exits without the extra peaks from additive route state?',
        'production_baseline':{'changed':False,'path':str(SOURCE.relative_to(ROOT)),'sha256':sha256_file(SOURCE)},
        'representation':{
            'runtime_inputs':'Exact P065 anonymous 93-D person tokens plus camera-local route equality used only to carry causal route state and a bounded recent-inside cache. Numeric tracker IDs never enter learned tensors and cross-camera ID equality is never used.',
            'relation':'Each current outside route state is related to every recent inside route state in the fixed 30-tick cache using anonymous learned state only. Pair embeddings are pooled by mean and max, then projected as one relation residual before the frozen P065 exit temporal stack.',
            'event_path':'P065 person encoding, anonymous camera pooling, exit temporal stack and exit head are frozen. Only the anonymous relation residual can alter the exit frame representation. Its projection is zero-initialized for exact epoch-zero P065 parity.',
            'auxiliary':'Training-only same-actor BCE on anonymous source/destination pair embeddings. Synthetic actor classes are labels only after runtime-visible tensors/routes exist; ambiguous routes are ignored. The auxiliary head is discarded at inference.',
            'source_memory':'30 model ticks = 1500 ms at the fixed 20 Hz Passage feature clock. This is frozen before selection data and is not tuned on the rejected 3101/3102 development set.',
        },
        'distinction':{
            'route_hazard_3101':'Time-local route progress improved TP/FN 252/62 to 257/57 and dense-crowd FP 17 to 15, but overall FP rose 25 to 28 and duplicates 12 to 16. This branch removes the additive per-route person residual and lets routed state affect events only through cross-camera relation context.',
            'relation_temporal_0611':'The prior in-model all-pairs relation branch used current-frame anonymous pairs with event loss only and regressed. This test adds causal route history and direct synthetic same-actor auxiliary supervision while keeping actor identity out of runtime inputs.',
            'transfer_bag_0571':'The post-hoc DeepSets transfer bag recovered 42/48 residual positives but made three false transfers. This test moves the relation into full temporal event context and has no standalone transfer threshold or rescue pulse.',
            'post_hoc_matchers':'Recent-route, endpoint and delayed matchers are closed. This branch does not emit, split, settle or assign events outside the frozen P065 event model.',
        },
        'selection':{
            'fit_validation':'Fresh train worlds are deterministically split by world ID. Epoch is selected only on internal validation objective = event focal + frozen-source preservation + fixed 0.02 same-actor pair BCE.',
            'independent_dev':'Fresh dev worlds are generated only after learned-state selection and are a one-way event-level gate; no dev threshold/weight/epoch tuning.',
            'decoder':'Installed P065 thresholds and peak prominence remain exact and are never calibrated for this experiment.',
        },
        'protocol':json.loads(json.dumps(PROTOCOL)),
        'acceptance':ACCEPTANCE,
        'data_policy':{'synthetic_only':True,'reviewed_real_used':False,'no_rescue_tuning_after_failed_dev':True},
        'retired_pre_freeze_seeds':{
            '2026113290':'already consumed by event-owned no-delay census; invalid relation census attempt terminated before result',
            '2026113291':'already consumed by event-owned technical smoke; do not reuse',
            '2026113201_3203':'never generated; retired with seed-collision draft',
            '2026113490':'partially consumed relation census interrupted during concurrent cleanup; no result used',
            '2026113491':'not used for selection; retired with the interrupted diagnostic pair to keep provenance unambiguous',
        },
        'helper_sha256':sha256_file(Path(__file__)),
        'owner_sources':owners,
        'owner_sources_sha256':_canonical_sha(owners),
    }
    if routing_proof is not None:
        payload['pre_freeze_routing_smoke']=dict(routing_proof)
    if relation_census is not None:
        payload['pre_freeze_relation_census']=dict(relation_census)
    return payload


def _run_smoke() -> dict[str,Any]:
    if not FREEZE.is_file(): raise FileNotFoundError(f'frozen protocol missing: {FREEZE}')
    freeze=json.loads(FREEZE.read_text(encoding='utf-8')); expected=_freeze_payload()
    for key in ('protocol','acceptance','helper_sha256','owner_sources','owner_sources_sha256'):
        if freeze.get(key)!=expected.get(key): raise RuntimeError(f'track-routed transfer relation freeze mismatch: {key}')
    if RESULT.exists() or CHECKPOINT.exists(): raise FileExistsError('refusing to overwrite track-routed transfer relation artifacts')
    routing_proof=dict(freeze['pre_freeze_routing_smoke'])
    if routing_proof['epoch0_max_abs_error_vs_p065_exit']!=0.0: raise RuntimeError('track-routed epoch-zero parity failed')
    if routing_proof['route_renumber_max_abs_error']>2e-5: raise RuntimeError('numeric route labels affect learned output')
    if routing_proof['person_permutation_max_abs_error']>2e-5: raise RuntimeError('track-routed person permutation invariance failed')
    if routing_proof.get('actor_label_noninput_max_abs_error')!=0.0: raise RuntimeError('training-only actor labels changed event output')
    if routing_proof.get('pair_aux_route_encoder_gradient_l1',0.0)<=0.0: raise RuntimeError('pair auxiliary does not train routed relation encoder')
    if not routing_proof['feature_tensor_parity']: raise RuntimeError('routing sidecar changed production feature tensors')
    base,metadata,source_sha=live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha!=freeze['production_baseline']['sha256']: raise RuntimeError('P065 changed after auxiliary freeze')
    if not isinstance(base,live.SceneCrossingDirectionalModel): raise TypeError('P065 directional source required')
    thresholds=tuple(tuple(float(v) for v in row) for row in metadata['thresholds'])
    prominence=float(metadata['architecture']['peak_prominence'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(int(PROTOCOL['model_seed'])); random.seed(int(PROTOCOL['model_seed']))
    if device.type=='cuda': torch.cuda.manual_seed_all(int(PROTOCOL['model_seed']))
    torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
    started=time.perf_counter()
    owners=freeze['owner_sources']
    with exclusive_heavy_job(ROOT,action='track-routed-transfer-relation'):
        all_train=_build('train',train=True)
        if source_bindings(scored_runtime_only=True)!=owners: raise RuntimeError('scored source changed during auxiliary train build')
        fit,validation=_split_train(all_train)
        fit_aux=_aux_population(fit); validation_aux=_aux_population(validation)
        if fit_aux['positive_segments']<int(PROTOCOL['min_fit_pair_positive_segments']) or fit_aux['negative_pairs']<2:
            raise RuntimeError(f'insufficient fit pair auxiliary population: {fit_aux}')
        if validation_aux['positive_segments']<int(PROTOCOL['min_validation_pair_positive_segments']) or validation_aux['negative_pairs']<2:
            raise RuntimeError(f'insufficient validation pair auxiliary population: {validation_aux}')
        fit_examples=[row.example for row in fit]; validation_examples=[row.example for row in validation]
        train_summary=training._summary([row.example for row in all_train])
        positive_weights=training._event_positive_weights(fit_examples)[1].to(device)
        fit_rows=_prepare_rows(base,fit); validation_rows=_prepare_rows(base,validation)
        del all_train,fit,validation,fit_examples,validation_examples
        aux_pos_weight=float(fit_aux['negative_pairs']/fit_aux['positive_pairs'])
        branch=TrackRoutedBranch(base.exit_expert).to(device)
        trainable=[p for p in branch.parameters() if p.requires_grad]
        trainable_names=[name for name,p in branch.named_parameters() if p.requires_grad]
        trainable_prefixes=('track_temporal.','pair_encoder.','relation_project.','pair_aux_head.')
        if not trainable_names or any(not name.startswith(trainable_prefixes) for name in trainable_names):
            raise AssertionError(trainable_names)
        initial=_validation_loss(branch,validation_rows,positive_weights=positive_weights,aux_pos_weight=aux_pos_weight,device=device)
        best_epoch=0; best_objective=initial['objective']
        prefixes=trainable_prefixes
        best_state=deepcopy({name:v.detach().cpu() for name,v in branch.state_dict().items() if name.startswith(prefixes)})
        history=[{'epoch':0,**initial}]; rng=random.Random(int(PROTOCOL['model_seed']))
        optimizer=torch.optim.AdamW(trainable,lr=float(PROTOCOL['learning_rate']),weight_decay=float(PROTOCOL['weight_decay']))
        for epoch in range(1,int(PROTOCOL['epochs'])+1):
            order=list(range(len(fit_rows))); rng.shuffle(order); branch.train(); total=event_total=pres_total=aux_total=0.0; batches=0
            for batch in _batches(fit_rows,order,batch_size=int(PROTOCOL['batch_size'])):
                focal,preservation,aux=_loss(branch,batch,positive_weights=positive_weights,aux_pos_weight=aux_pos_weight,device=device,weighted=True)
                loss=focal+float(PROTOCOL['source_preservation_weight'])*preservation+float(PROTOCOL['pair_aux_weight'])*aux
                if not bool(torch.isfinite(loss)): raise FloatingPointError('non-finite routed relation loss')
                optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(trainable,2.0,error_if_nonfinite=True); optimizer.step()
                total+=float(loss.detach()); event_total+=float(focal.detach()); pres_total+=float(preservation.detach()); aux_total+=float(aux.detach()); batches+=1
            current=_validation_loss(branch,validation_rows,positive_weights=positive_weights,aux_pos_weight=aux_pos_weight,device=device)
            row={'epoch':epoch,'train_objective':total/max(1,batches),'train_focal':event_total/max(1,batches),'train_preservation':pres_total/max(1,batches),'train_pair_aux':aux_total/max(1,batches),**current}; history.append(row)
            if current['objective']<best_objective-1e-12:
                best_epoch=epoch; best_objective=current['objective']; best_state=deepcopy({name:v.detach().cpu() for name,v in branch.state_dict().items() if name.startswith(prefixes)})
            print(json.dumps({'phase':'track_routed_transfer_relation_train','best_epoch':best_epoch,**row}),flush=True)
        state=branch.state_dict(); state.update(best_state); branch.load_state_dict(state); branch.eval()
        # Independent development is generated only after epoch/model selection.
        dev=_build('dev',train=False)
        if source_bindings(scored_runtime_only=True)!=owners: raise RuntimeError('scored source changed during auxiliary dev build')
        dev_examples=[row.example for row in dev]; dev_summary=training._summary(dev_examples); dev_aux=_aux_population(dev)
        dev_rows=_prepare_rows(base,dev); del dev
        baseline_logits=[row.teacher for row in dev_rows]; candidate_logits=_candidate_logits(branch,dev_rows,device=device)
        baseline=_compact(training._evaluate_logits(dev_examples,baseline_logits,thresholds=thresholds,peak_prominence=prominence))
        candidate=_compact(training._evaluate_logits(dev_examples,candidate_logits,thresholds=thresholds,peak_prominence=prominence))
        dev_objective_diagnostic=_validation_loss(branch,dev_rows,positive_weights=positive_weights,aux_pos_weight=aux_pos_weight,device=device)
        acceptance=_acceptance(baseline,candidate)
        torch.save({'schema_version':1,'kind':'passage_track_routed_transfer_relation_checkpoint','synthetic_only':True,'source_model_sha256':source_sha,'protocol':PROTOCOL,'selected_epoch':best_epoch,'branch_state_dict':best_state},CHECKPOINT)
    result={'schema_version':1,'kind':'passage_track_routed_transfer_relation','date':'2026-11-04','synthetic_only':True,
            'reviewed_real_used':False,'production_action':'none_P065_retained','decision':'eligible_for_fresh_holdout' if acceptance['pass'] else 'reject_before_holdout',
            'source_model_sha256':source_sha,'helper_sha256':sha256_file(Path(__file__)),'device':str(device),'protocol':PROTOCOL,
            'routing_proof':routing_proof,'train_summary':train_summary,'fit_aux_population':fit_aux,'validation_aux_population':validation_aux,
            'dev_summary':dev_summary,'dev_aux_population':dev_aux,'aux_pos_weight':aux_pos_weight,
            'selected_epoch':best_epoch,'selected_internal_validation_objective':best_objective,'history':history,'dev_objective_diagnostic':dev_objective_diagnostic,
            'baseline_dev':baseline,'candidate_dev':candidate,'acceptance':acceptance,
            'trainable_parameters':sum(p.numel() for p in trainable),'trainable_parameter_names':trainable_names,
            'checkpoint':str(CHECKPOINT.relative_to(ROOT)),'checkpoint_sha256':sha256_file(CHECKPOINT),'seconds':time.perf_counter()-started,
            'policy':'Fresh synthetic gate. Same-actor transfer is auxiliary supervision only; synthetic identity is never a runtime input. Local IDs route camera-local state only, cross-camera relation uses anonymous learned state, and P065 entry/decoder remain fixed. Independent dev is one-way and never tunes the selected model.'}
    RESULT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    return result


def main(argv: list[str] | None = None) -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routing-smoke',action='store_true')
    parser.add_argument('--relation-census',action='store_true')
    parser.add_argument('--freeze-payload',action='store_true')
    args=parser.parse_args(argv); lower_current_process_priority()
    if args.routing_smoke:
        print(json.dumps(_technical_smoke(),indent=2,sort_keys=True)); return
    if args.relation_census:
        print(json.dumps(_relation_census(),indent=2,sort_keys=True)); return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(),indent=2,sort_keys=True)); return
    result=_run_smoke()
    print(json.dumps({'decision':result['decision'],'selected_epoch':result['selected_epoch'],'baseline':result['baseline_dev'],'candidate':result['candidate_dev'],'acceptance':result['acceptance'],'result':str(RESULT)},indent=2,sort_keys=True))


if __name__ == '__main__':
    main()
