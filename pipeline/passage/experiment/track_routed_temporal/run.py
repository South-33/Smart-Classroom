"""Train one dense-focused anonymous track-routed P065 exit challenger.

Local TrackTrack IDs are used only as ephemeral routing keys for one shared
within-camera causal encoder. Their numeric values never enter a learned tensor,
and no key is linked across cameras. P065 entry and its installed decoder remain
exact. Synthetic-only validation selects one routed residual epoch; untouched
synthetic independent dev decides whether the branch may be frozen for one
reviewed-real comparison.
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
REAL_MANIFEST = ROOT / 'pipeline/passage/review/labels/passage_current_real_benchmark.json'
OUT = ROOT / 'pipeline/passage/output/tmp'
FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/track-routed-temporal-v2-freeze-20261105.json'
RESULT = ROOT / 'pipeline/passage/benchmark/receipts/track-routed-temporal-v2-result-20261105.json'
RUN_STATE = ROOT / 'pipeline/passage/benchmark/receipts/track-routed-temporal-v2-run-state-20261105.json'
CHECKPOINT = OUT / 'track-routed-temporal-v2-20261105.pt'
CANDIDATE_FREEZE = ROOT / 'pipeline/passage/benchmark/receipts/track-routed-temporal-v2-candidate-freeze-20261105.json'

DEBUG_SEED = 2026122870
PROTOCOL = {
    'train_seed': 2026122871,
    'validation_seed': 2026122872,
    'independent_dev_seed': 2026122873,
    'model_seed': 2026122874,
    'train_scale': 0.01,
    'validation_scale': 0.005,
    'independent_dev_scale': 0.005,
    'train_counts': {
        'multi_crossing': 32,
        'continuous_stream': 12,
        'local_multiplicity': 48,
        'handoff_robustness': 0,
        'dense_crowd': 96,
        'tangential_edge_transfer': 16,
    },
    'validation_counts': {
        'multi_crossing': 16,
        'continuous_stream': 6,
        'local_multiplicity': 24,
        'handoff_robustness': 0,
        'dense_crowd': 48,
        'tangential_edge_transfer': 8,
    },
    'independent_dev_counts': {
        'multi_crossing': 16,
        'continuous_stream': 6,
        'local_multiplicity': 24,
        'handoff_robustness': 0,
        'dense_crowd': 48,
        'tangential_edge_transfer': 8,
    },
    'source_fps': (15.0, 20.0, 30.0),
    'track_dilations': (1, 2, 4, 8),
    'epochs': 8,
    'batch_size': 4,
    'learning_rate': 3e-4,
    'weight_decay': 1e-4,
    'source_preservation_weight': 1.0,
    'dataset_workers': 2,
    'decoder_policy': 'exact_P065_thresholds_and_peak_prominence',
    'adaptation_scope': 'dense_focal_non_dense_full_preservation_v1',
}

SYNTHETIC_ACCEPTANCE = {
    'overall_error_reduction_min': 2,
    'dense_error_reduction_min': 2,
    'overall_precision_regression_max': 0.01,
    'overall_recall_regression_max': 0.0,
    'dense_fp_increase_max': 1,
    'local_error_increase_max': 1,
    'multi_error_increase_max': 1,
    'duplicate_increase_max': 1,
    'wrong_direction_increase_max': 1,
}

REAL_ACCEPTANCE = {
    'tp_gain_min': 2,
    'fn_reduction_min': 2,
    'fp_increase_max': 0,
    'duplicate_increase_max': 0,
    'wrong_direction_increase_max': 0,
    'precision_regression_max': 0.0,
    'recall_gain_min': 1e-9,
}

REAL_ACCEPTANCE = {
    'tp_gain_min': 2,
    'fn_reduction_min': 2,
    'fp_increase_max': 0,
    'duplicate_increase_max': 0,
    'wrong_direction_increase_max': 0,
    'precision_regression_max': 0.0,
    'recall_gain_min': 1e-9,
}

SOURCE_PATHS = (
    'pipeline/passage/scene_crossing.py',
    'pipeline/passage/features.py',
    'pipeline/passage/settlement.py',
    'pipeline/passage/training/crowded_worlds.py',
    'pipeline/passage/training/curriculum.py',
    'pipeline/passage/training/physical_worlds.py',
    'pipeline/passage/training/runtime_replay.py',
    'pipeline/passage/training/runtime_tape.py',
    'pipeline/passage/training/scene_crossing.py',
    'pipeline/passage/training/synthetic.py',
    'pipeline/passage/training/train.py',
    'pipeline/tracking/tracktrack.yaml',
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8'
    )
    json.loads(temporary.read_text(encoding='utf-8'))
    temporary.replace(path)


def _write_run_state(stage: str, **extra: Any) -> None:
    _write_json(
        RUN_STATE,
        {
            'schema_version': 1,
            'kind': 'passage_track_routed_temporal_v2_run_state',
            'date': '2026-11-05',
            'stage': stage,
            'helper_sha256': sha256_file(Path(__file__)),
            **{key: int(value) for key, value in PROTOCOL.items() if key.endswith('_seed')},
            **extra,
        },
    )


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

    def advance(self, timestamp_ms: float) -> None:
        frame = self.features.advance(timestamp_ms)
        if frame is None:
            return
        if frame.route_ids is None:
            raise RuntimeError('production feature frame is missing camera-local route IDs')
        routes = frame.route_ids.clone()
        if not torch.equal(routes >= 0, frame.people_mask):
            raise AssertionError('production route IDs do not align with person slots')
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


def _build(role: str) -> list[RoutedExample]:
    if role not in {'train', 'validation', 'independent_dev'}:
        raise ValueError(f'unsupported routed split role: {role}')
    items = _items(
        split=f'track-routed-temporal-v2-{role}',
        seed=int(PROTOCOL[f'{role}_seed']),
        scale=float(PROTOCOL[f'{role}_scale']),
        counts=PROTOCOL[f'{role}_counts'],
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
            for camera_index in range(encoded.shape[2]):
                route = routes[batch_index, :, camera_index]
                route_values = torch.unique(route[route >= 0], sorted=True)
                for route_value in route_values.tolist():
                    coordinates = (route == int(route_value)).nonzero(as_tuple=False)
                    if not len(coordinates):
                        continue
                    # A camera-local route has state only while TrackTrack still
                    # represents it in the unchanged P065 token set. Split gaps
                    # so a missing track cannot accumulate phantom history.
                    starts = [0]
                    for index in range(1, len(coordinates)):
                        if int(coordinates[index, 0]) != int(coordinates[index - 1, 0]) + 1:
                            starts.append(index)
                    starts.append(len(coordinates))
                    for start, end in zip(starts[:-1], starts[1:], strict=True):
                        segment = coordinates[start:end]
                        values = torch.stack([
                            encoded[
                                batch_index,
                                int(timestamp_index),
                                camera_index,
                                int(person_index),
                            ]
                            for timestamp_index, person_index in segment.tolist()
                        ])
                        trace = values.transpose(0, 1).unsqueeze(0)
                        for block in self.track_temporal:
                            trace = block(trace)
                        residual = self.track_project(
                            trace.squeeze(0).transpose(0, 1)
                        )
                        for row, (timestamp_index, person_index) in enumerate(
                            segment.tolist()
                        ):
                            output[
                                batch_index,
                                int(timestamp_index),
                                camera_index,
                                int(person_index),
                            ] = values[row] + residual[row]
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
class PreparedRow:
    encoded: torch.Tensor
    mask: torch.Tensor
    meta: torch.Tensor
    routes: torch.Tensor
    teacher: torch.Tensor
    targets: torch.Tensor
    supervision: torch.Tensor
    weights: torch.Tensor
    mode: torch.Tensor


def _preservation_mode(example: training.SceneCrossingExample) -> torch.Tensor:
    mode = torch.full(
        (len(example.timestamps_ms),),
        training.SOURCE_PRESERVATION_FULL,
        dtype=torch.uint8,
    )
    if example.family != 'dense_crowd':
        return mode
    mode.fill_(training.SOURCE_PRESERVATION_NOINCREASE)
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
        supervision = ex.event_supervision_mask[:, 1, :].cpu().clone()
        if ex.family != 'dense_crowd':
            supervision.zero_()
        prepared.append(PreparedRow(
            encoded=encoded, mask=ex.people_mask.cpu(), meta=ex.camera_meta.cpu(),
            routes=row.route_ids.cpu(), teacher=teacher,
            targets=ex.event_labels[:, 1, :].cpu(),
            supervision=supervision,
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
        teacher = torch.zeros((batch, steps, len(live.DIRECTIONS), len(live.EVENT_LANES)))
        targets = torch.zeros((batch, steps, len(live.EVENT_LANES)))
        supervision = torch.zeros_like(targets)
        weights = torch.ones((batch, steps))
        mode = torch.zeros((batch, steps), dtype=torch.uint8)
        valid = torch.zeros((batch, steps), dtype=torch.bool)
        for i, row in enumerate(selected):
            n = lengths[i]
            encoded[i,:n]=row.encoded; mask[i,:n]=row.mask; meta[i,:n]=row.meta; routes[i,:n]=row.routes
            teacher[i,:n]=row.teacher; targets[i,:n]=row.targets; supervision[i,:n]=row.supervision
            weights[i,:n]=row.weights; mode[i,:n]=row.mode; valid[i,:n]=True
        yield dict(encoded=encoded,mask=mask,meta=meta,routes=routes,teacher=teacher,targets=targets,
                   supervision=supervision,weights=weights,mode=mode,valid=valid)


def _loss(branch: TrackRoutedBranch, batch: Mapping[str, torch.Tensor], *, positive_weights: torch.Tensor, device: torch.device, weighted: bool):
    encoded=batch['encoded'].to(device); mask=batch['mask'].to(device); meta=batch['meta'].to(device); routes=batch['routes'].to(device)
    valid=batch['valid'].to(device); targets=batch['targets'].to(device); supervision=batch['supervision'].to(device)
    weights=batch['weights'].to(device); mode=batch['mode'].to(device); teacher=batch['teacher'].to(device)[...,1,:]
    logits=branch.forward_encoded(encoded,mask,meta,routes)
    focal=training._event_focal_loss(
        logits[valid], targets[valid], positive_weights=positive_weights,
        sample_weights=(weights[valid,None] if weighted else None), supervision_mask=supervision[valid],
    )
    preservation=training._source_preservation_kl(
        logits.unsqueeze(-2), teacher.unsqueeze(-2), preservation_mode=mode,
    )
    return focal,preservation


@torch.inference_mode()
def _dev_loss(branch, rows, *, positive_weights, device):
    branch.eval(); fs=ps=0.0; count=0
    for batch in _batches(rows,list(range(len(rows))),batch_size=int(PROTOCOL['batch_size'])):
        focal,preservation=_loss(branch,batch,positive_weights=positive_weights,device=device,weighted=False)
        fs+=float(focal); ps+=float(preservation); count+=1
    focal=fs/max(1,count); preservation=ps/max(1,count)
    return {'focal':focal,'preservation':preservation,'objective':focal+float(PROTOCOL['source_preservation_weight'])*preservation}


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
            'wrong_direction':int(metrics['wrong_direction']),'precision':float(metrics['precision']),
            'recall':float(metrics['recall']),'f1':float(metrics['f1']),
            'by_family':{family:{k:int(v) for k,v in row.items() if k in {'tp','fp','fn'}} for family,row in metrics.get('by_family',{}).items()}}


def _family_error(summary: Mapping[str,Any], family: str) -> int:
    row=summary.get('by_family',{}).get(family,{})
    return int(row.get('fp',0))+int(row.get('fn',0))


def _acceptance(base: Mapping[str,Any], candidate: Mapping[str,Any]) -> dict[str,Any]:
    dense_base = base.get('by_family', {}).get('dense_crowd', {})
    dense_candidate = candidate.get('by_family', {}).get('dense_crowd', {})
    checks={
        'overall_error_reduction': (
            base['fp'] + base['fn'] - candidate['fp'] - candidate['fn']
            >= int(SYNTHETIC_ACCEPTANCE['overall_error_reduction_min'])
        ),
        'dense_error_reduction': (
            int(dense_base.get('fp',0)) + int(dense_base.get('fn',0))
            - int(dense_candidate.get('fp',0)) - int(dense_candidate.get('fn',0))
            >= int(SYNTHETIC_ACCEPTANCE['dense_error_reduction_min'])
        ),
        'overall_precision': candidate['precision'] >= base['precision'] - float(SYNTHETIC_ACCEPTANCE['overall_precision_regression_max']),
        'overall_recall': candidate['recall'] >= base['recall'] - float(SYNTHETIC_ACCEPTANCE['overall_recall_regression_max']),
        'dense_fp': int(dense_candidate.get('fp',0)) <= int(dense_base.get('fp',0)) + int(SYNTHETIC_ACCEPTANCE['dense_fp_increase_max']),
        'local_error': _family_error(candidate,'local_multiplicity') <= _family_error(base,'local_multiplicity') + int(SYNTHETIC_ACCEPTANCE['local_error_increase_max']),
        'multi_error': _family_error(candidate,'multi_crossing') <= _family_error(base,'multi_crossing') + int(SYNTHETIC_ACCEPTANCE['multi_error_increase_max']),
        'duplicates': candidate['duplicates'] <= base['duplicates'] + int(SYNTHETIC_ACCEPTANCE['duplicate_increase_max']),
        'wrong_direction': candidate['wrong_direction'] <= base['wrong_direction'] + int(SYNTHETIC_ACCEPTANCE['wrong_direction_increase_max']),
    }
    return {'pass':all(checks.values()),'checks':checks}


def _selection_key(metrics: Mapping[str, Any]) -> tuple[float, ...]:
    compact = _compact(metrics)
    return (
        float(_family_error(compact, 'dense_crowd')),
        float(compact['fp'] + compact['fn']),
        float(compact['fp']),
        float(compact['wrong_direction']),
        float(compact['duplicates']),
        -float(compact['f1']),
    )


def _renumber(routes: torch.Tensor, *, seed: int) -> torch.Tensor:
    result = routes.clone()
    generator = torch.Generator().manual_seed(seed)
    for batch_index in range(len(result)):
        for camera_index in range(result.shape[2]):
            camera = result[batch_index, :, camera_index]
            values = torch.unique(camera[camera >= 0], sorted=True)
            if not len(values):
                continue
            permutation = torch.randperm(len(values), generator=generator)
            for index, value in enumerate(values.tolist()):
                camera[camera == int(value)] = 100_000 + int(permutation[index])
    return result


def _technical_smoke() -> dict[str, Any]:
    counts = {'multi_crossing': 2, 'continuous_stream': 0, 'local_multiplicity': 4, 'handoff_robustness': 0, 'dense_crowd': 2, 'tangential_edge_transfer': 0}
    items = _items('track-routed-routing-smoke', seed=DEBUG_SEED, scale=0.001, counts=counts)
    routed = [_routed_example_for_item(item, prove_feature_parity=True) for item in items]
    base, _meta, _sha = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(base, live.SceneCrossingDirectionalModel):
        raise TypeError('P065 directional source required')
    branch = TrackRoutedBranch(base.exit_expert).eval()
    max_epoch0 = max_renumber = max_person_permutation = max_birth_shift = 0.0
    active_renumber = active_person_permutation = runtime_branch = 0.0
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
        # Expose the new path and prove that identical track content does not
        # change solely because the route was born later in the sequence.
        branch.track_project.weight.normal_(std=0.01)
        branch.track_project.bias.normal_(std=0.01)
        runtime_model = live.SceneCrossingTrackRoutedDirectionalModel().eval()
        missing, unexpected = runtime_model.load_state_dict(base.state_dict(), strict=False)
        if unexpected or not missing:
            raise AssertionError((missing, unexpected))
        runtime_state = runtime_model.state_dict()
        branch_state = branch.state_dict()
        for name in tuple(runtime_state):
            if name.startswith(('track_temporal.', 'track_project.')):
                runtime_state[name] = branch_state[name].detach().clone()
        runtime_model.load_state_dict(runtime_state)
        for index, row in enumerate(routed):
            ex = row.example
            people = ex.people.unsqueeze(0)
            mask = ex.people_mask.unsqueeze(0)
            meta = ex.camera_meta.unsqueeze(0)
            routes = row.route_ids.unsqueeze(0)
            actual = branch(people, mask, meta, routes)[0]
            changed_routes = _renumber(routes, seed=DEBUG_SEED + 500 + index)
            changed = branch(people, mask, meta, changed_routes)[0]
            active_renumber = max(
                active_renumber, float((actual - changed).abs().max())
            )
            permutation = torch.randperm(
                live.MAX_PEOPLE,
                generator=torch.Generator().manual_seed(DEBUG_SEED + 700 + index),
            )
            permuted = branch(
                people[..., permutation, :],
                mask[..., permutation],
                meta,
                routes[..., permutation],
            )[0]
            active_person_permutation = max(
                active_person_permutation,
                float((actual - permuted).abs().max()),
            )
            runtime_exit = runtime_model(
                people, mask, meta, route_ids=routes
            )[0, :, 1, :]
            runtime_branch = max(
                runtime_branch, float((actual - runtime_exit).abs().max())
            )
        signal = torch.randn((1, 2, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_EMBED_DIM))
        early = torch.full((1, 8, len(live.CAMERA_ROLES), live.MAX_PEOPLE), -1, dtype=torch.long)
        late = early.clone()
        early[:, :2, 0, 0] = 0
        late[:, 5:7, 0, 0] = 0
        early_encoded = torch.zeros((1, 8, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_EMBED_DIM))
        late_encoded = torch.zeros_like(early_encoded)
        early_encoded[:, :2] = signal
        late_encoded[:, 5:7] = signal
        early_value = branch._temporalized(early_encoded, early)[:, :2, 0, 0]
        late_value = branch._temporalized(late_encoded, late)[:, 5:7, 0, 0]
        max_birth_shift = float((early_value - late_value).abs().max())
    return {
        'worlds': len(routed),
        'epoch0_max_abs_error_vs_p065_exit': max_epoch0,
        'route_renumber_max_abs_error': max_renumber,
        'person_permutation_max_abs_error': max_person_permutation,
        'active_route_renumber_max_abs_error': active_renumber,
        'active_person_permutation_max_abs_error': active_person_permutation,
        'runtime_branch_max_abs_error': runtime_branch,
        'track_birth_shift_max_abs_error': max_birth_shift,
        'feature_tensor_parity': True,
        'identity_policy': 'camera-local numeric track IDs are routing keys only; values never enter learned tensors and are never linked across cameras',
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    json.loads(temporary.read_text(encoding='utf-8'))
    temporary.replace(path)


def _source_hashes() -> dict[str, str]:
    return {relative: sha256_file(ROOT / relative) for relative in SOURCE_PATHS}


def _write_run_state(stage: str, **extra: Any) -> None:
    _write_json(
        RUN_STATE,
        {
            'schema_version': 1,
            'kind': 'passage_track_routed_temporal_v2_run_state',
            'date': '2026-11-05',
            'stage': stage,
            'helper_sha256': sha256_file(Path(__file__)),
            **{key: int(value) for key, value in PROTOCOL.items() if key.endswith('_seed')},
            **extra,
        },
    )


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, CHECKPOINT, CANDIDATE_FREEZE)):
        raise RuntimeError('refusing to freeze over existing V7 science artifacts')
    if not SOURCE.is_file() or not REAL_MANIFEST.is_file():
        raise FileNotFoundError('P065 source and current reviewed-real manifest are required')
    smoke = _technical_smoke()
    if smoke['epoch0_max_abs_error_vs_p065_exit'] != 0.0:
        raise RuntimeError('routed epoch-zero parity failed')
    if smoke['route_renumber_max_abs_error'] != 0.0:
        raise RuntimeError('numeric route values affect routed output')
    if smoke['person_permutation_max_abs_error'] > 2e-5:
        raise RuntimeError('routed person permutation invariance failed')
    if smoke['active_route_renumber_max_abs_error'] > 2e-5:
        raise RuntimeError('active routed residual depends on numeric route values')
    if smoke['active_person_permutation_max_abs_error'] > 2e-5:
        raise RuntimeError('active routed residual depends on person-slot order')
    if smoke['runtime_branch_max_abs_error'] > 2e-5:
        raise RuntimeError('offline routed branch differs from the V57 runtime model')
    if smoke['track_birth_shift_max_abs_error'] > 2e-5:
        raise RuntimeError('routed track birth position affects local causal trace')
    if not smoke['feature_tensor_parity']:
        raise RuntimeError('route sidecar changed production feature tensors')
    payload = {
        'schema_version': 1,
        'kind': 'passage_track_routed_temporal_v2_freeze',
        'date': '2026-11-05',
        'status': 'frozen_before_fresh_train_validation_or_dev_generation',
        'question': (
            'Can cap-8 camera-local temporal routing before anonymous exit pooling recover '
            'crowded/close exits on the corrected balanced merge/split simulator without '
            'the false-event, duplicate, or wrong-direction regressions of the prior routed residual?'
        ),
        'source_p065': {'path': str(SOURCE.relative_to(ROOT)), 'sha256': sha256_file(SOURCE)},
        'real_manifest_reserved_for_one_shot_comparison': {
            'path': str(REAL_MANIFEST.relative_to(ROOT)),
            'sha256': sha256_file(REAL_MANIFEST),
        },
        'protocol': PROTOCOL,
        'synthetic_acceptance': SYNTHETIC_ACCEPTANCE,
        'real_acceptance': REAL_ACCEPTANCE,
        'pre_freeze_routing_smoke': smoke,
        'owner_sources': _source_hashes(),
        'identity_policy': (
            'Camera-local TrackTrack IDs are equality/routing keys only. Numeric values never enter '
            'learned tensors, routes never cross cameras, and any missing-token gap resets route state.'
        ),
        'entry_contract': 'P065 entry weights, inputs, decoder and behavior remain exact.',
        'decoder_contract': 'P065 thresholds and peak prominence remain exact; no V7 threshold calibration.',
        'capacity_contract': 'Production cap-8 person admission is unchanged; cap-16 remains closed.',
        'training_contract': (
            'Dense worlds provide exit focal supervision. Dense non-positive ticks use one-sided '
            'no-increase preservation; non-dense families have focal supervision masked and full '
            'P065 source preservation. Only route temporal/project parameters are trainable.'
        ),
        'if_synthetic_fails': 'Reject before reviewed-real replay; do not tune consumed V7 seeds.',
        'if_real_fails': 'Reject the frozen candidate; do not retune from reviewed-real results.',
        'reviewed_real_used': False,
        'production_action': 'none_P065_retained',
        'helper_sha256': sha256_file(Path(__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError('freeze V7 before fresh science')
    payload = json.loads(FREEZE.read_text(encoding='utf-8'))
    if payload.get('helper_sha256') != sha256_file(Path(__file__)):
        raise RuntimeError('V7 helper changed after freeze')
    if payload.get('owner_sources') != _source_hashes():
        raise RuntimeError('Passage owner sources changed after V7 freeze')
    if payload.get('source_p065', {}).get('sha256') != sha256_file(SOURCE):
        raise RuntimeError('P065 changed after V7 freeze')
    if payload.get('real_manifest_reserved_for_one_shot_comparison', {}).get('sha256') != sha256_file(REAL_MANIFEST):
        raise RuntimeError('reviewed-real manifest changed after V7 freeze')
    return payload


def _branch_state(branch: TrackRoutedBranch) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in branch.state_dict().items()
        if name.startswith(('track_temporal.', 'track_project.'))
    }


def _save_candidate(
    base: live.SceneCrossingDirectionalModel,
    source_payload: Mapping[str, Any],
    branch_state: Mapping[str, torch.Tensor],
    *,
    selected_epoch: int,
    selection_key: Sequence[float],
) -> dict[str, Any]:
    if tuple(int(value) for value in PROTOCOL['track_dilations']) != tuple(live.TRACK_ROUTED_DILATIONS):
        raise RuntimeError('V7 protocol and production routed dilations differ')
    model = live.SceneCrossingTrackRoutedDirectionalModel().eval()
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    expected_missing = {
        'track_project.weight', 'track_project.bias',
        *{
            f'track_temporal.{index}.{suffix}'
            for index in range(len(live.TRACK_ROUTED_DILATIONS))
            for suffix in ('conv.weight', 'conv.bias', 'norm.weight', 'norm.bias')
        },
    }
    if set(missing) != expected_missing or unexpected:
        raise RuntimeError(f'unexpected P065->V57 state conversion missing={missing} unexpected={unexpected}')
    state = model.state_dict()
    for name, value in branch_state.items():
        if name not in expected_missing:
            raise RuntimeError(f'V7 branch tried to write non-routed parameter: {name}')
        state[name] = value
    model.load_state_dict(state)
    source_state = base.state_dict()
    for name, value in source_state.items():
        if not torch.equal(model.state_dict()[name].detach().cpu(), value.detach().cpu()):
            raise RuntimeError(f'V7 changed frozen P065 parameter: {name}')

    payload = deepcopy(dict(source_payload))
    payload['checkpoint_version'] = live.TRACK_ROUTED_CHECKPOINT_VERSION
    payload['state_dict'] = model.cpu().state_dict()
    architecture = dict(payload['architecture'])
    architecture.update({
        'direction_experts': 2,
        'lost_tracklet_policy': live.V46_LOST_TRACKLET_POLICY,
        'lost_tracklet_max_age_ms': live.LOST_TRACKLET_MAX_AGE_MS,
        'track_routing_policy': live.TRACK_ROUTING_POLICY,
        'track_dilations': list(live.TRACK_ROUTED_DILATIONS),
        'track_residual_position': 'exit_person_embedding_before_anonymous_pool',
    })
    payload['architecture'] = architecture
    payload['training'] = {
        'data_policy': 'synthetic_only',
        'source_model': str(SOURCE.relative_to(ROOT)),
        'source_model_sha256': sha256_file(SOURCE),
        'adaptation': {
            'kind': 'camera_local_track_routed_exit_residual_v2',
            'identity_policy': 'camera_local_equality_only_no_numeric_feature_no_cross_camera_link',
        },
        'protocol': PROTOCOL,
        'selected_epoch': int(selected_epoch),
        'selected_validation_runtime_key': [float(value) for value in selection_key],
        'decoder_selection': 'none_exact_P065',
    }
    payload['training_data_policy'] = 'synthetic_only'
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, CHECKPOINT)
    loaded, metadata, digest = live.load_scene_crossing_checkpoint(CHECKPOINT)
    if not isinstance(loaded, live.SceneCrossingTrackRoutedDirectionalModel):
        raise RuntimeError('frozen V7 checkpoint did not reload as routed directional model')
    if metadata['checkpoint_version'] != live.TRACK_ROUTED_CHECKPOINT_VERSION:
        raise RuntimeError('frozen V7 checkpoint lost its routed runtime contract')
    return {'path': str(CHECKPOINT.relative_to(ROOT)), 'sha256': digest}


def _real_acceptance(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    b = base['overall']; c = candidate['overall']
    checks = {
        'tp_gain': int(c['tp']) >= int(b['tp']) + int(REAL_ACCEPTANCE['tp_gain_min']),
        'fn_reduction': int(c['fn']) <= int(b['fn']) - int(REAL_ACCEPTANCE['fn_reduction_min']),
        'fp': int(c['fp']) <= int(b['fp']) + int(REAL_ACCEPTANCE['fp_increase_max']),
        'duplicates': int(c['duplicates']) <= int(b['duplicates']) + int(REAL_ACCEPTANCE['duplicate_increase_max']),
        'wrong_direction': int(c['wrong_direction']) <= int(b['wrong_direction']) + int(REAL_ACCEPTANCE['wrong_direction_increase_max']),
        'precision': float(c['precision_on_reviewed_event_coverage']) >= float(b['precision_on_reviewed_event_coverage']) - float(REAL_ACCEPTANCE['precision_regression_max']),
        'recall': float(c['recall']) >= float(b['recall']) + float(REAL_ACCEPTANCE['recall_gain_min']),
    }
    return {'pass': all(checks.values()), 'checks': checks}


def run() -> dict[str, Any]:
    freeze_payload = _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, CHECKPOINT, CANDIDATE_FREEZE)):
        raise RuntimeError('fresh V7 run artifacts already exist; do not reuse consumed seeds')
    base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != freeze_payload['source_p065']['sha256'] or not isinstance(base, live.SceneCrossingDirectionalModel):
        raise RuntimeError('V7 requires the frozen directional P065 source')
    source_payload = torch.load(SOURCE, map_location='cpu', weights_only=True)
    thresholds = tuple(tuple(float(v) for v in row) for row in metadata['thresholds'])
    prominence = float(metadata['architecture']['peak_prominence'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(int(PROTOCOL['model_seed'])); random.seed(int(PROTOCOL['model_seed']))
    if device.type == 'cuda': torch.cuda.manual_seed_all(int(PROTOCOL['model_seed']))
    torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
    started = time.perf_counter()

    with exclusive_heavy_job(ROOT, action='track-routed-temporal-v2'):
        _write_run_state('building_train')
        train = _build('train')
        _write_run_state('building_validation', train_worlds=len(train))
        validation = _build('validation')
        train_examples = [row.example for row in train]
        validation_examples = [row.example for row in validation]
        dense_train_examples = [example for example in train_examples if example.family == 'dense_crowd']
        positive_weights = training._event_positive_weights(dense_train_examples)[1].to(device)
        train_rows = _prepare_rows(base, train)
        validation_rows = _prepare_rows(base, validation)
        del train, validation

        branch = TrackRoutedBranch(base.exit_expert).to(device)
        trainable = [parameter for parameter in branch.parameters() if parameter.requires_grad]
        trainable_names = [name for name, parameter in branch.named_parameters() if parameter.requires_grad]
        if not trainable_names or any(not name.startswith(('track_temporal.', 'track_project.')) for name in trainable_names):
            raise AssertionError(trainable_names)

        initial_loss = _dev_loss(branch, validation_rows, positive_weights=positive_weights, device=device)
        initial_logits = _candidate_logits(branch, validation_rows, device=device)
        initial_metrics = training._evaluate_logits(
            validation_examples, initial_logits, thresholds=thresholds, peak_prominence=prominence
        )
        best_epoch = 0
        best_key = _selection_key(initial_metrics)
        best_loss = float(initial_loss['objective'])
        best_state = _branch_state(branch)
        history = [{'epoch': 0, **initial_loss, 'selection_key': list(best_key), 'runtime': _compact(initial_metrics)}]
        rng = random.Random(int(PROTOCOL['model_seed']))
        optimizer = torch.optim.AdamW(trainable, lr=float(PROTOCOL['learning_rate']), weight_decay=float(PROTOCOL['weight_decay']))
        _write_run_state('training', train_worlds=len(train_rows), validation_worlds=len(validation_rows), trainable_parameters=sum(p.numel() for p in trainable))

        for epoch in range(1, int(PROTOCOL['epochs']) + 1):
            order = list(range(len(train_rows))); rng.shuffle(order)
            branch.train(); total = 0.0; batches = 0
            for batch in _batches(train_rows, order, batch_size=int(PROTOCOL['batch_size'])):
                focal, preservation = _loss(branch, batch, positive_weights=positive_weights, device=device, weighted=True)
                loss = focal + float(PROTOCOL['source_preservation_weight']) * preservation
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('non-finite routed V7 loss')
                optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 2.0, error_if_nonfinite=True); optimizer.step()
                total += float(loss.detach()); batches += 1
            current_loss = _dev_loss(branch, validation_rows, positive_weights=positive_weights, device=device)
            candidate_logits = _candidate_logits(branch, validation_rows, device=device)
            metrics = training._evaluate_logits(
                validation_examples, candidate_logits, thresholds=thresholds, peak_prominence=prominence
            )
            key = _selection_key(metrics)
            row = {
                'epoch': epoch,
                'train_objective': total / max(1, batches),
                **current_loss,
                'selection_key': list(key),
                'runtime': _compact(metrics),
            }
            history.append(row)
            if key < best_key:
                best_epoch = epoch; best_key = key; best_loss = float(current_loss['objective']); best_state = _branch_state(branch)
            print(json.dumps({'phase': 'track_routed_v2_train', 'best_epoch': best_epoch, 'best_selection_key': list(best_key), **row}), flush=True)

        state = branch.state_dict(); state.update(best_state); branch.load_state_dict(state); branch.eval()
        _write_run_state('building_independent_dev', selected_epoch=best_epoch, selected_validation_key=list(best_key))
        independent = _build('independent_dev')
        independent_examples = [row.example for row in independent]
        independent_rows = _prepare_rows(base, independent)
        baseline_logits = [row.teacher for row in independent_rows]
        candidate_logits = _candidate_logits(branch, independent_rows, device=device)
        baseline_metrics = training._evaluate_logits(
            independent_examples, baseline_logits, thresholds=thresholds, peak_prominence=prominence
        )
        candidate_metrics = training._evaluate_logits(
            independent_examples, candidate_logits, thresholds=thresholds, peak_prominence=prominence
        )
        baseline = _compact(baseline_metrics); candidate = _compact(candidate_metrics)
        acceptance = _acceptance(baseline, candidate)
        _require_freeze()

        if not acceptance['pass']:
            result = {
                'schema_version': 1,
                'kind': 'passage_track_routed_temporal_v2_result',
                'date': '2026-11-05',
                'decision': 'reject_before_reviewed_real',
                'synthetic_only': True,
                'reviewed_real_used': False,
                'source_model_sha256': source_sha,
                'protocol': PROTOCOL,
                'routing_proof': freeze_payload['pre_freeze_routing_smoke'],
                'selected_epoch': best_epoch,
                'selected_validation_objective': best_loss,
                'selected_validation_runtime_key': list(best_key),
                'history': history,
                'independent_dev_baseline': baseline,
                'independent_dev_candidate': candidate,
                'synthetic_acceptance': acceptance,
                'population': {
                    'train_worlds': len(train_rows),
                    'validation_worlds': len(validation_rows),
                    'independent_dev_worlds': len(independent_rows),
                },
                'trainable_parameters': sum(p.numel() for p in trainable),
                'trainable_parameter_names': trainable_names,
                'production_action': 'none_P065_retained',
                'helper_sha256': sha256_file(Path(__file__)),
                'seed_disposition': 'train/validation/independent-dev/model seeds consumed; do not reuse',
                'seconds': time.perf_counter() - started,
            }
            _write_json(RESULT, result); _write_run_state('completed', decision=result['decision'])
            return result

        candidate_artifact = _save_candidate(
            base, source_payload, best_state, selected_epoch=best_epoch, selection_key=best_key
        )
        candidate_freeze = {
            'schema_version': 1,
            'kind': 'passage_track_routed_temporal_v2_candidate_freeze',
            'date': '2026-11-05',
            'status': 'frozen_before_reviewed_real_scoring',
            'candidate': candidate_artifact,
            'protocol_freeze': {'path': str(FREEZE.relative_to(ROOT)), 'sha256': sha256_file(FREEZE)},
            'real_manifest': {'path': str(REAL_MANIFEST.relative_to(ROOT)), 'sha256': sha256_file(REAL_MANIFEST)},
            'selected_epoch': best_epoch,
            'selected_validation_runtime_key': list(best_key),
            'thresholds': [list(row) for row in thresholds],
            'peak_prominence': prominence,
            'independent_dev_baseline': baseline,
            'independent_dev_candidate': candidate,
            'synthetic_acceptance': acceptance,
            'reviewed_real_used': False,
            'production_action': 'none_P065_retained',
            'helper_sha256': sha256_file(Path(__file__)),
        }
        _write_json(CANDIDATE_FREEZE, candidate_freeze)
        _require_freeze()

        from pipeline.passage.training.installed_benchmark import benchmark_installed_scene_crossing_suite
        _write_run_state('reviewed_real_baseline', candidate_sha256=candidate_artifact['sha256'])
        baseline_real = benchmark_installed_scene_crossing_suite(
            manifest_path=REAL_MANIFEST, model_path=SOURCE, max_sessions=4096
        )
        _write_run_state('reviewed_real_candidate', candidate_sha256=candidate_artifact['sha256'])
        candidate_real = benchmark_installed_scene_crossing_suite(
            manifest_path=REAL_MANIFEST, model_path=CHECKPOINT, max_sessions=4096
        )
        real_gate = _real_acceptance(baseline_real, candidate_real)
        decision = 'keep_for_fresh_review_confirmation' if real_gate['pass'] else 'reject_after_one_shot_reviewed_real'
        result = {
            'schema_version': 1,
            'kind': 'passage_track_routed_temporal_v2_result',
            'date': '2026-11-05',
            'decision': decision,
            'synthetic_only_training_and_selection': True,
            'reviewed_real_used_once_after_freeze': True,
            'candidate': candidate_artifact,
            'source_model_sha256': source_sha,
            'protocol': PROTOCOL,
            'routing_proof': freeze_payload['pre_freeze_routing_smoke'],
            'selected_epoch': best_epoch,
            'selected_validation_objective': best_loss,
            'selected_validation_runtime_key': list(best_key),
            'history': history,
            'independent_dev_baseline': baseline,
            'independent_dev_candidate': candidate,
            'synthetic_acceptance': acceptance,
            'reviewed_real_baseline': {
                'manifest': baseline_real['manifest'], 'session_count': baseline_real['session_count'],
                'aggregate_session_count': baseline_real['aggregate_session_count'],
                'overall': baseline_real['overall'], 'by_split': baseline_real['by_split'],
            },
            'reviewed_real_candidate': {
                'manifest': candidate_real['manifest'], 'session_count': candidate_real['session_count'],
                'aggregate_session_count': candidate_real['aggregate_session_count'],
                'overall': candidate_real['overall'], 'by_split': candidate_real['by_split'],
            },
            'real_acceptance': real_gate,
            'candidate_freeze_sha256': sha256_file(CANDIDATE_FREEZE),
            'production_action': 'none_P065_retained_pending_fresh_review' if real_gate['pass'] else 'none_P065_retained',
            'helper_sha256': sha256_file(Path(__file__)),
            'seed_disposition': 'train/validation/independent-dev/model seeds consumed; do not reuse',
            'seconds': time.perf_counter() - started,
        }
        _write_json(RESULT, result); _write_run_state('completed', decision=decision, candidate_sha256=candidate_artifact['sha256'])
        return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--routing-smoke', action='store_true')
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.routing_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True)); return
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True)); return
    result = run()
    print(json.dumps({
        'decision': result.get('decision'),
        'selected_epoch': result.get('selected_epoch'),
        'synthetic_acceptance': result.get('synthetic_acceptance'),
        'real_acceptance': result.get('real_acceptance'),
        'result': str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
