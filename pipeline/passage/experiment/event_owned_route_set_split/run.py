"""Synthetic-only delayed event-owned route-set split information gate.

The probe makes one bounded split/no-split decision for an already-settled P065
exit at the previously studied anchor+1500 ms causal deadline. P065 primary
ownership stays exact and the probe cannot create a free-standing event.

Each recent anonymous inside route receives a causal route-phase score. The
event head sees only frozen P065 event context plus the two strongest phase
scores, so the learned question is one versus multiple recent crossing
contributors rather than route identity or raw route count. Synthetic actor
identity is scorer-only supervision after runtime-visible histories/events are
built. Numeric tracker IDs remain camera-local routing keys only.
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
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/event-owned-route-set-split-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/event-owned-route-set-split-result-20261104.json"

DEBUG_SEED = 2026113490
TECHNICAL_SEED = 2026113491
PROTOCOL = {
    "train_seed": 2026113401, "dev_seed": 2026113402, "model_seed": 2026113403,
    "train_scale": 0.001, "dev_scale": 0.001,
    "train_counts": {"multi_crossing": 64, "continuous_stream": 24, "local_multiplicity": 128, "handoff_robustness": 16, "dense_crowd": 64, "tangential_edge_transfer": 24},
    "dev_counts": {"multi_crossing": 32, "continuous_stream": 12, "local_multiplicity": 64, "handoff_robustness": 8, "dense_crowd": 40, "tangential_edge_transfer": 16},
    "source_fps": (15.0, 20.0, 30.0), "multiplicity_window_ms": 1500.0, "split_wait_ms": 1500.0, "route_cache_ms": 3000.0,
    "track_dilations": (1, 2, 4, 8), "route_hidden_dim": 64, "epochs": 10, "batch_size": 24,
    "learning_rate": 3e-4, "weight_decay": 1e-4, "validation_modulus": 5, "phase_aux_weight": 0.25,
    "min_train_positive_events": 12, "min_dev_positive_events": 6, "min_positive_route_coverage": 0.80,
    "dataset_workers": 2,
}
ACCEPTANCE = {
    "overall_ap_min": 0.80, "overall_auc_min": 0.95,
    "fixed_boundary_dev_fp_max": 0, "fixed_boundary_dev_tp_min": 3,
    "close_family_dev_tp_min": 2, "dense_crowd_dev_fp_max": 0,
    "failure": "Reject before runtime splitting. Do not retune these dev seeds or the fixed 0.5 boundary.",
}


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
    route_actor_ids: dict[int, frozenset[str]]

@dataclass(slots=True)
class CachedRoute:
    track: torch.Tensor
    meta: torch.Tensor
    aux_label: int | None

@dataclass(slots=True)
class EventCandidate:
    world_id: str
    family: str
    routes: tuple[CachedRoute, ...]
    event_context: torch.Tensor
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
        raise RuntimeError("route-cache world did not retain runtime tape")
    collector = RoutedCollector(); replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("route-cache feature clock emitted no frames")
    route_actor: dict[int, set[str]] = defaultdict(set)
    for sample in build.samples:
        if sample.camera_role != "inside": continue
        matches = [route for (role, _slot, track_id), route in collector.route_labels.items() if role == "inside" and int(track_id) == int(sample.local_track_id)]
        if len(matches) == 1: route_actor[int(matches[0])].add(str(sample.actor_id))
    return RoutedWorld(
        world_id=str(item.world.world_id), family=str(item.family),
        people=torch.stack([f.people for f in collector.frames]), people_mask=torch.stack([f.people_mask for f in collector.frames]),
        camera_meta=torch.stack([f.camera_meta for f in collector.frames]),
        timestamps_ms=torch.tensor([float(f.timestamp_ms) for f in collector.frames], dtype=torch.float64),
        endpoint_edges=tuple(collector.endpoint_edges), truth_events=training._truth_events(item), observable_event_keys=frozenset(build.observable_event_keys),
        routes=torch.stack(collector.routes), route_actor_ids={r: frozenset(a) for r,a in route_actor.items()},
    )


def _items(split: str, *, seed: int, scale: float, counts: Mapping[str, int]):
    resolved = training.DEFAULT_COUNTS.scaled(float(scale))
    resolved = replace(resolved, **{key: int(value) for key, value in counts.items()})
    items = build_curriculum(split=split, counts=resolved, base_seed=int(seed))
    return [training._apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"]) for item in items]


def _build(prefix: str) -> list[RoutedWorld]:
    items = _items(
        split=f"event-owned-route-set-split-{prefix}",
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
def _prepare_candidates(base: live.SceneCrossingDirectionalModel, worlds: Sequence[RoutedWorld], *, device: torch.device, thresholds: tuple[tuple[float,float],...], peak_prominence: float) -> tuple[list[EventCandidate], dict[str,Any]]:
    base=base.to(device).eval(); inside_index=live.CAMERA_ROLES.index("inside"); output=[]
    total_exit_events=matched_exit_events=residual_exit_truth=assigned_extra_truth=0
    positive_events=positive_complete=incomplete_decisions=represented_extra_truth=total_extra_truth=0; set_sizes=[]
    for world in worlds:
        people=world.people.unsqueeze(0).to(device); mask=world.people_mask.unsqueeze(0).to(device); meta=world.camera_meta.unsqueeze(0).to(device)
        encoded=base.exit_expert.person(people)[0].cpu(); hidden=base.exit_expert._forward_hidden(people,mask,meta)[0].cpu(); logits=base(people,mask,meta)[0].cpu()
        labels,supervision=training._supervision_for(world.timestamps_ms,world.camera_meta,world.truth_events,policy=training.DEFAULT_SUPERVISION_POLICY)
        example=training.SceneCrossingExample(world_id=world.world_id,family=world.family,timestamps_ms=world.timestamps_ms,people=world.people,people_mask=world.people_mask,camera_meta=world.camera_meta,event_labels=labels,event_supervision_mask=supervision,truth_events=world.truth_events,observable_event_keys=world.observable_event_keys,endpoint_edges=world.endpoint_edges)
        events=tuple(e for e in training._events_for_logits(example,logits,thresholds=thresholds,peak_prominence=peak_prominence) if e.direction=="exit")
        exit_truth=tuple(t for t in world.truth_events if t.direction=="exit" and t.key in world.observable_event_keys)
        pairs,matched_event_indices,matched_truth_indices=_match_events_to_truth(events,exit_truth,event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS)
        matched_by_event={ei:exit_truth[ti] for ei,ti in pairs}; residual=[t for i,t in enumerate(exit_truth) if i not in matched_truth_indices]
        extra_by_event=_assign_extra_truth(tuple(matched_by_event.items()),residual)
        total_exit_events+=len(events); matched_exit_events+=len(matched_by_event); residual_exit_truth+=len(residual); assigned_extra_truth+=sum(len(v) for v in extra_by_event.values())
        last_timestamp=float(world.timestamps_ms[-1])
        for event_index,event in enumerate(events):
            evidence=tuple(float(v) for v in event.evidence_timestamps_ms)
            if not evidence: continue
            anchor=0.5*(min(evidence)+max(evidence)); decision=max(float(event.emitted_at_ms),anchor+float(PROTOCOL["split_wait_ms"]))
            if decision>last_timestamp+1e-9: incomplete_decisions+=1; continue
            eligible=(world.timestamps_ms<=decision+1e-9).nonzero(as_tuple=False).flatten()
            if not len(eligible): continue
            context_index=int(eligible[-1]); window_start=decision-float(PROTOCOL["route_cache_ms"])
            time_indices=((world.timestamps_ms>=window_start-1e-9)&(world.timestamps_ms<=decision+1e-9)).nonzero(as_tuple=False).flatten()
            route_ids=set()
            for t in time_indices.tolist(): route_ids.update(int(v) for v in world.routes[int(t),inside_index].tolist() if int(v)>=0)
            extras=[truth for truth in extra_by_event.get(event_index,[]) if float(truth.timestamp_ms)<=decision+1e-9]
            extra_actors={str(t.actor_id) for t in extras}; label=int(bool(extras)); routes=[]; represented=set()
            phase_start=anchor-float(PROTOCOL["multiplicity_window_ms"])
            phase_end=min(decision,anchor+float(PROTOCOL["multiplicity_window_ms"]))
            recent_exit_actors={
                str(truth.actor_id) for truth in exit_truth
                if phase_start-1e-9<=float(truth.timestamp_ms)<=phase_end+1e-9
            }
            for route in sorted(route_ids):
                coords=(world.routes[:,inside_index]==int(route)).nonzero(as_tuple=False)
                coords=coords[(world.timestamps_ms[coords[:,0]]>=window_start-1e-9)&(world.timestamps_ms[coords[:,0]]<=decision+1e-9)]
                segment=_last_contiguous_segment(coords)
                if not len(segment): continue
                first_ms=float(world.timestamps_ms[int(segment[0,0])]); last_ms=float(world.timestamps_ms[int(segment[-1,0])])
                track=torch.stack([encoded[int(t),inside_index,int(person)] for t,person in segment.tolist()])
                actors=world.route_actor_ids.get(int(route),frozenset()); aux=None
                if len(actors)==1:
                    actor=next(iter(actors)); aux=int(actor in recent_exit_actors)
                    if actor in extra_actors: represented.add(actor)
                rmeta=torch.tensor([(last_ms-anchor)/float(PROTOCOL["route_cache_ms"]),(decision-last_ms)/float(PROTOCOL["route_cache_ms"]),max(0.0,last_ms-first_ms)/float(PROTOCOL["route_cache_ms"])],dtype=torch.float32)
                routes.append(CachedRoute(track=track,meta=rmeta,aux_label=aux))
            complete=bool(extra_actors) and extra_actors.issubset(represented)
            # If a positive event is not fully represented in the causal cache,
            # its route-level target is incomplete. Keep the event-level label
            # for coverage/evaluation but do not teach the auxiliary scorer that
            # every visible route is a negative.
            if label and not complete:
                for cached in routes:
                    cached.aux_label=None
            if label:
                positive_events+=1; total_extra_truth+=len(extra_actors); represented_extra_truth+=len(extra_actors&represented); positive_complete+=int(complete)
            set_sizes.append(len(routes)); probs=torch.sigmoid(logits[context_index,1])
            event_context=torch.cat((hidden[context_index],probs,torch.tensor([(float(event.emitted_at_ms)-anchor)/live.EVENT_SUPPORT_MAX_DELAY_MS,(decision-anchor)/float(PROTOCOL["multiplicity_window_ms"]),min(2.0,len(evidence)/2.0)],dtype=hidden.dtype)))
            output.append(EventCandidate(world_id=world.world_id,family=world.family,routes=tuple(routes),event_context=event_context,baseline_score=float(probs[1]),label=label,assigned_extra_count=len(extras),relevant_extra_represented=complete,p065_truth_matched=event_index in matched_event_indices))
    ordered=sorted(set_sizes)
    def q(f): return 0 if not ordered else int(ordered[min(len(ordered)-1,int(round(f*(len(ordered)-1))))])
    return output,{"p065_exit_events":int(total_exit_events),"p065_truth_matched_exit_events":int(matched_exit_events),"residual_exit_truth_events":int(residual_exit_truth),"assigned_close_extra_truth_events":int(assigned_extra_truth),"positive_split_events":int(positive_events),"positive_split_events_with_complete_extra_routes":int(positive_complete),"positive_route_coverage":positive_complete/positive_events if positive_events else 0.0,"extra_truth_route_coverage":represented_extra_truth/total_extra_truth if total_extra_truth else 0.0,"incomplete_split_decisions":int(incomplete_decisions),"candidate_set_size":{"min":min(ordered) if ordered else 0,"median":q(0.5),"p95":q(0.95),"max":max(ordered) if ordered else 0}}

class EventOwnedRouteSetHead(nn.Module):
    EVENT_CONTEXT_DIM=live.JOINT_DIM+len(live.EVENT_LANES)+3
    def __init__(self):
        super().__init__(); self.track_temporal=nn.ModuleList(live.CausalConvBlock(live.PERSON_EMBED_DIM,d) for d in PROTOCOL["track_dilations"]); h=int(PROTOCOL["route_hidden_dim"]); self.route_encoder=nn.Sequential(nn.Linear(live.PERSON_EMBED_DIM+3+self.EVENT_CONTEXT_DIM,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU()); self.phase_head=nn.Linear(h,1); self.event_head=nn.Sequential(nn.Linear(self.EVENT_CONTEXT_DIM+2,h),nn.ReLU(),nn.Linear(h,1))
    def _track_state(self,track):
        value=track.transpose(0,1).unsqueeze(0)
        for block in self.track_temporal: value=block(value)
        return value[0,:,-1]
    def phase_logits(self,candidate,device):
        if not candidate.routes: return torch.empty((0,),dtype=candidate.event_context.dtype,device=device)
        context=candidate.event_context.to(device)
        values=[]
        for route in candidate.routes:
            encoded=self.route_encoder(torch.cat((self._track_state(route.track.to(device)),route.meta.to(device),context)))
            values.append(self.phase_head(encoded).squeeze(-1))
        return torch.stack(values)
    def forward_one(self,candidate,device):
        logits=self.phase_logits(candidate,device)
        if len(logits):
            top=torch.topk(logits,k=min(2,len(logits))).values
            top1=top[0]; top2=top[1] if len(top)>1 else top1.new_tensor(-20.0)
        else:
            top1=candidate.event_context.new_tensor(-20.0).to(device); top2=candidate.event_context.new_tensor(-20.0).to(device)
        return self.event_head(torch.cat((candidate.event_context.to(device),torch.stack((top1,top2))))).squeeze(-1)
    def forward_batch(self,candidates,device): return torch.stack([self.forward_one(c,device) for c in candidates])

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


def _losses(
    head: EventOwnedRouteSetHead,
    batch: Sequence[EventCandidate],
    device: torch.device,
    *,
    event_pos_weight: float,
) -> tuple[torch.Tensor, float, float]:
    logits=head.forward_batch(batch,device)
    labels=torch.tensor([row.label for row in batch],dtype=torch.float32,device=device)
    event_loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels,pos_weight=torch.tensor(event_pos_weight,dtype=torch.float32,device=device))
    # One event is one statistical unit. Normalize route supervision inside
    # each event before averaging events so a dense crowd with many cached
    # routes cannot outweigh a sparse close pair merely by cardinality.
    route_event_losses=[]
    for row in batch:
        local=head.phase_logits(row,device)
        supervised=[(logit,float(route.aux_label)) for route,logit in zip(row.routes,local,strict=True) if route.aux_label is not None]
        if not supervised:
            continue
        local_logits=torch.stack([value for value,_label in supervised])
        local_labels=torch.tensor([label for _value,label in supervised],dtype=torch.float32,device=device)
        positives=int(local_labels.sum().item()); negatives=len(supervised)-positives
        local_pos_weight=float(negatives/positives) if positives>0 and negatives>0 else 1.0
        route_event_losses.append(torch.nn.functional.binary_cross_entropy_with_logits(
            local_logits,local_labels,
            pos_weight=torch.tensor(local_pos_weight,dtype=torch.float32,device=device),
        ))
    route_loss=torch.stack(route_event_losses).mean() if route_event_losses else event_loss*0.0
    total=event_loss+float(PROTOCOL["phase_aux_weight"])*route_loss
    return total,float(event_loss.detach()),float(route_loss.detach())


def _train(candidates: Sequence[EventCandidate], *, device: torch.device):
    fit,validation=_split_train(candidates); fit=[row for row in fit if row.routes]
    positives=sum(row.label for row in fit); negatives=len(fit)-positives
    if positives<2 or negatives<2: raise RuntimeError(f"insufficient route-cache event train population: {positives=} {negatives=}")
    aux_labels=[route.aux_label for row in fit for route in row.routes if route.aux_label is not None]
    aux_pos=sum(int(v==1) for v in aux_labels); aux_neg=sum(int(v==0) for v in aux_labels)
    if aux_pos<2 or aux_neg<2: raise RuntimeError(f"insufficient route auxiliary population: {aux_pos=} {aux_neg=}")
    event_pos_weight=float(negatives/positives)
    torch.manual_seed(int(PROTOCOL["model_seed"])); random.seed(int(PROTOCOL["model_seed"]))
    if device.type=="cuda": torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
    head=EventOwnedRouteSetHead().to(device); optimizer=torch.optim.AdamW(head.parameters(),lr=float(PROTOCOL["learning_rate"]),weight_decay=float(PROTOCOL["weight_decay"]))
    history=[]; best_epoch=0; best_loss=float("inf"); best_state=deepcopy(head.state_dict()); rng=random.Random(int(PROTOCOL["model_seed"]))
    for epoch in range(1,int(PROTOCOL["epochs"])+1):
        order=list(range(len(fit))); rng.shuffle(order); head.train(); total=event_total=route_total=0.0; batches=0
        for start in range(0,len(order),int(PROTOCOL["batch_size"])):
            batch=[fit[i] for i in order[start:start+int(PROTOCOL["batch_size"])]]
            loss,event_loss,route_loss=_losses(head,batch,device,event_pos_weight=event_pos_weight)
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(),2.0); optimizer.step()
            total+=float(loss.detach()); event_total+=event_loss; route_total+=route_loss; batches+=1
        head.eval()
        with torch.inference_mode():
            val_loss,val_event,val_route=_losses(head,validation,device,event_pos_weight=event_pos_weight)
        row={"epoch":epoch,"train_loss":total/max(1,batches),"train_event_loss":event_total/max(1,batches),"train_route_loss":route_total/max(1,batches),"validation_loss":float(val_loss),"validation_event_loss":val_event,"validation_route_loss":val_route}
        history.append(row); print(json.dumps({"phase":"event_owned_route_set_split_train",**row}),flush=True)
        if float(val_loss)<best_loss-1e-12: best_loss=float(val_loss); best_epoch=epoch; best_state=deepcopy(head.state_dict())
    head.load_state_dict(best_state); head.eval()
    with torch.inference_mode(): validation_scores=torch.sigmoid(head.forward_batch(validation,device)).cpu()
    return head,best_epoch,history,_metrics(validation,validation_scores,0.5),event_pos_weight


@torch.inference_mode()
def _scores(head: EventOwnedRouteSetHead, candidates: Sequence[EventCandidate], device: torch.device) -> torch.Tensor:
    head.eval(); return torch.sigmoid(head.forward_batch(candidates,device)).cpu()


def _accept(candidate: Mapping[str,Any]) -> dict[str,Any]:
    overall=candidate["overall"]; local=candidate["by_family"].get("local_multiplicity",{}); multi=candidate["by_family"].get("multi_crossing",{}); dense=candidate["by_family"].get("dense_crowd",{})
    close_positives=int(local.get("positives",0))+int(multi.get("positives",0)); close_required=min(int(ACCEPTANCE["close_family_dev_tp_min"]),close_positives)
    checks={
        "overall_ap":(overall.get("ap") or 0.0)>=ACCEPTANCE["overall_ap_min"],
        "overall_auc":(overall.get("auc") or 0.0)>=ACCEPTANCE["overall_auc_min"],
        "fixed_boundary_dev_fp":int(overall.get("fp",10**9))<=ACCEPTANCE["fixed_boundary_dev_fp_max"],
        "fixed_boundary_dev_tp":int(overall.get("tp",0))>=ACCEPTANCE["fixed_boundary_dev_tp_min"],
        "close_family_dev_tp":int(local.get("tp",0))+int(multi.get("tp",0))>=close_required,
        "dense_crowd_dev_fp":int(dense.get("fp",0))<=ACCEPTANCE["dense_crowd_dev_fp_max"],
    }
    return {"pass":all(checks.values()),"checks":checks,"required_close_recoveries":close_required}


def _candidate_summary(candidates: Sequence[EventCandidate]) -> dict[str,Any]:
    families=defaultdict(lambda:{"events":0,"positives":0,"false_p065_events":0,"routes":0,"aux_positive_routes":0})
    for row in candidates:
        f=families[row.family]; f["events"]+=1; f["positives"]+=int(row.label); f["false_p065_events"]+=int(not row.p065_truth_matched); f["routes"]+=len(row.routes); f["aux_positive_routes"]+=sum(int(r.aux_label==1) for r in row.routes)
    return {"events":len(candidates),"positives":sum(row.label for row in candidates),"false_p065_events":sum(int(not row.p065_truth_matched) for row in candidates),"routes":sum(len(row.routes) for row in candidates),"aux_positive_routes":sum(int(r.aux_label==1) for row in candidates for r in row.routes),"by_family":dict(sorted(families.items()))}


def _canonical_sha(value: Mapping[str,Any]) -> str:
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def _freeze_payload(debug_census: Mapping[str,Any] | None=None, routing_smoke: Mapping[str,Any] | None=None) -> dict[str,Any]:
    owners=source_bindings(scored_runtime_only=True)
    payload={
        "schema_version":1,"kind":"passage_event_owned_route_set_split_freeze","date":"2026-11-04","status":"frozen_before_fresh_synthetic_train_or_dev_generation",
        "question":"At the established anchor+1500 ms causal split deadline, can the two strongest anonymous recent-route phase contributors distinguish one P065-owned crossing from a collapsed close pair precisely enough to justify a fresh runtime split model?",
        "production_baseline":{"changed":False,"path":str(SOURCE.relative_to(ROOT)),"sha256":sha256_file(SOURCE)},
        "representation":{
            "event_owner":"Only an already-settled frozen-P065 exit is scored; the probe cannot create a free-standing event cluster.",
            "route_cache":"All inside camera-local routes represented at least once in the 3000 ms ending at the causal split decision. Each route uses only frozen P065 per-person embeddings observed in that interval plus last-seen age, anchor offset and represented span.",
            "competition":"One shared route encoder scores recent crossing phase. The event head sees frozen P065 event context plus only the two strongest phase logits, so it learns one versus multiple contributors without route identity or raw route count. One existing P065 event can authorize at most one split.",
            "aux_supervision":"After runtime tensors and the frozen P065 event exist, scorer-only synthetic actor ownership labels an unambiguous route positive when that actor has an observable exit in the bounded phase window around the owned event. Ambiguous routes receive no phase label.",
            "routing_policy":"Numeric local tracker IDs only group an ephemeral camera-local route. Renumbering IDs cannot change learned tensors and no route is linked across cameras.",
        },
        "distinction":{
            "no_delay_3290":"The same bounded top-two contract at the existing P065 emission time had only 4/6 complete positive events (66.7% route coverage), below the retained 80% gate. That deadline is rejected rather than rescued.",
            "route_cache_2701":"The prior bounded max-route ownership gate had adequate delayed route coverage but only 50% extra-route top-1 accuracy and 18 FP. This experiment changes the representation to top-two recent crossing contributors rather than selecting one route.",
            "route_hazard_3101":"Continuous time-local routed hazard improved 252/25/62 to 257/28/57 and reduced dense FP, but duplicates rose 12 to 16. This experiment keeps the useful phase question but removes continuous heatmap modification.",
            "continuous_overflow_2201":"Continuous route scores doubled duplicates. This gate makes exactly one decision per existing P065 event.",
        },
        "selection":{
            "epoch":"Minimum combined event BCE plus per-event-normalized route-phase auxiliary BCE on a deterministic train-world internal validation split.",
            "boundary":"Fixed probability 0.5 / logit 0 from class-balanced event BCE. No validation or dev threshold search.",
            "dev":"One-way information gate only. A pass authorizes a separately frozen runtime split experiment with new seeds.",
        },
        "protocol":json.loads(json.dumps(PROTOCOL)),"acceptance":ACCEPTANCE,
        "fresh_selection_seeds":{"train":PROTOCOL["train_seed"],"dev":PROTOCOL["dev_seed"],"model":PROTOCOL["model_seed"],"status":"unconsumed_at_freeze"},
        "data_policy":{"synthetic_only":True,"reviewed_real_used":False,"no_rescue_tuning_after_failed_dev":True},
        "helper_sha256":sha256_file(Path(__file__)),"owner_sources":owners,"owner_sources_sha256":_canonical_sha(owners),
    }
    if debug_census is not None: payload["pre_freeze_debug_census"]=dict(debug_census)
    if routing_smoke is not None: payload["pre_freeze_routing_smoke"]=dict(routing_smoke)
    return payload


def _require_population(candidates: Sequence[EventCandidate], summary: Mapping[str,Any], *, split: str) -> None:
    positives=sum(row.label for row in candidates); minimum=int(PROTOCOL[f"min_{split}_positive_events"])
    if positives<minimum: raise RuntimeError(f"{split} event-owned population has {positives} positives; frozen minimum is {minimum}")
    coverage=float(summary.get("positive_route_coverage",0.0))
    if coverage+1e-12<float(PROTOCOL["min_positive_route_coverage"]): raise RuntimeError(f"{split} positive route coverage {coverage:.3f} is below frozen minimum {PROTOCOL['min_positive_route_coverage']:.3f}")


def _debug_census() -> dict[str,Any]:
    counts={"multi_crossing":24,"continuous_stream":8,"local_multiplicity":48,"handoff_robustness":4,"dense_crowd":24,"tangential_edge_transfer":8}
    items=_items("event-owned-route-set-split-debug",seed=DEBUG_SEED,scale=0.001,counts=counts); worlds=[_routed_world_for_item(item) for item in items]
    base,metadata,_sha=live.load_scene_crossing_checkpoint(SOURCE); thresholds=tuple(tuple(float(v) for v in row) for row in metadata["thresholds"]); prominence=float(metadata["architecture"]["peak_prominence"])
    candidates,summary=_prepare_candidates(base,worlds,device=torch.device("cpu"),thresholds=thresholds,peak_prominence=prominence)
    cardinality=torch.tensor([float(len(row.routes)) for row in candidates]); cardinality_metrics=_metrics(candidates,cardinality)
    return {"debug_seed":DEBUG_SEED,"worlds":len(worlds),"counts":counts,**_candidate_summary(candidates),"population":summary,"raw_cardinality":cardinality_metrics,"policy":"Population/causality smoke only. Debug seed is never used for epoch, class weight, threshold or acceptance selection."}


def _renumber_world(world: RoutedWorld) -> RoutedWorld:
    values=sorted(int(v) for v in torch.unique(world.routes[world.routes>=0]).tolist()); mapping={value:1009+i*37 for i,value in enumerate(values)}; routes=world.routes.clone()
    for old,new in mapping.items(): routes[world.routes==old]=new
    return replace(world,routes=routes,route_actor_ids={mapping.get(route,route):actors for route,actors in world.route_actor_ids.items()})


def _routing_smoke() -> dict[str,Any]:
    counts={"multi_crossing":3,"continuous_stream":1,"local_multiplicity":6,"handoff_robustness":1,"dense_crowd":4,"tangential_edge_transfer":2}
    items=_items("event-owned-route-set-split-routing-smoke",seed=TECHNICAL_SEED,scale=0.001,counts=counts); worlds=[_routed_world_for_item(item) for item in items]
    base,metadata,_sha=live.load_scene_crossing_checkpoint(SOURCE); thresholds=tuple(tuple(float(v) for v in row) for row in metadata["thresholds"]); prominence=float(metadata["architecture"]["peak_prominence"])
    original,_=_prepare_candidates(base,worlds,device=torch.device("cpu"),thresholds=thresholds,peak_prominence=prominence); renumbered,_=_prepare_candidates(base,[_renumber_world(w) for w in worlds],device=torch.device("cpu"),thresholds=thresholds,peak_prominence=prominence)
    if len(original)!=len(renumbered): raise AssertionError("route renumbering changed event count")
    max_error=0.0
    for left,right in zip(original,renumbered,strict=True):
        if len(left.routes)!=len(right.routes) or left.label!=right.label: raise AssertionError("route renumbering changed candidate membership/truth")
        max_error=max(max_error,float((left.event_context-right.event_context).abs().max()))
        for lr,rr in zip(left.routes,right.routes,strict=True):
            if lr.aux_label!=rr.aux_label: raise AssertionError("route renumbering changed auxiliary truth")
            max_error=max(max_error,float((lr.meta-rr.meta).abs().max()),float((lr.track-rr.track).abs().max()))
    multi=next((row for row in original if len(row.routes)>=2),None)
    if multi is None: raise RuntimeError("technical population produced no multi-route event")
    torch.manual_seed(2026113499); head=EventOwnedRouteSetHead().eval()
    with torch.inference_mode():
        left=head.forward_one(multi,torch.device("cpu")); right=head.forward_one(replace(multi,routes=tuple(reversed(multi.routes))),torch.device("cpu"))
    return {"technical_seed":TECHNICAL_SEED,"worlds":len(worlds),"events":len(original),"route_renumber_feature_max_abs_error":max_error,"candidate_order_score_max_abs_error":float((left-right).abs()),"identity_policy":"Numeric local route values are equality/routing keys only; renumbering changes no learned tensor and top-two route-phase aggregation is permutation invariant."}


def _population_rejection(*, stage: str, error: Exception, source_sha: str, population: Mapping[str,Any] | None=None) -> dict[str,Any]:
    trained=stage!="frozen_train_population_gate"
    result={"schema_version":1,"kind":"passage_event_owned_route_set_split_population_rejection","date":"2026-11-04","decision":"reject_before_runtime_split","failure_stage":stage,"failure":{"type":type(error).__name__,"message":str(error)},"synthetic_only":True,"reviewed_real_used":False,"production_action":"none_P065_retained","source_model_sha256":source_sha,"protocol":PROTOCOL,"acceptance":ACCEPTANCE,"selection_state":{"classifier_training_started":trained,"epoch_selected":trained,"fixed_boundary":0.5,"independent_dev_scored":False,"runtime_split_built":False},"seed_disposition":{"train_seed_2026113401":"consumed_do_not_reuse","dev_seed_2026113402":"not_generated_if_train_gate_failed_otherwise_consumed_do_not_reuse","model_seed_2026113403":"consumed_if_training_started_otherwise_retired_with_failed_protocol_do_not_reuse"},"helper_sha256":sha256_file(Path(__file__))}
    if population is not None: result["population"]=population
    RESULT.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8"); return result


def _run() -> dict[str,Any]:
    if not FREEZE.is_file(): raise FileNotFoundError(f"missing frozen protocol: {FREEZE}")
    freeze=json.loads(FREEZE.read_text(encoding="utf-8")); expected=_freeze_payload()
    for key in ("protocol","acceptance","helper_sha256","owner_sources","owner_sources_sha256"):
        if freeze.get(key)!=expected.get(key): raise RuntimeError(f"event-owned route-set freeze mismatch: {key}")
    if RESULT.exists(): raise FileExistsError(f"refusing to overwrite {RESULT}")
    base,metadata,source_sha=live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha!=freeze["production_baseline"]["sha256"]: raise RuntimeError("P065 changed after event-owned freeze")
    thresholds=tuple(tuple(float(v) for v in row) for row in metadata["thresholds"]); prominence=float(metadata["architecture"]["peak_prominence"]); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True); torch.set_num_threads(1)
    with exclusive_heavy_job(ROOT,action="event-owned-route-set-split"):
        train_worlds=_build("train")
        if source_bindings(scored_runtime_only=True)!=freeze["owner_sources"]: raise RuntimeError("Passage scored sources changed during train build")
        train_candidates,train_population=_prepare_candidates(base,train_worlds,device=device,thresholds=thresholds,peak_prominence=prominence)
        try: _require_population(train_candidates,train_population,split="train")
        except RuntimeError as exc: return _population_rejection(stage="frozen_train_population_gate",error=exc,source_sha=source_sha,population=train_population)
        # Select all learned state only from train worlds and their deterministic
        # internal validation split before independent development is generated.
        head,epoch,history,validation_metrics,event_pos_weight=_train(train_candidates,device=device)
        dev_worlds=_build("dev")
        if source_bindings(scored_runtime_only=True)!=freeze["owner_sources"]: raise RuntimeError("Passage scored sources changed during dev build")
        dev_candidates,dev_population=_prepare_candidates(base,dev_worlds,device=device,thresholds=thresholds,peak_prominence=prominence)
        try: _require_population(dev_candidates,dev_population,split="dev")
        except RuntimeError as exc: return _population_rejection(stage="frozen_dev_population_gate",error=exc,source_sha=source_sha,population=dev_population)
        dev_scores=_scores(head,dev_candidates,device); baseline_scores=torch.tensor([row.baseline_score for row in dev_candidates]); candidate_metrics=_metrics(dev_candidates,dev_scores,0.5); baseline_metrics=_metrics(dev_candidates,baseline_scores); acceptance=_accept(candidate_metrics)
    result={"schema_version":1,"kind":"passage_event_owned_route_set_split_result","date":"2026-11-04","decision":"eligible_for_fresh_runtime_split_experiment" if acceptance["pass"] else "reject_before_runtime_split","synthetic_only":True,"reviewed_real_used":False,"production_action":"none_P065_retained","source_model_sha256":source_sha,"protocol":PROTOCOL,"train_summary":_candidate_summary(train_candidates),"dev_summary":_candidate_summary(dev_candidates),"train_population":train_population,"dev_population":dev_population,"event_pos_weight":event_pos_weight,"selected_epoch":epoch,"history":history,"fixed_probability_boundary":0.5,"validation_metrics":validation_metrics,"baseline_dev":baseline_metrics,"candidate_dev":candidate_metrics,"acceptance":acceptance,"helper_sha256":sha256_file(Path(__file__)),"policy":"Synthetic-only information gate. One top-two route-phase set decision per already-settled P065 exit at the established delayed causal deadline. P065 primary is unchanged; no free-standing event emission, cross-camera identity, threshold tuning, or reviewed-real replay."}
    RESULT.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n",encoding="utf-8"); return result


def main(argv: Sequence[str] | None=None) -> None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--debug-census",action="store_true"); parser.add_argument("--routing-smoke",action="store_true"); parser.add_argument("--freeze-payload",action="store_true"); args=parser.parse_args(argv); lower_current_process_priority()
    if args.debug_census: print(json.dumps(_debug_census(),indent=2,sort_keys=True)); return
    if args.routing_smoke: print(json.dumps(_routing_smoke(),indent=2,sort_keys=True)); return
    if args.freeze_payload: print(json.dumps(_freeze_payload(),indent=2,sort_keys=True)); return
    result=_run(); print(json.dumps({"decision":result.get("decision"),"selected_epoch":result.get("selected_epoch"),"boundary":result.get("fixed_probability_boundary"),"acceptance":result.get("acceptance"),"candidate":result.get("candidate_dev"),"failure":result.get("failure"),"result":str(RESULT)},indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
