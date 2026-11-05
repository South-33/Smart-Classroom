"""Fresh matched information gate for cap-8 versus cap-16 routed exit counts.

Production P065 stays exact and capped at eight people. A diagnostic sidecar
reuses tokens already computed by the production feature owner for every local
track, preserves the exact top-8 prefix, and retains up to sixteen anonymous
camera-local routed hypotheses. Matched routed-count heads predict the same
0/1/2+ future-exit target. No decoder, threshold, settlement, actor ID,
cross-camera identity, or production input changes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import random
import time
import traceback
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import numpy as np
import torch
from torch.nn import functional as F

from pipeline.passage import scene_crossing as live
from pipeline.passage.experiment.track_routed_window_count import run as prior
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, initialize_cpu_worker, lower_current_process_priority
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import sha256_file, source_bindings

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/track-routed-window-count-cap16-v1-freeze-20261105.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/track-routed-window-count-cap16-v1-smoke-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/track-routed-window-count-cap16-v1-result-20261105.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/track-routed-window-count-cap16-v1-run-state-20261105.json"
CHECKPOINT = ROOT / "pipeline/passage/output/tmp/track-routed-window-count-cap16-v1-20261105.pt"

PRODUCTION_CAPACITY = int(live.MAX_PEOPLE)
EXPANDED_CAPACITY = 16
TECHNICAL_SEED = 2026122723
PROTOCOL = {
    "technical_seed": TECHNICAL_SEED,
    "train_seed": 2026122712,
    "dev_seed": 2026122713,
    "model_seed": 2026122714,
    "reserved_runtime_seed": 2026122715,
    "train_counts": dict(prior.PROTOCOL["train_counts"]),
    "dev_counts": dict(prior.PROTOCOL["dev_counts"]),
    "source_fps": list(prior.PROTOCOL["source_fps"]),
    "window_ms": float(prior.PROTOCOL["window_ms"]),
    "count_classes": int(prior.PROTOCOL["count_classes"]),
    "epochs": int(prior.PROTOCOL["epochs"]),
    "candidate_batch_size": int(prior.PROTOCOL["candidate_batch_size"]),
    "learning_rate": float(prior.PROTOCOL["learning_rate"]),
    "weight_decay": float(prior.PROTOCOL["weight_decay"]),
    "grad_clip_norm": float(prior.PROTOCOL["grad_clip_norm"]),
    "dataset_workers": int(prior.PROTOCOL["dataset_workers"]),
    "production_capacity": PRODUCTION_CAPACITY,
    "expanded_capacity": EXPANDED_CAPACITY,
}
POPULATION_GATE = {
    **dict(prior.POPULATION_GATE),
    "train_dense_tail_worlds_min": 12,
    "dev_dense_tail_worlds_min": 6,
    "fit_dense_tail_two_plus_ticks_min": 6,
    "validation_dense_tail_two_plus_ticks_min": 2,
    "dev_dense_tail_two_plus_ticks_min": 3,
}
ACCEPTANCE = {
    "overall_two_plus_auc_min": 0.90,
    "overall_two_plus_ap_min": 0.70,
    "dense_crowd_two_plus_ap_min": 0.15,
    "dense_crowd_two_plus_ap_gain_over_cap8_min": 0.05,
    "dense_crowd_two_plus_auc_regression_max": 0.01,
    "overall_two_plus_ap_regression_max": 0.02,
    "local_multiplicity_two_plus_ap_regression_max": 0.02,
    "multi_crossing_two_plus_ap_regression_max": 0.02,
    "overall_any_exit_ap_regression_max": 0.01,
}
PERMUTATION_ATOL = 2e-6


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _write_run_state(stage: str, **extra: Any) -> None:
    _write_json(RUN_STATE, {
        "schema_version": 1,
        "kind": "passage_track_routed_window_count_cap16_v1_run_state",
        "date": "2026-11-05",
        "stage": str(stage),
        "helper_sha256": sha256_file(Path(__file__)),
        "train_seed": int(PROTOCOL["train_seed"]),
        "dev_seed": int(PROTOCOL["dev_seed"]),
        "model_seed": int(PROTOCOL["model_seed"]),
        "reserved_runtime_seed": int(PROTOCOL["reserved_runtime_seed"]),
        **extra,
    })


@dataclass(slots=True)
class ExpandedRoutedExample:
    example: training.SceneCrossingExample
    expanded_people: torch.Tensor
    expanded_mask: torch.Tensor
    route_ids: torch.Tensor


class ExpandedCollector:
    """Exact production feature stream plus a 16-token non-feature sidecar."""
    settle_ms = 0.0

    def __init__(self) -> None:
        self.features = live.SceneCrossingFeatureStream(capture_endpoint_lifecycle=True)
        self.frames: list[live.SceneCrossingFrame] = []
        self.expanded_people: list[torch.Tensor] = []
        self.expanded_mask: list[torch.Tensor] = []
        self.routes: list[torch.Tensor] = []
        self.endpoint_edges: list[tuple[Any, ...]] = []
        self._pending_edges: list[Any] = []
        self._latest_expanded: dict[str, tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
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

    def _expanded_row(self, *, slot_id: str, camera_role: str, timestamp_ms: float, person_tracks: Sequence[Any], tracker_lifecycle: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        slot = str(slot_id)
        ranked = sorted(person_tracks, key=lambda track: (-float(track.confidence), -float(max(0, track.bbox[2]-track.bbox[0])*max(0, track.bbox[3]-track.bbox[1]))))[:EXPANDED_CAPACITY]
        keys: list[tuple[str, int, float | None]] = [(slot, int(track.track_id), None) for track in ranked]
        if self.features.retain_lost_tracklets and len(keys) < EXPANDED_CAPACITY:
            lost: list[tuple[float, tuple[str, int]]] = []
            for track_id in tracker_lifecycle.get("lost_track_ids") or ():
                key = (slot, int(track_id))
                if any((key[0], key[1]) == (existing[0], existing[1]) for existing in keys):
                    continue
                history = self.features._track_motion.get(key)
                if not history or key not in self.features._track_last_token:
                    continue
                age_ms = max(0.0, float(timestamp_ms) - history[-1].timestamp_ms)
                if age_ms <= self.features.lost_tracklet_max_age_ms + 1e-9:
                    lost.append((age_ms, key))
            lost.sort(key=lambda row: (row[0], row[1][1]))
            keys.extend((key[0], key[1], age_ms) for age_ms, key in lost[:EXPANDED_CAPACITY-len(keys)])
        people = np.zeros((EXPANDED_CAPACITY, live.PERSON_DIM), dtype=np.float32)
        mask = torch.zeros(EXPANDED_CAPACITY, dtype=torch.bool)
        routes = torch.full((EXPANDED_CAPACITY,), -1, dtype=torch.long)
        for index, (key_slot, track_id, lost_age_ms) in enumerate(keys):
            token = self.features._track_last_token[(key_slot, track_id)].copy()
            if lost_age_ms is not None:
                token[live.BASE_PERSON_DIM] = -1.0
                token[live.BASE_PERSON_DIM + 1] = min(2.0, float(lost_age_ms)/250.0)
            people[index] = token
            mask[index] = True
            routes[index] = self._label(camera_role, key_slot, track_id)
        return torch.from_numpy(people), mask, routes

    def observe_stream(self, *, slot_id, camera_role, timestamp_ms, frame_index, frame_size, person_tracks, tracker_lifecycle) -> None:
        del frame_index
        self._pending_edges.extend(self.features.observe_stream(slot_id=slot_id, camera_role=camera_role, timestamp_ms=timestamp_ms, frame_size=frame_size, person_tracks=person_tracks, tracker_lifecycle=tracker_lifecycle))
        people, mask, routes = self._expanded_row(slot_id=slot_id, camera_role=camera_role, timestamp_ms=timestamp_ms, person_tracks=person_tracks, tracker_lifecycle=tracker_lifecycle)
        self._latest_expanded[str(camera_role)] = (float(timestamp_ms), people, mask, routes)

    def advance(self, timestamp_ms: float) -> None:
        frame = self.features.advance(timestamp_ms)
        if frame is None:
            return
        people = torch.zeros((len(live.CAMERA_ROLES), EXPANDED_CAPACITY, live.PERSON_DIM), dtype=torch.float32)
        mask = torch.zeros((len(live.CAMERA_ROLES), EXPANDED_CAPACITY), dtype=torch.bool)
        routes = torch.full((len(live.CAMERA_ROLES), EXPANDED_CAPACITY), -1, dtype=torch.long)
        for role_index, role in enumerate(live.CAMERA_ROLES):
            latest = self.features._latest.get(role)
            expanded = self._latest_expanded.get(role)
            if latest is None or expanded is None:
                continue
            age_ms = max(0.0, float(timestamp_ms)-float(latest.timestamp_ms))
            if age_ms > live.MAX_CAMERA_AGE_MS + 1e-9:
                continue
            if abs(float(expanded[0])-float(latest.timestamp_ms)) > 1e-6:
                raise AssertionError("expanded sidecar source timestamp diverged")
            people[role_index], mask[role_index], routes[role_index] = expanded[1], expanded[2], expanded[3]
            if not torch.equal(people[role_index,:PRODUCTION_CAPACITY], frame.people[role_index]):
                raise AssertionError(f"expanded sidecar changed production people for {role}")
            if not torch.equal(mask[role_index,:PRODUCTION_CAPACITY], frame.people_mask[role_index]):
                raise AssertionError(f"expanded sidecar changed production mask for {role}")
        self.frames.append(frame)
        self.expanded_people.append(people)
        self.expanded_mask.append(mask)
        self.routes.append(routes)
        self.endpoint_edges.append(tuple(self._pending_edges))
        self._pending_edges.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


def _expanded_example_for_item(
    item: Any,
    *,
    prove_feature_parity: bool = False,
) -> ExpandedRoutedExample:
    build = training.samples_for_world(item, start_observe_seconds=1.0)
    if build.tape is None:
        raise RuntimeError("cap16 routed-count world did not retain runtime tape")
    collector = ExpandedCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("cap16 routed-count feature clock emitted no frames")
    if prove_feature_parity:
        reference = training._FeatureCollector()
        replay_runtime_tape(reference, build.tape, flush_ms=0.0)
        if len(reference.frames) != len(collector.frames):
            raise AssertionError("expanded sidecar changed feature frame count")
        for left, right in zip(reference.frames, collector.frames, strict=True):
            if not torch.equal(left.people, right.people):
                raise AssertionError("expanded sidecar changed production person tensor")
            if not torch.equal(left.people_mask, right.people_mask):
                raise AssertionError("expanded sidecar changed production person mask")
            if not torch.equal(left.camera_meta, right.camera_meta):
                raise AssertionError("expanded sidecar changed production camera metadata")
            if not torch.equal(left.lifecycle_events, right.lifecycle_events):
                raise AssertionError("expanded sidecar changed production lifecycle features")

    timestamps = torch.tensor(
        [float(frame.timestamp_ms) for frame in collector.frames],
        dtype=torch.float64,
    )
    camera_meta = torch.stack([frame.camera_meta for frame in collector.frames])
    truth = training._truth_events(item)
    labels, supervision = training._supervision_for(
        timestamps,
        camera_meta,
        truth,
        policy=training.DEFAULT_SUPERVISION_POLICY,
    )
    example = training.SceneCrossingExample(
        world_id=str(item.world.world_id),
        family=str(item.family),
        timestamps_ms=timestamps,
        people=torch.stack([frame.people for frame in collector.frames]),
        people_mask=torch.stack([frame.people_mask for frame in collector.frames]),
        camera_meta=camera_meta,
        lifecycle_events=torch.stack([
            frame.lifecycle_events
            if frame.lifecycle_events is not None
            else torch.zeros(live.LIFECYCLE_EVENT_DIM)
            for frame in collector.frames
        ]),
        endpoint_edges=tuple(collector.endpoint_edges),
        event_labels=labels,
        event_supervision_mask=supervision,
        truth_events=truth,
        observable_event_keys=frozenset(build.observable_event_keys),
    )
    return ExpandedRoutedExample(
        example=example,
        expanded_people=torch.stack(collector.expanded_people),
        expanded_mask=torch.stack(collector.expanded_mask),
        route_ids=torch.stack(collector.routes),
    )


def _items(prefix: str, *, seed: int, counts: Mapping[str, int]) -> list[Any]:
    return prior._items(
        f"cap16-{prefix}",
        seed=int(seed),
        counts=counts,
    )


def _build(prefix: str, *, train: bool) -> list[ExpandedRoutedExample]:
    counts = PROTOCOL["train_counts" if train else "dev_counts"]
    seed = int(PROTOCOL["train_seed" if train else "dev_seed"])
    items = _items(prefix, seed=seed, counts=counts)
    workers = int(PROTOCOL["dataset_workers"])
    started = time.perf_counter()
    if workers <= 1:
        rows: list[ExpandedRoutedExample] = []
        for index, item in enumerate(items, start=1):
            rows.append(_expanded_example_for_item(item))
            if index % 16 == 0 or index == len(items):
                print(json.dumps({
                    "phase": f"cap16_routed_count_{prefix}_build",
                    "completed": index,
                    "total": len(items),
                    "seconds": round(time.perf_counter() - started, 3),
                }), flush=True)
        return rows
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize_cpu_worker,
    ) as pool:
        rows = []
        for index, row in enumerate(
            pool.map(_expanded_example_for_item, items, chunksize=1),
            start=1,
        ):
            rows.append(row)
            if index % 16 == 0 or index == len(items):
                print(json.dumps({
                    "phase": f"cap16_routed_count_{prefix}_build",
                    "completed": index,
                    "total": len(items),
                    "seconds": round(time.perf_counter() - started, 3),
                }), flush=True)
        return rows


def _population(rows: Sequence[ExpandedRoutedExample]) -> dict[str, Any]:
    routed8 = [
        prior.RoutedExample(
            example=row.example,
            route_ids=row.route_ids[..., :PRODUCTION_CAPACITY],
        )
        for row in rows
    ]
    result = prior._population(routed8)
    tail_active_ticks = 0
    tail_two_plus_ticks = 0
    dense_tail_worlds = 0
    dense_tail_two_plus_ticks = 0
    for row in rows:
        tail = row.expanded_mask[..., PRODUCTION_CAPACITY:].any(dim=-1).any(dim=-1)
        targets, valid = prior._count_targets(row.example)
        relevant = tail & valid
        two_plus = targets >= 2
        tail_active_ticks += int(relevant.sum().item())
        tail_two_plus_ticks += int((relevant & two_plus).sum().item())
        if row.example.family == "dense_crowd":
            dense_tail_worlds += int(bool(tail.any().item()))
            dense_tail_two_plus_ticks += int((relevant & two_plus).sum().item())
    result.update({
        "tail_active_ticks": tail_active_ticks,
        "tail_two_plus_ticks": tail_two_plus_ticks,
        "dense_tail_worlds": dense_tail_worlds,
        "dense_tail_two_plus_ticks": dense_tail_two_plus_ticks,
    })
    return result


def _require_population(
    prefix: str,
    population: Mapping[str, Any],
) -> dict[str, bool]:
    checks = prior._require_population(prefix, population)
    extra = {
        "dense_tail_worlds": int(population["dense_tail_worlds"]),
        "dense_tail_two_plus_ticks": int(population["dense_tail_two_plus_ticks"]),
    }
    for name, value in extra.items():
        key = f"{prefix}_{name}_min"
        if key in POPULATION_GATE:
            checks[name] = value >= int(POPULATION_GATE[key])
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"cap16 routed count {prefix} population failed frozen minimums: "
            f"{failed}; population={dict(population)}"
        )
    return checks


@torch.inference_mode()
def _prepare(
    base: live.SceneCrossingDirectionalModel,
    rows: Sequence[ExpandedRoutedExample],
    *,
    device: torch.device,
    phase: str,
) -> list[prior.PreparedRow]:
    base = base.to(device).eval()
    base.requires_grad_(False)
    output: list[prior.PreparedRow] = []
    for index, row in enumerate(rows, start=1):
        ex = row.example
        production_people = ex.people.unsqueeze(0).to(device)
        production_mask = ex.people_mask.unsqueeze(0).to(device)
        meta = ex.camera_meta.unsqueeze(0).to(device)
        expanded_encoded = base.exit_expert.person(
            row.expanded_people.unsqueeze(0).to(device)
        )[0].cpu()
        hidden = base.exit_expert._forward_hidden(
            production_people,
            production_mask,
            meta,
        )[0].cpu()
        logits = base.exit_expert(
            production_people,
            production_mask,
            meta,
        )[0, :, 1, :].cpu()
        targets, valid = prior._count_targets(ex)
        output.append(prior.PreparedRow(
            world_id=ex.world_id,
            family=ex.family,
            encoded=expanded_encoded,
            mask=row.expanded_mask.cpu(),
            routes=row.route_ids.cpu(),
            hidden=hidden,
            targets=targets,
            valid=valid,
            baseline_any=torch.sigmoid(logits).max(dim=-1).values,
            baseline_two=torch.sigmoid(logits[..., 1]),
        ))
        if index % 24 == 0 or index == len(rows):
            print(json.dumps({
                "phase": f"cap16_routed_count_encode_{phase}",
                "completed": index,
                "total": len(rows),
            }), flush=True)
    return output


def _capacity_rows(
    rows: Sequence[prior.PreparedRow],
    capacity: int,
) -> list[prior.PreparedRow]:
    return [
        replace(
            row,
            encoded=row.encoded[..., :capacity, :],
            mask=row.mask[..., :capacity],
            routes=row.routes[..., :capacity],
        )
        for row in rows
    ]


def _collate(rows: Sequence[prior.PreparedRow]) -> dict[str, torch.Tensor]:
    steps = max(len(row.targets) for row in rows)
    batch = len(rows)
    capacity = int(rows[0].encoded.shape[-2])
    encoded = torch.zeros((
        batch,
        steps,
        len(live.CAMERA_ROLES),
        capacity,
        live.PERSON_EMBED_DIM,
    ))
    mask = torch.zeros(
        (batch, steps, len(live.CAMERA_ROLES), capacity),
        dtype=torch.bool,
    )
    routes = torch.full(
        (batch, steps, len(live.CAMERA_ROLES), capacity),
        -1,
        dtype=torch.long,
    )
    hidden = torch.zeros((batch, steps, live.JOINT_DIM))
    targets = torch.zeros((batch, steps), dtype=torch.long)
    valid = torch.zeros((batch, steps), dtype=torch.bool)
    for index, row in enumerate(rows):
        n = len(row.targets)
        encoded[index, :n] = row.encoded
        mask[index, :n] = row.mask
        routes[index, :n] = row.routes
        hidden[index, :n] = row.hidden
        targets[index, :n] = row.targets
        valid[index, :n] = row.valid
    return {
        "encoded": encoded,
        "mask": mask,
        "routes": routes,
        "hidden": hidden,
        "targets": targets,
        "valid": valid,
    }


def _batches(
    rows: Sequence[prior.PreparedRow],
    order: Sequence[int],
):
    size = int(PROTOCOL["candidate_batch_size"])
    for start in range(0, len(order), size):
        yield _collate([
            rows[index]
            for index in order[start:start + size]
        ])


@torch.inference_mode()
def _validation_loss(
    model: prior.RoutedCountHead,
    rows: Sequence[prior.PreparedRow],
    *,
    class_weights: torch.Tensor,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in _batches(rows, list(range(len(rows)))):
        logits = model(
            batch["encoded"].to(device),
            batch["mask"].to(device),
            batch["routes"].to(device),
            batch["hidden"].to(device),
        )
        valid = batch["valid"].to(device)
        targets = batch["targets"].to(device)
        n = int(valid.sum().item())
        loss = F.cross_entropy(
            logits[valid],
            targets[valid],
            weight=class_weights.to(device),
        )
        total += float(loss) * n
        count += n
    return total / max(1, count)


def _train_candidate(
    fit: Sequence[prior.PreparedRow],
    validation: Sequence[prior.PreparedRow],
    *,
    class_weights: torch.Tensor,
    device: torch.device,
    label: str,
) -> tuple[prior.RoutedCountHead, int, float, list[dict[str, Any]]]:
    seed = int(PROTOCOL["model_seed"])
    torch.manual_seed(seed)
    random.seed(seed)
    model = prior.RoutedCountHead().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(PROTOCOL["learning_rate"]),
        weight_decay=float(PROTOCOL["weight_decay"]),
    )
    rng = random.Random(seed)
    best_epoch = 0
    best_loss = _validation_loss(
        model,
        validation,
        class_weights=class_weights,
        device=device,
    )
    best_state = deepcopy({
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
    })
    history: list[dict[str, Any]] = [
        {"epoch": 0, "validation_loss": best_loss}
    ]
    print(json.dumps({
        "phase": f"cap16_routed_count_{label}_initial",
        "validation_loss": best_loss,
    }), flush=True)
    for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
        order = list(range(len(fit)))
        rng.shuffle(order)
        model.train()
        total = 0.0
        supervised = 0
        for batch in _batches(fit, order):
            encoded = batch["encoded"].to(device)
            mask = batch["mask"].to(device)
            routes = batch["routes"].to(device)
            hidden = batch["hidden"].to(device)
            targets = batch["targets"].to(device)
            valid = batch["valid"].to(device)
            logits = model(encoded, mask, routes, hidden)
            loss = F.cross_entropy(
                logits[valid],
                targets[valid],
                weight=class_weights.to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(PROTOCOL["grad_clip_norm"]),
                error_if_nonfinite=True,
            )
            optimizer.step()
            n = int(valid.sum().item())
            total += float(loss.detach()) * n
            supervised += n
        validation_loss = _validation_loss(
            model,
            validation,
            class_weights=class_weights,
            device=device,
        )
        row = {
            "epoch": epoch,
            "train_loss": total / max(1, supervised),
            "validation_loss": validation_loss,
        }
        history.append(row)
        print(json.dumps({
            "phase": f"cap16_routed_count_{label}_train",
            "best_epoch": best_epoch,
            **row,
        }), flush=True)
        if validation_loss < best_loss - 1e-12:
            best_epoch = epoch
            best_loss = validation_loss
            best_state = deepcopy({
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            })
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, best_loss, history


@torch.inference_mode()
def _score_candidate(
    model: prior.RoutedCountHead,
    rows: Sequence[prior.PreparedRow],
    *,
    device: torch.device,
) -> list[torch.Tensor]:
    model.eval()
    output: list[torch.Tensor] = []
    for row in rows:
        logits = model(
            row.encoded.unsqueeze(0).to(device),
            row.mask.unsqueeze(0).to(device),
            row.routes.unsqueeze(0).to(device),
            row.hidden.unsqueeze(0).to(device),
        )[0]
        output.append(torch.softmax(logits, dim=-1).cpu())
    return output


def _metric_value(
    metrics: Mapping[str, Any],
    family: str | None,
    name: str,
) -> float | None:
    row = metrics["overall"] if family is None else metrics.get("by_family", {}).get(family, {})
    value = row.get(name)
    return None if value is None else float(value)


def _accept(
    cap16: Mapping[str, Any],
    cap8: Mapping[str, Any],
) -> dict[str, Any]:
    c_overall_ap = _metric_value(cap16, None, "two_plus_ap") or 0.0
    b_overall_ap = _metric_value(cap8, None, "two_plus_ap") or 0.0
    c_overall_auc = _metric_value(cap16, None, "two_plus_auc") or 0.0
    c_dense_ap = _metric_value(cap16, "dense_crowd", "two_plus_ap") or 0.0
    b_dense_ap = _metric_value(cap8, "dense_crowd", "two_plus_ap") or 0.0
    c_dense_auc = _metric_value(cap16, "dense_crowd", "two_plus_auc") or 0.0
    b_dense_auc = _metric_value(cap8, "dense_crowd", "two_plus_auc") or 0.0
    c_local = _metric_value(cap16, "local_multiplicity", "two_plus_ap") or 0.0
    b_local = _metric_value(cap8, "local_multiplicity", "two_plus_ap") or 0.0
    c_multi = _metric_value(cap16, "multi_crossing", "two_plus_ap") or 0.0
    b_multi = _metric_value(cap8, "multi_crossing", "two_plus_ap") or 0.0
    c_any = _metric_value(cap16, None, "any_exit_ap") or 0.0
    b_any = _metric_value(cap8, None, "any_exit_ap") or 0.0
    checks = {
        "overall_two_plus_auc": c_overall_auc >= float(ACCEPTANCE["overall_two_plus_auc_min"]),
        "overall_two_plus_ap": c_overall_ap >= float(ACCEPTANCE["overall_two_plus_ap_min"]),
        "dense_crowd_two_plus_ap": c_dense_ap >= float(ACCEPTANCE["dense_crowd_two_plus_ap_min"]),
        "dense_crowd_two_plus_ap_gain": (
            c_dense_ap - b_dense_ap
            >= float(ACCEPTANCE["dense_crowd_two_plus_ap_gain_over_cap8_min"])
        ),
        "dense_crowd_two_plus_auc_nonregression": (
            c_dense_auc
            >= b_dense_auc - float(ACCEPTANCE["dense_crowd_two_plus_auc_regression_max"])
        ),
        "overall_two_plus_ap_nonregression": (
            c_overall_ap
            >= b_overall_ap - float(ACCEPTANCE["overall_two_plus_ap_regression_max"])
        ),
        "local_multiplicity_two_plus_ap_nonregression": (
            c_local
            >= b_local - float(ACCEPTANCE["local_multiplicity_two_plus_ap_regression_max"])
        ),
        "multi_crossing_two_plus_ap_nonregression": (
            c_multi
            >= b_multi - float(ACCEPTANCE["multi_crossing_two_plus_ap_regression_max"])
        ),
        "overall_any_exit_ap_nonregression": (
            c_any
            >= b_any - float(ACCEPTANCE["overall_any_exit_ap_regression_max"])
        ),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "dense_crowd_two_plus_ap_gain": c_dense_ap - b_dense_ap,
        "overall_two_plus_ap_delta": c_overall_ap - b_overall_ap,
        "local_multiplicity_two_plus_ap_delta": c_local - b_local,
        "multi_crossing_two_plus_ap_delta": c_multi - b_multi,
    }


def _technical_items() -> list[Any]:
    counts = training.DEFAULT_COUNTS.scaled(0.001)
    counts = replace(
        counts,
        multi_crossing=4,
        local_multiplicity=8,
        dense_crowd=16,
    )
    items = build_curriculum(
        split="track-routed-window-count-cap16-technical",
        counts=counts,
        base_seed=TECHNICAL_SEED,
    )
    return [
        training._apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"])
        for item in items
    ]


def _renumber_row(row: prior.PreparedRow, *, seed: int) -> prior.PreparedRow:
    routes = prior._renumber(row.routes.unsqueeze(0), seed=seed)[0]
    return replace(row, routes=routes)


def _canonical_routes(routes: torch.Tensor) -> torch.Tensor:
    """Normalize arbitrary route labels by first appearance without changing equality."""
    output = routes.clone()
    mapping: dict[int, int] = {}
    next_value = 0
    flat = output.view(-1)
    for index, raw in enumerate(flat.tolist()):
        value = int(raw)
        if value < 0:
            continue
        canonical = mapping.get(value)
        if canonical is None:
            canonical = next_value
            mapping[value] = canonical
            next_value += 1
        flat[index] = canonical
    return output


def _technical_smoke_locked() -> dict[str, Any]:
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    initial_state = prior._state_sha(base)
    items = _technical_items()
    rows = [
        _expanded_example_for_item(item, prove_feature_parity=(index == 0))
        for index, item in enumerate(items)
    ]
    tail_rows = [
        row
        for row in rows
        if bool(row.expanded_mask[..., PRODUCTION_CAPACITY:].any().item())
    ]
    if not tail_rows:
        raise RuntimeError("technical smoke did not exercise tokens 9-16")
    parity_index = next(
        index
        for index, row in enumerate(rows)
        if bool(row.expanded_mask[..., PRODUCTION_CAPACITY:].any().item())
    )
    expanded_parity = rows[parity_index]
    prior_parity = prior._routed_example_for_item(
        items[parity_index],
        prove_feature_parity=True,
    )
    if not torch.equal(expanded_parity.example.people, prior_parity.example.people):
        raise RuntimeError("cap16 sidecar changed prior cap8 production people")
    if not torch.equal(expanded_parity.example.people_mask, prior_parity.example.people_mask):
        raise RuntimeError("cap16 sidecar changed prior cap8 production mask")
    if not torch.equal(
        _canonical_routes(expanded_parity.route_ids[..., :PRODUCTION_CAPACITY]),
        _canonical_routes(prior_parity.route_ids),
    ):
        raise RuntimeError("cap16 sidecar changed prior cap8 route equality semantics")
    prior_prepared = prior._prepare(
        base,
        [prior_parity],
        device=torch.device("cpu"),
        phase="technical_control",
    )[0]
    expanded_prepared = _capacity_rows(
        _prepare(
            base,
            [expanded_parity],
            device=torch.device("cpu"),
            phase="technical_control_cap16",
        ),
        PRODUCTION_CAPACITY,
    )[0]
    for name in ("encoded", "mask", "hidden", "targets", "valid"):
        if not torch.equal(getattr(expanded_prepared, name), getattr(prior_prepared, name)):
            raise RuntimeError(f"cap16 sidecar changed prior cap8 prepared {name}")
    prepared = _prepare(
        base,
        tail_rows[:2],
        device=torch.device("cpu"),
        phase="technical",
    )
    cap16 = prepared
    cap8 = _capacity_rows(prepared, PRODUCTION_CAPACITY)
    torch.manual_seed(TECHNICAL_SEED)
    model = prior.RoutedCountHead().eval()
    with torch.inference_mode():
        control_parity_error = float((
            _score_candidate(model, [expanded_prepared], device=torch.device("cpu"))[0]
            - prior._score_candidate(model, [prior_prepared], device=torch.device("cpu"))[0]
        ).abs().max())
        left = _score_candidate(model, cap16, device=torch.device("cpu"))
        renumbered_rows = [
            _renumber_row(row, seed=TECHNICAL_SEED + index + 1)
            for index, row in enumerate(cap16)
        ]
        renumbered = _score_candidate(
            model,
            renumbered_rows,
            device=torch.device("cpu"),
        )
        renumber_error = max(
            float((a - b).abs().max())
            for a, b in zip(left, renumbered, strict=True)
        )
        row = cap16[0]
        permutation = torch.randperm(
            EXPANDED_CAPACITY,
            generator=torch.Generator().manual_seed(TECHNICAL_SEED + 100),
        )
        permuted = replace(
            row,
            encoded=row.encoded[..., permutation, :],
            mask=row.mask[..., permutation],
            routes=row.routes[..., permutation],
        )
        permutation_error = float((
            _score_candidate(model, [row], device=torch.device("cpu"))[0]
            - _score_candidate(model, [permuted], device=torch.device("cpu"))[0]
        ).abs().max())
        cap8_scores = _score_candidate(model, cap8, device=torch.device("cpu"))
        tail_effect = max(
            float((a - b).abs().max())
            for a, b in zip(left, cap8_scores, strict=True)
        )
    probe = cap16[0]
    probe_encoded = probe.encoded.detach().clone()
    probe_mask = probe.mask.detach().clone()
    probe_routes = probe.routes.detach().clone()
    probe_hidden = probe.hidden.detach().clone()
    target = probe.targets.detach().clone().unsqueeze(0)
    valid = probe.valid.detach().clone().unsqueeze(0)
    logits = model(
        probe_encoded.unsqueeze(0),
        probe_mask.unsqueeze(0),
        probe_routes.unsqueeze(0),
        probe_hidden.unsqueeze(0),
    )
    loss = F.cross_entropy(logits[valid], target[valid])
    model.zero_grad(set_to_none=True)
    loss.backward()
    gradient_l1 = sum(
        float(parameter.grad.abs().sum())
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    if renumber_error > PERMUTATION_ATOL or permutation_error > PERMUTATION_ATOL:
        raise RuntimeError("cap16 routed-count invariance smoke failed")
    if control_parity_error > PERMUTATION_ATOL:
        raise RuntimeError("cap16 sidecar does not reproduce prior cap8 routed control")
    if tail_effect <= 1e-8:
        raise RuntimeError("tokens 9-16 do not influence routed-count path")
    if gradient_l1 <= 1e-6:
        raise RuntimeError("cap16 routed-count path has no usable gradient")
    if prior._state_sha(base) != initial_state:
        raise RuntimeError("technical smoke changed frozen P065 state")
    return {
        "schema_version": 1,
        "kind": "passage_track_routed_window_count_cap16_v1_smoke",
        "date": "2026-11-05",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "worlds": len(rows),
        "tail_worlds": len(tail_rows),
        "top8_feature_parity": True,
        "prior_cap8_control_max_abs_error": control_parity_error,
        "route_renumber_max_abs_error": renumber_error,
        "person_permutation_max_abs_error": permutation_error,
        "tail_effect_max_abs": tail_effect,
        "gradient_l1": gradient_l1,
        "source_p065_sha256": source_sha,
        "source_state_sha256": initial_state,
        "helper_sha256": sha256_file(Path(__file__)),
        "policy": (
            "Technical-only smoke. Production P065 features remain exact top-8; "
            "tokens/routes 9-16 exist only in a diagnostic sidecar. Proves parity, "
            "routing-label and person-order invariance, tail sensitivity and trainability. "
            "No scientific train/dev, decoder, holdout, reviewed-real or production use."
        ),
    }


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(f"refusing to overwrite {SMOKE}")
    with exclusive_heavy_job(
        ROOT,
        action="track-routed-window-count-cap16-v1-smoke",
    ):
        result = _technical_smoke_locked()
    _write_json(SMOKE, result)
    return result


def _freeze_payload() -> dict[str, Any]:
    smoke_sha = sha256_file(SMOKE) if SMOKE.is_file() else None
    owners = source_bindings(scored_runtime_only=True)
    return {
        "schema_version": 1,
        "kind": "passage_track_routed_window_count_cap16_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_fresh_train_or_dev_generation",
        "question": (
            "Does retaining camera-local routed person hypotheses 9-16 repair "
            "the dense 2+ precision failure of the otherwise unchanged routed-count gate?"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SOURCE),
        },
        "representation": {
            "production": (
                "Exact P065 top-8 people, camera metadata, lifecycle features and "
                "hidden state remain unchanged."
            ),
            "diagnostic_sidecar": (
                "After the exact feature owner computes tokens for all observed local "
                "tracks, retain the same confidence/area-ranked sequence to 16 for "
                "routed-count input only. The first eight people/mask values must be "
                "bit-identical to production."
            ),
            "comparison": (
                "Train matched routed-count heads with identical architecture, "
                "initialization, target, split, loss and optimizer. Cap-8 sees the exact "
                "prefix; cap-16 sees the prefix plus hypotheses 9-16. Numeric tracker IDs "
                "remain equality/routing keys only and never learned values."
            ),
        },
        "target": {
            "definition": (
                "At each fully observable model tick t, classify observable physical exits "
                "in (t,t+1500ms] as 0/1/2+, excluding trailing censored ticks."
            ),
            "unchanged_from": "track-routed-window-count-v1",
        },
        "antecedents": {
            "cap16_support": (
                "Fresh structural census raised dense clean-route support from 68.3% at "
                "cap-8 to 92.7% at cap-16 without changing production features."
            ),
            "routed_count_cap8": (
                "Fresh routed-count V1 reached strong overall/local/multi 2+ ranking but "
                "dense 2+ AP 0.01538, below its frozen precision gate."
            ),
            "closed_paths": (
                "This is not another slots-9-16 overflow/tail summary, global count head, "
                "routed heatmap residual, event decoder or route-authoritative model. It "
                "is an information-only matched capacity test over separate routed hypotheses."
            ),
        },
        "selection": (
            "Generate fresh train and independent dev before fitting. Reject on frozen "
            "population/tail-overlap floors. Select both matched models only on the same "
            "train-internal split; score independent dev once with AP/AUROC and no "
            "threshold search or post-dev tuning."
        ),
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "technical_smoke": None if smoke_sha is None else {
            "path": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": smoke_sha,
        },
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": owners,
        "owner_sources_sha256": prior._canonical_sha(owners),
        "if_passes": (
            "Authorize only a separately frozen joint event objective over competing routed "
            "hypotheses. Reserved runtime seed remains unused by this information gate."
        ),
        "if_fails": (
            "Close expanded routed capacity as the explanation for dense routed-count "
            "precision. Do not tune capacity, ranking, target window, family mix, AP gates "
            "or consumed dev, and do not return to the closed overflow/heatmap paths."
        ),
    }


def _write_freeze() -> dict[str, Any]:
    if FREEZE.exists():
        raise FileExistsError(f"refusing to overwrite {FREEZE}")
    if RUN_STATE.exists() or RESULT.exists():
        raise RuntimeError("refusing to freeze after fresh science started")
    if not SMOKE.is_file():
        raise FileNotFoundError(f"technical smoke required before freeze: {SMOKE}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    payload = _freeze_payload()
    if smoke.get("helper_sha256") != payload["helper_sha256"]:
        raise RuntimeError("technical smoke does not bind current cap16 routed-count helper")
    if payload.get("technical_smoke", {}).get("sha256") != sha256_file(SMOKE):
        raise RuntimeError("technical smoke hash changed while freezing")
    _write_json(FREEZE, payload)
    if json.loads(FREEZE.read_text(encoding="utf-8")) != payload:
        raise RuntimeError("cap16 routed-count freeze round-trip mismatch")
    return payload


def _scientific_rejection(error: BaseException) -> bool:
    return isinstance(error, RuntimeError) and "population failed frozen minimums" in str(error)


def _seed_disposition(stage: str) -> dict[str, str]:
    dev_started = stage not in {"train_population"}
    model_started = stage in {"training", "independent_dev", "completed"}
    return {
        f"train_seed_{PROTOCOL['train_seed']}": "consumed_do_not_reuse",
        f"dev_seed_{PROTOCOL['dev_seed']}": (
            "consumed_do_not_reuse" if dev_started else "retired_unused_do_not_reuse"
        ),
        f"model_seed_{PROTOCOL['model_seed']}": (
            "consumed_do_not_reuse" if model_started else "retired_unused_do_not_reuse"
        ),
        f"reserved_runtime_seed_{PROTOCOL['reserved_runtime_seed']}": "retired_unused_do_not_reuse",
    }


def _failure_result(
    stage: str,
    error: BaseException,
    trace: str,
    **extra: Any,
) -> dict[str, Any]:
    decision = "reject_before_runtime" if _scientific_rejection(error) else "execution_aborted"
    payload = {
        "schema_version": 1,
        "kind": "passage_track_routed_window_count_cap16_v1_result",
        "date": "2026-11-05",
        "decision": decision,
        "failure_stage": stage,
        "error": f"{type(error).__name__}: {error}",
        "traceback": trace,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance_contract": ACCEPTANCE,
        "helper_sha256": sha256_file(Path(__file__)),
        "checkpoint": None,
        "seed_disposition": _seed_disposition(stage),
        **extra,
    }
    _write_json(RESULT, payload)
    return payload


def _run() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing frozen protocol: {FREEZE}")
    if RESULT.exists() or RUN_STATE.exists():
        raise FileExistsError("refusing to reuse cap16 routed-count fresh science state")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in (
        "protocol",
        "population_gate",
        "acceptance",
        "helper_sha256",
        "technical_smoke",
        "owner_sources",
        "owner_sources_sha256",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"cap16 routed-count freeze mismatch: {key}")
    base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(base, live.SceneCrossingDirectionalModel):
        raise TypeError("P065 directional source required")
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after cap16 routed-count freeze")
    initial_state = prior._state_sha(base)
    owners = source_bindings(scored_runtime_only=True)
    if owners != freeze["owner_sources"]:
        raise RuntimeError("Passage scored sources changed after cap16 routed-count freeze")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    random.seed(int(PROTOCOL["model_seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

    stage = "preflight"
    science_started = False
    train_population = fit_population = validation_population = dev_population = None
    try:
        with exclusive_heavy_job(ROOT, action="track-routed-window-count-cap16-v1"):
            science_started = True
            stage = "train_population"
            _write_run_state("train_generation_started")
            train_raw = _build("train", train=True)
            train_population = _population(train_raw)
            train_checks = _require_population("train", train_population)
            fit_raw, validation_raw = prior._split_train(train_raw)
            fit_population = _population(fit_raw)
            validation_population = _population(validation_raw)
            fit_checks = _require_population("fit", fit_population)
            validation_checks = _require_population("validation", validation_population)
            _write_run_state(
                "train_population_complete",
                worlds=len(train_raw),
                dense_tail_worlds=int(train_population["dense_tail_worlds"]),
            )

            stage = "dev_population"
            _write_run_state("dev_generation_started")
            dev_raw = _build("dev", train=False)
            dev_population = _population(dev_raw)
            dev_checks = _require_population("dev", dev_population)
            _write_run_state(
                "dev_population_complete",
                worlds=len(dev_raw),
                dense_tail_worlds=int(dev_population["dense_tail_worlds"]),
            )
            if source_bindings(scored_runtime_only=True) != freeze["owner_sources"]:
                raise RuntimeError("Passage scored sources changed during cap16 routed-count generation")

            stage = "encoding"
            _write_run_state("encoding_started")
            fit16 = _prepare(base, fit_raw, device=device, phase="fit")
            validation16 = _prepare(base, validation_raw, device=device, phase="validation")
            dev16 = _prepare(base, dev_raw, device=device, phase="dev")
            if prior._state_sha(base) != initial_state:
                raise RuntimeError("frozen P065 state changed during cap16 routed-count preparation")
            fit8 = _capacity_rows(fit16, PRODUCTION_CAPACITY)
            validation8 = _capacity_rows(validation16, PRODUCTION_CAPACITY)
            dev8 = _capacity_rows(dev16, PRODUCTION_CAPACITY)
            class_weights, fit_class_counts = prior._class_weights(fit8)

            stage = "training"
            _write_run_state("training_started")
            cap8_model, cap8_epoch, cap8_loss, cap8_history = _train_candidate(
                fit8,
                validation8,
                class_weights=class_weights,
                device=device,
                label="cap8",
            )
            cap16_model, cap16_epoch, cap16_loss, cap16_history = _train_candidate(
                fit16,
                validation16,
                class_weights=class_weights,
                device=device,
                label="cap16",
            )

            stage = "independent_dev"
            _write_run_state(
                "independent_dev_started",
                cap8_epoch=cap8_epoch,
                cap16_epoch=cap16_epoch,
            )
            p065_metrics = prior._metric_summary(dev8, prior._score_p065(dev8))
            cap8_metrics = prior._metric_summary(
                dev8,
                _score_candidate(cap8_model, dev8, device=device),
            )
            cap16_metrics = prior._metric_summary(
                dev16,
                _score_candidate(cap16_model, dev16, device=device),
            )
            acceptance = _accept(cap16_metrics, cap8_metrics)
            checkpoint = None
            if acceptance["pass"]:
                CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "schema_version": 1,
                    "kind": "passage_track_routed_window_count_cap16_v1_checkpoint",
                    "cap8_state": cap8_model.state_dict(),
                    "cap16_state": cap16_model.state_dict(),
                    "source_p065_sha256": source_sha,
                    "helper_sha256": sha256_file(Path(__file__)),
                    "protocol": PROTOCOL,
                    "selected_cap8_epoch": cap8_epoch,
                    "selected_cap16_epoch": cap16_epoch,
                }, CHECKPOINT)
                checkpoint = {
                    "path": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha256_file(CHECKPOINT),
                }
    except Exception as error:
        if not science_started:
            raise
        trace = traceback.format_exc()
        decision = "reject_before_runtime" if _scientific_rejection(error) else "execution_aborted"
        _write_run_state(
            decision,
            failure_stage=stage,
            error=f"{type(error).__name__}: {error}",
            traceback=trace,
        )
        return _failure_result(
            stage,
            error,
            trace,
            train_population=train_population,
            fit_population=fit_population,
            validation_population=validation_population,
            dev_population=dev_population,
        )

    decision = (
        "eligible_for_fresh_joint_routed_event_objective"
        if acceptance["pass"]
        else "reject_before_runtime"
    )
    result = {
        "schema_version": 1,
        "kind": "passage_track_routed_window_count_cap16_v1_result",
        "date": "2026-11-05",
        "decision": decision,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_p065_sha256": source_sha,
        "source_state_sha256": initial_state,
        "thresholds_unchanged": metadata["thresholds"],
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "population_checks": {
            "train": train_checks,
            "fit": fit_checks,
            "validation": validation_checks,
            "dev": dev_checks,
        },
        "train_population": train_population,
        "fit_population": fit_population,
        "validation_population": validation_population,
        "dev_population": dev_population,
        "fit_class_counts": fit_class_counts,
        "class_weights": [float(value) for value in class_weights.tolist()],
        "selected_cap8_epoch": cap8_epoch,
        "selected_cap8_validation_loss": cap8_loss,
        "selected_cap16_epoch": cap16_epoch,
        "selected_cap16_validation_loss": cap16_loss,
        "cap8_history": cap8_history,
        "cap16_history": cap16_history,
        "p065_dev": p065_metrics,
        "cap8_dev": cap8_metrics,
        "cap16_dev": cap16_metrics,
        "acceptance": acceptance,
        "checkpoint": checkpoint,
        "helper_sha256": sha256_file(Path(__file__)),
        "seed_disposition": _seed_disposition("completed") | {
            f"reserved_runtime_seed_{PROTOCOL['reserved_runtime_seed']}": (
                "reserved_only_if_information_gate_passes"
                if acceptance["pass"]
                else "retired_unused_do_not_reuse"
            )
        },
        "policy": (
            "Fresh synthetic matched information gate only. Production P065 remains "
            "exact cap-8. Cap-16 people/routes exist only in the count sidecar; no Passage "
            "event logits, decoder, settlement, threshold, reviewed-real evidence or "
            "production artifact changed."
        ),
    }
    _write_json(RESULT, result)
    _write_run_state(
        "completed",
        decision=decision,
        cap8_epoch=cap8_epoch,
        cap16_epoch=cap16_epoch,
    )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    parser.add_argument("--write-freeze", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.technical_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.write_freeze:
        print(json.dumps(_write_freeze(), indent=2, sort_keys=True))
        return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(json.dumps({
        "decision": result.get("decision"),
        "failure_stage": result.get("failure_stage"),
        "acceptance": result.get("acceptance"),
        "train_population": result.get("train_population"),
        "dev_population": result.get("dev_population"),
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
