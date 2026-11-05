"""Fresh synthetic information gate for camera-local routed exit-count state.

This does not change Passage runtime or production. It asks whether preserving
camera-local track continuity before anonymous pooling adds enough information
beyond frozen P065 scene hidden state to predict 0/1/2+ observable exits in the
next fixed 1.5 s window. Numeric tracker IDs are routing keys only: their values
never enter learned tensors and routes are never linked across cameras.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment
configure_development_environment()

import torch
from torch import nn
from torch.nn import functional as F

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    initialize_cpu_worker,
    lower_current_process_priority,
)
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import sha256_file, source_bindings

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/track-routed-window-count-v1-freeze-20261105.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/track-routed-window-count-v1-smoke-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/track-routed-window-count-v1-result-20261105.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/track-routed-window-count-v1-run-state-20261105.json"
CHECKPOINT = ROOT / "pipeline/passage/output/tmp/track-routed-window-count-v1-20261105.pt"

TECHNICAL_SEED = 2026122222
PROTOCOL = {
    "technical_seed": TECHNICAL_SEED,
    "train_seed": 2026122212,
    "dev_seed": 2026122213,
    "model_seed": 2026122214,
    "reserved_runtime_seed": 2026122215,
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
    "source_fps": [15.0, 20.0, 30.0],
    "window_ms": 1500.0,
    "count_classes": 3,
    "track_dilations": [1, 2, 4, 8],
    "route_set_slots": 2,
    "route_hidden": 96,
    "head_hidden": 64,
    "epochs": 8,
    "candidate_batch_size": 4,
    "control_batch_size": 4096,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "grad_clip_norm": 2.0,
    "validation_modulus": 5,
    "dataset_workers": 2,
}
POPULATION_GATE = {
    "train_worlds_min": 300,
    "dev_worlds_min": 160,
    "fit_two_plus_ticks_min": 80,
    "validation_two_plus_ticks_min": 15,
    "dev_two_plus_ticks_min": 40,
    "dev_local_multiplicity_two_plus_ticks_min": 12,
    "dev_multi_crossing_two_plus_ticks_min": 12,
    "dev_dense_crowd_two_plus_ticks_min": 4,
}
ACCEPTANCE = {
    "overall_two_plus_auc_min": 0.90,
    "overall_two_plus_ap_min": 0.70,
    "overall_two_plus_ap_gain_over_control_min": 0.10,
    "local_multiplicity_two_plus_ap_min": 0.70,
    "local_multiplicity_two_plus_ap_gain_min": 0.08,
    "dense_crowd_two_plus_ap_min": 0.15,
    "dense_crowd_two_plus_ap_gain_min": 0.05,
    "multi_crossing_two_plus_ap_regression_max": 0.02,
    "overall_any_exit_ap_regression_max": 0.01,
}
PERMUTATION_ATOL = 2e-6


def _canonical_sha(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _state_sha(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\r\n", encoding="utf-8")
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _write_run_state(stage: str, **extra: Any) -> None:
    _write_json(RUN_STATE, {
        "schema_version": 1,
        "kind": "passage_track_routed_window_count_v1_run_state",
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
class RoutedExample:
    example: training.SceneCrossingExample
    route_ids: torch.Tensor  # [T,C,P]; arbitrary per-example labels, -1 means no token


class RoutedCollector:
    """Production feature stream plus a non-feature camera-local routing sidecar."""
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

    def _route_row(self, *, slot_id: str, camera_role: str, timestamp_ms: float,
                   person_tracks: Sequence[Any], tracker_lifecycle: Mapping[str, Any]) -> torch.Tensor:
        ranked = sorted(
            person_tracks,
            key=lambda track: (
                -float(track.confidence),
                -float(max(0, track.bbox[2] - track.bbox[0]) * max(0, track.bbox[3] - track.bbox[1])),
            ),
        )[:live.MAX_PEOPLE]
        keys: list[tuple[str, int]] = [(str(slot_id), int(track.track_id)) for track in ranked]
        if self.features.retain_lost_tracklets and len(keys) < live.MAX_PEOPLE:
            lost_candidates: list[tuple[float, tuple[str, int]]] = []
            for track_id in tracker_lifecycle.get("lost_track_ids") or ():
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

    def observe_stream(self, *, slot_id, camera_role, timestamp_ms, frame_index,
                       frame_size, person_tracks, tracker_lifecycle) -> None:
        del frame_index
        self._pending_edges.extend(self.features.observe_stream(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            frame_size=frame_size,
            person_tracks=person_tracks,
            tracker_lifecycle=tracker_lifecycle,
        ))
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
                raise AssertionError("routing sidecar is not aligned to feature source timestamp")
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


def _routed_example_for_item(item: Any, *, prove_feature_parity: bool = False) -> RoutedExample:
    build = training.samples_for_world(item, start_observe_seconds=1.0)
    if build.tape is None:
        raise RuntimeError("routed count world did not retain runtime tape")
    collector = RoutedCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("routed count feature clock emitted no frames")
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
        world_id=str(item.world.world_id),
        family=str(item.family),
        timestamps_ms=timestamps,
        people=people,
        people_mask=people_mask,
        camera_meta=camera_meta,
        lifecycle_events=lifecycle_events,
        endpoint_edges=tuple(collector.endpoint_edges),
        event_labels=labels,
        event_supervision_mask=supervision,
        truth_events=truth,
        observable_event_keys=frozenset(build.observable_event_keys),
    )
    return RoutedExample(example=example, route_ids=torch.stack(collector.routes))


def _items(prefix: str, *, seed: int, counts: Mapping[str, int]) -> list[Any]:
    resolved = CurriculumCounts(
        ordinary=0,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
        multi_crossing=int(counts["multi_crossing"]),
        continuous_stream=int(counts["continuous_stream"]),
        local_multiplicity=int(counts["local_multiplicity"]),
        handoff_robustness=int(counts["handoff_robustness"]),
        dense_crowd=int(counts["dense_crowd"]),
        tangential_edge_transfer=int(counts["tangential_edge_transfer"]),
    )
    items = build_curriculum(split=f"track-routed-window-count-{prefix}", counts=resolved, base_seed=int(seed))
    return [training._apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"]) for item in items]


def _build(prefix: str, *, train: bool) -> list[RoutedExample]:
    counts = PROTOCOL["train_counts" if train else "dev_counts"]
    seed = int(PROTOCOL["train_seed" if train else "dev_seed"])
    items = _items(prefix, seed=seed, counts=counts)
    workers = int(PROTOCOL["dataset_workers"])
    started = time.perf_counter()
    if workers <= 1:
        rows = []
        for index, item in enumerate(items, start=1):
            rows.append(_routed_example_for_item(item))
            if index % 16 == 0 or index == len(items):
                print(json.dumps({"phase": f"routed_count_{prefix}_build", "completed": index, "total": len(items), "seconds": round(time.perf_counter()-started, 3)}), flush=True)
        return rows
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_cpu_worker) as pool:
        rows = []
        for index, row in enumerate(pool.map(_routed_example_for_item, items, chunksize=1), start=1):
            rows.append(row)
            if index % 16 == 0 or index == len(items):
                print(json.dumps({"phase": f"routed_count_{prefix}_build", "completed": index, "total": len(items), "seconds": round(time.perf_counter()-started, 3)}), flush=True)
        return rows


def _count_targets(example: training.SceneCrossingExample) -> tuple[torch.Tensor, torch.Tensor]:
    exit_times = sorted(
        float(truth.timestamp_ms)
        for truth in example.truth_events
        if truth.direction == "exit" and truth.key in example.observable_event_keys
    )
    window = float(PROTOCOL["window_ms"])
    last = float(example.timestamps_ms[-1])
    targets: list[int] = []
    valid: list[bool] = []
    for value in example.timestamps_ms.tolist():
        timestamp = float(value)
        end = timestamp + window
        targets.append(min(2, sum(timestamp - 1e-9 < exit_ms <= end + 1e-9 for exit_ms in exit_times)))
        valid.append(end <= last + 1e-9)
    return torch.tensor(targets, dtype=torch.long), torch.tensor(valid, dtype=torch.bool)


@dataclass(slots=True)
class PreparedRow:
    world_id: str
    family: str
    encoded: torch.Tensor
    mask: torch.Tensor
    routes: torch.Tensor
    hidden: torch.Tensor
    targets: torch.Tensor
    valid: torch.Tensor
    baseline_any: torch.Tensor
    baseline_two: torch.Tensor


@torch.inference_mode()
def _prepare(base: live.SceneCrossingDirectionalModel, rows: Sequence[RoutedExample], *, device: torch.device, phase: str) -> list[PreparedRow]:
    base = base.to(device).eval()
    base.requires_grad_(False)
    output: list[PreparedRow] = []
    for index, row in enumerate(rows, start=1):
        ex = row.example
        people = ex.people.unsqueeze(0).to(device)
        mask = ex.people_mask.unsqueeze(0).to(device)
        meta = ex.camera_meta.unsqueeze(0).to(device)
        encoded = base.exit_expert.person(people)[0].cpu()
        hidden = base.exit_expert._forward_hidden(people, mask, meta)[0].cpu()
        logits = base.exit_expert(people, mask, meta)[0, :, 1, :].cpu()
        targets, valid = _count_targets(ex)
        output.append(PreparedRow(
            world_id=ex.world_id,
            family=ex.family,
            encoded=encoded,
            mask=ex.people_mask.cpu(),
            routes=row.route_ids.cpu(),
            hidden=hidden,
            targets=targets,
            valid=valid,
            baseline_any=torch.sigmoid(logits).max(dim=-1).values,
            baseline_two=torch.sigmoid(logits[..., 1]),
        ))
        if index % 24 == 0 or index == len(rows):
            print(json.dumps({"phase": f"routed_count_encode_{phase}", "completed": index, "total": len(rows)}), flush=True)
    return output


class CountHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(live.JOINT_DIM, int(PROTOCOL["head_hidden"])),
            nn.ReLU(),
            nn.Linear(int(PROTOCOL["head_hidden"]), int(PROTOCOL["count_classes"])),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.net(hidden)


class RoutedCountHead(nn.Module):
    """Causal per-route state, anonymous camera-local pooling, then count readout."""
    def __init__(self) -> None:
        super().__init__()
        dim = live.PERSON_EMBED_DIM
        self.track_temporal = nn.ModuleList(
            live.CausalConvBlock(dim, int(dilation)) for dilation in PROTOCOL["track_dilations"]
        )
        self.route_set = live.AnonymousSetPool(dim=dim, slots=int(PROTOCOL["route_set_slots"]))
        per_camera = dim * (3 + int(PROTOCOL["route_set_slots"]))
        self.route_joint = nn.Sequential(
            nn.Linear(per_camera * len(live.CAMERA_ROLES), int(PROTOCOL["route_hidden"])),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(live.JOINT_DIM + int(PROTOCOL["route_hidden"]), int(PROTOCOL["head_hidden"])),
            nn.ReLU(),
            nn.Linear(int(PROTOCOL["head_hidden"]), int(PROTOCOL["count_classes"])),
        )

    def _temporal_states(self, encoded: torch.Tensor, routes: torch.Tensor) -> torch.Tensor:
        output = torch.zeros_like(encoded)
        for batch_index in range(encoded.shape[0]):
            route = routes[batch_index]
            for route_value in torch.unique(route[route >= 0], sorted=True).tolist():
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
                    for row_index, (t, c, p) in enumerate(segment.tolist()):
                        output[batch_index, int(t), int(c), int(p)] = states[row_index]
        return output

    def forward(self, encoded: torch.Tensor, mask: torch.Tensor, routes: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        states = self._temporal_states(encoded, routes)
        expanded = mask.unsqueeze(-1)
        masked = states * expanded
        count = mask.sum(dim=-1, keepdim=True).clamp(min=1).to(states.dtype)
        summed = masked.sum(dim=-2)
        mean = summed / count
        maximum = states.masked_fill(~expanded, -1e4).max(dim=-2).values
        maximum = torch.where(mask.any(dim=-1, keepdim=True), maximum, torch.zeros_like(maximum))
        slots = self.route_set(states, mask).flatten(start_dim=-2)
        camera = torch.cat((summed, mean, maximum, slots), dim=-1)
        route_hidden = self.route_joint(camera.flatten(start_dim=-2))
        return self.head(torch.cat((hidden, route_hidden), dim=-1))


def _split_train(rows: Sequence[RoutedExample]) -> tuple[list[RoutedExample], list[RoutedExample]]:
    validation_worlds = {
        row.example.world_id
        for row in rows
        if int(hashlib.sha256(row.example.world_id.encode()).hexdigest()[:8], 16)
        % int(PROTOCOL["validation_modulus"]) == 0
    }
    if not validation_worlds:
        validation_worlds.add(sorted(row.example.world_id for row in rows)[0])
    fit = [row for row in rows if row.example.world_id not in validation_worlds]
    validation = [row for row in rows if row.example.world_id in validation_worlds]
    if not fit or not validation:
        raise RuntimeError("routed count fit/validation split is empty")
    return fit, validation


def _population(rows: Sequence[RoutedExample]) -> dict[str, Any]:
    by_family: dict[str, dict[str, int]] = defaultdict(lambda: {"worlds": 0, "ticks": 0, "any_exit_ticks": 0, "two_plus_ticks": 0})
    total = {"worlds": len(rows), "ticks": 0, "any_exit_ticks": 0, "two_plus_ticks": 0}
    for row in rows:
        targets, valid = _count_targets(row.example)
        values = targets[valid]
        family = by_family[row.example.family]
        family["worlds"] += 1
        family["ticks"] += int(len(values))
        family["any_exit_ticks"] += int((values >= 1).sum().item())
        family["two_plus_ticks"] += int((values >= 2).sum().item())
        total["ticks"] += int(len(values))
        total["any_exit_ticks"] += int((values >= 1).sum().item())
        total["two_plus_ticks"] += int((values >= 2).sum().item())
    return {**total, "by_family": {key: dict(value) for key, value in sorted(by_family.items())}}


def _require_population(prefix: str, population: Mapping[str, Any]) -> dict[str, bool]:
    values = {
        "worlds": int(population["worlds"]),
        "two_plus_ticks": int(population["two_plus_ticks"]),
        "local_multiplicity_two_plus_ticks": int(population.get("by_family", {}).get("local_multiplicity", {}).get("two_plus_ticks", 0)),
        "multi_crossing_two_plus_ticks": int(population.get("by_family", {}).get("multi_crossing", {}).get("two_plus_ticks", 0)),
        "dense_crowd_two_plus_ticks": int(population.get("by_family", {}).get("dense_crowd", {}).get("two_plus_ticks", 0)),
    }
    checks: dict[str, bool] = {}
    for name, value in values.items():
        key = f"{prefix}_{name}_min"
        if key in POPULATION_GATE:
            checks[name] = int(value) >= int(POPULATION_GATE[key])
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"routed count {prefix} population failed frozen minimums: {failed}; population={dict(population)}")
    return checks


def _collate(rows: Sequence[PreparedRow]) -> dict[str, torch.Tensor]:
    steps = max(len(row.targets) for row in rows)
    batch = len(rows)
    encoded = torch.zeros((batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE, live.PERSON_EMBED_DIM))
    mask = torch.zeros((batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE), dtype=torch.bool)
    routes = torch.full((batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE), -1, dtype=torch.long)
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
    return {"encoded": encoded, "mask": mask, "routes": routes, "hidden": hidden, "targets": targets, "valid": valid}


def _batches(rows: Sequence[PreparedRow], order: Sequence[int], *, batch_size: int):
    for start in range(0, len(order), batch_size):
        yield _collate([rows[index] for index in order[start : start + batch_size]])


def _class_weights(rows: Sequence[PreparedRow]) -> tuple[torch.Tensor, list[int]]:
    values = torch.cat([row.targets[row.valid] for row in rows])
    counts = torch.bincount(values, minlength=int(PROTOCOL["count_classes"])).to(torch.float64)
    if bool((counts == 0).any()):
        raise RuntimeError(f"routed count fit class missing: {counts.tolist()}")
    weights = torch.sqrt(counts.sum() / counts)
    weights /= weights.mean()
    return weights.to(torch.float32), [int(value) for value in counts.tolist()]


def _flat_hidden(rows: Sequence[PreparedRow]) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.cat([row.hidden[row.valid] for row in rows]),
        torch.cat([row.targets[row.valid] for row in rows]),
    )


def _train_control(fit: Sequence[PreparedRow], validation: Sequence[PreparedRow], *, class_weights: torch.Tensor, device: torch.device) -> tuple[CountHead, int, float, list[dict[str, Any]]]:
    seed = int(PROTOCOL["model_seed"])
    torch.manual_seed(seed)
    control = CountHead().to(device)
    optimizer = torch.optim.AdamW(control.parameters(), lr=float(PROTOCOL["learning_rate"]), weight_decay=float(PROTOCOL["weight_decay"]))
    fit_hidden, fit_targets = _flat_hidden(fit)
    val_hidden, val_targets = _flat_hidden(validation)
    generator = torch.Generator().manual_seed(seed)
    best_epoch = 0
    best_loss = float("inf")
    best_state = deepcopy(control.state_dict())
    history: list[dict[str, Any]] = []
    for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
        control.train()
        order = torch.randperm(len(fit_targets), generator=generator)
        total = 0.0
        batches = 0
        for start in range(0, len(order), int(PROTOCOL["control_batch_size"])):
            index = order[start : start + int(PROTOCOL["control_batch_size"])]
            logits = control(fit_hidden[index].to(device))
            loss = F.cross_entropy(logits, fit_targets[index].to(device), weight=class_weights.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(control.parameters(), float(PROTOCOL["grad_clip_norm"]), error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())
            batches += 1
        control.eval()
        with torch.inference_mode():
            validation_loss = float(F.cross_entropy(control(val_hidden.to(device)), val_targets.to(device), weight=class_weights.to(device)))
        row = {"epoch": epoch, "train_loss": total / max(1, batches), "validation_loss": validation_loss}
        history.append(row)
        print(json.dumps({"phase": "routed_count_control_train", **row}), flush=True)
        if validation_loss < best_loss - 1e-12:
            best_epoch = epoch
            best_loss = validation_loss
            best_state = deepcopy({key: value.detach().cpu() for key, value in control.state_dict().items()})
    control.load_state_dict(best_state)
    return control.eval(), best_epoch, best_loss, history


@torch.inference_mode()
def _candidate_validation_loss(model: RoutedCountHead, rows: Sequence[PreparedRow], *, class_weights: torch.Tensor, device: torch.device) -> float:
    model.eval()
    total = 0.0
    count = 0
    for batch in _batches(rows, list(range(len(rows))), batch_size=int(PROTOCOL["candidate_batch_size"])):
        encoded = batch["encoded"].to(device)
        mask = batch["mask"].to(device)
        routes = batch["routes"].to(device)
        hidden = batch["hidden"].to(device)
        targets = batch["targets"].to(device)
        valid = batch["valid"].to(device)
        logits = model(encoded, mask, routes, hidden)
        n = int(valid.sum().item())
        loss = F.cross_entropy(logits[valid], targets[valid], weight=class_weights.to(device))
        total += float(loss) * n
        count += n
    return total / max(1, count)


def _train_candidate(fit: Sequence[PreparedRow], validation: Sequence[PreparedRow], *, class_weights: torch.Tensor, device: torch.device) -> tuple[RoutedCountHead, int, float, list[dict[str, Any]]]:
    seed = int(PROTOCOL["model_seed"])
    torch.manual_seed(seed)
    random.seed(seed)
    model = RoutedCountHead().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(PROTOCOL["learning_rate"]), weight_decay=float(PROTOCOL["weight_decay"]))
    rng = random.Random(seed)
    best_epoch = 0
    best_loss = _candidate_validation_loss(model, validation, class_weights=class_weights, device=device)
    best_state = deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
    history: list[dict[str, Any]] = [{"epoch": 0, "validation_loss": best_loss}]
    print(json.dumps({"phase": "routed_count_candidate_initial", "validation_loss": best_loss}), flush=True)
    for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
        order = list(range(len(fit)))
        rng.shuffle(order)
        model.train()
        total = 0.0
        supervised = 0
        for batch in _batches(fit, order, batch_size=int(PROTOCOL["candidate_batch_size"])):
            encoded = batch["encoded"].to(device)
            mask = batch["mask"].to(device)
            routes = batch["routes"].to(device)
            hidden = batch["hidden"].to(device)
            targets = batch["targets"].to(device)
            valid = batch["valid"].to(device)
            logits = model(encoded, mask, routes, hidden)
            loss = F.cross_entropy(logits[valid], targets[valid], weight=class_weights.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(PROTOCOL["grad_clip_norm"]), error_if_nonfinite=True)
            optimizer.step()
            n = int(valid.sum().item())
            total += float(loss.detach()) * n
            supervised += n
        validation_loss = _candidate_validation_loss(model, validation, class_weights=class_weights, device=device)
        row = {"epoch": epoch, "train_loss": total / max(1, supervised), "validation_loss": validation_loss}
        history.append(row)
        print(json.dumps({"phase": "routed_count_candidate_train", "best_epoch": best_epoch, **row}), flush=True)
        if validation_loss < best_loss - 1e-12:
            best_epoch = epoch
            best_loss = validation_loss
            best_state = deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, best_loss, history


def _auc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    labels = labels.bool()
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return None
    order = torch.argsort(scores, descending=False, stable=True)
    sorted_scores = scores[order]
    sorted_labels = labels[order].to(torch.float64)
    _unique, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    ends = torch.cumsum(counts, dim=0).to(torch.float64)
    starts = ends - counts.to(torch.float64) + 1.0
    average_ranks = (starts + ends) * 0.5
    group_ids = torch.repeat_interleave(torch.arange(len(counts)), counts)
    positive_counts = torch.zeros(len(counts), dtype=torch.float64)
    positive_counts.scatter_add_(0, group_ids, sorted_labels)
    positive_rank_sum = float((average_ranks * positive_counts).sum())
    return float((positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def _ap(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    labels = labels.bool()
    positives = int(labels.sum())
    if positives == 0:
        return None
    order = torch.argsort(scores, descending=True, stable=True)
    sorted_scores = scores[order]
    sorted_labels = labels[order].to(torch.float64)
    _unique, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    group_ids = torch.repeat_interleave(torch.arange(len(counts)), counts)
    positive_counts = torch.zeros(len(counts), dtype=torch.float64)
    positive_counts.scatter_add_(0, group_ids, sorted_labels)
    cumulative_positive = torch.cumsum(positive_counts, dim=0)
    cumulative_total = torch.cumsum(counts, dim=0).to(torch.float64)
    precision = cumulative_positive / cumulative_total
    return float((precision * positive_counts).sum().item() / positives)


def _metric_summary(rows: Sequence[PreparedRow], scores: Sequence[torch.Tensor]) -> dict[str, Any]:
    families = sorted({row.family for row in rows})

    def summarize(indices: Sequence[int]) -> dict[str, Any]:
        targets = torch.cat([rows[index].targets[rows[index].valid] for index in indices])
        values = torch.cat([scores[index][rows[index].valid] for index in indices])
        two_plus = targets >= 2
        any_exit = targets >= 1
        return {
            "ticks": int(len(targets)),
            "two_plus_ticks": int(two_plus.sum().item()),
            "any_exit_ticks": int(any_exit.sum().item()),
            "two_plus_auc": _auc(values[:, 2], two_plus),
            "two_plus_ap": _ap(values[:, 2], two_plus),
            "any_exit_auc": _auc(1.0 - values[:, 0], any_exit),
            "any_exit_ap": _ap(1.0 - values[:, 0], any_exit),
        }

    result = {"overall": summarize(list(range(len(rows)))), "by_family": {}}
    for family in families:
        indices = [index for index, row in enumerate(rows) if row.family == family]
        result["by_family"][family] = summarize(indices)
    return result


@torch.inference_mode()
def _score_control(model: CountHead, rows: Sequence[PreparedRow], *, device: torch.device) -> list[torch.Tensor]:
    model.eval()
    return [torch.softmax(model(row.hidden.to(device)), dim=-1).cpu() for row in rows]


@torch.inference_mode()
def _score_candidate(model: RoutedCountHead, rows: Sequence[PreparedRow], *, device: torch.device) -> list[torch.Tensor]:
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


def _score_p065(rows: Sequence[PreparedRow]) -> list[torch.Tensor]:
    output: list[torch.Tensor] = []
    for row in rows:
        values = torch.zeros((len(row.targets), 3), dtype=torch.float32)
        values[:, 0] = 1.0 - row.baseline_any
        values[:, 2] = row.baseline_two
        output.append(values)
    return output


def _metric_value(metrics: Mapping[str, Any], family: str | None, name: str) -> float | None:
    row = metrics["overall"] if family is None else metrics.get("by_family", {}).get(family, {})
    value = row.get(name)
    return None if value is None else float(value)


def _accept(candidate: Mapping[str, Any], control: Mapping[str, Any]) -> dict[str, Any]:
    overall_ap = _metric_value(candidate, None, "two_plus_ap") or 0.0
    overall_auc = _metric_value(candidate, None, "two_plus_auc") or 0.0
    control_overall_ap = _metric_value(control, None, "two_plus_ap")
    local_ap = _metric_value(candidate, "local_multiplicity", "two_plus_ap") or 0.0
    control_local_ap = _metric_value(control, "local_multiplicity", "two_plus_ap")
    dense_ap = _metric_value(candidate, "dense_crowd", "two_plus_ap") or 0.0
    control_dense_ap = _metric_value(control, "dense_crowd", "two_plus_ap")
    multi_ap = _metric_value(candidate, "multi_crossing", "two_plus_ap")
    control_multi_ap = _metric_value(control, "multi_crossing", "two_plus_ap")
    any_ap = _metric_value(candidate, None, "any_exit_ap")
    control_any_ap = _metric_value(control, None, "any_exit_ap")
    checks = {
        "overall_two_plus_auc": overall_auc >= float(ACCEPTANCE["overall_two_plus_auc_min"]),
        "overall_two_plus_ap": overall_ap >= float(ACCEPTANCE["overall_two_plus_ap_min"]),
        "overall_two_plus_ap_gain": control_overall_ap is not None and overall_ap - control_overall_ap >= float(ACCEPTANCE["overall_two_plus_ap_gain_over_control_min"]),
        "local_multiplicity_two_plus_ap": local_ap >= float(ACCEPTANCE["local_multiplicity_two_plus_ap_min"]),
        "local_multiplicity_two_plus_ap_gain": control_local_ap is not None and local_ap - control_local_ap >= float(ACCEPTANCE["local_multiplicity_two_plus_ap_gain_min"]),
        "dense_crowd_two_plus_ap": dense_ap >= float(ACCEPTANCE["dense_crowd_two_plus_ap_min"]),
        "dense_crowd_two_plus_ap_gain": control_dense_ap is not None and dense_ap - control_dense_ap >= float(ACCEPTANCE["dense_crowd_two_plus_ap_gain_min"]),
        "multi_crossing_two_plus_ap_nonregression": multi_ap is not None and control_multi_ap is not None and multi_ap >= control_multi_ap - float(ACCEPTANCE["multi_crossing_two_plus_ap_regression_max"]),
        "overall_any_exit_ap_nonregression": any_ap is not None and control_any_ap is not None and any_ap >= control_any_ap - float(ACCEPTANCE["overall_any_exit_ap_regression_max"]),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "overall_two_plus_ap_gain": None if control_overall_ap is None else overall_ap - control_overall_ap,
        "local_multiplicity_two_plus_ap_gain": None if control_local_ap is None else local_ap - control_local_ap,
        "dense_crowd_two_plus_ap_gain": None if control_dense_ap is None else dense_ap - control_dense_ap,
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


def _technical_smoke_locked() -> dict[str, Any]:
    counts = {
        "multi_crossing": 2,
        "continuous_stream": 0,
        "local_multiplicity": 4,
        "handoff_robustness": 0,
        "dense_crowd": 2,
        "tangential_edge_transfer": 0,
    }
    items = _items("technical", seed=TECHNICAL_SEED, counts=counts)
    routed = [_routed_example_for_item(item, prove_feature_parity=True) for item in items]
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(base, live.SceneCrossingDirectionalModel):
        raise TypeError("P065 directional source required")
    source_state = _state_sha(base)
    prepared = _prepare(base, routed, device=torch.device("cpu"), phase="technical")
    batch = _collate(prepared)
    torch.manual_seed(TECHNICAL_SEED)
    model = RoutedCountHead().eval()
    with torch.inference_mode():
        actual = model(batch["encoded"], batch["mask"], batch["routes"], batch["hidden"])
        renumbered = model(batch["encoded"], batch["mask"], _renumber(batch["routes"], seed=TECHNICAL_SEED + 1), batch["hidden"])
        permutation = torch.randperm(live.MAX_PEOPLE, generator=torch.Generator().manual_seed(TECHNICAL_SEED + 2))
        permuted = model(
            batch["encoded"][..., permutation, :],
            batch["mask"][..., permutation],
            batch["routes"][..., permutation],
            batch["hidden"],
        )
    renumber_error = float((actual - renumbered).abs().max())
    permutation_error = float((actual - permuted).abs().max())
    model.train()
    logits = model(batch["encoded"], batch["mask"], batch["routes"], batch["hidden"])
    valid = batch["valid"]
    loss = F.cross_entropy(logits[valid], batch["targets"][valid])
    model.zero_grad(set_to_none=True)
    loss.backward()
    gradient_l1 = sum(float(parameter.grad.abs().sum()) for parameter in model.parameters() if parameter.grad is not None)
    population = _population(routed)
    result = {
        "schema_version": 1,
        "kind": "passage_track_routed_window_count_v1_smoke",
        "date": "2026-11-05",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "worlds": len(routed),
        "feature_tensor_parity": True,
        "route_renumber_max_abs_error": renumber_error,
        "person_permutation_max_abs_error": permutation_error,
        "permutation_atol": PERMUTATION_ATOL,
        "gradient_l1": gradient_l1,
        "target_population": population,
        "source_p065_sha256": source_sha,
        "source_state_sha256": source_state,
        "helper_sha256": sha256_file(Path(__file__)),
        "identity_policy": "camera-local numeric tracker IDs are routing equality keys only; values never enter learned tensors and routes are never linked across cameras",
        "policy": "Technical-only smoke. Proves runtime-feature parity, route-label invariance, person-order invariance, a live trainable routed count path and unchanged P065 state. No scientific train/dev, decoder, holdout, reviewed-real or production use.",
    }
    if renumber_error > PERMUTATION_ATOL:
        raise RuntimeError(f"numeric route labels changed routed count output: {renumber_error}")
    if permutation_error > PERMUTATION_ATOL:
        raise RuntimeError(f"person permutation changed routed count output: {permutation_error}")
    if not gradient_l1 > 1e-6:
        raise RuntimeError("routed count path has no usable gradient")
    if _state_sha(base) != source_state:
        raise RuntimeError("technical smoke changed frozen P065 state")
    return result


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(f"refusing to overwrite {SMOKE}")
    with exclusive_heavy_job(ROOT, action="track-routed-window-count-v1-smoke"):
        result = _technical_smoke_locked()
    _write_json(SMOKE, result)
    return result


def _freeze_payload() -> dict[str, Any]:
    owners = source_bindings(scored_runtime_only=True)
    smoke_sha = sha256_file(SMOKE) if SMOKE.is_file() else None
    return {
        "schema_version": 1,
        "kind": "passage_track_routed_window_count_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_fresh_train_or_dev_generation",
        "question": "Does preserving camera-local route continuity before anonymous pooling add enough count information beyond frozen P065 hidden state to justify a new joint close-event objective/readout?",
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)),
            "sha256": sha256_file(SOURCE),
            "changed": False,
        },
        "representation": {
            "routing": "Reuse the validated production feature stream and carry camera-local tracker equality only as an ephemeral hidden-state routing key. Numeric IDs never enter learned tensors and no route is linked across cameras.",
            "candidate": "Freeze P065 person and exit hidden features. Apply one shared causal person-embedding TCN independently to each represented camera-local route segment, then anonymously pool routed states per camera with sum/mean/max plus two learned set slots. Concatenate that routed summary with frozen P065 exit hidden state and predict 0/1/2+ exits.",
            "control": "Matched fresh 96->64->3 count head over frozen P065 exit hidden state only, selected on the same train-internal validation split.",
        },
        "target": {
            "direction": "exit only",
            "definition": "At each fully observable model tick t, classify the number of observable physical exits with truth time in (t, t+1500ms], clipped to 2+.",
            "training_truth_only": "Future physical truth creates the synthetic training/evaluation target only and is never a model input.",
            "trailing_censoring": "Ticks whose full 1500ms future window extends beyond the generated sequence are excluded.",
        },
        "distinction": {
            "track_routed_temporal_1501": "The prior routed residual gained 14 TP but added dense FP, a duplicate and a wrong-direction event under the sparse P065 heatmap objective. This gate changes the objective/readout question and does not emit runtime events.",
            "track_routed_hazard_3101": "The time-local hazard auxiliary gained 5 TP but still raised aggregate FP/duplicates. Here several routed traces compete jointly through one count target rather than independently strengthening the existing heatmap.",
            "window_count_1701": "The old global P065-hidden count head reached overall 2+ AP 0.575 but local 0.632 and dense 0.0099. The fresh matched control reproduces that information class while the candidate adds pre-pooling route continuity.",
            "source_track_slots": "Prior source-bound lane residuals directly modified runtime logits. This gate has no lane residual, threshold or decoder and therefore cannot rescue-tune those consumed paths.",
            "extra_token_overflow": "The November 5 slots-9-16 overflow line is closed. This uses production-capacity routed continuity, not capacity expansion or another overflow owner.",
        },
        "selection": {
            "population": "Generate fresh train and independent dev first; reject before fitting if frozen class/family count floors fail.",
            "train_internal": "Split fresh train deterministically by world ID. Select control and routed candidate epochs only by weighted 3-class cross-entropy on the internal validation partition.",
            "independent_dev": "Score the selected states once on fresh dev using AP/AUROC. No threshold exists in this information gate and no post-dev architecture/target/weight tuning is allowed.",
        },
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "data_policy": {
            "synthetic_only": True,
            "reviewed_real_used": False,
            "decoder_or_runtime_changed": False,
            "no_rescue_tuning_after_failed_dev": True,
        },
        "technical_smoke": None if smoke_sha is None else {"path": str(SMOKE.relative_to(ROOT)), "sha256": smoke_sha},
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": owners,
        "owner_sources_sha256": _canonical_sha(owners),
        "if_passes": "Freeze a separate fresh synthetic joint event-readout experiment. Reserved seed 2026122215 is not used by this information gate.",
        "if_fails": "Close routed short-window count as the next objective bridge; do not repeat the old routed heatmap residual or tune this dev set.",
    }


def _write_freeze() -> dict[str, Any]:
    if FREEZE.exists():
        raise FileExistsError(f"refusing to overwrite {FREEZE}")
    if RUN_STATE.exists() or RESULT.exists():
        raise RuntimeError("refusing to freeze after fresh science has started")
    if not SMOKE.is_file():
        raise FileNotFoundError(f"technical smoke required before freeze: {SMOKE}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    helper_sha = sha256_file(Path(__file__))
    if smoke.get("helper_sha256") != helper_sha:
        raise RuntimeError("technical smoke helper hash does not match current routed-count helper")
    payload = _freeze_payload()
    if payload.get("technical_smoke", {}).get("sha256") != sha256_file(SMOKE):
        raise RuntimeError("technical smoke hash changed while freezing")
    _write_json(FREEZE, payload)
    parsed = json.loads(FREEZE.read_text(encoding="utf-8"))
    if parsed != payload:
        raise RuntimeError("routed count freeze round-trip mismatch")
    return payload


def _scientific_rejection(error: BaseException) -> bool:
    return isinstance(error, RuntimeError) and "population failed frozen minimums" in str(error)


def _seed_disposition(stage: str) -> dict[str, str]:
    dev_started = stage not in {"train_population"}
    model_started = stage in {"training", "independent_dev", "completed"}
    return {
        f"train_seed_{PROTOCOL['train_seed']}": "consumed_do_not_reuse",
        f"dev_seed_{PROTOCOL['dev_seed']}": "consumed_do_not_reuse" if dev_started else "retired_unused_do_not_reuse",
        f"model_seed_{PROTOCOL['model_seed']}": "consumed_do_not_reuse" if model_started else "retired_unused_do_not_reuse",
        f"reserved_runtime_seed_{PROTOCOL['reserved_runtime_seed']}": "retired_unused_do_not_reuse",
    }


def _failure_result(stage: str, error: BaseException, trace: str, **extra: Any) -> dict[str, Any]:
    decision = "reject_before_runtime" if _scientific_rejection(error) else "execution_aborted"
    payload = {
        "schema_version": 1,
        "kind": "passage_track_routed_window_count_v1_result",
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
        raise FileExistsError("refusing to reuse routed-count fresh science state")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in ("protocol", "population_gate", "acceptance", "helper_sha256", "technical_smoke", "owner_sources", "owner_sources_sha256"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"routed count freeze mismatch: {key}")
    base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(base, live.SceneCrossingDirectionalModel):
        raise TypeError("P065 directional source required")
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after routed-count freeze")
    initial_state = _state_sha(base)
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
    train_population = dev_population = fit_population = validation_population = None
    try:
        with exclusive_heavy_job(ROOT, action="track-routed-window-count-v1"):
            science_started = True
            stage = "train_population"
            _write_run_state("train_generation_started")
            train_raw = _build("train", train=True)
            train_population = _population(train_raw)
            train_checks = _require_population("train", train_population)
            fit_raw, validation_raw = _split_train(train_raw)
            fit_population = _population(fit_raw)
            validation_population = _population(validation_raw)
            fit_checks = _require_population("fit", fit_population)
            validation_checks = _require_population("validation", validation_population)
            _write_run_state("train_population_complete", worlds=len(train_raw), two_plus_ticks=int(train_population["two_plus_ticks"]))

            stage = "dev_population"
            _write_run_state("dev_generation_started")
            dev_raw = _build("dev", train=False)
            dev_population = _population(dev_raw)
            dev_checks = _require_population("dev", dev_population)
            _write_run_state("dev_population_complete", worlds=len(dev_raw), two_plus_ticks=int(dev_population["two_plus_ticks"]))
            if source_bindings(scored_runtime_only=True) != freeze["owner_sources"]:
                raise RuntimeError("Passage scored sources changed during routed-count data generation")

            stage = "encoding"
            _write_run_state("encoding_started")
            fit = _prepare(base, fit_raw, device=device, phase="fit")
            validation = _prepare(base, validation_raw, device=device, phase="validation")
            dev = _prepare(base, dev_raw, device=device, phase="dev")
            if _state_sha(base) != initial_state:
                raise RuntimeError("frozen P065 state changed during routed-count preparation")
            class_weights, fit_class_counts = _class_weights(fit)

            stage = "training"
            _write_run_state("training_started")
            control, control_epoch, control_loss, control_history = _train_control(
                fit, validation, class_weights=class_weights, device=device
            )
            candidate, candidate_epoch, candidate_loss, candidate_history = _train_candidate(
                fit, validation, class_weights=class_weights, device=device
            )

            stage = "independent_dev"
            _write_run_state("independent_dev_started", control_epoch=control_epoch, candidate_epoch=candidate_epoch)
            p065_metrics = _metric_summary(dev, _score_p065(dev))
            control_metrics = _metric_summary(dev, _score_control(control, dev, device=device))
            candidate_metrics = _metric_summary(dev, _score_candidate(candidate, dev, device=device))
            acceptance = _accept(candidate_metrics, control_metrics)
            checkpoint = None
            if acceptance["pass"]:
                CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "schema_version": 1,
                    "kind": "passage_track_routed_window_count_v1_checkpoint",
                    "candidate_state": candidate.state_dict(),
                    "control_state": control.state_dict(),
                    "source_p065_sha256": source_sha,
                    "helper_sha256": sha256_file(Path(__file__)),
                    "protocol": PROTOCOL,
                    "selected_candidate_epoch": candidate_epoch,
                    "selected_control_epoch": control_epoch,
                }, CHECKPOINT)
                checkpoint = {"path": str(CHECKPOINT.relative_to(ROOT)), "sha256": sha256_file(CHECKPOINT)}
    except Exception as error:
        if not science_started:
            raise
        trace = traceback.format_exc()
        decision = "reject_before_runtime" if _scientific_rejection(error) else "execution_aborted"
        _write_run_state(decision, failure_stage=stage, error=f"{type(error).__name__}: {error}", traceback=trace)
        return _failure_result(
            stage, error, trace,
            train_population=train_population,
            fit_population=fit_population,
            validation_population=validation_population,
            dev_population=dev_population,
        )

    decision = "eligible_for_fresh_joint_event_readout" if acceptance["pass"] else "reject_before_runtime"
    result = {
        "schema_version": 1,
        "kind": "passage_track_routed_window_count_v1_result",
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
        "selected_control_epoch": control_epoch,
        "selected_control_validation_loss": control_loss,
        "selected_candidate_epoch": candidate_epoch,
        "selected_candidate_validation_loss": candidate_loss,
        "control_history": control_history,
        "candidate_history": candidate_history,
        "p065_dev": p065_metrics,
        "control_dev": control_metrics,
        "candidate_dev": candidate_metrics,
        "acceptance": acceptance,
        "checkpoint": checkpoint,
        "helper_sha256": sha256_file(Path(__file__)),
        "seed_disposition": _seed_disposition("completed") | {
            f"reserved_runtime_seed_{PROTOCOL['reserved_runtime_seed']}": (
                "reserved_only_if_information_gate_passes" if acceptance["pass"] else "retired_unused_do_not_reuse"
            )
        },
        "policy": "Fresh synthetic information gate only. No Passage event logits, decoder, settlement, threshold, reviewed-real evidence or production artifact changed. A pass authorizes only a separately frozen fresh joint-readout experiment.",
    }
    _write_json(RESULT, result)
    _write_run_state("completed", decision=decision, control_epoch=control_epoch, candidate_epoch=candidate_epoch)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--technical-smoke", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    parser.add_argument("--write-freeze", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.technical_smoke:
        result = _technical_smoke()
        print(json.dumps({"smoke": str(SMOKE), "helper_sha256": result["helper_sha256"], "gradient_l1": result["gradient_l1"]}, indent=2, sort_keys=True))
        return
    if args.write_freeze:
        payload = _write_freeze()
        print(json.dumps({"freeze": str(FREEZE), "helper_sha256": payload["helper_sha256"], "smoke_sha256": payload["technical_smoke"]["sha256"]}, indent=2, sort_keys=True))
        return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(json.dumps({
        "decision": result["decision"],
        "acceptance": result.get("acceptance"),
        "selected_control_epoch": result.get("selected_control_epoch"),
        "selected_candidate_epoch": result.get("selected_candidate_epoch"),
        "result": str(RESULT),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
