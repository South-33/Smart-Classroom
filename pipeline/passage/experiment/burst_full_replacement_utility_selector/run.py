"""Fresh synthetic relative-utility selector for P065 vs burst replacement.

The already-qualified P065 burst owner and full-replacement event-set model are
kept unchanged. A second train-only selector sees runtime-visible replacement
hidden/count/time evidence and decides, once per world, whether all P065 exits
or all replacement exits should be used. Its training label is comparative:
replacement must recover at least one canonical truth without worsening false
events, duplicates, or wrong-direction errors. Truth never enters inference.
Camera-local tracker IDs remain equality/routing keys only; numeric ID values
never enter learned tensors and no route is linked across cameras.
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
import traceback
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
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/burst-full-replacement-utility-selector-v1-freeze-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-full-replacement-utility-selector-v1-result-20261105.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/burst-full-replacement-utility-selector-v1-smoke-20261105.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/burst-full-replacement-utility-selector-v1-run-state-20261105.json"
CHECKPOINT = ROOT / "pipeline/passage/output/tmp/burst-full-replacement-utility-selector-v1-20261105.pt"
FULL_REPLACEMENT_RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-event-set-information-v2-result-20261104.json"
SELECTIVE_UNDERCOUNT_RESULT = ROOT / "pipeline/passage/benchmark/receipts/burst-selective-replacement-gate-v2-result-20261104.json"
ORACLE_DIAGNOSIS = ROOT / "pipeline/passage/benchmark/receipts/burst-full-replacement-world-selector-oracle-diagnosis-20261105.json"
TECHNICAL_RETIREMENT = ROOT / "pipeline/passage/benchmark/receipts/burst-full-replacement-utility-selector-v1-technical-abort-2322-20261105.json"

TECHNICAL_SEED = 2026122522
PROTOCOL = {
    "train_seed": 2026122311,
    "selector_train_seed": 2026122312,
    "dev_seed": 2026122313,
    "model_seed": 2026122314,
    "selector_model_seed": 2026122315,
    "reserved_runtime_seed": 2026122316,
    "train_source_counts": {
        "multi_crossing": 144,
        "continuous_stream": 24,
        "local_multiplicity": 144,
        "handoff_robustness": 8,
        "dense_crowd": 96,
        "tangential_edge_transfer": 16,
    },
    "selector_train_source_counts": {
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
    "time_loss_weight": 2.0,
    "epochs": 10,
    "batch_size": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "fit_fraction": 0.8,
    "selector_hidden": 64,
    "selector_epochs": 12,
    "selector_learning_rate": 3e-4,
    "selector_weight_decay": 1e-4,
    "selector_validation_fraction": 0.2,
    "selector_validation_false_positive_max": 0,
    "selector_validation_true_positive_min": 3,
}

PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit", "local_exit_single_confuser"),
}

POPULATION_GATE = {
    "train_zero_bursts_min": 4,
    "dev_zero_bursts_min": 4,
    "train_single_bursts_min": 48,
    "dev_single_bursts_min": 40,
    "train_multi_bursts_min": 48,
    "dev_multi_bursts_min": 32,
    "train_count3_bursts_min": 16,
    "dev_count3_bursts_min": 8,
    "train_triple_close_count3_min": 16,
    "dev_triple_close_count3_min": 8,
    "train_local_double_count2_min": 20,
    "dev_local_double_count2_min": 10,
    "fit_zero_bursts_min": 2,
    "validation_zero_bursts_min": 1,
    "fit_multi_bursts_min": 32,
    "validation_multi_bursts_min": 8,
    "fit_count3_bursts_min": 10,
    "validation_count3_bursts_min": 2,
    "fit_triple_close_count3_min": 10,
    "validation_triple_close_count3_min": 2,
    "fit_local_double_count2_min": 12,
    "validation_local_double_count2_min": 2,
    "overflow_bursts_max": 0,
    "train_helpful_worlds_min": 20,
    "fit_helpful_worlds_min": 14,
    "validation_helpful_worlds_min": 3,
    "fit_nonhelpful_worlds_min": 80,
    "validation_nonhelpful_worlds_min": 16,
    "dev_helpful_worlds_min": 10,
}

ACCEPTANCE = {
    "overall_tp_gain_min": 8,
    "triple_exit_close_tp_gain_min": 3,
    "triple_exit_close_fp_nonincrease": True,
    "triple_exit_close_duplicates_nonincrease": True,
    "triple_exit_close_wrong_direction_nonincrease": True,
    "local_double_exit_fp_nonincrease": True,
    "local_double_exit_fn_nonincrease": True,
    "local_double_exit_duplicates_nonincrease": True,
    "local_double_exit_wrong_direction_nonincrease": True,
    "multi_crossing_tp_gain_min": 3,
    "multi_crossing_fp_nonincrease": True,
    "multi_crossing_duplicates_nonincrease": True,
    "multi_crossing_wrong_direction_nonincrease": True,
    "local_multiplicity_fp_nonincrease": True,
    "local_multiplicity_fn_nonincrease": True,
    "local_multiplicity_duplicates_nonincrease": True,
    "local_multiplicity_wrong_direction_nonincrease": True,
    "overall_fp_nonincrease": True,
    "overall_duplicates_nonincrease": True,
    "overall_wrong_direction_nonincrease": True,
    "overall_tp_nondecrease": True,
    "selector_precision_min": 0.90,
    "selector_recall_min": 0.30,
    "dense_fp_nonincrease": True,
    "dense_fn_nonincrease": True,
    "dense_duplicates_nonincrease": True,
    "dense_wrong_direction_nonincrease": True,
    "continuous_fp_fn_nonincrease": True,
    "continuous_duplicates_nonincrease": True,
    "continuous_wrong_direction_nonincrease": True,
    "handoff_fp_fn_nonincrease": True,
    "handoff_duplicates_nonincrease": True,
    "handoff_wrong_direction_nonincrease": True,
    "tangential_fp_fn_nonincrease": True,
    "tangential_duplicates_nonincrease": True,
    "tangential_wrong_direction_nonincrease": True,
    "failure": "Reject before runtime integration or holdout. Do not tune burst ownership, event count, loss weights, argmax count, pattern strata, family counts, or consumed seeds on independent dev.",
}


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write deterministic LF JSON so Git normalization cannot invalidate hashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(raw)
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _write_run_state(stage: str, **extra: Any) -> None:
    _write_json(
        RUN_STATE,
        {
            "schema_version": 1,
            "kind": "passage_burst_full_replacement_utility_selector_v1_run_state",
            "date": "2026-11-05",
            "stage": str(stage),
            "helper_sha256": sha256_file(Path(__file__)),
            "train_seed": int(PROTOCOL["train_seed"]),
            "selector_train_seed": int(PROTOCOL["selector_train_seed"]),
            "dev_seed": int(PROTOCOL["dev_seed"]),
            "model_seed": int(PROTOCOL["model_seed"]),
            "selector_model_seed": int(PROTOCOL["selector_model_seed"]),
            "reserved_runtime_seed": int(PROTOCOL["reserved_runtime_seed"]),
            **extra,
        },
    )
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

    multiplier = 2 if prefix in {"train", "selector_train"} else 1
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


def _selector_feature_dim() -> int:
    per_burst = (
        live.JOINT_DIM
        + 3
        + int(PROTOCOL["max_events_per_burst"]) + 1
        + int(PROTOCOL["max_events_per_burst"])
    )
    return per_burst * 3 + 1


class UtilitySelector(nn.Module):
    """World-level P065-vs-replacement selector over runtime-visible evidence."""

    def __init__(self) -> None:
        super().__init__()
        hidden = int(PROTOCOL["selector_hidden"])
        self.net = nn.Sequential(
            nn.Linear(_selector_feature_dim(), hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value).squeeze(-1)


@torch.inference_mode()
def _selector_features(
    model: BurstEventSetModel,
    rows: Sequence[BurstRow],
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Pool burst evidence without family labels, truth, or identity features."""
    output: dict[str, torch.Tensor] = {}
    model.eval()
    max_events = int(PROTOCOL["max_events_per_burst"])
    per_burst = live.JOINT_DIM + 3 + (max_events + 1) + max_events
    for row in rows:
        if not len(row.anchor_indices):
            pooled = torch.zeros(per_burst * 3 + 1, dtype=torch.float32)
            output[row.world_id] = pooled
            continue
        hidden = model.hidden(
            row.encoded.unsqueeze(0).to(device),
            row.mask.unsqueeze(0).to(device),
            row.meta.unsqueeze(0).to(device),
            row.routes.unsqueeze(0).to(device),
        )[0]
        anchors = row.anchor_indices.to(device)
        anchor_hidden = hidden[anchors]
        count_logits, time_logits = model.heads(
            anchor_hidden,
            row.owner_meta.to(device),
        )
        count_probability = torch.softmax(count_logits, dim=-1)
        time_fraction = torch.sort(torch.sigmoid(time_logits), dim=-1).values
        burst = torch.cat(
            (
                anchor_hidden,
                row.owner_meta.to(device),
                count_probability,
                time_fraction,
            ),
            dim=-1,
        )
        if int(burst.shape[-1]) != per_burst:
            raise RuntimeError(f"unexpected selector burst feature shape: {tuple(burst.shape)}")
        pooled = torch.cat(
            (
                burst.sum(dim=0),
                burst.mean(dim=0),
                burst.max(dim=0).values,
                torch.log1p(
                    torch.tensor([float(len(burst))], dtype=burst.dtype, device=device)
                ),
            )
        )
        output[row.world_id] = pooled.detach().cpu()
    return output


def _world_metric(
    row: BurstRow,
    events_by_world: Mapping[str, Sequence[Any]],
) -> dict[str, Any]:
    return _score([row], events_by_world)


def _relative_utility_labels(
    rows: Sequence[BurstRow],
    baseline_events: Mapping[str, Sequence[Any]],
    replacement_events: Mapping[str, Sequence[Any]],
) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
    labels: dict[str, int] = {}
    details: dict[str, dict[str, Any]] = {}
    for row in rows:
        baseline = _world_metric(row, baseline_events)
        replacement = _world_metric(row, replacement_events)
        b = baseline["confusion"]
        c = replacement["confusion"]
        helpful = (
            int(c["tp"]) > int(b["tp"])
            and int(c["fn"]) < int(b["fn"])
            and int(c["fp"]) <= int(b["fp"])
            and int(replacement["duplicates"]) <= int(baseline["duplicates"])
            and int(replacement["wrong_direction"]) <= int(baseline["wrong_direction"])
        )
        labels[row.world_id] = int(helpful)
        details[row.world_id] = {
            "family": row.family,
            "pattern": row.pattern,
            "helpful": bool(helpful),
            "baseline": {
                "tp": int(b["tp"]),
                "fp": int(b["fp"]),
                "fn": int(b["fn"]),
                "duplicates": int(baseline["duplicates"]),
                "wrong_direction": int(baseline["wrong_direction"]),
            },
            "replacement": {
                "tp": int(c["tp"]),
                "fp": int(c["fp"]),
                "fn": int(c["fn"]),
                "duplicates": int(replacement["duplicates"]),
                "wrong_direction": int(replacement["wrong_direction"]),
            },
        }
    return labels, details


def _selector_split(
    rows: Sequence[BurstRow],
    labels: Mapping[str, int],
) -> tuple[list[BurstRow], list[BurstRow]]:
    groups: dict[tuple[int, str, str], list[BurstRow]] = defaultdict(list)
    for row in rows:
        groups[(int(labels[row.world_id]), row.family, row.pattern)].append(row)
    fit: list[BurstRow] = []
    validation: list[BurstRow] = []
    fraction = float(PROTOCOL["selector_validation_fraction"])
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
        raise RuntimeError("utility selector fit/validation split is empty")
    return fit, validation


def _selector_population(
    rows: Sequence[BurstRow],
    labels: Mapping[str, int],
) -> dict[str, Any]:
    by_family: dict[str, dict[str, int]] = defaultdict(
        lambda: {"worlds": 0, "helpful": 0, "nonhelpful": 0}
    )
    helpful = 0
    for row in rows:
        value = int(labels[row.world_id])
        helpful += value
        family = by_family[row.family]
        family["worlds"] += 1
        family["helpful"] += value
        family["nonhelpful"] += 1 - value
    return {
        "worlds": len(rows),
        "helpful": helpful,
        "nonhelpful": len(rows) - helpful,
        "by_family": {key: dict(value) for key, value in sorted(by_family.items())},
    }


def _require_selector_population(
    train: Mapping[str, Any],
    fit: Mapping[str, Any],
    validation: Mapping[str, Any],
    dev: Mapping[str, Any] | None = None,
) -> dict[str, bool]:
    checks = {
        "train_helpful": int(train["helpful"])
        >= int(POPULATION_GATE["train_helpful_worlds_min"]),
        "fit_helpful": int(fit["helpful"])
        >= int(POPULATION_GATE["fit_helpful_worlds_min"]),
        "validation_helpful": int(validation["helpful"])
        >= int(POPULATION_GATE["validation_helpful_worlds_min"]),
        "fit_nonhelpful": int(fit["nonhelpful"])
        >= int(POPULATION_GATE["fit_nonhelpful_worlds_min"]),
        "validation_nonhelpful": int(validation["nonhelpful"])
        >= int(POPULATION_GATE["validation_nonhelpful_worlds_min"]),
    }
    if dev is not None:
        checks["dev_helpful"] = int(dev["helpful"]) >= int(
            POPULATION_GATE["dev_helpful_worlds_min"]
        )
    failed = [key for key, value in checks.items() if not value]
    if failed:
        raise RuntimeError(
            "utility selector population failed frozen minimums: "
            f"{failed}; train={dict(train)} fit={dict(fit)} "
            f"validation={dict(validation)} dev={None if dev is None else dict(dev)}"
        )
    return checks


def _selector_tensor(
    rows: Sequence[BurstRow],
    features: Mapping[str, torch.Tensor],
    labels: Mapping[str, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.stack([features[row.world_id] for row in rows]),
        torch.tensor([float(labels[row.world_id]) for row in rows], dtype=torch.float32),
    )


def _train_selector(
    fit: Sequence[BurstRow],
    validation: Sequence[BurstRow],
    *,
    features: Mapping[str, torch.Tensor],
    labels: Mapping[str, int],
    device: torch.device,
) -> tuple[UtilitySelector, int, float, list[dict[str, Any]]]:
    seed = int(PROTOCOL["selector_model_seed"])
    torch.manual_seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = UtilitySelector().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(PROTOCOL["selector_learning_rate"]),
        weight_decay=float(PROTOCOL["selector_weight_decay"]),
    )
    fit_x, fit_y = _selector_tensor(fit, features, labels)
    validation_x, validation_y = _selector_tensor(validation, features, labels)
    positives = max(1.0, float(fit_y.sum()))
    negatives = max(1.0, float(len(fit_y) - fit_y.sum()))
    pos_weight = torch.tensor(
        min(18.0, max(1.0, (negatives / positives) ** 0.5)),
        dtype=torch.float32,
        device=device,
    )
    generator = torch.Generator().manual_seed(seed)
    best_epoch = 0
    best_loss = float("inf")
    best_state = deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
    history: list[dict[str, Any]] = []
    for epoch in range(1, int(PROTOCOL["selector_epochs"]) + 1):
        model.train()
        order = torch.randperm(len(fit_y), generator=generator)
        logits = model(fit_x[order].to(device))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            fit_y[order].to(device),
            pos_weight=pos_weight,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        model.eval()
        with torch.inference_mode():
            validation_loss = float(
                torch.nn.functional.binary_cross_entropy_with_logits(
                    model(validation_x.to(device)),
                    validation_y.to(device),
                    pos_weight=pos_weight,
                )
            )
        row = {
            "epoch": epoch,
            "train_loss": float(loss.detach()),
            "validation_loss": validation_loss,
        }
        history.append(row)
        print(json.dumps({"phase": "utility_selector_train", **row}), flush=True)
        if validation_loss < best_loss - 1e-12:
            best_epoch = epoch
            best_loss = validation_loss
            best_state = deepcopy(
                {key: value.detach().cpu() for key, value in model.state_dict().items()}
            )
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, best_loss, history


@torch.inference_mode()
def _selector_scores(
    model: UtilitySelector,
    rows: Sequence[BurstRow],
    *,
    features: Mapping[str, torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    if not rows:
        return {}
    value = torch.stack([features[row.world_id] for row in rows]).to(device)
    probability = torch.sigmoid(model(value)).cpu().tolist()
    return {row.world_id: float(score) for row, score in zip(rows, probability, strict=True)}


def _select_threshold(
    rows: Sequence[BurstRow],
    scores: Mapping[str, float],
    labels: Mapping[str, int],
) -> tuple[float, dict[str, Any]]:
    negatives = [float(scores[row.world_id]) for row in rows if not int(labels[row.world_id])]
    positives = [float(scores[row.world_id]) for row in rows if int(labels[row.world_id])]
    if not negatives or not positives:
        raise RuntimeError("selector validation threshold requires both classes")
    maximum_negative = max(negatives)
    threshold = float(torch.nextafter(
        torch.tensor(maximum_negative, dtype=torch.float64),
        torch.tensor(float("inf"), dtype=torch.float64),
    ).item())
    tp = sum(value >= threshold for value in positives)
    fp = sum(value >= threshold for value in negatives)
    if fp > int(PROTOCOL["selector_validation_false_positive_max"]):
        raise RuntimeError("selector threshold failed frozen validation false-positive rule")
    if tp < int(PROTOCOL["selector_validation_true_positive_min"]):
        raise RuntimeError(
            "selector validation threshold failed frozen true-positive minimum: "
            f"{tp} < {PROTOCOL['selector_validation_true_positive_min']}"
        )
    return threshold, {
        "threshold": threshold,
        "true_positive": tp,
        "false_positive": fp,
        "positive": len(positives),
        "negative": len(negatives),
        "recall": tp / len(positives),
        "precision": tp / max(1, tp + fp),
        "maximum_negative_score": maximum_negative,
    }


def _selector_classification(
    rows: Sequence[BurstRow],
    scores: Mapping[str, float],
    labels: Mapping[str, int],
    *,
    threshold: float,
) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    by_family: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    )
    selected_worlds: list[str] = []
    for row in rows:
        target = bool(labels[row.world_id])
        predicted = float(scores[row.world_id]) >= float(threshold)
        if predicted:
            selected_worlds.append(row.world_id)
        key = "tp" if predicted and target else "fp" if predicted else "fn" if target else "tn"
        if key == "tp":
            tp += 1
        elif key == "fp":
            fp += 1
        elif key == "fn":
            fn += 1
        else:
            tn += 1
        by_family[row.family][key] += 1
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "selected_worlds": selected_worlds,
        "by_family": {key: dict(value) for key, value in sorted(by_family.items())},
    }


def _selected_events(
    rows: Sequence[BurstRow],
    *,
    scores: Mapping[str, float],
    threshold: float,
    baseline: Mapping[str, Sequence[Any]],
    replacement: Mapping[str, Sequence[Any]],
) -> dict[str, list[Any]]:
    output: dict[str, list[Any]] = {}
    for row in rows:
        source = replacement if float(scores[row.world_id]) >= float(threshold) else baseline
        output[row.world_id] = list(source.get(row.world_id, ()))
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
    overall_tp_gain = int(candidate_overall["confusion"]["tp"]) - int(
        baseline_overall["confusion"]["tp"]
    )
    checks = {
        "overall_tp_gain": overall_tp_gain
        >= int(ACCEPTANCE["overall_tp_gain_min"]),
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
        "overall_tp_gain": overall_tp_gain,
        "triple_exit_close_tp_gain": triple_tp_gain,
        "multi_crossing_tp_gain": multi_tp_gain,
    }


def _accept_selector(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    classification: Mapping[str, Any],
) -> dict[str, Any]:
    event = _accept(candidate, baseline)
    selector_checks = {
        "selector_precision": float(classification["precision"])
        >= float(ACCEPTANCE["selector_precision_min"]),
        "selector_recall": float(classification["recall"])
        >= float(ACCEPTANCE["selector_recall_min"]),
    }
    checks = {**event["checks"], **selector_checks}
    return {
        **{key: value for key, value in event.items() if key not in {"pass", "checks"}},
        "pass": all(checks.values()),
        "checks": checks,
        "selector_precision": float(classification["precision"]),
        "selector_recall": float(classification["recall"]),
    }


def _freeze_payload() -> dict[str, Any]:
    owners = source_bindings(scored_runtime_only=True)
    smoke_sha = sha256_file(SMOKE) if SMOKE.is_file() else None
    return {
        "schema_version": 1,
        "kind": "passage_burst_full_replacement_utility_selector_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_fresh_train_or_dev_generation",
        "question": "Can a train-only relative-utility selector identify worlds where the proven full-replacement burst event-set expert is safer and more complete than exact P065, while leaving P065 untouched everywhere else?",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SOURCE),
        },
        "antecedents": {
            "full_replacement_result": {
                "path": str(FULL_REPLACEMENT_RESULT.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(FULL_REPLACEMENT_RESULT),
                "lesson": "Using the event-set replacement everywhere recovered 27 TP but added 15 FP and 11 duplicates relative to P065. The expert has recall headroom but needs selective ownership.",
            },
            "world_selector_oracle": {
                "path": str(ORACLE_DIAGNOSIS.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(ORACLE_DIAGNOSIS),
                "lesson": "Diagnosis-only truth selection could choose 26 helpful worlds and recover all 27 TP without increasing FP. It does not certify duplicates/direction and provides no inference threshold.",
            },
            "selective_undercount_rejection": {
                "path": str(SELECTIVE_UNDERCOUNT_RESULT.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(SELECTIVE_UNDERCOUNT_RESULT),
                "lesson": "The earlier selector predicted only whether P065 undercounted a qualified burst and failed a dev positive-population gate. This experiment instead predicts comparative replacement utility, including FP/duplicate/direction harm.",
            },
        },
        "identity_policy": (
            "Tracker IDs are camera-local equality/routing keys only. Numeric values never "
            "enter learned tensors; no route is linked across cameras and no Recognition or "
            "synthetic actor identity is a runtime/model input."
        ),
        "replacement_expert": "Retrain the previously validated burst-event-set architecture unchanged on fresh expert-train worlds only: frozen P065 burst owner, camera-local routing equality only, count 0/1/2/3 plus unordered normalized event times, fixed 750 ms close gap, 1.5 s history/wait, and the same count CE + 2x SmoothL1 objective. Epoch selection stays inside that expert-train population.",
        "selector_input": "For each world, use only runtime-visible evidence from the selected replacement expert: causal burst hidden states at readout, owner metadata, count probabilities, predicted relative times, and burst count. Pool per-burst vectors by sum/mean/max. Do not provide family/pattern labels, truth, actor identity, Recognition identity, or numeric tracker IDs.",
        "selector_target": "On a separate fresh selector-train population that the replacement expert never fit or selected on, replacement is helpful iff canonical world scoring gains at least one TP/reduces FN and does not increase FP, duplicates, or wrong-direction errors versus exact P065. Neutral and harmful worlds are negatives. Truth defines the training/evaluation label only and is never an inference input.",
        "selection": "First generate expert-train and select the replacement expert epoch only on its deterministic internal validation split. Next generate a disjoint selector-train population, compute comparative utility labels there, make a deterministic label/family/pattern-stratified selector fit/validation split, select selector epoch by validation BCE, and choose one validation-only threshold immediately above the maximum validation-negative score; it must have zero validation FP and at least three TP. Only after expert state, selector state and threshold are frozen may independent dev be generated and scored once. No dev-selected threshold or post-dev tuning is allowed.",
        "runtime_contract": "This is an information gate, not a deployable switch: for scoring, a selected synthetic world uses all replacement exit events plus exact P065 entry events; an unselected world stays exact P065. Whole-world selection intentionally matches the diagnosis-only oracle and may use the complete set of runtime-visible burst evidence. A pass authorizes only a separately frozen causal runtime-replacement experiment; it is not a production accuracy claim.",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "technical_seed": TECHNICAL_SEED,
        "technical_seed_status": "must already be consumed only by routing/feature/selector mechanics smoke",
        "prior_technical_retirement": {
            "path": str(TECHNICAL_RETIREMENT.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(TECHNICAL_RETIREMENT),
            "seed": 2026122322,
            "reason": "A technically healthy smoke was retired before freeze because the numeric seed had already been consumed by an abandoned scratch selector. No scientific seed started.",
        },
        "technical_smoke": None if smoke_sha is None else {
            "path": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": smoke_sha,
        },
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
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": owners,
        "if_passes": "Authorize only a separately frozen fresh causal runtime-replacement experiment. A later synthetic holdout, reviewed-real and Jetson/runtime vetoes remain separate; P065 stays production meanwhile.",
        "if_fails": "Close relative-utility selection. Do not tune selector threshold, hidden size, utility label, replacement expert, burst owner, family counts, or consumed dev, and do not revert to the old undercount target.",
    }


def _technical_smoke_locked() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(f"refusing to overwrite {SMOKE}")
    helper_sha = sha256_file(Path(__file__))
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
    selector_rows = usable[: min(2, len(usable))]
    selector_features = _selector_features(
        model,
        selector_rows,
        device=torch.device("cpu"),
    )
    changed_selector_feature = _selector_features(
        model,
        [replace(first, routes=routes)],
        device=torch.device("cpu"),
    )[first.world_id]
    selector_route_error = float(
        (selector_features[first.world_id] - changed_selector_feature).abs().max()
    )
    predicted_exits = _predict_exit_rows(
        model,
        selector_rows,
        device=torch.device("cpu"),
    )
    baseline_events = _baseline_events(
        base,
        selector_rows,
        device=torch.device("cpu"),
    )
    replacement_events = _candidate_events(predicted_exits, baseline_events)
    utility_labels, _utility_details = _relative_utility_labels(
        selector_rows,
        baseline_events,
        replacement_events,
    )
    selector = UtilitySelector()
    selector_x = torch.stack(
        [selector_features[row.world_id] for row in usable[: min(2, len(usable))]]
    )
    selector_y = torch.tensor(
        [float(index % 2) for index in range(len(selector_x))],
        dtype=torch.float32,
    )
    selector_logits = selector(selector_x)
    selector_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        selector_logits,
        selector_y,
    )
    selector.zero_grad(set_to_none=True)
    selector_loss.backward()
    selector_gradient_l1 = sum(
        float(parameter.grad.abs().sum())
        for parameter in selector.parameters()
        if parameter.grad is not None
    )
    result = {
        "schema_version": 1,
        "kind": "passage_burst_full_replacement_utility_selector_v1_smoke",
        "date": "2026-11-05",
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
        "selector_feature_dim": int(selector_x.shape[-1]),
        "selector_feature_finite": bool(torch.isfinite(selector_x).all()),
        "selector_route_numeric_renumber_max_error": selector_route_error,
        "utility_labels_constructed": len(utility_labels) == len(selector_rows),
        "selector_loss": float(selector_loss.detach()),
        "selector_gradient_l1": selector_gradient_l1,
        "helper_sha256": helper_sha,
        "policy": (
            "Technical-only smoke. Proves the retained burst-event-set routing/feature path, "
            "finite replacement loss, runtime-visible selector feature construction and a live "
            "selector gradient. No scientific train/dev population, epoch selection, threshold "
            "selection, independent-dev scoring, holdout, reviewed-real or production use."
        ),
    }
    if not result["finite_loss"] or not result["max_count_finite_loss"]:
        raise RuntimeError("burst event-set technical loss is not finite")
    if result["max_count_time_loss"] <= 0.0:
        raise RuntimeError("burst event-set max-count timing path was not exercised")
    if selector_route_error > 1e-7:
        raise RuntimeError("numeric route labels changed utility-selector features")
    if not result["utility_labels_constructed"]:
        raise RuntimeError("relative-utility label construction failed")
    if not result["selector_feature_finite"] or selector_gradient_l1 <= 1e-6:
        raise RuntimeError("utility selector technical path is not finite/trainable")
    if sha256_file(Path(__file__)) != helper_sha:
        raise RuntimeError("utility selector helper changed during technical smoke")
    _write_json(SMOKE, result)
    return result


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(f"refusing to overwrite {SMOKE}")
    with exclusive_heavy_job(ROOT, action="burst-full-replacement-utility-selector-v1-smoke"):
        return _technical_smoke_locked()



def _train_replacement_expert(
    base: live.SceneCrossingDirectionalModel,
    train_rows: Sequence[BurstRow],
    *,
    device: torch.device,
) -> tuple[
    BurstEventSetModel,
    int,
    float,
    list[dict[str, Any]],
    torch.Tensor,
    dict[str, Any],
    dict[str, Any],
]:
    fit_rows, validation_rows = _split_fit_validation(train_rows)
    fit_population = _population(fit_rows, 0)
    validation_population = _population(validation_rows, 0)
    _require_fit_validation_population(fit_population, validation_population)
    weights = _class_weights(fit_rows)
    seed = int(PROTOCOL["model_seed"])
    torch.manual_seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = BurstEventSetModel(base.exit_expert).to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(PROTOCOL["learning_rate"]),
        weight_decay=float(PROTOCOL["weight_decay"]),
    )
    rng = random.Random(seed)
    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = deepcopy(model.state_dict())
    for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
        order = list(range(len(fit_rows)))
        rng.shuffle(order)
        model.train()
        total = 0.0
        batches = 0
        for batch_start in range(0, len(order), int(PROTOCOL["batch_size"])):
            batch = [
                fit_rows[index]
                for index in order[batch_start:batch_start + int(PROTOCOL["batch_size"])]
            ]
            loss, _count_loss, _time_loss = _burst_loss(
                model,
                batch,
                class_weights=weights,
                device=device,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                2.0,
                error_if_nonfinite=True,
            )
            optimizer.step()
            total += float(loss.detach())
            batches += 1
        model.eval()
        validation_total = 0.0
        count_total = 0.0
        time_total = 0.0
        validation_batches = 0
        with torch.inference_mode():
            for batch_start in range(
                0, len(validation_rows), int(PROTOCOL["batch_size"])
            ):
                batch = validation_rows[
                    batch_start:batch_start + int(PROTOCOL["batch_size"])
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
            "validation_count_loss": count_total / max(1, validation_batches),
            "validation_time_loss": time_total / max(1, validation_batches),
        }
        history.append(row)
        print(json.dumps({"phase": "replacement_expert_train", **row}), flush=True)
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
    return (
        model.to(device).eval(),
        best_epoch,
        best_loss,
        history,
        weights,
        fit_population,
        validation_population,
    )


def _scientific_rejection(error: BaseException) -> bool:
    if not isinstance(error, RuntimeError):
        return False
    message = str(error)
    return any(
        token in message
        for token in (
            "population failed frozen minimums",
            "frozen population gate failed",
            "fit/validation population failed frozen minimums",
            "train population failed frozen minimums",
            "selector validation threshold failed",
            "selector validation threshold requires both classes",
        )
    )


def _seed_disposition(stage: str, *, passed: bool = False) -> dict[str, str]:
    order = {
        "preflight": 0,
        "expert_train_generation": 1,
        "expert_training": 2,
        "selector_train_generation": 3,
        "selector_training": 4,
        "dev_generation": 5,
        "independent_dev": 6,
        "completed": 7,
    }
    value = order.get(stage, 0)
    return {
        f"train_seed_{PROTOCOL['train_seed']}": (
            "consumed_do_not_reuse" if value >= 1 else "retired_unused_do_not_reuse"
        ),
        f"model_seed_{PROTOCOL['model_seed']}": (
            "consumed_do_not_reuse" if value >= 2 else "retired_unused_do_not_reuse"
        ),
        f"selector_train_seed_{PROTOCOL['selector_train_seed']}": (
            "consumed_do_not_reuse" if value >= 3 else "retired_unused_do_not_reuse"
        ),
        f"selector_model_seed_{PROTOCOL['selector_model_seed']}": (
            "consumed_do_not_reuse" if value >= 4 else "retired_unused_do_not_reuse"
        ),
        f"dev_seed_{PROTOCOL['dev_seed']}": (
            "consumed_do_not_reuse" if value >= 5 else "retired_unused_do_not_reuse"
        ),
        f"reserved_runtime_seed_{PROTOCOL['reserved_runtime_seed']}": (
            "reserved_only_if_selector_dev_passes"
            if passed else "retired_unused_do_not_reuse"
        ),
    }


def _write_rejection(
    *,
    stage: str,
    error: BaseException,
    trace: str,
    train_population: Mapping[str, Any] | None = None,
    fit_population: Mapping[str, Any] | None = None,
    validation_population: Mapping[str, Any] | None = None,
    selector_train_burst_population: Mapping[str, Any] | None = None,
    selector_train_population: Mapping[str, Any] | None = None,
    selector_fit_population: Mapping[str, Any] | None = None,
    selector_validation_population: Mapping[str, Any] | None = None,
    dev_population: Mapping[str, Any] | None = None,
    selector_dev_population: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    decision = "reject_before_runtime" if _scientific_rejection(error) else "execution_aborted"
    result = {
        "schema_version": 1,
        "kind": "passage_burst_full_replacement_utility_selector_v1_result",
        "date": "2026-11-05",
        "decision": decision,
        "failure_stage": stage,
        "failure": {"type": type(error).__name__, "message": str(error)},
        "traceback": trace,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance_contract": ACCEPTANCE,
        "train_population": train_population,
        "fit_population": fit_population,
        "validation_population": validation_population,
        "selector_train_burst_population": selector_train_burst_population,
        "selector_train_population": selector_train_population,
        "selector_fit_population": selector_fit_population,
        "selector_validation_population": selector_validation_population,
        "dev_population": dev_population,
        "selector_dev_population": selector_dev_population,
        "seed_disposition": _seed_disposition(stage),
        "helper_sha256": sha256_file(Path(__file__)),
        "checkpoint": None,
    }
    _write_json(RESULT, result)
    return result


def _write_freeze() -> dict[str, Any]:
    if FREEZE.exists():
        raise FileExistsError(f"refusing to overwrite {FREEZE}")
    if RESULT.exists() or RUN_STATE.exists():
        raise RuntimeError("refusing to freeze after fresh selector science has started")
    if not SMOKE.is_file():
        raise FileNotFoundError(f"missing technical smoke: {SMOKE}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    payload = json.loads(json.dumps(_freeze_payload()))
    if int(smoke.get("seed", -1)) != TECHNICAL_SEED:
        raise RuntimeError("utility selector technical smoke seed mismatch")
    if smoke.get("helper_sha256") != payload["helper_sha256"]:
        raise RuntimeError("utility selector technical smoke does not bind current helper")
    if float(smoke.get("selector_route_numeric_renumber_max_error", 1.0)) > 1e-7:
        raise RuntimeError("utility selector technical smoke route invariance failed")
    if not bool(smoke.get("utility_labels_constructed")):
        raise RuntimeError("utility selector technical smoke did not exercise utility labels")
    technical = payload.get("technical_smoke") or {}
    if technical.get("sha256") != sha256_file(SMOKE):
        raise RuntimeError("utility selector freeze does not bind current smoke bytes")
    _write_json(FREEZE, payload)
    if json.loads(FREEZE.read_text(encoding="utf-8")) != payload:
        raise RuntimeError("utility selector freeze round-trip validation failed")
    return payload


def _run() -> dict[str, Any]:
    if RESULT.exists() or RUN_STATE.exists():
        raise FileExistsError("refusing to reuse utility-selector fresh science state")
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing freeze: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = json.loads(json.dumps(_freeze_payload()))
    for key in (
        "protocol",
        "population_gate",
        "acceptance",
        "helper_sha256",
        "owner_sources",
        "technical_smoke",
        "antecedents",
        "replacement_expert",
        "selector_input",
        "selector_target",
        "selection",
        "runtime_contract",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"utility selector freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    helper_sha = sha256_file(Path(__file__))
    technical = freeze.get("technical_smoke") or {}
    if int(smoke.get("seed", -1)) != TECHNICAL_SEED:
        raise RuntimeError("utility selector technical smoke seed mismatch")
    if smoke.get("helper_sha256") != freeze["helper_sha256"]:
        raise RuntimeError("utility selector technical smoke was not run with frozen helper")
    if helper_sha != freeze["helper_sha256"]:
        raise RuntimeError("utility selector helper changed after freeze")
    if technical.get("sha256") != sha256_file(SMOKE):
        raise RuntimeError("utility selector frozen smoke hash mismatch")
    if max(
        float(smoke.get("route_numeric_renumber_count_max_error", 1.0)),
        float(smoke.get("route_numeric_renumber_time_max_error", 1.0)),
        float(smoke.get("selector_route_numeric_renumber_max_error", 1.0)),
    ) > 1e-7:
        raise RuntimeError("utility selector routing numeric-ID invariance smoke failed")
    if (
        not bool(smoke.get("finite_loss"))
        or not bool(smoke.get("max_count_finite_loss"))
        or float(smoke.get("max_count_time_loss", 0.0)) <= 0.0
        or not bool(smoke.get("selector_feature_finite"))
        or not bool(smoke.get("utility_labels_constructed"))
        or float(smoke.get("selector_gradient_l1", 0.0)) <= 1e-6
    ):
        raise RuntimeError("utility selector technical trainability smoke failed")

    base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if not isinstance(base, live.SceneCrossingDirectionalModel):
        raise TypeError("P065 directional source required")
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after utility-selector freeze")
    if source_bindings(scored_runtime_only=True) != freeze["owner_sources"]:
        raise RuntimeError("Passage scored sources changed after utility-selector freeze")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage = "preflight"
    train_population = fit_population = validation_population = None
    selector_train_burst_population = None
    selector_train_population = selector_fit_population = selector_validation_population = None
    selector_dev_population = dev_population = None
    train_pattern_population = selector_train_pattern_population = dev_pattern_population = None
    selector_threshold = None
    selector_validation_threshold = None
    expert_history: list[dict[str, Any]] = []
    selector_history: list[dict[str, Any]] = []

    try:
        with exclusive_heavy_job(ROOT, action="burst-full-replacement-utility-selector-v1"):
            stage = "expert_train_generation"
            _write_run_state("expert_train_generation_started")
            train_raw, train_pattern_population = _build("train")
            train_rows, train_overflow = _prepare_rows(
                base,
                train_raw,
                retain_example=False,
            )
            del train_raw
            train_population = _population(train_rows, train_overflow)
            _require_train_population(train_population)

            stage = "expert_training"
            _write_run_state("expert_training_started")
            (
                expert,
                best_expert_epoch,
                best_expert_loss,
                expert_history,
                weights,
                fit_population,
                validation_population,
            ) = _train_replacement_expert(base, train_rows, device=device)
            del train_rows

            stage = "selector_train_generation"
            _write_run_state(
                "selector_train_generation_started",
                selected_expert_epoch=best_expert_epoch,
                selected_expert_validation_loss=best_expert_loss,
            )
            selector_raw, selector_train_pattern_population = _build("selector_train")
            selector_rows, selector_overflow = _prepare_rows(
                base,
                selector_raw,
                retain_example=True,
            )
            del selector_raw
            selector_train_burst_population = _population(selector_rows, selector_overflow)
            _require_train_population(selector_train_burst_population)
            selector_baseline_events = _baseline_events(base, selector_rows, device=device)
            selector_replacement_exits = _predict_exit_rows(expert, selector_rows, device=device)
            selector_replacement_events = _candidate_events(
                selector_replacement_exits,
                selector_baseline_events,
            )
            selector_labels, _selector_utility_details = _relative_utility_labels(
                selector_rows,
                selector_baseline_events,
                selector_replacement_events,
            )
            selector_train_population = _selector_population(selector_rows, selector_labels)
            selector_fit_rows, selector_validation_rows = _selector_split(
                selector_rows,
                selector_labels,
            )
            selector_fit_population = _selector_population(
                selector_fit_rows,
                selector_labels,
            )
            selector_validation_population = _selector_population(
                selector_validation_rows,
                selector_labels,
            )
            selector_population_checks = _require_selector_population(
                selector_train_population,
                selector_fit_population,
                selector_validation_population,
            )
            selector_features = _selector_features(expert, selector_rows, device=device)

            stage = "selector_training"
            _write_run_state("selector_training_started")
            (
                selector,
                best_selector_epoch,
                best_selector_loss,
                selector_history,
            ) = _train_selector(
                selector_fit_rows,
                selector_validation_rows,
                features=selector_features,
                labels=selector_labels,
                device=device,
            )
            validation_scores = _selector_scores(
                selector,
                selector_validation_rows,
                features=selector_features,
                device=device,
            )
            selector_threshold, selector_validation_threshold = _select_threshold(
                selector_validation_rows,
                validation_scores,
                selector_labels,
            )
            _write_run_state(
                "selector_frozen_before_dev",
                selected_expert_epoch=best_expert_epoch,
                selected_selector_epoch=best_selector_epoch,
                selector_threshold=float(selector_threshold),
            )
            del selector_rows, selector_features

            stage = "dev_generation"
            _write_run_state("dev_generation_started")
            dev_raw, dev_pattern_population = _build("dev")
            dev_rows, dev_overflow = _prepare_rows(base, dev_raw, retain_example=True)
            del dev_raw
            dev_population = _population(dev_rows, dev_overflow)
            _require_population(train_population, dev_population)
            if source_bindings(scored_runtime_only=True) != freeze["owner_sources"]:
                raise RuntimeError("Passage scored sources changed during utility-selector run")

            stage = "independent_dev"
            _write_run_state("independent_dev_started")
            baseline_events = _baseline_events(base, dev_rows, device=device)
            replacement_exits = _predict_exit_rows(expert, dev_rows, device=device)
            replacement_events = _candidate_events(replacement_exits, baseline_events)
            dev_labels, _dev_utility_details = _relative_utility_labels(
                dev_rows,
                baseline_events,
                replacement_events,
            )
            selector_dev_population = _selector_population(dev_rows, dev_labels)
            selector_population_checks = _require_selector_population(
                selector_train_population,
                selector_fit_population,
                selector_validation_population,
                selector_dev_population,
            )
            dev_features = _selector_features(expert, dev_rows, device=device)
            dev_scores = _selector_scores(
                selector,
                dev_rows,
                features=dev_features,
                device=device,
            )
            classification = _selector_classification(
                dev_rows,
                dev_scores,
                dev_labels,
                threshold=float(selector_threshold),
            )
            selected_events = _selected_events(
                dev_rows,
                scores=dev_scores,
                threshold=float(selector_threshold),
                baseline=baseline_events,
                replacement=replacement_events,
            )
            baseline = _score_groups(dev_rows, baseline_events)
            replacement = _score_groups(dev_rows, replacement_events)
            candidate = _score_groups(dev_rows, selected_events)
            acceptance = _accept_selector(candidate, baseline, classification)
            if sha256_file(Path(__file__)) != helper_sha:
                raise RuntimeError("utility selector helper changed during fresh science")
    except Exception as error:
        trace = traceback.format_exc()
        if stage == "preflight":
            raise
        decision = "reject_before_runtime" if _scientific_rejection(error) else "execution_aborted"
        _write_run_state(
            decision,
            failure_stage=stage,
            error=f"{type(error).__name__}: {error}",
            traceback=trace,
        )
        return _write_rejection(
            stage=stage,
            error=error,
            trace=trace,
            train_population=train_population,
            fit_population=fit_population,
            validation_population=validation_population,
            selector_train_burst_population=selector_train_burst_population,
            selector_train_population=selector_train_population,
            selector_fit_population=selector_fit_population,
            selector_validation_population=selector_validation_population,
            dev_population=dev_population,
            selector_dev_population=selector_dev_population,
        )

    decision = (
        "eligible_for_fresh_runtime_replacement_experiment"
        if acceptance["pass"] else "reject_before_runtime"
    )
    checkpoint = None
    if acceptance["pass"]:
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": 1,
                "kind": "passage_burst_full_replacement_utility_selector_v1_checkpoint",
                "replacement_expert_state": expert.state_dict(),
                "selector_state": selector.state_dict(),
                "selector_threshold": float(selector_threshold),
                "source_p065_sha256": source_sha,
                "helper_sha256": helper_sha,
                "protocol": PROTOCOL,
                "selected_expert_epoch": best_expert_epoch,
                "selected_selector_epoch": best_selector_epoch,
            },
            CHECKPOINT,
        )
        checkpoint = {
            "path": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(CHECKPOINT),
        }

    result = {
        "schema_version": 1,
        "kind": "passage_burst_full_replacement_utility_selector_v1_result",
        "date": "2026-11-05",
        "decision": decision,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_model_sha256": source_sha,
        "thresholds_unchanged": metadata["thresholds"],
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": acceptance,
        "train_population": train_population,
        "fit_population": fit_population,
        "validation_population": validation_population,
        "selector_train_burst_population": selector_train_burst_population,
        "selector_train_population": selector_train_population,
        "selector_fit_population": selector_fit_population,
        "selector_validation_population": selector_validation_population,
        "dev_population": dev_population,
        "selector_dev_population": selector_dev_population,
        "selector_population_checks": selector_population_checks,
        "train_pattern_population": train_pattern_population,
        "selector_train_pattern_population": selector_train_pattern_population,
        "dev_pattern_population": dev_pattern_population,
        "selected_expert_epoch": best_expert_epoch,
        "selected_expert_validation_loss": best_expert_loss,
        "expert_history": expert_history,
        "class_weights": [float(value) for value in weights.tolist()],
        "selected_selector_epoch": best_selector_epoch,
        "selected_selector_validation_loss": best_selector_loss,
        "selector_history": selector_history,
        "selector_validation_threshold": selector_validation_threshold,
        "selector_threshold": float(selector_threshold),
        "selector_dev_classification": classification,
        "baseline_dev": baseline,
        "full_replacement_dev": replacement,
        "candidate_dev": candidate,
        "checkpoint": checkpoint,
        "helper_sha256": helper_sha,
        "seed_disposition": _seed_disposition(
            "completed",
            passed=bool(acceptance["pass"]),
        ),
        "policy": (
            "Fresh synthetic relative-utility selector gate. Replacement expert selection "
            "uses only expert-train internal validation; selector fitting, epoch selection "
            "and zero-FP threshold use a separate selector-train population; independent dev "
            "is generated only after expert state, selector state and threshold are fixed. "
            "P065 production, reviewed real and later runtime/holdout gates remain untouched."
        ),
    }
    _write_json(RESULT, result)
    _write_run_state(
        "completed",
        decision=decision,
        selected_expert_epoch=best_expert_epoch,
        selected_selector_epoch=best_selector_epoch,
        selector_threshold=float(selector_threshold),
    )
    return result

def main(argv: list[str] | None = None) -> None:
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
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "selected_expert_epoch": result.get("selected_expert_epoch"),
                "selected_selector_epoch": result.get("selected_selector_epoch"),
                "selector_threshold": result.get("selector_threshold"),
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


