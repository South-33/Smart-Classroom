"""Fresh synthetic gate for event-order-conditioned routed exit renewal.

The model sees the unchanged production Passage observation tensors plus an
anonymous camera-local routing sidecar.  Local tracker IDs are equality keys
only: their numeric values never enter learned tensors, and no route is linked
across cameras.

The rejected reset renewal recovered substantial close-event recall but still
mixed two different calibration problems: first-event false alarms in dense
worlds and later close-event survival. This experiment keeps the exact routed
observation representation, Poisson interval likelihood, temporal reset, and
fixed unit-hazard decoder, but uses one scalar head before any emitted exit and
a second scalar head after the first event. Event order is only the binary
runtime state "no exit yet" versus "one or more exits emitted"; it is not an
actor identity, route count, cumulative target, threshold, or family feature.
No reusable lane, family post-filter, residual event addition, or settlement
rescue is used.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import sha256_file, source_bindings


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/global-exit-ordered-renewal-v1-freeze-20261105.json"
SMOKE = ROOT / "pipeline/passage/benchmark/receipts/global-exit-ordered-renewal-v1-smoke-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/global-exit-ordered-renewal-v1-result-20261105.json"
CHECKPOINT = ROOT / "pipeline/passage/output/tmp/global-exit-ordered-renewal-v1-20261105.pt"

TECHNICAL_SEED = 2026120916
PROTOCOL = {
    "train_seed": 2026120912,
    "dev_seed": 2026120913,
    "model_seed": 2026120914,
    "reserved_holdout_seed": 2026120915,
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
    "track_dilations": (1, 2, 4, 8),
    "intensity_dilations": (1, 2, 4, 8, 16),
    "intensity_head_dim": 64,
    "epochs": 10,
    "batch_size": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "fit_fraction": 0.8,
    "event_clock_delay_ms": float(live.DECISION_DELAY_MS),
    "intensity_unit": "events_per_second",
    "decoder_hazard_step": 1.0,
    "predicted_events_per_world_guard": 128,
}

PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit", "local_exit_single_confuser"),
}

# These floors are sequence/event coverage checks, not P065-burst counts.  They
# are intentionally below the prior consumed populations while still requiring
# the close patterns and true no-exit controls to be represented before any
# optimizer step.
POPULATION_GATE = {
    "train_eligible_worlds_min": 180,
    "dev_eligible_worlds_min": 115,
    "train_exit_events_min": 140,
    "dev_exit_events_min": 80,
    "train_multi_exit_worlds_min": 30,
    "dev_multi_exit_worlds_min": 15,
    "train_no_exit_worlds_min": 8,
    "dev_no_exit_worlds_min": 4,
    "train_triple_close_exit_events_min": 36,
    "dev_triple_close_exit_events_min": 18,
    "train_local_double_exit_events_min": 24,
    "dev_local_double_exit_events_min": 8,
    "fit_eligible_worlds_min": 135,
    "validation_eligible_worlds_min": 30,
    "fit_exit_events_min": 100,
    "validation_exit_events_min": 20,
    "fit_multi_exit_worlds_min": 20,
    "validation_multi_exit_worlds_min": 5,
    "fit_no_exit_worlds_min": 5,
    "validation_no_exit_worlds_min": 1,
    "fit_triple_close_exit_events_min": 24,
    "validation_triple_close_exit_events_min": 6,
    "fit_local_double_exit_events_min": 16,
    "validation_local_double_exit_events_min": 4,
}

ACCEPTANCE = {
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
    "failure": (
        "Reject before holdout/runtime integration. Do not tune intensity scaling, "
        "hazard step, loss weighting, route temporalization, family counts, or "
        "consumed seeds on independent dev."
    ),
}


@dataclass(slots=True)
class RoutedExample:
    example: training.SceneCrossingExample
    pattern: str
    route_ids: torch.Tensor  # [T,C,P], arbitrary equality labels; -1 is no token


@dataclass(slots=True)
class EncodedRow:
    world_id: str
    family: str
    pattern: str
    encoded: torch.Tensor
    mask: torch.Tensor
    meta: torch.Tensor
    routes: torch.Tensor
    timestamps_ms: torch.Tensor
    target_counts: torch.Tensor
    example: training.SceneCrossingExample | None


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
                -float(
                    max(0, track.bbox[2] - track.bbox[0])
                    * max(0, track.bbox[3] - track.bbox[1])
                ),
            ),
        )[: live.MAX_PEOPLE]
        keys: list[tuple[str, int]] = [
            (str(slot_id), int(track.track_id)) for track in ranked
        ]
        if self.features.retain_lost_tracklets and len(keys) < live.MAX_PEOPLE:
            values = tracker_lifecycle.get("lost_track_ids") or ()
            lost_candidates: list[tuple[float, tuple[str, int]]] = []
            for track_id in values:
                key = (str(slot_id), int(track_id))
                history = self.features._track_motion.get(key)
                if not history or key not in self.features._track_last_token:
                    continue
                missing_age_ms = max(
                    0.0, float(timestamp_ms) - history[-1].timestamp_ms
                )
                if missing_age_ms <= self.features.lost_tracklet_max_age_ms + 1e-9:
                    lost_candidates.append((missing_age_ms, key))
            lost_candidates.sort(key=lambda row: (row[0], row[1][1]))
            keys.extend(
                key
                for _age, key in lost_candidates[
                    : live.MAX_PEOPLE - len(keys)
                ]
            )
        route = torch.full((live.MAX_PEOPLE,), -1, dtype=torch.long)
        for index, (slot, track_id) in enumerate(keys):
            route[index] = self._label(camera_role, slot, track_id)
        return route

    def observe_stream(
        self,
        *,
        slot_id,
        camera_role,
        timestamp_ms,
        frame_index,
        frame_size,
        person_tracks,
        tracker_lifecycle,
    ) -> None:
        del frame_index
        self._pending_edges.extend(
            self.features.observe_stream(
                slot_id=slot_id,
                camera_role=camera_role,
                timestamp_ms=timestamp_ms,
                frame_size=frame_size,
                person_tracks=person_tracks,
                tracker_lifecycle=tracker_lifecycle,
            )
        )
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
        routes = torch.full(
            (len(live.CAMERA_ROLES), live.MAX_PEOPLE), -1, dtype=torch.long
        )
        for role_index, role in enumerate(live.CAMERA_ROLES):
            latest = self.features._latest.get(role)
            routed = self._latest_routes.get(role)
            if latest is None or routed is None:
                continue
            age_ms = max(0.0, float(timestamp_ms) - float(latest.timestamp_ms))
            if age_ms > live.MAX_CAMERA_AGE_MS + 1e-9:
                continue
            if abs(float(routed[0]) - float(latest.timestamp_ms)) > 1e-6:
                raise AssertionError(
                    "routing sidecar is not aligned to feature source timestamp"
                )
            routes[role_index] = routed[1]
            expected = int(frame.people_mask[role_index].sum().item())
            actual = int((routes[role_index] >= 0).sum().item())
            if expected != actual:
                raise AssertionError(
                    f"route/token count mismatch role={role}: {actual} != {expected}"
                )
        self.frames.append(frame)
        self.routes.append(routes)
        self.endpoint_edges.append(tuple(self._pending_edges))
        self._pending_edges.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


def _routed_example_for_item(
    item, *, prove_feature_parity: bool = False
) -> RoutedExample:
    build = training.samples_for_world(item, start_observe_seconds=1.0)
    if build.tape is None:
        raise RuntimeError("routed training world did not retain runtime tape")
    collector = RoutedCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("routed feature clock emitted no frames")
    if prove_feature_parity:
        reference = training._FeatureCollector()
        replay_runtime_tape(reference, build.tape, flush_ms=0.0)
        if len(reference.frames) != len(collector.frames):
            raise AssertionError("routed collector changed feature frame count")
        for left, right in zip(reference.frames, collector.frames, strict=True):
            if not torch.equal(left.people, right.people):
                raise AssertionError("routing sidecar changed production person tensor")
            if not torch.equal(left.people_mask, right.people_mask):
                raise AssertionError("routing sidecar changed production person mask")
            if not torch.equal(left.camera_meta, right.camera_meta):
                raise AssertionError("routing sidecar changed production camera metadata")
    timestamps = torch.tensor(
        [float(frame.timestamp_ms) for frame in collector.frames],
        dtype=torch.float64,
    )
    people = torch.stack([frame.people for frame in collector.frames])
    people_mask = torch.stack([frame.people_mask for frame in collector.frames])
    camera_meta = torch.stack([frame.camera_meta for frame in collector.frames])
    lifecycle_events = torch.stack(
        [
            frame.lifecycle_events
            if frame.lifecycle_events is not None
            else torch.zeros(live.LIFECYCLE_EVENT_DIM)
            for frame in collector.frames
        ]
    )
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
        split=f"global-exit-ordered-renewal-{prefix}",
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
                item, PROTOCOL["source_fps"]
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
                f"renewal source pattern count changed: {key}="
                f"{pattern_counts.get(key, 0)} expected={count}"
            )
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(pattern_counts.items())
    }


def _build(
    prefix: str, *, prove_feature_parity: bool = False
) -> tuple[list[RoutedExample], dict[str, int]]:
    items, pattern_population = _selected_items(
        prefix, seed=int(PROTOCOL[f"{prefix}_seed"])
    )
    started = time.perf_counter()
    rows = []
    for index, item in enumerate(items, start=1):
        rows.append(
            _routed_example_for_item(
                item, prove_feature_parity=prove_feature_parity
            )
        )
        if index % 8 == 0 or index == len(items):
            print(
                json.dumps(
                    {
                        "phase": f"global_exit_ordered_renewal_{prefix}_build",
                        "completed": index,
                        "total": len(items),
                        "seconds": round(time.perf_counter() - started, 3),
                    }
                ),
                flush=True,
            )
    return rows, pattern_population


def _exit_truths(row: RoutedExample) -> list[Any]:
    return sorted(
        (
            truth
            for truth in row.example.truth_events
            if str(truth.direction) == "exit"
        ),
        key=lambda truth: float(truth.timestamp_ms),
    )


def _target_index(example: training.SceneCrossingExample, truth: Any) -> int | None:
    target_ms = float(truth.timestamp_ms) + float(PROTOCOL["event_clock_delay_ms"])
    for index, timestamp in enumerate(example.timestamps_ms.tolist()):
        if index < 1:
            continue
        if float(timestamp) >= target_ms - 1e-9:
            return index
    return None


def _eligibility(row: RoutedExample) -> tuple[bool, str | None]:
    for truth in _exit_truths(row):
        if truth.key not in row.example.observable_event_keys:
            return False, "unobservable_exit"
        if _target_index(row.example, truth) is None:
            return False, "untargetable_exit"
    return True, None


def _target_counts(row: RoutedExample) -> torch.Tensor:
    eligible, reason = _eligibility(row)
    if not eligible:
        raise RuntimeError(
            f"cannot train renewal process on ineligible world {row.example.world_id}: {reason}"
        )
    counts = torch.zeros(len(row.example.timestamps_ms), dtype=torch.float32)
    for truth in _exit_truths(row):
        index = _target_index(row.example, truth)
        if index is None:
            raise RuntimeError("eligible exit unexpectedly lacks a target tick")
        counts[index] += 1.0
    return counts


def _population(rows: Sequence[RoutedExample]) -> dict[str, Any]:
    eligible_rows = []
    reasons = Counter()
    for row in rows:
        eligible, reason = _eligibility(row)
        if eligible:
            eligible_rows.append(row)
        else:
            reasons[str(reason)] += 1

    def summary(selected: Sequence[RoutedExample]) -> dict[str, int]:
        exit_counts = [len(_exit_truths(row)) for row in selected]
        return {
            "worlds": len(selected),
            "exit_events": int(sum(exit_counts)),
            "no_exit_worlds": int(sum(count == 0 for count in exit_counts)),
            "multi_exit_worlds": int(sum(count >= 2 for count in exit_counts)),
            "count3_worlds": int(sum(count >= 3 for count in exit_counts)),
        }

    by_family = {}
    for family in sorted({row.example.family for row in rows}):
        selected = [row for row in eligible_rows if row.example.family == family]
        by_family[family] = summary(selected)
    by_pattern = {}
    for pattern in sorted({row.pattern for row in rows}):
        selected = [row for row in eligible_rows if row.pattern == pattern]
        by_pattern[pattern] = summary(selected)
    result = summary(eligible_rows)
    result.update(
        {
            "source_worlds": len(rows),
            "eligible_worlds": len(eligible_rows),
            "ineligible_worlds": len(rows) - len(eligible_rows),
            "ineligible_reasons": dict(sorted(reasons.items())),
            "by_family": by_family,
            "by_pattern": by_pattern,
        }
    )
    return result


def _eligible_rows(rows: Sequence[RoutedExample]) -> list[RoutedExample]:
    return [row for row in rows if _eligibility(row)[0]]


def _split_fit_validation(rows: Sequence[RoutedExample]) -> tuple[list[RoutedExample], list[RoutedExample]]:
    eligible = _eligible_rows(rows)
    if len(eligible) < 2:
        raise RuntimeError("renewal train population has fewer than two eligible worlds")
    groups: dict[tuple[str, str, int], list[RoutedExample]] = defaultdict(list)
    for row in eligible:
        bucket = min(3, len(_exit_truths(row)))
        groups[(row.example.family, row.pattern, bucket)].append(row)
    fit: list[RoutedExample] = []
    validation: list[RoutedExample] = []
    validation_fraction = 1.0 - float(PROTOCOL["fit_fraction"])
    for key in sorted(groups):
        ordered = sorted(
            groups[key],
            key=lambda row: hashlib.sha256(row.example.world_id.encode()).hexdigest(),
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
    if not fit or not validation:
        raise RuntimeError("renewal train split produced an empty partition")
    return fit, validation


def _gate_value(population: Mapping[str, Any], name: str) -> int:
    if name == "eligible_worlds":
        return int(population["eligible_worlds"])
    if name in {"exit_events", "multi_exit_worlds", "no_exit_worlds"}:
        return int(population[name])
    if name == "triple_close_exit_events":
        return int(population["by_pattern"].get("triple_exit_close", {}).get("exit_events", 0))
    if name == "local_double_exit_events":
        return int(population["by_pattern"].get("local_double_exit", {}).get("exit_events", 0))
    raise KeyError(name)


def _require_named_population(prefix: str, population: Mapping[str, Any]) -> None:
    checks = {}
    suffixes = (
        "eligible_worlds",
        "exit_events",
        "multi_exit_worlds",
        "no_exit_worlds",
        "triple_close_exit_events",
        "local_double_exit_events",
    )
    for suffix in suffixes:
        key = f"{prefix}_{suffix}_min"
        if key not in POPULATION_GATE:
            continue
        checks[suffix] = _gate_value(population, suffix) >= int(POPULATION_GATE[key])
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            f"renewal {prefix} population failed frozen minimums: {failed}; "
            f"population={dict(population)}"
        )


class TrackRoutedEncoder(nn.Module):
    """Frozen P065 frame encoder plus trainable local-route temporal residual."""

    def __init__(self, exit_expert: live.SceneCrossingModel) -> None:
        super().__init__()
        self.person_set = deepcopy(exit_expert.person_set).requires_grad_(False)
        self.camera = deepcopy(exit_expert.camera).requires_grad_(False)
        self.joint = deepcopy(exit_expert.joint).requires_grad_(False)
        self.track_temporal = nn.ModuleList(
            live.CausalConvBlock(live.PERSON_EMBED_DIM, int(dilation))
            for dilation in PROTOCOL["track_dilations"]
        )
        self.track_project = nn.Linear(
            live.PERSON_EMBED_DIM, live.PERSON_EMBED_DIM
        )
        nn.init.zeros_(self.track_project.weight)
        nn.init.zeros_(self.track_project.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        self.person_set.eval()
        self.camera.eval()
        self.joint.eval()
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
                starts = [0]
                for index in range(1, len(coordinates)):
                    if int(coordinates[index, 0]) != int(coordinates[index - 1, 0]) + 1:
                        starts.append(index)
                starts.append(len(coordinates))
                for start, end in zip(starts[:-1], starts[1:], strict=True):
                    segment = coordinates[start:end]
                    values = torch.stack(
                        [
                            encoded[batch_index, int(t), int(c), int(p)]
                            for t, c, p in segment.tolist()
                        ]
                    )
                    trace = values.transpose(0, 1).unsqueeze(0)
                    for block in self.track_temporal:
                        trace = block(trace)
                    residual = self.track_project(
                        trace.squeeze(0).transpose(0, 1)
                    )
                    for row, (t, c, p) in enumerate(segment.tolist()):
                        output[batch_index, int(t), int(c), int(p)] = (
                            values[row] + residual[row]
                        )
        return output

    def forward(
        self,
        encoded: torch.Tensor,
        people_mask: torch.Tensor,
        camera_meta: torch.Tensor,
        route_ids: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self._temporalized(encoded, route_ids)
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
        camera = self.camera(
            torch.cat((summed, mean, maximum, slots, camera_meta), dim=-1)
        )
        return self.joint(camera.flatten(start_dim=-2))


class OrderedExitRenewal(nn.Module):
    """Reset next-exit risk with separate first and repeat event heads."""

    def __init__(self, exit_expert: live.SceneCrossingModel) -> None:
        super().__init__()
        self.routed = TrackRoutedEncoder(exit_expert)
        self.temporal = nn.ModuleList(
            live.CausalConvBlock(live.JOINT_DIM, int(dilation))
            for dilation in PROTOCOL["intensity_dilations"]
        )
        hidden = int(PROTOCOL["intensity_head_dim"])
        self.first_intensity_head = nn.Sequential(
            nn.Linear(live.JOINT_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.repeat_intensity_head = nn.Sequential(
            nn.Linear(live.JOINT_DIM, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.routed.person_set.eval()
        self.routed.camera.eval()
        self.routed.joint.eval()
        return self

    def routed_hidden(
        self,
        encoded: torch.Tensor,
        mask: torch.Tensor,
        meta: torch.Tensor,
        routes: torch.Tensor,
    ) -> torch.Tensor:
        return self.routed(encoded, mask, meta, routes)

    def intensity_logits(self, hidden: torch.Tensor, *, repeat: bool) -> torch.Tensor:
        value = hidden.transpose(1, 2)
        for block in self.temporal:
            value = block(value)
        hidden = value.transpose(1, 2)
        head = self.repeat_intensity_head if repeat else self.first_intensity_head
        return head(hidden).squeeze(-1)


def _encode_rows(
    base: live.SceneCrossingDirectionalModel,
    rows: Sequence[RoutedExample],
    *,
    retain_example: bool,
) -> list[EncodedRow]:
    expert = base.exit_expert.cpu().eval()
    output = []
    started = time.perf_counter()
    for index, row in enumerate(rows, start=1):
        if not _eligibility(row)[0] and not retain_example:
            continue
        with torch.no_grad():
            encoded = expert.person(row.example.people.unsqueeze(0))[0].cpu()
        target_counts = (
            _target_counts(row)
            if _eligibility(row)[0]
            else torch.zeros(len(row.example.timestamps_ms), dtype=torch.float32)
        )
        output.append(
            EncodedRow(
                world_id=row.example.world_id,
                family=row.example.family,
                pattern=row.pattern,
                encoded=encoded,
                mask=row.example.people_mask.cpu(),
                meta=row.example.camera_meta.cpu(),
                routes=row.route_ids.cpu(),
                timestamps_ms=row.example.timestamps_ms.cpu(),
                target_counts=target_counts,
                example=row.example if retain_example else None,
            )
        )
        if index % 16 == 0 or index == len(rows):
            print(
                json.dumps(
                    {
                        "phase": "global_exit_ordered_renewal_encode",
                        "completed": index,
                        "total": len(rows),
                        "retained": len(output),
                        "seconds": round(time.perf_counter() - started, 3),
                    }
                ),
                flush=True,
            )
    return output


def _batch_tensors(rows: Sequence[EncodedRow]):
    lengths = [len(row.encoded) for row in rows]
    steps = max(lengths)
    batch = len(rows)
    encoded = torch.zeros(
        (
            batch,
            steps,
            len(live.CAMERA_ROLES),
            live.MAX_PEOPLE,
            live.PERSON_EMBED_DIM,
        )
    )
    mask = torch.zeros(
        (batch, steps, len(live.CAMERA_ROLES), live.MAX_PEOPLE),
        dtype=torch.bool,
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
    return encoded, mask, meta, routes, lengths


def _event_ticks(target_counts: torch.Tensor, *, length: int) -> list[int]:
    return [
        int(index)
        for index in (target_counts[:length] > 0.0).nonzero(as_tuple=False).flatten().tolist()
        if int(index) >= 1
    ]


def _renewal_loss(
    model: OrderedExitRenewal,
    rows: Sequence[EncodedRow],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    encoded, mask, meta, routes, lengths = _batch_tensors(rows)
    hidden = model.routed_hidden(
        encoded.to(device),
        mask.to(device),
        meta.to(device),
        routes.to(device),
    )
    losses = []
    survival_sum = 0.0
    events = 0.0
    intervals = 0
    reset_segments = 0
    first_segments = 0
    repeat_segments = 0
    for index, row in enumerate(rows):
        n = lengths[index]
        if n < 2:
            continue
        timestamps = row.timestamps_ms.to(device)
        dt_seconds = (timestamps[1:n] - timestamps[: n - 1]).to(torch.float32) / 1000.0
        if bool((dt_seconds <= 0.0).any().item()):
            raise RuntimeError(f"non-positive renewal interval in {row.world_id}")

        start = 0
        boundaries = _event_ticks(row.target_counts, length=n) + [n - 1]
        for segment_index, end in enumerate(boundaries):
            if end <= start:
                continue
            segment = hidden[index : index + 1, start : end + 1]
            repeat = segment_index > 0
            segment_logits = model.intensity_logits(segment, repeat=repeat)[0, 1:]
            rate = torch.nn.functional.softplus(segment_logits)
            interval_dt = dt_seconds[start:end]
            mu = rate * interval_dt
            # Target tensors are constants, but generated examples can carry
            # inference-tensor provenance. Clone before autograd saves them.
            target = row.target_counts[start + 1 : end + 1].to(device).clone()
            nll = mu - target * torch.log(mu.clamp(min=1e-8)) + torch.lgamma(target + 1.0)
            losses.append(nll)
            survival_sum += float(mu.detach().sum().cpu())
            events += float(target.detach().sum().cpu())
            intervals += len(target)
            reset_segments += 1
            if repeat:
                repeat_segments += 1
            else:
                first_segments += 1
            start = end
    if not losses:
        raise RuntimeError("renewal batch contains no intervals")
    flat = torch.cat(losses)
    return flat.mean(), {
        "mean_nll": float(flat.detach().mean().cpu()),
        "mean_integrated_intensity": survival_sum / max(1, intervals),
        "target_events": events,
        "intervals": float(intervals),
        "reset_segments": float(reset_segments),
        "first_segments": float(first_segments),
        "repeat_segments": float(repeat_segments),
    }


def _renewal_crossing_fractions(
    *,
    accumulated: float,
    interval_mu: float,
) -> tuple[float, ...]:
    """Fixed within-interval crossings before the caller resets renewal risk."""

    step = float(PROTOCOL["decoder_hazard_step"])
    if step <= 0.0:
        raise ValueError("renewal hazard step must be positive")
    previous = max(0.0, float(accumulated))
    mu = max(0.0, float(interval_mu))
    total = previous + mu
    count = max(0, int(math.floor((total + 1e-12) / step)))
    if count > int(PROTOCOL["predicted_events_per_world_guard"]):
        raise RuntimeError("renewal interval exceeded event guard")
    if count == 0:
        return ()
    return tuple(
        min(1.0, max(0.0, ((index + 1) * step - previous) / max(mu, 1e-12)))
        for index in range(count)
    )


def _events_from_renewal_hidden(
    *,
    model: OrderedExitRenewal,
    hidden: torch.Tensor,
    world_id: str,
    timestamps_ms: Sequence[float],
    device: torch.device,
) -> list[Any]:
    from pipeline.passage.settlement import SettledEvent

    if hidden.ndim != 2 or hidden.shape[0] != len(timestamps_ms):
        raise ValueError("renewal hidden state and timestamps do not align")
    step = float(PROTOCOL["decoder_hazard_step"])
    if step <= 0.0:
        raise ValueError("renewal hazard step must be positive")
    events = []
    guard = int(PROTOCOL["predicted_events_per_world_guard"])
    start = 0
    while start < len(timestamps_ms) - 1:
        segment = hidden[start:].unsqueeze(0).to(device)
        logits = model.intensity_logits(segment, repeat=bool(events))[0]
        cumulative = 0.0
        emitted = False
        for local_index in range(1, len(logits)):
            global_index = start + local_index
            left_ms = float(timestamps_ms[global_index - 1])
            right_ms = float(timestamps_ms[global_index])
            dt_seconds = max(1e-9, (right_ms - left_ms) / 1000.0)
            mu = float(torch.nn.functional.softplus(logits[local_index]).item()) * dt_seconds
            previous = cumulative
            cumulative += max(0.0, mu)
            fractions = _renewal_crossing_fractions(
                accumulated=previous,
                interval_mu=mu,
            )
            if not fractions:
                continue

            for fraction in fractions:
                if len(events) >= guard:
                    raise RuntimeError(
                        f"renewal prediction exceeded {guard} events in {world_id}"
                    )
                decision_ms = left_ms + fraction * (right_ms - left_ms)
                evidence_ms = max(
                    0.0, decision_ms - float(PROTOCOL["event_clock_delay_ms"])
                )
                events.append(
                    SettledEvent(
                        stream_id=world_id,
                        direction="exit",
                        emitted_at_ms=right_ms,
                        evidence_ids=(f"ordered-renewal:{len(events)}",),
                        evidence_timestamps_ms=(evidence_ms,),
                        settlement="single",
                    )
                )
            # Discard all accumulated risk and restart the temporal risk state
            # at the causal tick that emitted the event interval.
            start = global_index
            emitted = True
            break
        if not emitted:
            break
    return events


@torch.inference_mode()
def _predict_exit_rows(
    model: OrderedExitRenewal,
    rows: Sequence[EncodedRow],
    *,
    device: torch.device,
) -> dict[str, list[Any]]:
    output = {}
    model.eval()
    for row in rows:
        hidden = model.routed_hidden(
            row.encoded.unsqueeze(0).to(device),
            row.mask.unsqueeze(0).to(device),
            row.meta.unsqueeze(0).to(device),
            row.routes.unsqueeze(0).to(device),
        )[0]
        timestamps = [float(value) for value in row.timestamps_ms.tolist()]
        if len(timestamps) < 2:
            output[row.world_id] = []
            continue
        output[row.world_id] = _events_from_renewal_hidden(
            model=model,
            hidden=hidden,
            world_id=row.world_id,
            timestamps_ms=timestamps,
            device=device,
        )
    return output


@torch.inference_mode()
def _baseline_events(
    base: live.SceneCrossingDirectionalModel,
    rows: Sequence[EncodedRow],
    *,
    device: torch.device,
) -> dict[str, list[Any]]:
    base = base.to(device).eval()
    thresholds, prominence = training._decoder_settings_from_checkpoint(SOURCE)
    output = {}
    for row in rows:
        if row.example is None:
            raise RuntimeError("baseline scoring requires retained Passage examples")
        example = row.example
        logits = base(
            example.people.unsqueeze(0).to(device),
            example.people_mask.unsqueeze(0).to(device),
            example.camera_meta.unsqueeze(0).to(device),
        )[0].cpu()
        output[row.world_id] = list(
            training._events_for_logits(
                example,
                logits,
                thresholds=thresholds,
                peak_prominence=prominence,
            )
        )
    return output


def _candidate_events(
    predicted_exits: Mapping[str, Sequence[Any]],
    baseline: Mapping[str, Sequence[Any]],
) -> dict[str, list[Any]]:
    output = {}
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
    rows: Sequence[EncodedRow], events_by_world: Mapping[str, Sequence[Any]]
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
    rows: Sequence[EncodedRow], events_by_world: Mapping[str, Sequence[Any]]
) -> dict[str, Any]:
    result = {"overall": _score(rows, events_by_world), "by_family": {}, "by_pattern": {}}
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


def _accept(candidate: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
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
    triple_tp_gain = int(c_triple["confusion"]["tp"]) - int(b_triple["confusion"]["tp"])
    multi_tp_gain = int(c_multi["confusion"]["tp"]) - int(b_multi["confusion"]["tp"])
    checks = {
        "triple_exit_close_tp_gain": triple_tp_gain >= int(ACCEPTANCE["triple_exit_close_tp_gain_min"]),
        "triple_exit_close_fp": int(c_triple["confusion"]["fp"]) <= int(b_triple["confusion"]["fp"]),
        "triple_exit_close_duplicates": int(c_triple["duplicates"]) <= int(b_triple["duplicates"]),
        "triple_exit_close_wrong_direction": int(c_triple["wrong_direction"]) <= int(b_triple["wrong_direction"]),
        "local_double_exit_fp": int(c_local_double["confusion"]["fp"]) <= int(b_local_double["confusion"]["fp"]),
        "local_double_exit_fn": int(c_local_double["confusion"]["fn"]) <= int(b_local_double["confusion"]["fn"]),
        "local_double_exit_duplicates": int(c_local_double["duplicates"]) <= int(b_local_double["duplicates"]),
        "local_double_exit_wrong_direction": int(c_local_double["wrong_direction"]) <= int(b_local_double["wrong_direction"]),
        "multi_crossing_tp_gain": multi_tp_gain >= int(ACCEPTANCE["multi_crossing_tp_gain_min"]),
        "multi_crossing_fp": int(c_multi["confusion"]["fp"]) <= int(b_multi["confusion"]["fp"]),
        "multi_crossing_duplicates": int(c_multi["duplicates"]) <= int(b_multi["duplicates"]),
        "multi_crossing_wrong_direction": int(c_multi["wrong_direction"]) <= int(b_multi["wrong_direction"]),
        "local_multiplicity_fp": int(c_local["confusion"]["fp"]) <= int(b_local["confusion"]["fp"]),
        "local_multiplicity_fn": int(c_local["confusion"]["fn"]) <= int(b_local["confusion"]["fn"]),
        "local_multiplicity_duplicates": int(c_local["duplicates"]) <= int(b_local["duplicates"]),
        "local_multiplicity_wrong_direction": int(c_local["wrong_direction"]) <= int(b_local["wrong_direction"]),
        "overall_fp": int(candidate_overall["confusion"]["fp"]) <= int(baseline_overall["confusion"]["fp"]),
        "overall_duplicates": int(candidate_overall["duplicates"]) <= int(baseline_overall["duplicates"]),
        "overall_wrong_direction": int(candidate_overall["wrong_direction"]) <= int(baseline_overall["wrong_direction"]),
        "overall_tp": int(candidate_overall["confusion"]["tp"]) >= int(baseline_overall["confusion"]["tp"]),
    }
    for family, key in (
        ("continuous_stream", "continuous"),
        ("handoff_robustness", "handoff"),
        ("tangential_edge_transfer", "tangential"),
    ):
        checks[f"{key}_fp_fn"] = _fp_fn(candidate["by_family"][family]) <= _fp_fn(baseline["by_family"][family])
        checks[f"{key}_duplicates"] = int(candidate["by_family"][family]["duplicates"]) <= int(baseline["by_family"][family]["duplicates"])
        checks[f"{key}_wrong_direction"] = int(candidate["by_family"][family]["wrong_direction"]) <= int(baseline["by_family"][family]["wrong_direction"])
    c_dense = candidate["by_family"]["dense_crowd"]
    b_dense = baseline["by_family"]["dense_crowd"]
    checks["dense_fp"] = int(c_dense["confusion"]["fp"]) <= int(b_dense["confusion"]["fp"])
    checks["dense_fn"] = int(c_dense["confusion"]["fn"]) <= int(b_dense["confusion"]["fn"])
    checks["dense_duplicates"] = int(c_dense["duplicates"]) <= int(b_dense["duplicates"])
    checks["dense_wrong_direction"] = int(c_dense["wrong_direction"]) <= int(b_dense["wrong_direction"])
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "triple_exit_close_tp_gain": triple_tp_gain,
        "multi_crossing_tp_gain": multi_tp_gain,
    }


def _renumber_routes(routes: torch.Tensor) -> torch.Tensor:
    output = routes.clone()
    values = torch.unique(routes[routes >= 0], sorted=True).tolist()
    for index, value in enumerate(values):
        output[routes == int(value)] = 10_000 + (len(values) - index) * 17
    return output


def _technical_items() -> tuple[Any, ...]:
    counts = _counts(
        {
            "multi_crossing": 12,
            "continuous_stream": 4,
            "local_multiplicity": 12,
            "handoff_robustness": 2,
            "dense_crowd": 8,
            "tangential_edge_transfer": 4,
        }
    )
    items = build_curriculum(
        split="global-exit-ordered-renewal-technical",
        counts=counts,
        base_seed=TECHNICAL_SEED,
    )
    selected = []
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        patterns = PATTERN_SELECTION.get(family)
        if patterns is not None and pattern not in patterns:
            continue
        selected.append(
            training._apply_source_fps_domain_randomization(item, PROTOCOL["source_fps"])
        )
        if len(selected) >= 8:
            break
    if len(selected) < 4:
        raise RuntimeError("technical renewal smoke did not select enough worlds")
    return tuple(selected)


def _state_dict_sha256(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(f"refusing to overwrite {SMOKE}")
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    routed = [
        _routed_example_for_item(item, prove_feature_parity=True)
        for item in _technical_items()
    ]
    eligible = _eligible_rows(routed)
    if not eligible:
        raise RuntimeError("technical renewal smoke has no eligible world")
    encoded = _encode_rows(base, eligible[:4], retain_example=False)
    torch.manual_seed(TECHNICAL_SEED)
    model = OrderedExitRenewal(base.exit_expert).eval()
    loss, diagnostics = _renewal_loss(model, encoded, device=torch.device("cpu"))
    row = encoded[0]
    with torch.inference_mode():
        original_hidden = model.routed_hidden(
            row.encoded.unsqueeze(0),
            row.mask.unsqueeze(0),
            row.meta.unsqueeze(0),
            row.routes.unsqueeze(0),
        )
        renumbered_hidden = model.routed_hidden(
            row.encoded.unsqueeze(0),
            row.mask.unsqueeze(0),
            row.meta.unsqueeze(0),
            _renumber_routes(row.routes).unsqueeze(0),
        )
        original_first = model.intensity_logits(original_hidden, repeat=False)
        renumbered_first = model.intensity_logits(renumbered_hidden, repeat=False)
        original_repeat = model.intensity_logits(original_hidden, repeat=True)
        renumbered_repeat = model.intensity_logits(renumbered_hidden, repeat=True)
    route_error = max(
        float((original_first - renumbered_first).abs().max()),
        float((original_repeat - renumbered_repeat).abs().max()),
    )
    forced = deepcopy(row)
    forced.target_counts = row.target_counts.clone()
    if len(forced.target_counts) < 3:
        raise RuntimeError("technical renewal row is too short")
    forced.target_counts[2] = 2.0
    forced_loss, forced_diag = _renewal_loss(
        model, [forced], device=torch.device("cpu")
    )
    model.zero_grad(set_to_none=True)
    forced_loss.backward()
    first_head_grad = sum(
        float(parameter.grad.abs().sum())
        for parameter in model.first_intensity_head.parameters()
        if parameter.grad is not None
    )
    repeat_head_grad = sum(
        float(parameter.grad.abs().sum())
        for parameter in model.repeat_intensity_head.parameters()
        if parameter.grad is not None
    )

    class _ForcedDecoder(nn.Module):
        def intensity_logits(self, hidden: torch.Tensor, *, repeat: bool) -> torch.Tensor:
            del repeat
            return hidden[..., 0]

    class _PhaseSwitchDecoder(nn.Module):
        def intensity_logits(self, hidden: torch.Tensor, *, repeat: bool) -> torch.Tensor:
            if repeat:
                return torch.full(hidden.shape[:-1], -20.0, dtype=hidden.dtype)
            return hidden[..., 0]

    # 1.2 event mass in each 100 ms interval must produce one event per
    # interval with a reset in between. This also proves same-interval decoder
    # multiplicity remains possible when the local interval itself exceeds 2.
    forced_rate = 12.0
    forced_logit = math.log(math.expm1(forced_rate))
    manual_events = _events_from_renewal_hidden(
        model=_ForcedDecoder(),
        hidden=torch.tensor([[0.0], [forced_logit], [forced_logit]]),
        world_id="technical",
        timestamps_ms=(0.0, 100.0, 200.0),
        device=torch.device("cpu"),
    )
    same_interval_rate = 22.0
    same_interval_logit = math.log(math.expm1(same_interval_rate))
    same_interval_events = _events_from_renewal_hidden(
        model=_ForcedDecoder(),
        hidden=torch.tensor([[0.0], [same_interval_logit]]),
        world_id="technical-same-interval",
        timestamps_ms=(0.0, 100.0),
        device=torch.device("cpu"),
    )
    # Three intervals at 0.7 mass each distinguish renewal from the rejected
    # global accumulator: global cumulative mass would cross 2.0; renewal
    # emits after interval two, discards the 0.4 overshoot, then has only 0.7
    # mass after reset and must finish with one event.
    reset_rate = 7.0
    reset_logit = math.log(math.expm1(reset_rate))
    reset_events = _events_from_renewal_hidden(
        model=_ForcedDecoder(),
        hidden=torch.tensor([[0.0], [reset_logit], [reset_logit], [reset_logit]]),
        world_id="technical-reset",
        timestamps_ms=(0.0, 100.0, 200.0, 300.0),
        device=torch.device("cpu"),
    )
    # If the decoder reuses the first-event head after reset, two 1.2-mass
    # intervals would emit twice. The repeat head is deliberately muted here,
    # so exactly one event proves the event-order switch is authoritative.
    phase_switch_events = _events_from_renewal_hidden(
        model=_PhaseSwitchDecoder(),
        hidden=torch.tensor([[0.0], [forced_logit], [forced_logit]]),
        world_id="technical-phase-switch",
        timestamps_ms=(0.0, 100.0, 200.0),
        device=torch.device("cpu"),
    )
    result = {
        "schema_version": 1,
        "kind": "passage_global_exit_ordered_renewal_v1_smoke",
        "date": "2026-11-05",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "source_p065_sha256": source_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "worlds": len(routed),
        "eligible_worlds_used": len(encoded),
        "finite_loss": bool(torch.isfinite(loss)),
        "forced_multi_event_interval_finite_loss": bool(torch.isfinite(forced_loss)),
        "forced_multi_event_reset_segments": int(forced_diag["reset_segments"]),
        "first_head_gradient_l1": first_head_grad,
        "repeat_head_gradient_l1": repeat_head_grad,
        "route_numeric_renumber_logit_max_error": route_error,
        "decoder_manual_event_count": len(manual_events),
        "decoder_same_interval_event_count": len(same_interval_events),
        "decoder_reset_discard_event_count": len(reset_events),
        "decoder_phase_switch_event_count": len(phase_switch_events),
        "decoder_manual_evidence_ms": [
            float(event.evidence_timestamps_ms[0]) for event in manual_events
        ],
        "loss_diagnostics": diagnostics,
        "policy": (
            "Technical-only smoke. Proves production feature parity, local route-ID numeric "
            "invariance, nonzero first/repeat-head gradients, finite reset-segment Poisson loss, "
            "same-interval multiplicity, reset discard, and authoritative event-order switching. "
            "No population/model selection or reviewed-real use."
        ),
    }
    if route_error > 1e-7:
        raise AssertionError(
            f"numeric route labels changed renewal output: {route_error}"
        )
    if not result["finite_loss"] or not result["forced_multi_event_interval_finite_loss"]:
        raise RuntimeError("renewal technical loss is not finite")
    if first_head_grad <= 0.0 or repeat_head_grad <= 0.0:
        raise RuntimeError("ordered renewal did not train both event-order heads")
    if len(manual_events) != 2:
        raise RuntimeError("event-reset renewal decoder failed two-event smoke")
    if len(same_interval_events) != 2:
        raise RuntimeError("event-reset renewal decoder lost same-interval multiplicity")
    if len(reset_events) != 1:
        raise RuntimeError("event-reset renewal decoder carried pre-event hazard across reset")
    if len(phase_switch_events) != 1:
        raise RuntimeError("ordered renewal decoder did not switch to repeat-event head")
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _freeze_payload() -> dict[str, Any]:
    owners = source_bindings(scored_runtime_only=True)
    smoke_sha = sha256_file(SMOKE) if SMOKE.is_file() else None
    return {
        "schema_version": 1,
        "kind": "passage_global_exit_ordered_renewal_v1_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_fresh_train_or_dev_generation",
        "question": (
            "Can separating first-event from post-event renewal hazard preserve the strong fresh-dev "
            "recall gain of event-reset renewal while removing its dense first-event false alarms and "
            "restoring close local multiplicity without any threshold or family-specific rule?"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SOURCE),
        },
        "identity_policy": (
            "Tracker IDs are camera-local equality/routing keys only. Numeric values never "
            "enter learned tensors; no route is linked across cameras and no Recognition or "
            "synthetic actor identity is a runtime/model input. Synthetic observability is "
            "used only to select fully observable exit-training worlds."
        ),
        "distinction": {
            "global_renewal_v1": (
                "Fresh independent dev improved 209/21/61 to 219/22/51 with multi-crossing +8 TP "
                "and triple_exit_close +6 TP, but failed because FP rose by one, duplicates by one, "
                "dense added two FP/one duplicate and local_double_exit lost four TP. Three of four "
                "candidate exit false positives were first emitted events. This gate changes only the "
                "scalar hazard head selected before versus after the first emitted exit; reset, loss, "
                "decoder, routed representation, population mix and acceptance remain unchanged."
            ),
            "global_point_process_v1": (
                "Fresh independent dev rejected the sequence-long global compensator at 199/27/77 "
                "versus P065 202/19/74 with duplicates 14 versus 8. The later reset-renewal gate proved "
                "that discarding residual risk fixes most of that failure while preserving useful signal."
            ),
            "route_hazard_auxiliary": (
                "The rejected 3101 hazard was a binary future-1.5s training auxiliary while "
                "the ordinary P065 heatmap/peak decoder remained authoritative. Here the renewal "
                "survival likelihood and fixed reset decoder own exit emission."
            ),
            "cumulative_count_v1": (
                "Burst cumulative BCE made evidence irreversible and improved close patterns "
                "while adding multi/handoff false events. Here no-event duration contributes "
                "the exact survival term, and weak intensity is charged for as long as it persists."
            ),
            "event_set_v2": (
                "The prior event set classified a whole burst count and regressed times at readout. "
                "This gate has no P065 burst owner, count class, time-regression slots, or burst readout."
            ),
            "ctc_transcript": (
                "The older transcript family learned blank/entry/exit symbol sequences with prefix "
                "decoding. This model is exit-only and optimizes a calibrated nonnegative event intensity."
            ),
            "installed_peak_lanes": (
                "The installed target uses two reusable heatmap lanes and local peak thresholds. "
                "This gate has exactly one active scalar next-event intensity at a time, selected by the "
                "binary event-order state, and a fixed unit crossing inside each reset renewal segment."
            ),
        },
        "target_and_loss": (
            "For each fully observable training world, observable physical exits are shifted only "
            "by the fixed production DECISION_DELAY_MS and assigned to the first causal feature "
            "interval ending at or after that target time. Each physical exit ends the current renewal "
            "segment and the next segment starts at that causal event tick. The first segment uses the "
            "first-event scalar head; every segment after the first physical exit uses one shared repeat-event "
            "scalar head. The routed encoder and temporal stack are shared. Within each segment the model "
            "predicts rate lambda_i in events/second using softplus. With interval duration dt_i "
            "and event count y_i, mu_i=lambda_i*dt_i and loss_i = mu_i - y_i*log(mu_i) + log(y_i!). "
            "Every zero-event interval therefore pays survival cost directly and no pre-event temporal "
            "risk state is carried across the event boundary. No class weight is used."
        ),
        "decoder": (
            "Starting at the current renewal boundary, select the first-event head if no exit has yet "
            "been emitted in the sequence, otherwise select the repeat-event head. Run the shared causal "
            "next-event temporal stack and "
            "integrate mu_i until cumulative intensity crosses the fixed unit step 1.0. Emit at that "
            "causal interval, interpolate evidence time inside the interval, discard all accumulated "
            "risk and overshoot, and restart the temporal risk state from the emission tick. Multiple "
            "unit crossings inside one interval may emit same-tick multiplicity before the reset. "
            "Evidence time subtracts the same fixed DECISION_DELAY_MS. No learned/tuned threshold, "
            "peak prominence, lane reuse, family filter, or settlement rescue is permitted."
        ),
        "selection": (
            "Generate and validate both fresh train and fresh independent-dev population floors before "
            "any optimizer step. Split only eligible train worlds deterministically by family/pattern/"
            "exit-count bucket. Select epoch on internal validation renewal NLL only. Independent "
            "dev remains one-way model scoring after epoch selection. P065 entries remain exact."
        ),
        "protocol": PROTOCOL,
        "population_gate": POPULATION_GATE,
        "acceptance": ACCEPTANCE,
        "technical_seed": TECHNICAL_SEED,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "technical_smoke_sha256": smoke_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": owners,
        "if_passes": (
            "Only authorize one separately frozen fresh synthetic holdout of this exact model state "
            "and decoder. No reviewed-real replay or production change yet."
        ),
        "if_fails": (
            "Close this two-state event-order renewal objective. Do not add event-order buckets, tune the "
            "crossing step, reset rule, intensity scale, loss weights, family counts or decoder on consumed "
            "independent dev. Reassess representation/ownership rather than adding a post-hoc rescue."
        ),
    }


def _write_rejection(
    *,
    stage: str,
    error: Exception,
    train_population=None,
    dev_population=None,
    fit_population=None,
    validation_population=None,
) -> dict[str, Any]:
    result = {
        "schema_version": 1,
        "kind": "passage_global_exit_ordered_renewal_v1_result",
        "date": "2026-11-05",
        "decision": "reject_before_holdout",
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
            f"dev_seed_{PROTOCOL['dev_seed']}": "consumed_if_generation_started_do_not_reuse",
            f"model_seed_{PROTOCOL['model_seed']}": "consumed_if_training_started_otherwise_retired_do_not_reuse",
            f"reserved_holdout_seed_{PROTOCOL['reserved_holdout_seed']}": "reserved_only_if_dev_passes_otherwise_retired_do_not_reuse",
        },
        "helper_sha256": sha256_file(Path(__file__)),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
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
        "technical_smoke_sha256",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"renewal freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if smoke.get("seed") != TECHNICAL_SEED:
        raise RuntimeError("renewal routing smoke seed mismatch")
    if smoke.get("helper_sha256") != freeze["helper_sha256"]:
        raise RuntimeError("renewal smoke helper does not match freeze")
    if float(smoke.get("route_numeric_renumber_logit_max_error", 1.0)) > 1e-7:
        raise RuntimeError("renewal route numeric-ID invariance smoke failed")
    if not bool(smoke.get("finite_loss")) or not bool(
        smoke.get("forced_multi_event_interval_finite_loss")
    ):
        raise RuntimeError("renewal technical loss smoke failed")
    if int(smoke.get("decoder_manual_event_count", 0)) != 2:
        raise RuntimeError("renewal decoder smoke failed")
    if int(smoke.get("decoder_same_interval_event_count", 0)) != 2:
        raise RuntimeError("renewal same-interval multiplicity smoke failed")
    if int(smoke.get("decoder_reset_discard_event_count", 0)) != 1:
        raise RuntimeError("renewal reset-discard smoke failed")

    base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after renewal freeze")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(PROTOCOL["model_seed"]))
    random.seed(int(PROTOCOL["model_seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))

    train_population = dev_population = fit_population = validation_population = None
    stage = "train_generation"
    train_pattern_population = dev_pattern_population = None
    with exclusive_heavy_job(ROOT, action="global-exit-ordered-renewal-v1"):
        try:
            train_raw, train_pattern_population = _build("train")
            train_population = _population(train_raw)
            _require_named_population("train", train_population)

            stage = "dev_population_preflight"
            dev_preflight, dev_pattern_population = _build("dev")
            dev_population = _population(dev_preflight)
            _require_named_population("dev", dev_population)
            del dev_preflight

            stage = "train_split_preflight"
            fit_raw, validation_raw = _split_fit_validation(train_raw)
            fit_population = _population(fit_raw)
            validation_population = _population(validation_raw)
            _require_named_population("fit", fit_population)
            _require_named_population("validation", validation_population)

            stage = "encoding"
            fit_rows = _encode_rows(base, fit_raw, retain_example=False)
            validation_rows = _encode_rows(base, validation_raw, retain_example=False)
            del train_raw, fit_raw, validation_raw

            stage = "training"
            model = OrderedExitRenewal(base.exit_expert).to(device)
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
                train_total = 0.0
                train_batches = 0
                for start in range(0, len(order), int(PROTOCOL["batch_size"])):
                    batch = [
                        fit_rows[index]
                        for index in order[start : start + int(PROTOCOL["batch_size"])]
                    ]
                    loss, _diagnostics = _renewal_loss(model, batch, device=device)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                    train_total += float(loss.detach())
                    train_batches += 1
                model.eval()
                validation_total = 0.0
                validation_batches = 0
                validation_integrated = 0.0
                with torch.inference_mode():
                    for start in range(0, len(validation_rows), int(PROTOCOL["batch_size"])):
                        batch = validation_rows[start : start + int(PROTOCOL["batch_size"])]
                        value, diagnostics = _renewal_loss(model, batch, device=device)
                        validation_total += float(value)
                        validation_integrated += float(diagnostics["mean_integrated_intensity"])
                        validation_batches += 1
                validation_loss = validation_total / max(1, validation_batches)
                row = {
                    "epoch": epoch,
                    "train_loss": train_total / max(1, train_batches),
                    "validation_loss": validation_loss,
                    "validation_mean_integrated_intensity": validation_integrated
                    / max(1, validation_batches),
                }
                history.append(row)
                print(json.dumps({"phase": "global_exit_ordered_renewal_train", **row}), flush=True)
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
            selected_state_sha256 = _state_dict_sha256(best_state)

            stage = "dev_regeneration"
            dev_raw, replay_pattern_population = _build("dev")
            replay_population = _population(dev_raw)
            if replay_population != dev_population:
                raise RuntimeError("independent dev population changed between preflight and scoring")
            if replay_pattern_population != dev_pattern_population:
                raise RuntimeError("independent dev pattern population changed between preflight and scoring")
            if source_bindings(scored_runtime_only=True) != freeze["owner_sources"]:
                raise RuntimeError("Passage scored sources changed during renewal run")

            stage = "independent_dev_scoring"
            dev_rows = _encode_rows(base, dev_raw, retain_example=True)
            del dev_raw
            predicted_exits = _predict_exit_rows(model, dev_rows, device=device)
            baseline_events = _baseline_events(base, dev_rows, device=device)
            candidate_events = _candidate_events(predicted_exits, baseline_events)
            candidate = _score_groups(dev_rows, candidate_events)
            baseline = _score_groups(dev_rows, baseline_events)
            acceptance = _accept(candidate, baseline)
        except Exception as error:
            if CHECKPOINT.exists():
                CHECKPOINT.unlink()
            return _write_rejection(
                stage=stage,
                error=error,
                train_population=train_population,
                dev_population=dev_population,
                fit_population=fit_population,
                validation_population=validation_population,
            )

    checkpoint = None
    if acceptance["pass"]:
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "kind": "passage_global_exit_ordered_renewal_v1",
                "source_p065_sha256": source_sha,
                "protocol": PROTOCOL,
                "state_dict": best_state,
                "state_dict_sha256": selected_state_sha256,
                "synthetic_only": True,
            },
            CHECKPOINT,
        )
        checkpoint = {
            "path": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(CHECKPOINT),
            "state_dict_sha256": selected_state_sha256,
        }
    elif CHECKPOINT.exists():
        CHECKPOINT.unlink()

    result = {
        "schema_version": 1,
        "kind": "passage_global_exit_ordered_renewal_v1_result",
        "date": "2026-11-05",
        "decision": "eligible_for_fresh_synthetic_holdout" if acceptance["pass"] else "reject_before_holdout",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_model_sha256": source_sha,
        "production_thresholds_unchanged": metadata["thresholds"],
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
        "selected_state_sha256": selected_state_sha256,
        "history": history,
        "baseline_dev": baseline,
        "candidate_dev": candidate,
        "checkpoint": checkpoint,
        "helper_sha256": sha256_file(Path(__file__)),
        "seed_disposition": {
            f"train_seed_{PROTOCOL['train_seed']}": "consumed_do_not_reuse",
            f"dev_seed_{PROTOCOL['dev_seed']}": "consumed_do_not_reuse",
            f"model_seed_{PROTOCOL['model_seed']}": "consumed_do_not_reuse",
            f"reserved_holdout_seed_{PROTOCOL['reserved_holdout_seed']}": "reserved_only_if_dev_passes_otherwise_retired_do_not_reuse",
        },
        "policy": (
            "Fresh synthetic full-sequence routed event-reset renewal gate. Both train/dev population "
            "floors were checked before optimization. P065 entries remain exact; candidate exits use "
            "the fixed unit-hazard reset decoder. No threshold search, holdout, reviewed-real replay, "
            "or production change occurred."
        ),
    }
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
                "failure_stage": result.get("failure_stage"),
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

