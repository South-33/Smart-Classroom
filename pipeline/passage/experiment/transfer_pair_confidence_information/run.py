"""Synthetic-only causal anonymous transfer-pair confidence information gate.

This probe does not change Passage logits, settlement, or events. For each
outside-camera route segment, after a fixed six model ticks of causal destination
history, it scores every recent inside-camera route plus an explicit no-match
option. Camera-local tracker IDs are routing keys only; their numeric values
never enter learned tensors and are never compared across cameras. Synthetic
actor identity is attached only after runtime-visible tensors/routes exist and
is used only as a training/evaluation label.

A pass means anonymous route-state confidence can reject dense confusers well
enough to justify a separately frozen event-path relation experiment. It does
not authorize production or reviewed-real tuning.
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
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/transfer-pair-confidence-information-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/transfer-pair-confidence-information-result-20261104.json"

CENSUS_SEED = 2026114090
TECHNICAL_SEED = 2026114091
PROTOCOL = {
    "train_seed": 2026113801,
    "dev_seed": 2026113802,
    "model_seed": 2026113803,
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
    "track_dilations": (1, 2, 4, 8),
    "source_memory_ticks": 30,
    "destination_history_ticks": 6,
    "relation_dim": 32,
    "epochs": 8,
    "batch_size_worlds": 4,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "validation_modulus": 5,
    "fixed_accept_probability": 0.5,
    "min_fit_positive_sets": 24,
    "min_validation_positive_sets": 6,
    "min_fit_negative_sets": 24,
    "min_validation_negative_sets": 6,
    "dataset_workers": 2,
}

ACCEPTANCE = {
    "overall_false_accept_max": 0,
    "overall_true_accept_min": 12,
    "overall_positive_top1_accuracy_min": 0.80,
    "overall_negative_no_match_accuracy_min": 0.90,
    "dense_crowd_false_accept_max": 0,
    "dense_crowd_positive_top1_accuracy_min": 0.75,
    "local_multiplicity_true_accept_min": 3,
    "multi_crossing_true_accept_min": 3,
    "tangential_edge_transfer_true_accept_min": 3,
    "failure": (
        "Reject before any event-path relation model. Do not tune confidence, "
        "memory, destination history, model, or consumed dev seeds."
    ),
}

CENSUS_GATE = {
    "positive_sets_min": 24,
    "negative_sets_min": 24,
    "dense_positive_sets_min": 4,
    "dense_negative_sets_min": 12,
    "local_positive_sets_min": 6,
    "multi_positive_sets_min": 6,
    "tangential_positive_sets_min": 3,
}


@dataclass(slots=True)
class RoutedExample:
    example: training.SceneCrossingExample
    route_ids: torch.Tensor
    route_actor_labels: torch.Tensor
    route_actor_ids: dict[int, frozenset[str]]


@dataclass(frozen=True, slots=True)
class PairSetSpec:
    tick: int
    destination_person: int
    destination_route: int
    sources: tuple[tuple[int, int, int], ...]
    positive_indices: tuple[int, ...]


@dataclass(slots=True)
class PreparedWorld:
    world_id: str
    family: str
    timestamps_ms: torch.Tensor
    encoded: torch.Tensor
    routes: torch.Tensor
    specs: tuple[PairSetSpec, ...]
    truth_events: tuple[Any, ...]
    observable_event_keys: frozenset[tuple[str, str, str, float]]
    route_actor_ids: dict[int, frozenset[str]]


class RoutedCollector:
    """Production feature stream plus a non-feature camera-local route sidecar."""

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
        slot_id,
        camera_role,
        timestamp_ms,
        person_tracks,
        tracker_lifecycle,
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
        keys = [(str(slot_id), int(track.track_id)) for track in ranked]
        if self.features.retain_lost_tracklets and len(keys) < live.MAX_PEOPLE:
            lost = []
            for track_id in tracker_lifecycle.get("lost_track_ids") or ():
                key = (str(slot_id), int(track_id))
                history = self.features._track_motion.get(key)
                if not history or key not in self.features._track_last_token:
                    continue
                age = max(0.0, float(timestamp_ms) - history[-1].timestamp_ms)
                if age <= self.features.lost_tracklet_max_age_ms + 1e-9:
                    lost.append((age, key))
            lost.sort(key=lambda row: (row[0], row[1][1]))
            keys.extend(
                key for _age, key in lost[: live.MAX_PEOPLE - len(keys)]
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
        routes = torch.full(
            (len(live.CAMERA_ROLES), live.MAX_PEOPLE), -1, dtype=torch.long
        )
        for role_index, role in enumerate(live.CAMERA_ROLES):
            latest = self.features._latest.get(role)
            routed = self._latest_routes.get(role)
            if latest is None or routed is None:
                continue
            age = max(0.0, float(timestamp_ms) - float(latest.timestamp_ms))
            if age > live.MAX_CAMERA_AGE_MS + 1e-9:
                continue
            if abs(float(routed[0]) - float(latest.timestamp_ms)) > 1e-6:
                raise AssertionError("routing sidecar timestamp mismatch")
            routes[role_index] = routed[1]
            if int((routes[role_index] >= 0).sum()) != int(
                frame.people_mask[role_index].sum()
            ):
                raise AssertionError("route/token count mismatch")
        self.frames.append(frame)
        self.routes.append(routes)
        self.endpoint_edges.append(tuple(self._pending_edges))
        self._pending_edges.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


def _routed_example_for_item(
    item, prove_feature_parity: bool = False
) -> RoutedExample:
    build = training.samples_for_world(item, start_observe_seconds=1.0)
    if build.tape is None:
        raise RuntimeError("confidence world missing runtime tape")
    collector = RoutedCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("confidence world emitted no feature frames")
    if prove_feature_parity:
        reference = training._FeatureCollector()
        replay_runtime_tape(reference, build.tape, flush_ms=0.0)
        if len(reference.frames) != len(collector.frames):
            raise AssertionError("routing sidecar changed frame count")
        for left, right in zip(
            reference.frames, collector.frames, strict=True
        ):
            if (
                not torch.equal(left.people, right.people)
                or not torch.equal(left.people_mask, right.people_mask)
                or not torch.equal(left.camera_meta, right.camera_meta)
            ):
                raise AssertionError("routing sidecar changed production tensors")

    timestamps = torch.tensor(
        [float(frame.timestamp_ms) for frame in collector.frames],
        dtype=torch.float64,
    )
    people = torch.stack([frame.people for frame in collector.frames])
    people_mask = torch.stack(
        [frame.people_mask for frame in collector.frames]
    )
    camera_meta = torch.stack(
        [frame.camera_meta for frame in collector.frames]
    )
    lifecycle = torch.stack(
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
    observable = frozenset(build.observable_event_keys)
    example = training.SceneCrossingExample(
        world_id=str(item.world.world_id),
        family=str(item.family),
        timestamps_ms=timestamps,
        people=people,
        people_mask=people_mask,
        camera_meta=camera_meta,
        lifecycle_events=lifecycle,
        endpoint_edges=tuple(collector.endpoint_edges),
        event_labels=labels,
        event_supervision_mask=supervision,
        truth_events=truth,
        observable_event_keys=observable,
    )
    route_ids = torch.stack(collector.routes)
    route_actors: dict[int, set[str]] = defaultdict(set)
    for sample in build.samples:
        matches = [
            route
            for (role, _slot, track_id), route in collector.route_labels.items()
            if role == str(sample.camera_role)
            and int(track_id) == int(sample.local_track_id)
        ]
        if len(matches) == 1:
            route_actors[int(matches[0])].add(str(sample.actor_id))

    actors = sorted(
        {
            next(iter(values))
            for values in route_actors.values()
            if len(values) == 1
        }
    )
    actor_class = {actor: index for index, actor in enumerate(actors)}
    route_actor_labels = torch.full(
        route_ids.shape, -1, dtype=torch.int32
    )
    for route, values in route_actors.items():
        if len(values) != 1:
            continue
        route_actor_labels[route_ids == int(route)] = int(
            actor_class[next(iter(values))]
        )
    return RoutedExample(
        example=example,
        route_ids=route_ids,
        route_actor_labels=route_actor_labels,
        route_actor_ids={
            route: frozenset(values) for route, values in route_actors.items()
        },
    )


def _items(
    split: str, *, seed: int, scale: float, counts: Mapping[str, int]
):
    resolved = training.DEFAULT_COUNTS.scaled(float(scale))
    resolved = replace(
        resolved, **{key: int(value) for key, value in counts.items()}
    )
    items = build_curriculum(
        split=split, counts=resolved, base_seed=int(seed)
    )
    return [
        training._apply_source_fps_domain_randomization(
            item, PROTOCOL["source_fps"]
        )
        for item in items
    ]


def _build(prefix: str) -> list[RoutedExample]:
    items = _items(
        f"transfer-pair-confidence-{prefix}",
        seed=int(PROTOCOL[f"{prefix}_seed"]),
        scale=float(PROTOCOL[f"{prefix}_scale"]),
        counts=PROTOCOL[f"{prefix}_counts"],
    )
    workers = int(PROTOCOL["dataset_workers"])
    if workers <= 1:
        return [_routed_example_for_item(item) for item in items]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=initialize_cpu_worker
    ) as pool:
        return list(
            pool.map(_routed_example_for_item, items, chunksize=1)
        )


def _candidate_specs(row: RoutedExample) -> tuple[PairSetSpec, ...]:
    routes = row.route_ids
    labels = row.route_actor_labels
    memory = int(PROTOCOL["source_memory_ticks"])
    need = int(PROTOCOL["destination_history_ticks"])
    source_cache: dict[int, tuple[int, int, int]] = {}
    destination_runs: dict[int, int] = {}
    output: list[PairSetSpec] = []
    for tick in range(len(routes)):
        inside = routes[tick, 0]
        for person in (inside >= 0).nonzero(as_tuple=False).flatten().tolist():
            route = int(inside[person])
            source_cache[route] = (
                tick,
                int(person),
                int(labels[tick, 0, person]),
            )
        for route, (last, _person, _label) in list(source_cache.items()):
            if tick - last > memory:
                del source_cache[route]

        outside = routes[tick, 1]
        present = {
            int(outside[person]): int(person)
            for person in (outside >= 0)
            .nonzero(as_tuple=False)
            .flatten()
            .tolist()
        }
        for route in list(destination_runs):
            if route not in present:
                del destination_runs[route]
        for route, person in present.items():
            run = destination_runs.get(route, 0) + 1
            destination_runs[route] = run
            if run != need:
                continue
            destination_label = int(labels[tick, 1, person])
            if destination_label < 0 or not source_cache:
                continue
            sources = tuple(
                (last, source_person, source_route)
                for source_route, (last, source_person, _label) in sorted(
                    source_cache.items()
                )
            )
            positive = tuple(
                index
                for index, (_last, _person, source_route) in enumerate(
                    sources
                )
                if int(source_cache[source_route][2]) == destination_label
            )
            output.append(
                PairSetSpec(
                    tick=tick,
                    destination_person=person,
                    destination_route=route,
                    sources=sources,
                    positive_indices=positive,
                )
            )
    return tuple(output)


@torch.inference_mode()
def _prepare_worlds(
    base: live.SceneCrossingDirectionalModel,
    rows: Sequence[RoutedExample],
) -> list[PreparedWorld]:
    expert = base.exit_expert.cpu().eval()
    output: list[PreparedWorld] = []
    for index, row in enumerate(rows):
        encoded = expert.person(row.example.people.unsqueeze(0))[0].cpu()
        output.append(
            PreparedWorld(
                world_id=row.example.world_id,
                family=row.example.family,
                timestamps_ms=row.example.timestamps_ms.cpu(),
                encoded=encoded,
                routes=row.route_ids.cpu(),
                specs=_candidate_specs(row),
                truth_events=row.example.truth_events,
                observable_event_keys=row.example.observable_event_keys,
                route_actor_ids=row.route_actor_ids,
            )
        )
        if (index + 1) % 32 == 0 or index + 1 == len(rows):
            print(
                json.dumps(
                    {
                        "phase": "pair_confidence_encode",
                        "completed": index + 1,
                        "total": len(rows),
                    }
                ),
                flush=True,
            )
    return output


class PairConfidenceHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.track_temporal = nn.ModuleList(
            live.CausalConvBlock(live.PERSON_EMBED_DIM, dilation)
            for dilation in PROTOCOL["track_dilations"]
        )
        hidden = int(PROTOCOL["relation_dim"])
        self.pair_encoder = nn.Sequential(
            nn.Linear(live.PERSON_EMBED_DIM * 4 + 1, 64),
            nn.ReLU(),
            nn.Linear(64, hidden),
            nn.ReLU(),
        )
        self.pair_head = nn.Linear(hidden, 1)
        self.no_match_head = nn.Sequential(
            nn.Linear(live.PERSON_EMBED_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def _states(
        self, world: PreparedWorld, device: torch.device
    ) -> torch.Tensor:
        encoded = world.encoded.to(device)
        routes = world.routes.to(device)
        output = encoded.new_zeros(encoded.shape)
        route_values = torch.unique(routes[routes >= 0], sorted=True)
        for route_value in route_values.tolist():
            coordinates = (routes == int(route_value)).nonzero(
                as_tuple=False
            )
            if not len(coordinates):
                continue
            starts = [0]
            for index in range(1, len(coordinates)):
                if (
                    int(coordinates[index, 0])
                    != int(coordinates[index - 1, 0]) + 1
                    or int(coordinates[index, 1])
                    != int(coordinates[index - 1, 1])
                ):
                    starts.append(index)
            starts.append(len(coordinates))
            for start, end in zip(
                starts[:-1], starts[1:], strict=True
            ):
                segment = coordinates[start:end]
                values = torch.stack(
                    [
                        encoded[int(tick), int(camera), int(person)]
                        for tick, camera, person in segment.tolist()
                    ]
                )
                trace = values.transpose(0, 1).unsqueeze(0)
                for block in self.track_temporal:
                    trace = block(trace)
                states = trace[0].transpose(0, 1)
                for row_index, (tick, camera, person) in enumerate(
                    segment.tolist()
                ):
                    output[int(tick), int(camera), int(person)] = states[
                        row_index
                    ]
        return output

    def logits_for(
        self,
        world: PreparedWorld,
        spec: PairSetSpec,
        states: torch.Tensor,
    ) -> torch.Tensor:
        destination = states[
            spec.tick, 1, spec.destination_person
        ]
        pair_logits = []
        memory = float(PROTOCOL["source_memory_ticks"])
        for last_tick, person, _route in spec.sources:
            source = states[last_tick, 0, person]
            age = destination.new_tensor(
                [(spec.tick - last_tick) / memory]
            )
            feature = torch.cat(
                (
                    source,
                    destination,
                    (source - destination).abs(),
                    source * destination,
                    age,
                )
            )
            pair_logits.append(
                self.pair_head(self.pair_encoder(feature)).squeeze(-1)
            )
        no_match = self.no_match_head(destination).squeeze(-1)
        return torch.cat(
            (torch.stack(pair_logits), no_match.unsqueeze(0))
        )


def _set_loss(
    logits: torch.Tensor, positive_indices: tuple[int, ...]
) -> torch.Tensor:
    denominator = torch.logsumexp(logits, dim=0)
    if positive_indices:
        indices = torch.tensor(
            positive_indices, dtype=torch.long, device=logits.device
        )
        numerator = torch.logsumexp(logits[indices], dim=0)
    else:
        numerator = logits[-1]
    return denominator - numerator


def _world_loss(
    head: PairConfidenceHead,
    world: PreparedWorld,
    device: torch.device,
) -> torch.Tensor | None:
    if not world.specs:
        return None
    states = head._states(world, device)
    losses = [
        _set_loss(
            head.logits_for(world, spec, states),
            spec.positive_indices,
        )
        for spec in world.specs
    ]
    return torch.stack(losses).mean()


def _split_train(
    worlds: Sequence[PreparedWorld],
) -> tuple[list[PreparedWorld], list[PreparedWorld]]:
    validation_ids = {
        world.world_id
        for world in worlds
        if int(
            hashlib.sha256(world.world_id.encode()).hexdigest()[:8], 16
        )
        % int(PROTOCOL["validation_modulus"])
        == 0
    }
    if not validation_ids:
        validation_ids.add(sorted(world.world_id for world in worlds)[0])
    fit = [
        world for world in worlds if world.world_id not in validation_ids
    ]
    validation = [
        world for world in worlds if world.world_id in validation_ids
    ]
    if not fit or not validation:
        raise RuntimeError("pair confidence fit/validation split is empty")
    return fit, validation


def _population(worlds: Sequence[PreparedWorld]) -> dict[str, Any]:
    family = defaultdict(
        lambda: {
            "sets": 0,
            "positive_sets": 0,
            "negative_sets": 0,
            "candidate_pairs": 0,
        }
    )
    for world in worlds:
        for spec in world.specs:
            row = family[world.family]
            row["sets"] += 1
            row["positive_sets"] += int(bool(spec.positive_indices))
            row["negative_sets"] += int(not spec.positive_indices)
            row["candidate_pairs"] += len(spec.sources)
    total = {
        key: sum(row[key] for row in family.values())
        for key in (
            "sets",
            "positive_sets",
            "negative_sets",
            "candidate_pairs",
        )
    }
    total["by_family"] = {
        key: dict(value) for key, value in sorted(family.items())
    }
    return total


def _coverage(worlds: Sequence[PreparedWorld]) -> dict[str, Any]:
    family = defaultdict(
        lambda: {
            "observable_exit_truth": 0,
            "covered_exit_truth": 0,
        }
    )
    window_ms = float(PROTOCOL["source_memory_ticks"]) * float(
        live.SAMPLE_PERIOD_MS
    )
    for world in worlds:
        positive_specs = [
            spec for spec in world.specs if spec.positive_indices
        ]
        for truth in world.truth_events:
            if (
                truth.direction != "exit"
                or truth.key not in world.observable_event_keys
            ):
                continue
            row = family[world.family]
            row["observable_exit_truth"] += 1
            actor = str(truth.actor_id)
            covered = False
            for spec in positive_specs:
                timestamp = float(world.timestamps_ms[spec.tick])
                if (
                    abs(timestamp - float(truth.timestamp_ms))
                    > window_ms + 1e-9
                ):
                    continue
                if world.route_actor_ids.get(
                    spec.destination_route, frozenset()
                ) == frozenset((actor,)):
                    covered = True
                    break
            row["covered_exit_truth"] += int(covered)
    overall_truth = sum(
        value["observable_exit_truth"] for value in family.values()
    )
    overall_covered = sum(
        value["covered_exit_truth"] for value in family.values()
    )
    return {
        "observable_exit_truth": overall_truth,
        "covered_exit_truth": overall_covered,
        "coverage": (
            overall_covered / overall_truth if overall_truth else 0.0
        ),
        "by_family": {
            key: {
                **dict(value),
                "coverage": (
                    value["covered_exit_truth"]
                    / value["observable_exit_truth"]
                    if value["observable_exit_truth"]
                    else None
                ),
            }
            for key, value in sorted(family.items())
        },
    }


@torch.inference_mode()
def _evaluate(
    head: PairConfidenceHead,
    worlds: Sequence[PreparedWorld],
    device: torch.device,
) -> dict[str, Any]:
    head.eval()
    threshold = float(PROTOCOL["fixed_accept_probability"])
    family = defaultdict(
        lambda: {
            "sets": 0,
            "positive_sets": 0,
            "negative_sets": 0,
            "positive_top1_correct": 0,
            "negative_no_match_correct": 0,
            "true_accept": 0,
            "false_accept": 0,
            "missed_positive": 0,
            "wrong_source_accept": 0,
        }
    )
    for world in worlds:
        states = head._states(world, device)
        for spec in world.specs:
            logits = head.logits_for(world, spec, states)
            probabilities = torch.softmax(logits, dim=0)
            predicted = int(torch.argmax(probabilities))
            pair_count = len(spec.sources)
            best_pair = int(torch.argmax(probabilities[:pair_count]))
            best_pair_probability = float(probabilities[best_pair])
            positive = bool(spec.positive_indices)
            row = family[world.family]
            row["sets"] += 1
            row["positive_sets"] += int(positive)
            row["negative_sets"] += int(not positive)
            if positive:
                row["positive_top1_correct"] += int(
                    predicted in spec.positive_indices
                )
            else:
                row["negative_no_match_correct"] += int(
                    predicted == pair_count
                )
            accepted = (
                predicted < pair_count
                and best_pair_probability >= threshold
            )
            correct_pair = (
                predicted in spec.positive_indices if positive else False
            )
            if accepted and correct_pair:
                row["true_accept"] += 1
            elif accepted:
                row["false_accept"] += 1
                row["wrong_source_accept"] += int(positive)
            if positive and not (accepted and correct_pair):
                row["missed_positive"] += 1

    def finish(values: Mapping[str, int]) -> dict[str, Any]:
        result = dict(values)
        positive = result["positive_sets"]
        negative = result["negative_sets"]
        accepted = result["true_accept"] + result["false_accept"]
        result["positive_top1_accuracy"] = (
            result["positive_top1_correct"] / positive
            if positive
            else None
        )
        result["negative_no_match_accuracy"] = (
            result["negative_no_match_correct"] / negative
            if negative
            else None
        )
        result["accepted_precision"] = (
            result["true_accept"] / accepted if accepted else 1.0
        )
        result["accepted_recall"] = (
            result["true_accept"] / positive if positive else 0.0
        )
        return result

    by_family = {
        key: finish(value) for key, value in sorted(family.items())
    }
    keys = (
        "sets",
        "positive_sets",
        "negative_sets",
        "positive_top1_correct",
        "negative_no_match_correct",
        "true_accept",
        "false_accept",
        "missed_positive",
        "wrong_source_accept",
    )
    total = {
        key: sum(value[key] for value in family.values()) for key in keys
    }
    return {
        "overall": finish(total),
        "by_family": by_family,
        "fixed_accept_probability": threshold,
    }


@torch.inference_mode()
def _validation_loss(
    head: PairConfidenceHead,
    worlds: Sequence[PreparedWorld],
    device: torch.device,
) -> float:
    head.eval()
    losses = []
    for world in worlds:
        value = _world_loss(head, world, device)
        if value is not None:
            losses.append(float(value))
    return sum(losses) / len(losses) if losses else float("inf")


def _train(
    worlds: Sequence[PreparedWorld], device: torch.device
) -> tuple[
    PairConfidenceHead,
    int,
    float,
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    fit, validation = _split_train(worlds)
    fit_population = _population(fit)
    validation_population = _population(validation)
    for name, population, positive_min, negative_min in (
        (
            "fit",
            fit_population,
            PROTOCOL["min_fit_positive_sets"],
            PROTOCOL["min_fit_negative_sets"],
        ),
        (
            "validation",
            validation_population,
            PROTOCOL["min_validation_positive_sets"],
            PROTOCOL["min_validation_negative_sets"],
        ),
    ):
        if (
            population["positive_sets"] < positive_min
            or population["negative_sets"] < negative_min
        ):
            raise RuntimeError(
                f"insufficient {name} confidence population: {population}"
            )

    torch.manual_seed(int(PROTOCOL["model_seed"]))
    random.seed(int(PROTOCOL["model_seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(PROTOCOL["model_seed"]))
    head = PairConfidenceHead().to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=float(PROTOCOL["learning_rate"]),
        weight_decay=float(PROTOCOL["weight_decay"]),
    )
    best_epoch = 0
    best_loss = _validation_loss(head, validation, device)
    best_state = deepcopy(head.state_dict())
    history = [{"epoch": 0, "validation_loss": best_loss}]
    rng = random.Random(int(PROTOCOL["model_seed"]))
    for epoch in range(1, int(PROTOCOL["epochs"]) + 1):
        order = list(range(len(fit)))
        rng.shuffle(order)
        head.train()
        total = 0.0
        batches = 0
        for start in range(
            0, len(order), int(PROTOCOL["batch_size_worlds"])
        ):
            batch = [
                fit[index]
                for index in order[
                    start : start + int(PROTOCOL["batch_size_worlds"])
                ]
            ]
            losses = []
            for world in batch:
                value = _world_loss(head, world, device)
                if value is not None:
                    losses.append(value)
            if not losses:
                continue
            loss = torch.stack(losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 2.0, error_if_nonfinite=True
            )
            optimizer.step()
            total += float(loss.detach())
            batches += 1
        current = _validation_loss(head, validation, device)
        row = {
            "epoch": epoch,
            "train_loss": total / max(1, batches),
            "validation_loss": current,
        }
        history.append(row)
        print(
            json.dumps(
                {
                    "phase": "transfer_pair_confidence_train",
                    "best_epoch": best_epoch,
                    **row,
                }
            ),
            flush=True,
        )
        if current < best_loss - 1e-12:
            best_epoch = epoch
            best_loss = current
            best_state = deepcopy(head.state_dict())
    head.load_state_dict(best_state)
    head.eval()
    return (
        head,
        best_epoch,
        best_loss,
        history,
        fit_population,
        validation_population,
        _evaluate(head, validation, device),
    )


def _accept(metrics: Mapping[str, Any]) -> dict[str, Any]:
    overall = metrics["overall"]
    dense = metrics["by_family"].get("dense_crowd", {})
    local = metrics["by_family"].get("local_multiplicity", {})
    multi = metrics["by_family"].get("multi_crossing", {})
    tangential = metrics["by_family"].get(
        "tangential_edge_transfer", {}
    )
    checks = {
        "overall_false_accept": int(
            overall.get("false_accept", 10**9)
        )
        <= ACCEPTANCE["overall_false_accept_max"],
        "overall_true_accept": int(overall.get("true_accept", 0))
        >= ACCEPTANCE["overall_true_accept_min"],
        "overall_positive_top1_accuracy": float(
            overall.get("positive_top1_accuracy") or 0.0
        )
        >= ACCEPTANCE["overall_positive_top1_accuracy_min"],
        "overall_negative_no_match_accuracy": float(
            overall.get("negative_no_match_accuracy") or 0.0
        )
        >= ACCEPTANCE["overall_negative_no_match_accuracy_min"],
        "dense_crowd_false_accept": int(
            dense.get("false_accept", 0)
        )
        <= ACCEPTANCE["dense_crowd_false_accept_max"],
        "dense_crowd_positive_top1_accuracy": float(
            dense.get("positive_top1_accuracy") or 0.0
        )
        >= ACCEPTANCE["dense_crowd_positive_top1_accuracy_min"],
        "local_multiplicity_true_accept": int(
            local.get("true_accept", 0)
        )
        >= ACCEPTANCE["local_multiplicity_true_accept_min"],
        "multi_crossing_true_accept": int(multi.get("true_accept", 0))
        >= ACCEPTANCE["multi_crossing_true_accept_min"],
        "tangential_edge_transfer_true_accept": int(
            tangential.get("true_accept", 0)
        )
        >= ACCEPTANCE["tangential_edge_transfer_true_accept_min"],
    }
    return {"pass": all(checks.values()), "checks": checks}


def _census_gate(population: Mapping[str, Any]) -> dict[str, Any]:
    by_family = population["by_family"]
    checks = {
        "positive_sets": population["positive_sets"]
        >= CENSUS_GATE["positive_sets_min"],
        "negative_sets": population["negative_sets"]
        >= CENSUS_GATE["negative_sets_min"],
        "dense_positive_sets": by_family.get("dense_crowd", {}).get(
            "positive_sets", 0
        )
        >= CENSUS_GATE["dense_positive_sets_min"],
        "dense_negative_sets": by_family.get("dense_crowd", {}).get(
            "negative_sets", 0
        )
        >= CENSUS_GATE["dense_negative_sets_min"],
        "local_positive_sets": by_family.get(
            "local_multiplicity", {}
        ).get("positive_sets", 0)
        >= CENSUS_GATE["local_positive_sets_min"],
        "multi_positive_sets": by_family.get("multi_crossing", {}).get(
            "positive_sets", 0
        )
        >= CENSUS_GATE["multi_positive_sets_min"],
        "tangential_positive_sets": by_family.get(
            "tangential_edge_transfer", {}
        ).get("positive_sets", 0)
        >= CENSUS_GATE["tangential_positive_sets_min"],
    }
    return {"pass": all(checks.values()), "checks": checks}


def _renumber(row: RoutedExample) -> RoutedExample:
    values = sorted(
        int(value)
        for value in torch.unique(
            row.route_ids[row.route_ids >= 0]
        ).tolist()
    )
    mapping = {
        value: 1009 + index * 37
        for index, value in enumerate(values)
    }
    routes = row.route_ids.clone()
    for old, new in mapping.items():
        routes[row.route_ids == old] = new
    return RoutedExample(
        example=row.example,
        route_ids=routes,
        route_actor_labels=row.route_actor_labels.clone(),
        route_actor_ids={
            mapping.get(route, route): actors
            for route, actors in row.route_actor_ids.items()
        },
    )


def _technical_smoke() -> dict[str, Any]:
    counts = {
        "multi_crossing": 2,
        "continuous_stream": 0,
        "local_multiplicity": 3,
        "handoff_robustness": 0,
        "dense_crowd": 2,
        "tangential_edge_transfer": 2,
    }
    with exclusive_heavy_job(
        ROOT, action="transfer-pair-confidence-smoke"
    ):
        items = _items(
            "transfer-pair-confidence-smoke",
            seed=TECHNICAL_SEED,
            scale=0.001,
            counts=counts,
        )
        rows = [
            _routed_example_for_item(
                item, prove_feature_parity=True
            )
            for item in items
        ]
        base, _metadata, _sha = live.load_scene_crossing_checkpoint(
            SOURCE
        )
        prepared = _prepare_worlds(base, rows)
        renumbered = _prepare_worlds(
            base, [_renumber(row) for row in rows]
        )
    torch.manual_seed(TECHNICAL_SEED)
    head = PairConfidenceHead().eval()
    max_sorted = 0.0
    max_no_match = 0.0
    compared = 0
    with torch.inference_mode():
        for left, right in zip(prepared, renumbered, strict=True):
            if len(left.specs) != len(right.specs):
                raise AssertionError(
                    "route renumbering changed candidate set count"
                )
            left_states = head._states(left, torch.device("cpu"))
            right_states = head._states(right, torch.device("cpu"))
            for left_spec, right_spec in zip(
                left.specs, right.specs, strict=True
            ):
                left_logits = head.logits_for(
                    left, left_spec, left_states
                )
                right_logits = head.logits_for(
                    right, right_spec, right_states
                )
                if len(left_logits) != len(right_logits):
                    raise AssertionError(
                        "route renumbering changed candidate count"
                    )
                max_sorted = max(
                    max_sorted,
                    float(
                        (
                            torch.sort(left_logits[:-1]).values
                            - torch.sort(right_logits[:-1]).values
                        )
                        .abs()
                        .max()
                    ),
                )
                max_no_match = max(
                    max_no_match,
                    float((left_logits[-1] - right_logits[-1]).abs()),
                )
                compared += 1
    return {
        "technical_seed": TECHNICAL_SEED,
        "worlds": len(rows),
        "candidate_sets": compared,
        "route_renumber_sorted_pair_logit_max_abs_error": max_sorted,
        "route_renumber_no_match_logit_max_abs_error": max_no_match,
        "feature_tensor_parity": True,
        "identity_policy": (
            "numeric camera-local tracker IDs route ephemeral state only; "
            "synthetic actor labels are scorer-only and never model inputs"
        ),
    }


def _census() -> dict[str, Any]:
    counts = {
        "multi_crossing": 32,
        "continuous_stream": 12,
        "local_multiplicity": 64,
        "handoff_robustness": 8,
        "dense_crowd": 48,
        "tangential_edge_transfer": 24,
    }
    with exclusive_heavy_job(
        ROOT, action="transfer-pair-confidence-census"
    ):
        items = _items(
            "transfer-pair-confidence-census",
            seed=CENSUS_SEED,
            scale=0.001,
            counts=counts,
        )
        workers = int(PROTOCOL["dataset_workers"])
        if workers <= 1:
            rows = [_routed_example_for_item(item) for item in items]
        else:
            with ProcessPoolExecutor(
                max_workers=workers, initializer=initialize_cpu_worker
            ) as pool:
                rows = list(
                    pool.map(
                        _routed_example_for_item, items, chunksize=1
                    )
                )
        base, _metadata, _sha = live.load_scene_crossing_checkpoint(
            SOURCE
        )
        prepared = _prepare_worlds(base, rows)
    population = _population(prepared)
    coverage = _coverage(prepared)
    gate = _census_gate(population)
    return {
        "census_seed": CENSUS_SEED,
        "worlds": len(prepared),
        "counts": counts,
        "population": population,
        "truth_coverage": coverage,
        "gate": gate,
        "policy": (
            "Structural synthetic-only population gate. No weights, "
            "threshold, epoch, confidence, memory, or acceptance values "
            "are selected from this census."
        ),
    }


def _canonical_sha(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _freeze_payload(
    technical: Mapping[str, Any] | None = None,
    census: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    owners = source_bindings(scored_runtime_only=True)
    payload = {
        "schema_version": 1,
        "kind": "passage_transfer_pair_confidence_information_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_synthetic_train_or_dev_generation",
        "question": (
            "Can explicit listwise no-match confidence over causal anonymous "
            "source-route candidates reject dense confusers while retaining "
            "actionable true transfer matches?"
        ),
        "production_baseline": {
            "changed": False,
            "path": str(SOURCE.relative_to(ROOT)),
            "sha256": sha256_file(SOURCE),
        },
        "representation": {
            "decision_unit": (
                "One decision per unambiguous outside-camera route segment "
                "after exactly six causal destination ticks. Candidates are "
                "recent inside routes from a fixed 30-tick/1500 ms cache plus "
                "one learned no-match option."
            ),
            "pair_features": (
                "Shared causal route state for source and destination, absolute "
                "state difference, state product, and normalized source age. "
                "No route number, actor identity, event label, or cross-camera "
                "ID equality is a model input."
            ),
            "training_label": (
                "Synthetic same-actor ownership supplies a multi-positive "
                "listwise target after runtime tensors/routes exist. If no "
                "recent source has the destination actor, the target is no-match."
            ),
            "acceptance_rule": (
                "Information-only fixed rule: a pair must beat learned no-match "
                "and every other source and have softmax probability >=0.5. "
                "No threshold search."
            ),
            "runtime_effect": (
                "None. This gate does not alter P065 logits, events, decoder, "
                "settlement, or production state."
            ),
        },
        "distinction": {
            "ungated_relation_3690_3794": (
                "Mean+max all-pairs relation was aborted because dense transfer "
                "coverage stayed 34-41% amid about 170k dense negative pairs. "
                "This gate learns explicit candidate competition and abstention "
                "before any relation can enter the event model."
            ),
            "joint_history_0522": (
                "The prior endpoint joint-history matcher reached 19 TP/2 FP "
                "with a validation-selected threshold. This gate uses causal "
                "learned route states, one explicit no-match class, and a fixed "
                "0.5 confidence rule; it remains information-only."
            ),
            "transfer_bag_0572": (
                "The prior post-hoc transfer bag recovered 42/48 but made three "
                "false transfers. This gate asks whether abstention itself can "
                "remove those dense/multi confusers before any event effect exists."
            ),
        },
        "selection": {
            "epoch": (
                "Minimum listwise no-match loss on a deterministic internal "
                "split of fresh train worlds."
            ),
            "confidence": (
                "Fixed 0.5 softmax pair probability, frozen before train/dev; "
                "no validation/dev threshold search."
            ),
            "dev": (
                "Fresh dev worlds are generated only after epoch selection and "
                "are one-way. A pass only authorizes a separately frozen "
                "event-path relation experiment."
            ),
        },
        "protocol": json.loads(json.dumps(PROTOCOL)),
        "acceptance": ACCEPTANCE,
        "census_gate": CENSUS_GATE,
        "fresh_selection_seeds": {
            "train": PROTOCOL["train_seed"],
            "dev": PROTOCOL["dev_seed"],
            "model": PROTOCOL["model_seed"],
            "status": "unconsumed_at_freeze",
        },
        "data_policy": {
            "synthetic_only": True,
            "reviewed_real_used": False,
            "no_rescue_tuning_after_failed_dev": True,
        },
        "helper_sha256": sha256_file(Path(__file__)),
        "owner_sources": owners,
        "owner_sources_sha256": _canonical_sha(owners),
    }
    if technical is not None:
        payload["pre_freeze_technical_smoke"] = dict(technical)
    if census is not None:
        payload["pre_freeze_population_census"] = dict(census)
    return payload


def _run() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError(f"missing frozen protocol: {FREEZE}")
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in (
        "protocol",
        "acceptance",
        "census_gate",
        "helper_sha256",
        "owner_sources",
        "owner_sources_sha256",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"pair-confidence freeze mismatch: {key}")
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    if not freeze["pre_freeze_population_census"]["gate"]["pass"]:
        raise RuntimeError("frozen confidence census did not pass")
    base, _metadata, source_sha = live.load_scene_crossing_checkpoint(
        SOURCE
    )
    if source_sha != freeze["production_baseline"]["sha256"]:
        raise RuntimeError("P065 changed after confidence freeze")
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    owners = freeze["owner_sources"]
    with exclusive_heavy_job(
        ROOT, action="transfer-pair-confidence-information"
    ):
        train_rows = _build("train")
        if source_bindings(scored_runtime_only=True) != owners:
            raise RuntimeError("scored sources changed during train build")
        train = _prepare_worlds(base, train_rows)
        (
            head,
            epoch,
            best_loss,
            history,
            fit_population,
            validation_population,
            validation_metrics,
        ) = _train(train, device)
        dev_rows = _build("dev")
        if source_bindings(scored_runtime_only=True) != owners:
            raise RuntimeError("scored sources changed during dev build")
        dev = _prepare_worlds(base, dev_rows)
        dev_population = _population(dev)
        dev_coverage = _coverage(dev)
        dev_metrics = _evaluate(head, dev, device)
        acceptance = _accept(dev_metrics)
    result = {
        "schema_version": 1,
        "kind": "passage_transfer_pair_confidence_information_result",
        "date": "2026-11-04",
        "decision": (
            "eligible_for_fresh_event_path_relation_experiment"
            if acceptance["pass"]
            else "reject_before_event_path_relation"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_model_sha256": source_sha,
        "protocol": PROTOCOL,
        "selected_epoch": epoch,
        "selected_internal_validation_loss": best_loss,
        "history": history,
        "fit_population": fit_population,
        "validation_population": validation_population,
        "validation_metrics": validation_metrics,
        "dev_population": dev_population,
        "dev_truth_coverage": dev_coverage,
        "dev_metrics": dev_metrics,
        "acceptance": acceptance,
        "helper_sha256": sha256_file(Path(__file__)),
        "policy": (
            "Information-only no-match confidence gate. No Passage event/logit/"
            "decoder/settlement change and no threshold tuning."
        ),
    }
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing-smoke", action="store_true")
    parser.add_argument("--census", action="store_true")
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    lower_current_process_priority()
    if args.routing_smoke:
        print(json.dumps(_technical_smoke(), indent=2, sort_keys=True))
        return
    if args.census:
        print(json.dumps(_census(), indent=2, sort_keys=True))
        return
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "selected_epoch": result["selected_epoch"],
                "dev_metrics": result["dev_metrics"],
                "acceptance": result["acceptance"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
