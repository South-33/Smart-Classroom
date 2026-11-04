"""Test which frozen-P065 pooling component suppresses close exits.

This synthetic-only census is diagnosis, not a runtime candidate. Normal
runtime features are built first. Synthetic actor identity is attached only to
the aligned scorer sidecar so the truth actor's existing inside person tokens
can be selected for counterfactual replay. Numeric tracker IDs are never model
features and no cross-camera identity is constructed.

For each close observable exit, frozen P065 is replayed with the outside view,
camera metadata, decoder and thresholds unchanged. The inside truth actor is
isolated in (a) every person-pooling component, (b) only the four learned
softmax set slots, or (c) only the sum/mean/max summaries. Entry logits remain
exactly baseline. Recovery uses the canonical one-to-one matcher over every
observable exit in the world, so one close-pair event cannot be reassigned to
a different truth and counted as a new recovery. The result is diagnosis
before any new architecture is trained.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.source_binding import (
    require_stable_source_binding,
    sha256_file,
    source_bindings,
)
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    _match_events_to_truth,
)


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
ISOLATION_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-actor-isolation-census-v1-20261104.json"
)
ROUTE_MAX_REJECTION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "anonymous-route-isolation-max-technical-rejection-20261104.json"
)
V1_PROVENANCE_CORRECTION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-pool-component-isolation-v1-seed-provenance-correction-20261104.json"
)
V2_BINDING_ABORT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-pool-component-isolation-v2-binding-abort-20261104.json"
)
ASSIGNMENT_SCORING_CORRECTION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-pool-component-isolation-assignment-scoring-correction-20261104.json"
)
V4_SOURCE_RACE_ABORT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-pool-component-isolation-v4-source-race-abort-20261104.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-pool-component-isolation-census-v5-freeze-20261104.json"
)
SMOKE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-pool-component-isolation-census-v5-smoke-20261104.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "close-pool-component-isolation-census-v5-20261104.json"
)

TECHNICAL_SEED = 2026119960
SCIENTIFIC_SEED = 2026119970
SOURCE_COUNTS = {
    "multi_crossing": 96,
    "local_multiplicity": 120,
}
SMOKE_COUNTS = {
    "multi_crossing": 12,
    "local_multiplicity": 12,
}
PROTOCOL = {
    "technical_seed": TECHNICAL_SEED,
    "scientific_seed": SCIENTIFIC_SEED,
    "source_counts": SOURCE_COUNTS,
    "source_fps": [15.0, 20.0, 30.0],
    "close_gap_ms": 750.0,
    "truth_support_ms": 1500.0,
    "camera_role": "inside",
    "variants": ["full_target", "set_slots_only", "summary_only"],
    "entry_logits": "baseline_exact",
    "camera_meta": "baseline_exact",
    "decoder": "installed_P065_thresholds_prominence_and_settlement",
    "recovery_scoring": "canonical_all_observable_exits_preserve_baseline_matches_no_unmatched_event_increase",
}
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit",),
}
GATE = {
    "close_truths_min": 48,
    "baseline_missed_min": 12,
    "multi_missed_min": 8,
    "local_missed_min": 2,
    "matched_controls_min": 24,
    "missed_token_support_min": 0.85,
    "matched_token_support_min": 0.90,
    "full_recovery_min": 0.50,
    "full_matched_retention_min": 0.90,
    "component_strong_recovery_min": 0.50,
    "component_weak_recovery_max": 0.20,
    "component_matched_retention_min": 0.90,
}


@dataclass(slots=True)
class TokenWorld:
    world_id: str
    family: str
    pattern: str
    timestamps_ms: torch.Tensor
    people: torch.Tensor
    people_mask: torch.Tensor
    camera_meta: torch.Tensor
    lifecycle_events: torch.Tensor
    endpoint_edges: tuple[tuple[Any, ...], ...]
    truth_events: tuple[Any, ...]
    observable_event_keys: frozenset[Any]
    token_label_indices: torch.Tensor
    scorer_labels: tuple[Mapping[str, Any], ...]


class ActorTokenCollector:
    """Exact production feature stream plus scorer-only person-slot labels."""

    settle_ms = 0.0

    def __init__(self, label_index: Mapping[tuple[str, str, int, int], int]) -> None:
        self.features = live.SceneCrossingFeatureStream(capture_endpoint_lifecycle=True)
        self.label_index = dict(label_index)
        self.frames: list[live.SceneCrossingFrame] = []
        self.token_label_indices: list[torch.Tensor] = []
        self.endpoint_edges: list[tuple[Any, ...]] = []
        self._pending_edges: list[Any] = []
        self._latest_rows: dict[str, tuple[float, torch.Tensor]] = {}
        self._last_label_by_track: dict[tuple[str, str, int], int] = {}

    def _token_row(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_index: int,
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
        values: list[int] = []
        for track in ranked:
            track_id = int(track.track_id)
            key = (str(slot_id), str(camera_role), track_id, int(frame_index))
            if key not in self.label_index:
                raise RuntimeError(f"missing scorer label for active runtime token: {key}")
            label = int(self.label_index[key])
            self._last_label_by_track[(str(slot_id), str(camera_role), track_id)] = label
            values.append(label)

        if self.features.retain_lost_tracklets and len(values) < live.MAX_PEOPLE:
            lost: list[tuple[float, int, int]] = []
            for track_id_value in tracker_lifecycle.get("lost_track_ids") or ():
                track_id = int(track_id_value)
                key = (str(slot_id), track_id)
                label = self._last_label_by_track.get(
                    (str(slot_id), str(camera_role), track_id)
                )
                history = self.features._track_motion.get(key)
                if (
                    not history
                    or key not in self.features._track_last_token
                    or label is None
                ):
                    continue
                age_ms = max(0.0, float(timestamp_ms) - float(history[-1].timestamp_ms))
                if age_ms <= self.features.lost_tracklet_max_age_ms + 1e-9:
                    lost.append((age_ms, track_id, int(label)))
            lost.sort(key=lambda row: (row[0], row[1]))
            values.extend(
                label
                for _age, _track_id, label in lost[: live.MAX_PEOPLE - len(values)]
            )

        row = torch.full((live.MAX_PEOPLE,), -1, dtype=torch.long)
        for index, label in enumerate(values):
            row[index] = int(label)
        return row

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
        self._latest_rows[str(camera_role)] = (
            float(timestamp_ms),
            self._token_row(
                slot_id=str(slot_id),
                camera_role=str(camera_role),
                timestamp_ms=float(timestamp_ms),
                frame_index=int(frame_index),
                person_tracks=person_tracks,
                tracker_lifecycle=tracker_lifecycle,
            ),
        )

    def advance(self, timestamp_ms: float) -> None:
        frame = self.features.advance(timestamp_ms)
        if frame is None:
            return
        rows = torch.full(
            (len(live.CAMERA_ROLES), live.MAX_PEOPLE),
            -1,
            dtype=torch.long,
        )
        for role_index, role in enumerate(live.CAMERA_ROLES):
            latest = self.features._latest.get(role)
            sidecar = self._latest_rows.get(role)
            if latest is None or sidecar is None:
                continue
            age_ms = max(0.0, float(timestamp_ms) - float(latest.timestamp_ms))
            if age_ms > live.MAX_CAMERA_AGE_MS + 1e-9:
                continue
            if abs(float(sidecar[0]) - float(latest.timestamp_ms)) > 1e-6:
                raise AssertionError("token sidecar source timestamp diverged")
            rows[role_index] = sidecar[1]
            expected = int(frame.people_mask[role_index].sum().item())
            actual = int((rows[role_index] >= 0).sum().item())
            if actual != expected:
                raise AssertionError(
                    f"token sidecar count mismatch role={role}: {actual} != {expected}"
                )
        self.frames.append(frame)
        self.token_label_indices.append(rows)
        self.endpoint_edges.append(tuple(self._pending_edges))
        self._pending_edges.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


def _actor_ids(label: Mapping[str, Any]) -> frozenset[str]:
    values = label.get("actor_ids")
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return frozenset(str(value) for value in values if value is not None)
    actor = label.get("actor_id")
    return frozenset() if actor is None else frozenset((str(actor),))


def _world_for_item(item: Any, *, prove_feature_parity: bool = False) -> TokenWorld:
    build = training.samples_for_world(
        item,
        start_observe_seconds=1.0,
        retain_scorer_labels=True,
    )
    if build.tape is None:
        raise RuntimeError("pool-component world did not retain runtime tape")
    if len(build.scorer_labels) != len(build.tape.observations):
        raise RuntimeError("scorer labels no longer align with runtime tape")

    label_index: dict[tuple[str, str, int, int], int] = {}
    for index, (observation, label) in enumerate(
        zip(build.tape.observations, build.scorer_labels, strict=True)
    ):
        observation_key = (
            str(observation["slot_id"]),
            str(observation["camera_role"]),
            int(observation["local_track_id"]),
            int(observation["frame_index"]),
            float(observation["timestamp_ms"]),
        )
        label_key = (
            str(label["slot_id"]),
            str(label["camera_role"]),
            int(label["local_track_id"]),
            int(label["frame_index"]),
            float(label["timestamp_ms"]),
        )
        if observation_key != label_key:
            raise RuntimeError("scorer label key diverged from runtime tape")
        key = label_key[:4]
        if key in label_index:
            raise RuntimeError(f"duplicate scorer label key: {key}")
        label_index[key] = int(index)

    collector = ActorTokenCollector(label_index)
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("pool-component feature clock emitted no frames")
    if prove_feature_parity:
        reference = training._FeatureCollector()
        replay_runtime_tape(reference, build.tape, flush_ms=0.0)
        if len(reference.frames) != len(collector.frames):
            raise AssertionError("token sidecar changed feature frame count")
        for left, right in zip(reference.frames, collector.frames, strict=True):
            if not torch.equal(left.people, right.people):
                raise AssertionError("token sidecar changed person tensor")
            if not torch.equal(left.people_mask, right.people_mask):
                raise AssertionError("token sidecar changed person mask")
            if not torch.equal(left.camera_meta, right.camera_meta):
                raise AssertionError("token sidecar changed camera metadata")

    return TokenWorld(
        world_id=str(item.world.world_id),
        family=str(item.family),
        pattern=str(getattr(item.world, "pattern", "unknown")),
        timestamps_ms=torch.tensor(
            [float(frame.timestamp_ms) for frame in collector.frames],
            dtype=torch.float64,
        ),
        people=torch.stack([frame.people for frame in collector.frames]),
        people_mask=torch.stack([frame.people_mask for frame in collector.frames]),
        camera_meta=torch.stack([frame.camera_meta for frame in collector.frames]),
        lifecycle_events=torch.stack(
            [
                frame.lifecycle_events
                if frame.lifecycle_events is not None
                else torch.zeros(live.LIFECYCLE_EVENT_DIM)
                for frame in collector.frames
            ]
        ),
        endpoint_edges=tuple(collector.endpoint_edges),
        truth_events=training._truth_events(item),
        observable_event_keys=frozenset(build.observable_event_keys),
        token_label_indices=torch.stack(collector.token_label_indices),
        scorer_labels=tuple(build.scorer_labels),
    )


def _example(world: TokenWorld) -> training.SceneCrossingExample:
    labels, supervision = training._supervision_for(
        world.timestamps_ms,
        world.camera_meta,
        world.truth_events,
        policy=training.DEFAULT_SUPERVISION_POLICY,
    )
    return training.SceneCrossingExample(
        world_id=world.world_id,
        family=world.family,
        timestamps_ms=world.timestamps_ms,
        people=world.people,
        people_mask=world.people_mask,
        camera_meta=world.camera_meta,
        lifecycle_events=world.lifecycle_events,
        endpoint_edges=world.endpoint_edges,
        event_labels=labels,
        event_supervision_mask=supervision,
        truth_events=world.truth_events,
        observable_event_keys=world.observable_event_keys,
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
        local_multiplicity=int(values["local_multiplicity"]),
    )


def _selected_items(
    *, seed: int, counts: Mapping[str, int]
) -> tuple[tuple[Any, ...], dict[str, int]]:
    items = build_curriculum(
        split="close-pool-component-isolation-census",
        counts=_counts(counts),
        base_seed=int(seed),
    )
    selected = []
    population = Counter()
    for item in items:
        family = str(item.family)
        pattern = str(getattr(item.world, "pattern", "unknown"))
        allowed = PATTERN_SELECTION.get(family)
        if allowed is None or pattern not in allowed:
            continue
        population[(family, pattern)] += 1
        selected.append(
            training._apply_source_fps_domain_randomization(
                item,
                PROTOCOL["source_fps"],
            )
        )
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(population.items())
    }


def _close_exit_truths(example: training.SceneCrossingExample) -> list[Any]:
    exits = sorted(
        [
            truth
            for truth in example.truth_events
            if truth.direction == "exit" and truth.key in example.observable_event_keys
        ],
        key=lambda truth: float(truth.timestamp_ms),
    )
    gap = float(PROTOCOL["close_gap_ms"])
    return [
        truth
        for truth in exits
        if any(
            other.key != truth.key
            and abs(float(other.timestamp_ms) - float(truth.timestamp_ms))
            <= gap + 1e-9
            for other in exits
        )
    ]


def _target_mask(world: TokenWorld, *, actor: str) -> torch.Tensor:
    result = torch.zeros_like(world.people_mask)
    inside = live.CAMERA_ROLES.index("inside")
    for time_index in range(len(world.timestamps_ms)):
        for person_index in range(live.MAX_PEOPLE):
            label_index = int(
                world.token_label_indices[time_index, inside, person_index].item()
            )
            if label_index < 0:
                continue
            if _actor_ids(world.scorer_labels[label_index]) == frozenset((actor,)):
                result[time_index, inside, person_index] = True
    result[:, inside] &= world.people_mask[:, inside]
    for role_index, role in enumerate(live.CAMERA_ROLES):
        if role != "inside":
            result[:, role_index] = world.people_mask[:, role_index]
    return result


def _has_truth_local_support(
    world: TokenWorld,
    target_mask: torch.Tensor,
    *,
    truth_ms: float,
) -> bool:
    inside = live.CAMERA_ROLES.index("inside")
    support = float(PROTOCOL["truth_support_ms"])
    time_mask = (
        (world.timestamps_ms >= truth_ms - support - 1e-9)
        & (world.timestamps_ms <= truth_ms + support + 1e-9)
    )
    return bool(target_mask[time_mask, inside].any())


def _summaries(
    encoded: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    expanded = mask.unsqueeze(-1)
    masked = encoded * expanded
    count = mask.sum(dim=-1, keepdim=True).clamp(min=1).to(encoded.dtype)
    summed = masked.sum(dim=-2)
    mean = summed / count
    maximum = encoded.masked_fill(~expanded, -1e4).max(dim=-2).values
    maximum = torch.where(
        mask.any(dim=-1, keepdim=True),
        maximum,
        torch.zeros_like(maximum),
    )
    return summed, mean, maximum


@torch.inference_mode()
def _exit_logits_with_masks(
    expert: live.SceneCrossingModel,
    example: training.SceneCrossingExample,
    target_mask: torch.Tensor,
    *,
    summary_target_only: bool,
    set_target_only: bool,
) -> torch.Tensor:
    people = example.people.unsqueeze(0)
    full_mask = example.people_mask.unsqueeze(0)
    meta = example.camera_meta.unsqueeze(0)
    target = target_mask.unsqueeze(0)
    encoded = expert.person(people)

    summary_mask = target if summary_target_only else full_mask
    set_mask = target if set_target_only else full_mask
    summed, mean, maximum = _summaries(encoded, summary_mask)
    set_slots = expert.person_set(encoded, set_mask).flatten(start_dim=-2)
    camera = expert.camera(
        torch.cat((summed, mean, maximum, set_slots, meta), dim=-1)
    )
    frame = expert.joint(camera.flatten(start_dim=-2))
    hidden = frame.transpose(1, 2)
    for block in expert.temporal:
        hidden = block(hidden)
    hidden = hidden.transpose(1, 2)
    logits = expert.head(hidden).reshape(
        *hidden.shape[:-1], len(live.DIRECTIONS), len(live.EVENT_LANES)
    )
    return logits[0, :, 1, :].cpu()


def _exit_events(
    example: training.SceneCrossingExample,
    logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> list[Any]:
    return [
        event
        for event in training._events_for_logits(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
        if event.direction == "exit"
    ]


def _canonical_assignment(
    events: Sequence[Any],
    truths: Sequence[Any],
) -> tuple[frozenset[Any], int]:
    _pairs, matched_events, matched_truth = _match_events_to_truth(
        events,
        truths,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    matched_keys = frozenset(truths[index].key for index in matched_truth)
    return matched_keys, len(events) - len(matched_events)


def _canonical_target_outcome(
    events: Sequence[Any],
    truths: Sequence[Any],
    *,
    target_key: Any,
    baseline_matched_keys: frozenset[Any],
    baseline_unmatched_events: int,
) -> dict[str, Any]:
    candidate_matched_keys, candidate_unmatched_events = _canonical_assignment(
        events,
        truths,
    )
    target_was_matched = target_key in baseline_matched_keys
    target_matched = target_key in candidate_matched_keys
    preserves_baseline_matches = baseline_matched_keys.issubset(candidate_matched_keys)
    required_matched = len(baseline_matched_keys) + (0 if target_was_matched else 1)
    enough_matches = len(candidate_matched_keys) >= required_matched
    unmatched_not_increased = candidate_unmatched_events <= baseline_unmatched_events
    clean = (
        target_matched
        and preserves_baseline_matches
        and enough_matches
        and unmatched_not_increased
    )
    return {
        "clean": bool(clean),
        "target_matched": bool(target_matched),
        "preserves_baseline_matches": bool(preserves_baseline_matches),
        "matched_truths": len(candidate_matched_keys),
        "unmatched_events": int(candidate_unmatched_events),
        "unmatched_not_increased": bool(unmatched_not_increased),
    }


@torch.inference_mode()
def _world_rows(
    model: live.SceneCrossingDirectionalModel,
    world: TokenWorld,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
    prove_component_parity: bool = False,
) -> tuple[list[dict[str, Any]], float, float]:
    example = _example(world)
    baseline_logits = training._logits_for_examples(
        model,
        [example],
        device=torch.device("cpu"),
    )[0].cpu()
    baseline_events = _exit_events(
        example,
        baseline_logits,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )
    observable_exits = [
        truth
        for truth in example.truth_events
        if truth.direction == "exit" and truth.key in example.observable_event_keys
    ]
    matched_keys, baseline_unmatched_events = _canonical_assignment(
        baseline_events,
        observable_exits,
    )

    full_exit = _exit_logits_with_masks(
        model.exit_expert,
        example,
        example.people_mask,
        summary_target_only=False,
        set_target_only=False,
    )
    baseline_parity_error = float(
        (full_exit - baseline_logits[:, 1, :]).abs().max().item()
    )
    isolation_parity_error = 0.0
    parity_checked = False
    rows: list[dict[str, Any]] = []
    for truth in _close_exit_truths(example):
        actor = str(truth.actor_id)
        target_mask = _target_mask(world, actor=actor)
        support = _has_truth_local_support(
            world,
            target_mask,
            truth_ms=float(truth.timestamp_ms),
        )
        row: dict[str, Any] = {
            "world_id": world.world_id,
            "family": world.family,
            "pattern": world.pattern,
            "actor_id": actor,
            "truth_ms": float(truth.timestamp_ms),
            "baseline_matched": truth.key in matched_keys,
            "baseline_unmatched_events": int(baseline_unmatched_events),
            "target_token_support": support,
            "full_target_clean": None,
            "set_slots_clean": None,
            "summary_clean": None,
            "full_target_outcome": None,
            "set_slots_outcome": None,
            "summary_outcome": None,
        }
        if support:
            variants = {
                "full_target": (True, True),
                "set_slots": (False, True),
                "summary": (True, False),
            }
            for prefix, (summary_target_only, set_target_only) in variants.items():
                exit_logits = _exit_logits_with_masks(
                    model.exit_expert,
                    example,
                    target_mask,
                    summary_target_only=summary_target_only,
                    set_target_only=set_target_only,
                )
                variant_logits = baseline_logits.clone()
                variant_logits[:, 1, :] = exit_logits
                events = _exit_events(
                    example,
                    variant_logits,
                    thresholds=thresholds,
                    peak_prominence=peak_prominence,
                )
                outcome = _canonical_target_outcome(
                    events,
                    observable_exits,
                    target_key=truth.key,
                    baseline_matched_keys=matched_keys,
                    baseline_unmatched_events=baseline_unmatched_events,
                )
                row[f"{prefix}_clean"] = outcome["clean"]
                row[f"{prefix}_outcome"] = outcome

                if prove_component_parity and not parity_checked and prefix == "full_target":
                    masked_people = example.people.clone()
                    masked_mask = example.people_mask.clone()
                    inside = live.CAMERA_ROLES.index("inside")
                    masked_mask[:, inside] &= target_mask[:, inside]
                    masked_people[:, inside] = torch.where(
                        masked_mask[:, inside].unsqueeze(-1),
                        masked_people[:, inside],
                        torch.zeros_like(masked_people[:, inside]),
                    )
                    direct = model.exit_expert(
                        masked_people.unsqueeze(0),
                        masked_mask.unsqueeze(0),
                        example.camera_meta.unsqueeze(0),
                    )[0, :, 1, :].cpu()
                    isolation_parity_error = float(
                        (direct - exit_logits).abs().max().item()
                    )
                    parity_checked = True
        rows.append(row)
    return rows, baseline_parity_error, isolation_parity_error


def _fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    missed = [row for row in rows if not bool(row["baseline_matched"])]
    matched = [row for row in rows if bool(row["baseline_matched"])]
    missed_supported = [row for row in missed if bool(row["target_token_support"])]
    matched_supported = [row for row in matched if bool(row["target_token_support"])]

    def hits(selected: Sequence[Mapping[str, Any]], key: str) -> int:
        return sum(int(row.get(key) is True) for row in selected)

    output: dict[str, Any] = {
        "close_truths": len(rows),
        "baseline_matched": len(matched),
        "baseline_missed": len(missed),
        "missed_token_support": len(missed_supported),
        "missed_token_support_fraction": _fraction(len(missed_supported), len(missed)),
        "matched_token_support": len(matched_supported),
        "matched_token_support_fraction": _fraction(len(matched_supported), len(matched)),
    }
    for prefix, key in (
        ("full", "full_target_clean"),
        ("set_slots", "set_slots_clean"),
        ("summary", "summary_clean"),
    ):
        recovered = hits(missed_supported, key)
        retained = hits(matched_supported, key)
        output[f"{prefix}_recovered_misses"] = recovered
        output[f"{prefix}_recovery"] = _fraction(recovered, len(missed_supported))
        output[f"{prefix}_retained_matches"] = retained
        output[f"{prefix}_matched_retention"] = _fraction(
            retained,
            len(matched_supported),
        )
    return output


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_family: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_pattern: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_family[str(row["family"])].append(row)
        by_pattern[str(row["pattern"])].append(row)
    return {
        "overall": _group(rows),
        "by_family": {key: _group(value) for key, value in sorted(by_family.items())},
        "by_pattern": {key: _group(value) for key, value in sorted(by_pattern.items())},
    }


def _decision(summary: Mapping[str, Any]) -> dict[str, Any]:
    overall = summary["overall"]
    multi = summary["by_family"].get("multi_crossing", {})
    local = summary["by_family"].get("local_multiplicity", {})
    population_checks = {
        "close_truths": int(overall["close_truths"]) >= int(GATE["close_truths_min"]),
        "baseline_missed": int(overall["baseline_missed"]) >= int(GATE["baseline_missed_min"]),
        "multi_missed": int(multi.get("baseline_missed", 0)) >= int(GATE["multi_missed_min"]),
        "local_missed": int(local.get("baseline_missed", 0)) >= int(GATE["local_missed_min"]),
        "matched_controls": int(overall["baseline_matched"]) >= int(GATE["matched_controls_min"]),
        "missed_token_support": float(overall.get("missed_token_support_fraction") or 0.0)
        >= float(GATE["missed_token_support_min"]),
        "matched_token_support": float(overall.get("matched_token_support_fraction") or 0.0)
        >= float(GATE["matched_token_support_min"]),
    }
    if not all(population_checks.values()):
        return {
            "decision": "inconclusive_population",
            "population_pass": False,
            "population_checks": population_checks,
        }

    full_recovery = float(overall.get("full_recovery") or 0.0)
    full_retention = float(overall.get("full_matched_retention") or 0.0)
    if (
        full_recovery < float(GATE["full_recovery_min"])
        or full_retention < float(GATE["full_matched_retention_min"])
    ):
        return {
            "decision": "actor_token_isolation_not_reproduced",
            "population_pass": True,
            "population_checks": population_checks,
        }

    set_recovery = float(overall.get("set_slots_recovery") or 0.0)
    set_retention = float(overall.get("set_slots_matched_retention") or 0.0)
    summary_recovery = float(overall.get("summary_recovery") or 0.0)
    summary_retention = float(overall.get("summary_matched_retention") or 0.0)
    strong = float(GATE["component_strong_recovery_min"])
    weak = float(GATE["component_weak_recovery_max"])
    retention = float(GATE["component_matched_retention_min"])
    set_strong = set_recovery >= strong and set_retention >= retention
    summary_strong = summary_recovery >= strong and summary_retention >= retention
    set_weak = set_recovery <= weak
    summary_weak = summary_recovery <= weak
    if set_strong and summary_weak:
        decision = "learned_set_slots_primary_competition"
    elif summary_strong and set_weak:
        decision = "aggregate_summaries_primary_competition"
    elif set_strong and summary_strong:
        decision = "distributed_pool_competition"
    elif set_weak and summary_weak:
        decision = "cross_component_pool_interaction"
    else:
        decision = "mixed_pool_competition"
    return {
        "decision": decision,
        "population_pass": True,
        "population_checks": population_checks,
    }


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "live_source_sha256": sha256_file(ROOT / "pipeline/passage/scene_crossing.py"),
        "training_source_sha256": sha256_file(ROOT / "pipeline/passage/training/train.py"),
        "source_p065_sha256": sha256_file(SOURCE),
        "actor_isolation_result_sha256": sha256_file(ISOLATION_RESULT),
        "route_max_rejection_sha256": sha256_file(ROUTE_MAX_REJECTION),
        "v1_provenance_correction_sha256": sha256_file(V1_PROVENANCE_CORRECTION),
        "v2_binding_abort_sha256": sha256_file(V2_BINDING_ABORT),
        "assignment_scoring_correction_sha256": sha256_file(
            ASSIGNMENT_SCORING_CORRECTION
        ),
        "v4_source_race_abort_sha256": sha256_file(V4_SOURCE_RACE_ABORT),
    }


def _antecedents() -> dict[str, Any]:
    isolation = json.loads(ISOLATION_RESULT.read_text(encoding="utf-8"))
    route_max = json.loads(ROUTE_MAX_REJECTION.read_text(encoding="utf-8"))
    correction = json.loads(V1_PROVENANCE_CORRECTION.read_text(encoding="utf-8"))
    v2_abort = json.loads(V2_BINDING_ABORT.read_text(encoding="utf-8"))
    scoring = json.loads(ASSIGNMENT_SCORING_CORRECTION.read_text(encoding="utf-8"))
    v4_abort = json.loads(V4_SOURCE_RACE_ABORT.read_text(encoding="utf-8"))
    if isolation.get("decision") != "inconclusive_population":
        raise RuntimeError("actor-isolation diagnosis changed")
    if route_max.get("decision") != "reject_before_scientific_freeze":
        raise RuntimeError("anonymous route-max rejection changed")
    if correction.get("decision") != "retire_v1_due_to_reused_technical_seed":
        raise RuntimeError("V1 pool-component provenance correction changed")
    if v2_abort.get("decision") != "retire_v2_after_antecedent_binding_changed":
        raise RuntimeError("V2 pool-component binding abort changed")
    if scoring.get("decision") != (
        "invalidate_single_truth_isolation_recovery_and_refreeze_canonical_scoring"
    ):
        raise RuntimeError("assignment-scoring correction changed")
    if v4_abort.get("decision") != "retire_v4_after_helper_changed_post_smoke":
        raise RuntimeError("V4 pool-component source-race abort changed")
    invalidated_seeds = {
        int(row["seed"])
        for row in scoring.get("invalidated_evidence", ())
        if row.get("seed") is not None
    }
    if 2026119910 not in invalidated_seeds:
        raise RuntimeError("V3 assignment-invalid science is not bound")
    return {
        "actor_isolation_decision": isolation["decision"],
        "actor_isolation_supported_misses": int(
            isolation["summary"]["overall"]["missed_inside_support"]
        ),
        "actor_isolation_recovery_metrics": "invalidated_by_assignment_scoring",
        "route_max_decision": route_max["decision"],
        "route_max_retired_scientific_seed": int(route_max["retired_scientific_seed"]),
        "v1_provenance_decision": correction["decision"],
        "v1_consumed_scientific_seed": int(correction["v1_scientific_seed"]),
        "v2_abort_decision": v2_abort["decision"],
        "v2_retired_scientific_seed": int(v2_abort["v2_scientific_seed"]),
        "assignment_scoring_correction": scoring["decision"],
        "v3_consumed_scientific_seed": 2026119910,
        "v4_abort_decision": v4_abort["decision"],
        "v4_consumed_technical_seed": int(v4_abort["technical_seed"]),
        "v4_retired_scientific_seed": int(v4_abort["scientific_seed"]),
    }


def _freeze_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "passage_close_pool_component_isolation_census_v5_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_canonical_assignment_pool_component_census",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": (
            "Under canonical one-to-one assignment over all observable exits, does "
            "scorer-selected target-token isolation add a clean close-exit match without "
            "stealing baseline matches or increasing unmatched events; and if so, is that "
            "effect carried by the learned set slots, aggregate summaries, or both?"
        ),
        "protocol": PROTOCOL,
        "gate": GATE,
        "antecedents": _antecedents(),
        "bindings": _bindings(),
        "owner_sources": source_bindings(scored_runtime_only=True),
        "interpretation": (
            "Diagnosis only. Synthetic actor identity selects existing runtime person tokens "
            "after feature construction; it is not a runtime feature. Candidate recovery is "
            "canonical over the complete observable-exit set and must preserve baseline "
            "matches without increasing unmatched exit events. A component result may "
            "authorize one separately frozen anonymous representation experiment. It does not "
            "authorize thresholds, event emission, holdout, reviewed-real selection, or a "
            "production change."
        ),
    }


def _run_population(
    *,
    seed: int,
    counts: Mapping[str, int],
    prove_feature_parity: bool,
) -> tuple[list[dict[str, Any]], int, dict[str, int], float, float]:
    model, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    if source_sha != sha256_file(SOURCE):
        raise RuntimeError("loaded P065 hash changed")
    thresholds = tuple(
        tuple(float(value) for value in row) for row in metadata["thresholds"]
    )
    prominence = float(metadata["architecture"]["peak_prominence"])
    items, population = _selected_items(seed=seed, counts=counts)
    rows: list[dict[str, Any]] = []
    baseline_error = 0.0
    isolation_error = 0.0
    for index, item in enumerate(items):
        world = _world_for_item(
            item,
            prove_feature_parity=prove_feature_parity and index == 0,
        )
        local, local_baseline_error, local_isolation_error = _world_rows(
            model,
            world,
            thresholds=thresholds,
            peak_prominence=prominence,
            prove_component_parity=prove_feature_parity and index == 0,
        )
        rows.extend(local)
        baseline_error = max(baseline_error, local_baseline_error)
        isolation_error = max(isolation_error, local_isolation_error)
    return rows, len(items), population, baseline_error, isolation_error


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="close-pool-component-isolation-smoke"):
        rows, worlds, population, baseline_error, isolation_error = _run_population(
            seed=TECHNICAL_SEED,
            counts=SMOKE_COUNTS,
            prove_feature_parity=True,
        )
    require_stable_source_binding(owners, scored_runtime_only=True)
    summary = _summary(rows)
    result = {
        "schema_version": 1,
        "kind": "passage_close_pool_component_isolation_census_v5_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "worlds": worlds,
        "pattern_population": population,
        "summary": summary,
        "feature_parity": True,
        "custom_baseline_max_error": baseline_error,
        "full_isolation_max_error": isolation_error,
        "bindings": _bindings(),
        "owner_sources": owners,
        "pass": (
            worlds > 0
            and int(summary["overall"]["close_truths"]) > 0
            and baseline_error <= 1e-7
            and isolation_error <= 1e-7
        ),
        "policy": "Technical mechanics and parity only; no scientific interpretation.",
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(FREEZE)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = json.loads(json.dumps(_freeze_payload()))
    for key in ("protocol", "gate", "antecedents", "bindings", "owner_sources"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"pool-component freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        not smoke.get("pass")
        or smoke.get("bindings") != expected["bindings"]
        or smoke.get("owner_sources") != expected["owner_sources"]
    ):
        raise RuntimeError("pool-component technical smoke is not bound")

    owners = source_bindings(scored_runtime_only=True)
    with exclusive_heavy_job(ROOT, action="close-pool-component-isolation-census"):
        rows, worlds, population, baseline_error, isolation_error = _run_population(
            seed=SCIENTIFIC_SEED,
            counts=SOURCE_COUNTS,
            prove_feature_parity=False,
        )
    require_stable_source_binding(owners, scored_runtime_only=True)
    summary = _summary(rows)
    decision = _decision(summary)
    result = {
        "schema_version": 1,
        "kind": "passage_close_pool_component_isolation_census_v5",
        "date": "2026-11-04",
        "decision": decision["decision"],
        "population_pass": decision["population_pass"],
        "population_checks": decision["population_checks"],
        "seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "protocol": PROTOCOL,
        "gate": GATE,
        "worlds": worlds,
        "pattern_population": population,
        "summary": summary,
        "rows": rows,
        "custom_baseline_max_error": baseline_error,
        "full_isolation_max_error": isolation_error,
        "bindings": _bindings(),
        "owner_sources": owners,
        "policy": (
            "Counterfactual diagnosis only. Synthetic actor identity labels existing runtime "
            "person tokens after feature construction; numeric tracker IDs are not model "
            "features. Entry logits, decoder and production P065 remain exact."
        ),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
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
                "population_pass": result["population_pass"],
                "summary": result["summary"]["overall"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
