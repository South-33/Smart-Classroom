"""Measure anonymous person-time support for P065 residual exits.

This is an information gate only. It does not train a model or emit events.
Frozen P065 peaks define each qualified burst. Runtime-visible inside person
tokens are built first. Synthetic actor labels are attached afterward only to
measure whether a missed observable exit has a usable token near physical truth.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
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
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    _match_events_to_truth,
)

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
TRAINING_SOURCE = ROOT / "pipeline/passage/training/train.py"
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-anonymous-token-census-v1-freeze-20261104.json"
)
SMOKE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-anonymous-token-census-v1-smoke-20261104.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "burst-residual-anonymous-token-census-v1-20261104.json"
)

TECHNICAL_SEED = 2026118960
SCIENTIFIC_SEED = 2026118970
PROTOCOL = {
    "seed": SCIENTIFIC_SEED,
    "source_counts": {
        "multi_crossing": 72,
        "continuous_stream": 24,
        "local_multiplicity": 72,
        "handoff_robustness": 8,
        "dense_crowd": 64,
        "tangential_edge_transfer": 16,
    },
    "source_fps": [15.0, 20.0, 30.0],
    "history_ms": 1500.0,
    "wait_ms": 1500.0,
    "max_residual_events_per_burst": 2,
}
PATTERN_SELECTION = {
    "multi_crossing": ("triple_exit_close", "triple_exit_staggered"),
    "local_multiplicity": ("local_double_exit", "local_exit_single_confuser"),
}
GATE = {
    "supervised_bursts_min": 90,
    "zero_residual_bursts_min": 40,
    "positive_residual_bursts_min": 20,
    "residual_truth_events_min": 24,
    "residual_token_coverage_min": 0.90,
    "canonical_timing_coverage_min": 0.90,
    "multi_crossing_token_coverage_min": 0.90,
    "local_multiplicity_token_coverage_min": 0.90,
    "triple_exit_close_positive_bursts_min": 6,
    "triple_exit_close_token_coverage_min": 0.90,
    "count2_bursts_min": 2,
    "count2_complete_token_coverage_min": 0.80,
    "handoff_zero_residual_bursts_min": 4,
    "candidate_token_p95_max": 384,
    "overflow_bursts_max": 0,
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


class TokenCollector:
    """Exact production features plus scorer-only token labels."""

    settle_ms = 0.0

    def __init__(
        self,
        label_index: Mapping[tuple[str, str, int, int], int],
    ) -> None:
        self.features = live.SceneCrossingFeatureStream(
            capture_endpoint_lifecycle=True
        )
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
            key = (
                str(slot_id),
                str(camera_role),
                track_id,
                int(frame_index),
            )
            if key not in self.label_index:
                raise RuntimeError(
                    f"missing scorer label for active runtime token: {key}"
                )
            label = int(self.label_index[key])
            self._last_label_by_track[
                (str(slot_id), str(camera_role), track_id)
            ] = label
            values.append(label)

        if self.features.retain_lost_tracklets and len(values) < live.MAX_PEOPLE:
            lost: list[tuple[float, int, int]] = []
            for track_id_value in tracker_lifecycle.get("lost_track_ids") or ():
                track_id = int(track_id_value)
                track_key = (str(slot_id), track_id)
                label = self._last_label_by_track.get(
                    (str(slot_id), str(camera_role), track_id)
                )
                history = self.features._track_motion.get(track_key)
                if (
                    not history
                    or track_key not in self.features._track_last_token
                    or label is None
                ):
                    continue
                age_ms = max(
                    0.0,
                    float(timestamp_ms) - float(history[-1].timestamp_ms),
                )
                if age_ms <= self.features.lost_tracklet_max_age_ms + 1e-9:
                    lost.append((age_ms, track_id, int(label)))
            lost.sort(key=lambda row: (row[0], row[1]))
            values.extend(
                label
                for _age, _track_id, label in lost[
                    : live.MAX_PEOPLE - len(values)
                ]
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
            age_ms = max(
                0.0,
                float(timestamp_ms) - float(latest.timestamp_ms),
            )
            if age_ms > live.MAX_CAMERA_AGE_MS + 1e-9:
                continue
            if abs(float(sidecar[0]) - float(latest.timestamp_ms)) > 1e-6:
                raise AssertionError("token sidecar source timestamp diverged")
            rows[role_index] = sidecar[1]
            expected = int(frame.people_mask[role_index].sum().item())
            actual = int((rows[role_index] >= 0).sum().item())
            if actual != expected:
                raise AssertionError(
                    f"token sidecar count mismatch role={role}: "
                    f"{actual} != {expected}"
                )
        self.frames.append(frame)
        self.token_label_indices.append(rows)
        self.endpoint_edges.append(tuple(self._pending_edges))
        self._pending_edges.clear()

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


def _token_world_for_item(
    item,
    *,
    prove_feature_parity: bool = False,
) -> TokenWorld:
    build = training.samples_for_world(
        item,
        start_observe_seconds=1.0,
        retain_scorer_labels=True,
    )
    if build.tape is None:
        raise RuntimeError("token census world did not retain runtime tape")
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

    collector = TokenCollector(label_index)
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("token census feature clock emitted no frames")
    if prove_feature_parity:
        reference = training._FeatureCollector()
        replay_runtime_tape(reference, build.tape, flush_ms=0.0)
        if len(reference.frames) != len(collector.frames):
            raise AssertionError("token sidecar changed feature frame count")
        for left, right in zip(reference.frames, collector.frames, strict=True):
            if not torch.equal(left.people, right.people):
                raise AssertionError("token sidecar changed production person tensor")
            if not torch.equal(left.people_mask, right.people_mask):
                raise AssertionError("token sidecar changed production person mask")
            if not torch.equal(left.camera_meta, right.camera_meta):
                raise AssertionError(
                    "token sidecar changed production camera metadata"
                )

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
        continuous_stream=int(values["continuous_stream"]),
        local_multiplicity=int(values["local_multiplicity"]),
        handoff_robustness=int(values["handoff_robustness"]),
        dense_crowd=int(values["dense_crowd"]),
        tangential_edge_transfer=int(values["tangential_edge_transfer"]),
    )


def _selected_items(
    *,
    seed: int,
    counts: Mapping[str, int],
) -> tuple[tuple[Any, ...], dict[str, int]]:
    items = build_curriculum(
        split="burst-residual-anonymous-token-census",
        counts=_counts(counts),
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
    return tuple(selected), {
        f"{family}:{pattern}": int(count)
        for (family, pattern), count in sorted(pattern_counts.items())
    }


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
        example.timestamps_ms.tolist(),
        probabilities,
        strict=True,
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


def _bursts(peaks: Sequence[Mapping[str, Any]]) -> list[dict[str, float]]:
    bursts: list[dict[str, float]] = []
    index = 0
    previous_right = -float("inf")
    while index < len(peaks):
        anchor = peaks[index]
        decision_ms = float(anchor["decision_ms"])
        evidence_ms = float(anchor["evidence_ms"])
        deadline_ms = decision_ms + float(PROTOCOL["wait_ms"])
        while (
            index < len(peaks)
            and float(peaks[index]["decision_ms"]) <= deadline_ms + 1e-9
        ):
            index += 1
        left_ms = max(
            previous_right,
            evidence_ms - float(PROTOCOL["history_ms"]),
        )
        right_ms = evidence_ms + float(PROTOCOL["wait_ms"])
        bursts.append(
            {
                "readout_ms": deadline_ms,
                "left_ms": left_ms,
                "right_ms": right_ms,
            }
        )
        previous_right = right_ms
    return bursts


def _sources(label: Mapping[str, Any]) -> tuple[str, ...]:
    values = label.get("actor_ids")
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        return tuple(sorted({str(value) for value in values if value is not None}))
    actor = label.get("actor_id")
    return () if actor is None else (str(actor),)


def _world_bursts(
    base: live.SceneCrossingDirectionalModel,
    world: TokenWorld,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> tuple[list[dict[str, Any]], int]:
    example = _example(world)
    logits = training._logits_for_examples(
        base,
        [example],
        device=torch.device("cpu"),
    )[0].cpu()
    baseline_events = tuple(
        training._events_for_logits(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
    )
    observable_exit_truths = [
        truth
        for truth in example.truth_events
        if truth.direction == "exit"
        and truth.key in example.observable_event_keys
    ]
    exit_events = [
        event for event in baseline_events if event.direction == "exit"
    ]
    _pairs, _matched_events, matched_truth = _match_events_to_truth(
        exit_events,
        observable_exit_truths,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    matched_keys = frozenset(
        observable_exit_truths[index].key for index in matched_truth
    )
    all_exit_truths = [
        truth for truth in example.truth_events if truth.direction == "exit"
    ]
    inside_index = live.CAMERA_ROLES.index("inside")
    rows: list[dict[str, Any]] = []
    excluded_unobservable = 0
    for burst in _bursts(
        _decoded_exit_peaks(
            example,
            logits,
            thresholds=thresholds,
            peak_prominence=peak_prominence,
        )
    ):
        start_ms = float(burst["left_ms"])
        end_ms = float(burst["right_ms"])
        readout_ms = float(burst["readout_ms"])
        physical = [
            truth
            for truth in all_exit_truths
            if start_ms < float(truth.timestamp_ms) <= end_ms + 1e-9
        ]
        if not all(
            truth.key in example.observable_event_keys for truth in physical
        ):
            excluded_unobservable += 1
            continue
        residual = sorted(
            (
                truth
                for truth in physical
                if truth.key in example.observable_event_keys
                and truth.key not in matched_keys
            ),
            key=lambda truth: float(truth.timestamp_ms),
        )
        time_indices = (
            (
                (world.timestamps_ms >= start_ms - 1e-9)
                & (world.timestamps_ms <= readout_ms + 1e-9)
            )
            .nonzero(as_tuple=False)
            .flatten()
            .tolist()
        )
        candidates: list[tuple[int, float, int]] = []
        for time_index in time_indices:
            for person_index in range(live.MAX_PEOPLE):
                label_index = int(
                    world.token_label_indices[
                        int(time_index),
                        inside_index,
                        person_index,
                    ].item()
                )
                if label_index < 0:
                    continue
                candidates.append(
                    (
                        len(candidates),
                        float(world.timestamps_ms[int(time_index)]),
                        label_index,
                    )
                )

        represented = 0
        canonical_hits = 0
        nearest_errors: list[float] = []
        supported_sets: list[set[int]] = []
        for truth in residual:
            actor = str(truth.actor_id)
            supported = {
                ordinal
                for ordinal, _timestamp, label_index in candidates
                if _sources(world.scorer_labels[label_index]) == (actor,)
            }
            supported_sets.append(supported)
            if not supported:
                continue
            represented += 1
            error = min(
                abs(timestamp - float(truth.timestamp_ms))
                for ordinal, timestamp, label_index in candidates
                if ordinal in supported
            )
            nearest_errors.append(float(error))
            canonical_hits += int(
                error <= float(DEFAULT_EVENT_ASSOCIATION_MS) + 1e-9
            )

        count2_complete = bool(
            len(residual) == 2
            and all(supported_sets)
            and supported_sets[0].isdisjoint(supported_sets[1])
        )
        rows.append(
            {
                "world_id": world.world_id,
                "family": world.family,
                "pattern": world.pattern,
                "residual_count": len(residual),
                "represented_truths": int(represented),
                "canonical_hits": int(canonical_hits),
                "candidate_token_count": len(candidates),
                "nearest_errors_ms": nearest_errors,
                "count2_complete": count2_complete,
            }
        )
    return rows, excluded_unobservable


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = min(
        len(ordered) - 1,
        int(round(float(fraction) * (len(ordered) - 1))),
    )
    return float(ordered[index])


def _new_group() -> dict[str, Any]:
    return {
        "supervised_bursts": 0,
        "zero_residual_bursts": 0,
        "positive_residual_bursts": 0,
        "residual_truth_events": 0,
        "represented_residual_truth_events": 0,
        "canonical_timing_hits": 0,
        "count2_bursts": 0,
        "count2_complete_token_bursts": 0,
        "overflow_bursts": 0,
        "candidate_token_counts": [],
        "nearest_token_abs_ms": [],
    }


def _add_burst(group: dict[str, Any], burst: Mapping[str, Any]) -> None:
    group["supervised_bursts"] += 1
    residual_count = int(burst["residual_count"])
    group["zero_residual_bursts"] += int(residual_count == 0)
    group["positive_residual_bursts"] += int(residual_count > 0)
    group["residual_truth_events"] += residual_count
    group["represented_residual_truth_events"] += int(
        burst["represented_truths"]
    )
    group["canonical_timing_hits"] += int(burst["canonical_hits"])
    group["count2_bursts"] += int(residual_count == 2)
    group["count2_complete_token_bursts"] += int(
        residual_count == 2 and burst["count2_complete"]
    )
    group["overflow_bursts"] += int(
        residual_count > int(PROTOCOL["max_residual_events_per_burst"])
    )
    group["candidate_token_counts"].append(int(burst["candidate_token_count"]))
    group["nearest_token_abs_ms"].extend(
        float(value) for value in burst["nearest_errors_ms"]
    )


def _finalize_group(group: Mapping[str, Any]) -> dict[str, Any]:
    residual = int(group["residual_truth_events"])
    count2 = int(group["count2_bursts"])
    candidate_counts = [
        float(value) for value in group["candidate_token_counts"]
    ]
    nearest = [float(value) for value in group["nearest_token_abs_ms"]]
    return {
        "supervised_bursts": int(group["supervised_bursts"]),
        "zero_residual_bursts": int(group["zero_residual_bursts"]),
        "positive_residual_bursts": int(group["positive_residual_bursts"]),
        "residual_truth_events": residual,
        "represented_residual_truth_events": int(
            group["represented_residual_truth_events"]
        ),
        "residual_token_coverage": (
            int(group["represented_residual_truth_events"]) / residual
            if residual
            else None
        ),
        "canonical_timing_coverage": (
            int(group["canonical_timing_hits"]) / residual
            if residual
            else None
        ),
        "count2_bursts": count2,
        "count2_complete_token_bursts": int(
            group["count2_complete_token_bursts"]
        ),
        "count2_complete_token_coverage": (
            int(group["count2_complete_token_bursts"]) / count2
            if count2
            else None
        ),
        "overflow_bursts": int(group["overflow_bursts"]),
        "candidate_token_count": {
            "min": min(candidate_counts) if candidate_counts else None,
            "median": _quantile(candidate_counts, 0.50),
            "p95": _quantile(candidate_counts, 0.95),
            "max": max(candidate_counts) if candidate_counts else None,
        },
        "nearest_token_abs_ms": {
            "median": _quantile(nearest, 0.50),
            "p95": _quantile(nearest, 0.95),
            "max": max(nearest) if nearest else None,
        },
    }


def _summarize(
    rows: Sequence[Mapping[str, Any]],
    *,
    worlds: int,
    excluded_unobservable: int,
) -> dict[str, Any]:
    overall = _new_group()
    by_family: dict[str, dict[str, Any]] = {}
    by_pattern: dict[str, dict[str, Any]] = {}
    for row in rows:
        _add_burst(overall, row)
        family = str(row["family"])
        pattern = str(row["pattern"])
        by_family.setdefault(family, _new_group())
        by_pattern.setdefault(pattern, _new_group())
        _add_burst(by_family[family], row)
        _add_burst(by_pattern[pattern], row)
    return {
        "worlds": int(worlds),
        "excluded_unobservable_bursts": int(excluded_unobservable),
        "overall": _finalize_group(overall),
        "by_family": {
            key: _finalize_group(value)
            for key, value in sorted(by_family.items())
        },
        "by_pattern": {
            key: _finalize_group(value)
            for key, value in sorted(by_pattern.items())
        },
    }


def _gate(summary: Mapping[str, Any]) -> dict[str, Any]:
    overall = summary["overall"]
    multi = summary["by_family"].get("multi_crossing", {})
    local = summary["by_family"].get("local_multiplicity", {})
    handoff = summary["by_family"].get("handoff_robustness", {})
    triple = summary["by_pattern"].get("triple_exit_close", {})

    def at_least(
        row: Mapping[str, Any],
        name: str,
        minimum: float,
    ) -> bool:
        value = row.get(name)
        return value is not None and float(value) >= float(minimum)

    checks = {
        "supervised_bursts": int(overall.get("supervised_bursts", 0))
        >= int(GATE["supervised_bursts_min"]),
        "zero_residual_bursts": int(overall.get("zero_residual_bursts", 0))
        >= int(GATE["zero_residual_bursts_min"]),
        "positive_residual_bursts": int(
            overall.get("positive_residual_bursts", 0)
        )
        >= int(GATE["positive_residual_bursts_min"]),
        "residual_truth_events": int(overall.get("residual_truth_events", 0))
        >= int(GATE["residual_truth_events_min"]),
        "residual_token_coverage": at_least(
            overall,
            "residual_token_coverage",
            GATE["residual_token_coverage_min"],
        ),
        "canonical_timing_coverage": at_least(
            overall,
            "canonical_timing_coverage",
            GATE["canonical_timing_coverage_min"],
        ),
        "multi_token_coverage": at_least(
            multi,
            "residual_token_coverage",
            GATE["multi_crossing_token_coverage_min"],
        ),
        "local_token_coverage": at_least(
            local,
            "residual_token_coverage",
            GATE["local_multiplicity_token_coverage_min"],
        ),
        "triple_positive_bursts": int(
            triple.get("positive_residual_bursts", 0)
        )
        >= int(GATE["triple_exit_close_positive_bursts_min"]),
        "triple_token_coverage": at_least(
            triple,
            "residual_token_coverage",
            GATE["triple_exit_close_token_coverage_min"],
        ),
        "count2_bursts": int(overall.get("count2_bursts", 0))
        >= int(GATE["count2_bursts_min"]),
        "count2_complete_token_coverage": at_least(
            overall,
            "count2_complete_token_coverage",
            GATE["count2_complete_token_coverage_min"],
        ),
        "handoff_zero_residual_bursts": int(
            handoff.get("zero_residual_bursts", 0)
        )
        >= int(GATE["handoff_zero_residual_bursts_min"]),
        "candidate_token_p95": float(
            overall.get("candidate_token_count", {}).get("p95") or math.inf
        )
        <= float(GATE["candidate_token_p95_max"]),
        "overflow": int(overall.get("overflow_bursts", 0))
        <= int(GATE["overflow_bursts_max"]),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
    }


def _representative_items() -> tuple[Any, ...]:
    counts = {
        "multi_crossing": 12,
        "continuous_stream": 4,
        "local_multiplicity": 12,
        "handoff_robustness": 8,
        "dense_crowd": 8,
        "tangential_edge_transfer": 4,
    }
    items, _ = _selected_items(seed=TECHNICAL_SEED, counts=counts)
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
        raise RuntimeError(
            "technical smoke did not find every retained pattern/context"
        )
    return tuple(selected)


def _technical_smoke() -> dict[str, Any]:
    if SMOKE.exists():
        raise FileExistsError(SMOKE)
    base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
    thresholds = tuple(
        tuple(float(value) for value in row)
        for row in metadata["thresholds"]
    )
    prominence = float(metadata["architecture"]["peak_prominence"])
    rows: list[dict[str, Any]] = []
    excluded = 0
    items = _representative_items()
    for index, item in enumerate(items):
        world = _token_world_for_item(
            item,
            prove_feature_parity=(index == 0),
        )
        burst_rows, row_excluded = _world_bursts(
            base,
            world,
            thresholds=thresholds,
            peak_prominence=prominence,
        )
        rows.extend(burst_rows)
        excluded += row_excluded
    summary = _summarize(
        rows,
        worlds=len(items),
        excluded_unobservable=excluded,
    )
    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_anonymous_token_census_smoke",
        "date": "2026-11-04",
        "seed": TECHNICAL_SEED,
        "seed_disposition": "consumed_technical_only_do_not_reuse",
        "worlds": len(items),
        "feature_parity": True,
        "source_p065_sha256": source_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "training_source_sha256": sha256_file(TRAINING_SOURCE),
        "summary": summary,
        "policy": (
            "Technical-only smoke. No scientific population inference, model "
            "fitting, threshold selection, candidate scoring, holdout, runtime "
            "change, or reviewed-real evidence."
        ),
    }
    SMOKE.parent.mkdir(parents=True, exist_ok=True)
    SMOKE.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def _freeze_payload() -> dict[str, Any]:
    if not SMOKE.is_file():
        raise FileNotFoundError("technical smoke must exist before freeze")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    helper_sha = sha256_file(Path(__file__))
    training_sha = sha256_file(TRAINING_SOURCE)
    if smoke.get("seed") != TECHNICAL_SEED:
        raise RuntimeError("technical smoke seed changed")
    if (
        smoke.get("helper_sha256") != helper_sha
        or smoke.get("training_source_sha256") != training_sha
    ):
        raise RuntimeError("technical smoke bindings changed")
    return {
        "schema_version": 1,
        "kind": "passage_burst_residual_anonymous_token_census_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_fresh_scientific_generation",
        "question": (
            "When persistent camera-local route ownership is unstable, do "
            "scorer-exact P065 residual exits still have runtime-visible "
            "anonymous inside person-time tokens near physical truth inside "
            "the qualified burst?"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "production_baseline": {
            "path": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(SOURCE),
        },
        "protocol": PROTOCOL,
        "gate": GATE,
        "technical_seed": TECHNICAL_SEED,
        "technical_smoke": str(SMOKE.relative_to(ROOT)).replace("\\", "/"),
        "training_source": {
            "path": str(TRAINING_SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": training_sha,
        },
        "owner_sources": source_bindings(scored_runtime_only=True),
        "complete_route_owner_evidence": {
            "result": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-complete-route-owner-census-v4-20261104.json"
            ),
            "seed": 2026118930,
            "decision": "unique_route_ownership_pass",
        },
        "rejected_complete_route_pointer": {
            "result": (
                "pipeline/passage/benchmark/receipts/"
                "burst-residual-complete-route-pointer-information-v1-result-"
                "20261104.json"
            ),
            "train_seed": 2026118951,
            "decision": "reject_before_runtime_integration",
            "lesson": (
                "A second fresh population retained complete unique-route "
                "supervision for only 70.7% of positive bursts. Persistent "
                "route identity is therefore not stable enough to remain the "
                "required residual target."
            ),
        },
        "identity_policy": (
            "Runtime candidates are production inside person-time tokens. "
            "Numeric tracker IDs are not model features. Synthetic actor IDs "
            "are scorer-only labels attached after runtime-visible tokens are "
            "built. No cross-camera recognition, re-ID, or persistent identity "
            "is used."
        ),
        "candidate_definition": (
            "Every inside person token emitted by the unchanged production "
            "feature stream from the frozen burst interval start through causal "
            "readout is a candidate. Lost-tracklet tokens remain candidates "
            "because they are already present in the production feature stream."
        ),
        "if_passes": (
            "Authorizes one separately frozen fresh synthetic anonymous-token "
            "pointer experiment. It does not authorize runtime integration, "
            "holdout, or reviewed-real use."
        ),
        "if_fails": (
            "Close token-owned residual work. Do not tune burst windows, token "
            "support, timing, candidate bounds, or population gates on this seed."
        ),
        "helper_sha256": helper_sha,
    }


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(FREEZE)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in (
        "protocol",
        "gate",
        "helper_sha256",
        "training_source",
        "owner_sources",
    ):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"anonymous-token census freeze mismatch: {key}")
    smoke = json.loads(SMOKE.read_text(encoding="utf-8"))
    if (
        smoke.get("seed") != TECHNICAL_SEED
        or smoke.get("helper_sha256") != expected["helper_sha256"]
        or smoke.get("training_source_sha256")
        != expected["training_source"]["sha256"]
    ):
        raise RuntimeError("anonymous-token technical smoke does not match freeze")

    with exclusive_heavy_job(
        ROOT,
        action="burst-residual-anonymous-token-census",
    ):
        base, metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
        if source_sha != freeze["production_baseline"]["sha256"]:
            raise RuntimeError("P065 changed after anonymous-token freeze")
        thresholds = tuple(
            tuple(float(value) for value in row)
            for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        items, pattern_population = _selected_items(
            seed=SCIENTIFIC_SEED,
            counts=PROTOCOL["source_counts"],
        )
        rows: list[dict[str, Any]] = []
        excluded = 0
        started = time.perf_counter()
        owners = source_bindings(scored_runtime_only=True)
        for index, item in enumerate(items, start=1):
            world = _token_world_for_item(item)
            burst_rows, row_excluded = _world_bursts(
                base,
                world,
                thresholds=thresholds,
                peak_prominence=prominence,
            )
            rows.extend(burst_rows)
            excluded += row_excluded
            if index % 8 == 0 or index == len(items):
                print(
                    json.dumps(
                        {
                            "phase": "anonymous_token_census",
                            "completed": index,
                            "total": len(items),
                            "seconds": round(
                                time.perf_counter() - started,
                                3,
                            ),
                        }
                    ),
                    flush=True,
                )
        if source_bindings(scored_runtime_only=True) != owners:
            raise RuntimeError(
                "Passage scored sources changed during token census"
            )

    summary = _summarize(
        rows,
        worlds=len(items),
        excluded_unobservable=excluded,
    )
    gate = _gate(summary)
    result = {
        "schema_version": 1,
        "kind": "passage_burst_residual_anonymous_token_census",
        "date": "2026-11-04",
        "decision": (
            "anonymous_token_information_pass"
            if gate["pass"]
            else "anonymous_token_information_fail"
        ),
        "seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_scientific_do_not_reuse",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "source_p065_sha256": source_sha,
        "helper_sha256": sha256_file(Path(__file__)),
        "training_source_sha256": sha256_file(TRAINING_SOURCE),
        "protocol": PROTOCOL,
        "gate": gate,
        "pattern_population": pattern_population,
        "summary": summary,
        "policy": freeze["identity_policy"],
    }
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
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
                "gate": result["gate"],
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
