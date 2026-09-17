"""Train/evaluate the first simple per-track bbox+pose passage baseline.

The purpose of this script is diagnostic, not architecture search. It uses one
fixed 32-unit GRU, one fixed sequence representation, argmax decisions, and a
failure ledger. If it fails, inspect the data/simulation before adding model
complexity or runtime heuristics.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any, Iterable, Sequence

import torch
from torch.nn.utils.rnn import pad_sequence

from smartcampus.passage.track_sequence import (
    PassageTrackGRU,
    TRACK_STEP_DIM,
    TRACK_STEP_FEATURES,
    TrackSequenceBuffer,
    TrackSequenceObservation,
    parameter_count,
)

from pipeline.validation.experiments.passage_research.crowded_harness import (
    CrowdedWorld,
    crowded_detection_frame_count,
    generate_crowded_detection_stream,
)
from pipeline.validation.experiments.passage_research.physical_harness import (
    Scene,
    World,
    _tracker_args,
    calibrated_observation_stress_v2,
)
from pipeline.validation.experiments.passage_research.synthetic_curriculum import (
    DEFAULT_COUNTS,
    CurriculumCounts,
    CurriculumWorld,
    _truth,
    build_curriculum,
)
from .synthetic import (
    SyntheticCadenceProfile,
    SyntheticPoseProfile,
    assert_runtime_boundary,
    runtime_track_observations,
    camera_pitch_variants,
)
from pipeline.validation.experiments.passage_research.synthetic_training_cache import (
    DEFAULT_CAMERA_GEOMETRY_PROFILE,
    DEFAULT_CAMERA_TIMING_PROFILE,
    DEFAULT_TEMPORAL_PHASE_PROFILE,
    apply_temporal_phase,
    camera_pair_source_skew_ms,
    cameras_for_world,
)


DEFAULT_TRACKER = Path("pipeline/src/smartcampus/person/sfsort.yaml")
DEFAULT_SAMPLE_HZ = 10.0
DEFAULT_HISTORY_SECONDS = 5.0
DEFAULT_EVENT_ASSOCIATION_MS = 3_000.0
DEFAULT_START_OBSERVE_SECONDS = 1.0
DEFAULT_MIN_SEQUENCE_STEPS = 2
DEFAULT_SEED = 917


@dataclass(slots=True)
class TrackSample:
    world_id: str
    sample_id: str
    family: str
    camera_role: str
    local_track_id: int
    actor_id: str
    boundary: str
    label: int
    window_start_ms: float
    decision_timestamp_ms: float
    decision_frame_index: int
    crossing_event_ms: float | None
    crossing_direction: str | None
    features: torch.Tensor


@dataclass(slots=True)
class DatasetBuild:
    samples: list[TrackSample]
    worlds: int
    mixed_actor_tracks: int
    insufficient_observation_tracks: int
    collapsed_identical_boundaries: int
    truth_events: int
    observable_truth_events: int
    unobservable_truth_preview: list[dict[str, Any]]


def _as_crowded_world(item: CurriculumWorld) -> CrowdedWorld:
    world = item.world
    if isinstance(world, CrowdedWorld):
        return world
    if isinstance(world, World):
        return CrowdedWorld(
            world_id=world.world_id,
            split=world.split,
            seed=world.seed,
            pattern="ordinary",  # type: ignore[arg-type]
            actors=(world.actor,),
        )
    raise TypeError(f"unsupported synthetic world type: {type(world)!r}")


def _sequence_observation(row: dict[str, Any]) -> TrackSequenceObservation:
    pose = tuple(
        (float(point[0]), float(point[1]), float(point[2]))
        for point in row["pose_keypoints"]
    )
    return TrackSequenceObservation(
        camera_role=str(row["camera_role"]),  # type: ignore[arg-type]
        timestamp_ms=float(row["timestamp_ms"]),
        bbox=tuple(int(value) for value in row["bbox"]),  # type: ignore[arg-type]
        frame_size=tuple(int(value) for value in row["frame_size"]),  # type: ignore[arg-type]
        detection_confidence=float(row["detection_confidence"]),
        pose_keypoints=pose,
    )


def _destination_role(direction: str) -> str:
    if direction == "entry":
        return "inside"
    if direction == "exit":
        return "outside"
    raise ValueError(f"unsupported passage direction: {direction!r}")


def _source_role(direction: str) -> str:
    if direction == "entry":
        return "outside"
    if direction == "exit":
        return "inside"
    raise ValueError(f"unsupported passage direction: {direction!r}")


def _predicted_direction(*, camera_role: str, boundary: str) -> str:
    if boundary == "start":
        if camera_role == "inside":
            return "entry"
        if camera_role == "outside":
            return "exit"
    elif boundary == "end":
        if camera_role == "inside":
            return "exit"
        if camera_role == "outside":
            return "entry"
    raise ValueError(f"unsupported lifecycle mapping: role={camera_role!r}, boundary={boundary!r}")


def _boundary_event(
    events: Sequence[tuple[str, float]],
    *,
    camera_role: str,
    boundary: str,
    boundary_timestamp_ms: float,
    decision_timestamp_ms: float,
    max_event_distance_ms: float,
) -> tuple[str, float] | None:
    """Associate one truth crossing with one camera-local lifecycle boundary.

    Start-boundary evidence is destination-side emergence and must be causal by
    its decision time. End-boundary evidence is source-side departure and may
    predict a crossing in the short blind gap immediately after disappearance.
    The latter is deliberately reported as predictive evidence, not silently
    treated as an already-completed event.
    """

    candidates: list[tuple[float, str, float]] = []
    for direction, event_ms_raw in events:
        event_ms = float(event_ms_raw)
        if boundary == "start":
            if _destination_role(direction) != camera_role or event_ms > decision_timestamp_ms:
                continue
        elif boundary == "end":
            if _source_role(direction) != camera_role:
                continue
        else:
            raise ValueError(f"unsupported lifecycle boundary: {boundary!r}")
        distance = abs(event_ms - boundary_timestamp_ms)
        if distance <= max_event_distance_ms:
            candidates.append((distance, str(direction), event_ms))
    if not candidates:
        return None
    _distance, direction, event_ms = min(candidates, key=lambda item: item[0])
    return direction, event_ms


def _track_window(
    observations: Sequence[dict[str, Any]],
    *,
    boundary: str,
    sample_hz: float,
    history_seconds: float,
    start_observe_seconds: float,
    min_sequence_steps: int,
) -> tuple[torch.Tensor, float, float, int] | None:
    """Build one bounded start or end window from a camera-local track."""

    ordered = sorted(observations, key=lambda value: float(value["timestamp_ms"]))
    if not ordered:
        return None
    if boundary == "start":
        cutoff_ms = float(ordered[0]["timestamp_ms"]) + start_observe_seconds * 1_000.0
        selected = [row for row in ordered if float(row["timestamp_ms"]) <= cutoff_ms]
    elif boundary == "end":
        selected = ordered
    else:
        raise ValueError(f"unsupported lifecycle boundary: {boundary!r}")
    if not selected:
        return None
    history = TrackSequenceBuffer(
        sample_hz=sample_hz,
        max_history_seconds=history_seconds,
    )
    for row in selected[:-1]:
        history.observe(_sequence_observation(row))
    final_row = selected[-1]
    history.observe(_sequence_observation(final_row), force=True)
    if len(history) < min_sequence_steps:
        return None
    window_start_ms = history.oldest_timestamp_ms
    decision_timestamp_ms = history.latest_timestamp_ms
    if window_start_ms is None or decision_timestamp_ms is None:
        raise RuntimeError("sampled lifecycle history unexpectedly has no timestamps")
    return (
        history.tensor(),
        float(window_start_ms),
        float(decision_timestamp_ms),
        int(final_row["frame_index"]),
    )


def _lifecycle_track_samples(
    observations: Sequence[dict[str, Any]],
    *,
    world_id: str,
    family: str,
    slot_id: str,
    local_track_id: int,
    actor_by_frame: dict[int, str],
    events_by_actor: dict[str, Sequence[tuple[str, float]]],
    sample_hz: float,
    history_seconds: float,
    start_observe_seconds: float,
    event_association_ms: float,
    min_sequence_steps: int,
) -> tuple[list[TrackSample], int]:
    """Create at most one start and one end decision for a local tracker episode."""

    ordered = sorted(observations, key=lambda value: float(value["timestamp_ms"]))
    if not ordered:
        return [], 0
    camera_role = str(ordered[0]["camera_role"])
    track_start_ms = float(ordered[0]["timestamp_ms"])
    track_end_ms = float(ordered[-1]["timestamp_ms"])
    candidates: list[TrackSample] = []
    for boundary in ("start", "end"):
        window = _track_window(
            ordered,
            boundary=boundary,
            sample_hz=sample_hz,
            history_seconds=history_seconds,
            start_observe_seconds=start_observe_seconds,
            min_sequence_steps=min_sequence_steps,
        )
        if window is None:
            continue
        features, window_start_ms, decision_timestamp_ms, frame_index = window
        actor_id = actor_by_frame.get(frame_index)
        if actor_id is None:
            raise RuntimeError("missing synthetic boundary actor label for lifecycle frame")
        boundary_timestamp_ms = track_start_ms if boundary == "start" else track_end_ms
        matched = _boundary_event(
            events_by_actor.get(actor_id, ()),
            camera_role=camera_role,
            boundary=boundary,
            boundary_timestamp_ms=boundary_timestamp_ms,
            decision_timestamp_ms=decision_timestamp_ms,
            max_event_distance_ms=event_association_ms,
        )
        direction = None if matched is None else matched[0]
        event_ms = None if matched is None else matched[1]
        candidates.append(
            TrackSample(
                world_id=world_id,
                sample_id=f"{world_id}:{slot_id}:{local_track_id}:{boundary}",
                family=family,
                camera_role=camera_role,
                local_track_id=local_track_id,
                actor_id=actor_id,
                boundary=boundary,
                label=int(matched is not None),
                window_start_ms=window_start_ms,
                decision_timestamp_ms=decision_timestamp_ms,
                decision_frame_index=frame_index,
                crossing_event_ms=event_ms,
                crossing_direction=direction,
                features=features,
            )
        )

    if len(candidates) == 2:
        first, second = candidates
        same_window = (
            first.features.shape == second.features.shape
            and torch.equal(first.features, second.features)
        )
        if same_window:
            if first.label != second.label:
                return [first if first.label else second], 1
            return [first], 1
    return candidates, 0


def samples_for_world(
    item: CurriculumWorld,
    *,
    tracker_path: Path = DEFAULT_TRACKER,
    sample_hz: float = DEFAULT_SAMPLE_HZ,
    history_seconds: float = DEFAULT_HISTORY_SECONDS,
    event_association_ms: float = DEFAULT_EVENT_ASSOCIATION_MS,
    start_observe_seconds: float = DEFAULT_START_OBSERVE_SECONDS,
    min_sequence_steps: int = DEFAULT_MIN_SEQUENCE_STEPS,
    pose_profile: SyntheticPoseProfile | None = None,
    cadence_profile: SyntheticCadenceProfile | None = None,
    camera_pitch_sensitivity: bool = False,
) -> tuple[list[TrackSample], int, int, int]:
    """Build bounded lifecycle camera-local samples plus exclusion counts."""

    prepared = apply_temporal_phase(item, profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE)
    world = _as_crowded_world(prepared)
    cameras = cameras_for_world(
        world_seed=world.seed,
        profile_name=DEFAULT_CAMERA_GEOMETRY_PROFILE,
    )
    if camera_pitch_sensitivity:
        cameras = camera_pitch_variants(cameras, world_seed=world.seed)
    fps = 30.0
    pair_skew = camera_pair_source_skew_ms(
        world_seed=world.seed,
        frame_count=crowded_detection_frame_count(world, fps=fps),
        fps=fps,
        profile_name=DEFAULT_CAMERA_TIMING_PROFILE,
    )
    stream = generate_crowded_detection_stream(
        world,
        cameras=dict(cameras),
        scene=Scene(),
        fps=fps,
        stress_profile=calibrated_observation_stress_v2(),
        pair_source_skew_ms=pair_skew,
    )
    observations, labels = runtime_track_observations(
        world,
        stream,
        cameras=cameras,
        tracker_args=_tracker_args(tracker_path),
        scene=Scene(),
        pose_profile=pose_profile,
        cadence_profile=cadence_profile,
    )
    assert_runtime_boundary(observations)
    if len(observations) != len(labels):
        raise RuntimeError("runtime observations and synthetic labels are not aligned")

    grouped_observations: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    grouped_actor_ids: dict[tuple[str, int], list[str]] = defaultdict(list)
    for observation, label in zip(observations, labels, strict=True):
        observation_key = (
            str(observation["slot_id"]),
            int(observation["local_track_id"]),
            int(observation["frame_index"]),
        )
        label_key = (
            str(label["slot_id"]),
            int(label["local_track_id"]),
            int(label["frame_index"]),
        )
        if observation_key != label_key:
            raise RuntimeError("runtime/label tracker observation alignment changed")
        key = (observation_key[0], observation_key[1])
        grouped_observations[key].append(observation)
        grouped_actor_ids[key].append(str(label["actor_id"]))

    truth_by_actor: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for event in _truth(prepared.world):
        truth_by_actor[str(event.actor_id)].append(
            (str(event.direction), float(event.timestamp_ms))
        )

    output: list[TrackSample] = []
    mixed_actor_tracks = 0
    insufficient_observation_tracks = 0
    collapsed_identical_boundaries = 0
    for (slot_id, local_track_id), track_observations in sorted(grouped_observations.items()):
        actor_counts = Counter(grouped_actor_ids[(slot_id, local_track_id)])
        if len(actor_counts) > 1:
            mixed_actor_tracks += 1
        actor_by_frame = {
            int(observation["frame_index"]): actor_id
            for observation, actor_id in zip(
                grouped_observations[(slot_id, local_track_id)],
                grouped_actor_ids[(slot_id, local_track_id)],
                strict=True,
            )
        }
        lifecycle, conflicts = _lifecycle_track_samples(
            track_observations,
            world_id=world.world_id,
            family=item.family,
            slot_id=slot_id,
            local_track_id=local_track_id,
            actor_by_frame=actor_by_frame,
            events_by_actor=truth_by_actor,
            sample_hz=sample_hz,
            history_seconds=history_seconds,
            start_observe_seconds=start_observe_seconds,
            event_association_ms=event_association_ms,
            min_sequence_steps=min_sequence_steps,
        )
        collapsed_identical_boundaries += conflicts
        if not lifecycle:
            insufficient_observation_tracks += 1
            continue
        output.extend(lifecycle)
    return output, mixed_actor_tracks, insufficient_observation_tracks, collapsed_identical_boundaries


def build_dataset(
    *,
    split: str,
    counts: CurriculumCounts,
    base_seed: int,
    tracker_path: Path = DEFAULT_TRACKER,
    camera_pitch_sensitivity: bool = False,
) -> DatasetBuild:
    items = build_curriculum(split=split, counts=counts, base_seed=base_seed)
    samples: list[TrackSample] = []
    mixed_actor_tracks = 0
    insufficient_observation_tracks = 0
    collapsed_identical_boundaries = 0
    truth_event_rows: dict[tuple[str, str, str, float], dict[str, Any]] = {}
    for item in items:
        prepared = apply_temporal_phase(item, profile_name=DEFAULT_TEMPORAL_PHASE_PROFILE)
        for event in _truth(prepared.world):
            key = (
                str(prepared.world.world_id),
                str(event.actor_id),
                str(event.direction),
                round(float(event.timestamp_ms), 6),
            )
            truth_event_rows[key] = {
                "world_id": str(prepared.world.world_id),
                "family": item.family,
                "actor_id": str(event.actor_id),
                "direction": str(event.direction),
                "timestamp_ms": float(event.timestamp_ms),
            }
        world_samples, mixed, insufficient, conflicts = samples_for_world(
            item,
            tracker_path=tracker_path,
            camera_pitch_sensitivity=camera_pitch_sensitivity,
        )
        samples.extend(world_samples)
        mixed_actor_tracks += mixed
        insufficient_observation_tracks += insufficient
        collapsed_identical_boundaries += conflicts
    observable_event_keys = {
        (
            sample.world_id,
            sample.actor_id,
            str(sample.crossing_direction),
            round(float(sample.crossing_event_ms), 6),
        )
        for sample in samples
        if sample.crossing_event_ms is not None
    }
    unobservable_truth_preview = [
        truth_event_rows[key]
        for key in sorted(truth_event_rows)
        if key not in observable_event_keys
    ][:30]
    return DatasetBuild(
        samples=samples,
        worlds=len(items),
        mixed_actor_tracks=mixed_actor_tracks,
        insufficient_observation_tracks=insufficient_observation_tracks,
        collapsed_identical_boundaries=collapsed_identical_boundaries,
        truth_events=len(truth_event_rows),
        observable_truth_events=len(observable_event_keys),
        unobservable_truth_preview=unobservable_truth_preview,
    )


def _batches(
    samples: Sequence[TrackSample],
    *,
    batch_size: int,
    shuffle_seed: int | None,
) -> Iterable[list[TrackSample]]:
    indices = list(range(len(samples)))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        yield [samples[index] for index in indices[start : start + batch_size]]


def _collate(
    batch: Sequence[TrackSample],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sequences = [sample.features for sample in batch]
    lengths = torch.tensor([sequence.shape[0] for sequence in sequences], dtype=torch.long)
    padded = pad_sequence(sequences, batch_first=True).to(device)
    labels = torch.tensor([sample.label for sample in batch], dtype=torch.long, device=device)
    return padded, lengths, labels


def _sample_metrics(
    model: PassageTrackGRU,
    samples: Sequence[TrackSample],
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, Any], list[tuple[TrackSample, int]]]:
    model.eval()
    tp = fp = tn = fn = 0
    failures: list[dict[str, Any]] = []
    family_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    )
    boundary_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    )
    predicted_rows: list[tuple[TrackSample, int]] = []
    with torch.inference_mode():
        for batch in _batches(samples, batch_size=batch_size, shuffle_seed=None):
            padded, lengths, labels = _collate(batch, device=device)
            predictions = torch.argmax(model(padded, lengths), dim=-1).cpu().tolist()
            truth = labels.cpu().tolist()
            for sample, predicted, expected in zip(batch, predictions, truth, strict=True):
                predicted_rows.append((sample, int(predicted)))
                key = (
                    "tp" if expected == 1 and predicted == 1 else
                    "fp" if expected == 0 and predicted == 1 else
                    "fn" if expected == 1 and predicted == 0 else
                    "tn"
                )
                if key == "tp":
                    tp += 1
                elif key == "fp":
                    fp += 1
                elif key == "fn":
                    fn += 1
                else:
                    tn += 1
                family_counts[sample.family][key] += 1
                boundary_counts[sample.boundary][key] += 1
                if predicted != expected and len(failures) < 20:
                    failures.append(
                        {
                            "sample_id": sample.sample_id,
                            "family": sample.family,
                            "camera_role": sample.camera_role,
                            "boundary": sample.boundary,
                            "local_track_id": sample.local_track_id,
                            "label": PassageTrackGRU.CLASS_NAMES[expected],
                            "prediction": PassageTrackGRU.CLASS_NAMES[predicted],
                            "sequence_steps": int(sample.features.shape[0]),
                            "window_start_ms": sample.window_start_ms,
                            "decision_timestamp_ms": sample.decision_timestamp_ms,
                            "decision_frame_index": sample.decision_frame_index,
                            "crossing_event_ms": sample.crossing_event_ms,
                            "event_age_ms": (
                                None
                                if sample.crossing_event_ms is None
                                else sample.decision_timestamp_ms - sample.crossing_event_ms
                            ),
                        }
                    )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(1, tp + fp + tn + fn)
    return {
        "samples": tp + fp + tn + fn,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "by_family": {family: dict(counts) for family, counts in sorted(family_counts.items())},
        "by_boundary": {
            boundary: dict(counts) for boundary, counts in sorted(boundary_counts.items())
        },
        "failure_preview": failures,
    }, predicted_rows


def _event_key(sample: TrackSample) -> tuple[str, str, str, float] | None:
    if sample.crossing_event_ms is None or sample.crossing_direction is None:
        return None
    return (
        sample.world_id,
        sample.actor_id,
        sample.crossing_direction,
        round(float(sample.crossing_event_ms), 6),
    )


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = int(round((len(ordered) - 1) * fraction))
    return ordered[max(0, min(index, len(ordered) - 1))]


def _event_metrics(predicted_rows: Sequence[tuple[TrackSample, int]]) -> dict[str, Any]:
    """Score whether any lifecycle decision detects each observable truth event.

    A true crossing may have both source-end and destination-start evidence.
    Multiple correct positive boundary decisions for the same truth event are
    reported as duplicate evidence rather than counted as extra physical
    events. Runtime deduplication remains a separate deterministic concern.
    """

    truth_events: dict[tuple[str, str, str, float], TrackSample] = {}
    for sample, predicted in predicted_rows:
        key = _event_key(sample)
        if key is not None:
            truth_events.setdefault(key, sample)

    matched_truth: set[tuple[str, str, str, float]] = set()
    false_events = 0
    true_events = 0
    duplicate_true_evidence = 0
    latencies_ms: list[float] = []
    failures: list[dict[str, Any]] = []
    family_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0}
    )

    for sample, predicted in predicted_rows:
        if predicted != 1:
            continue
        key = _event_key(sample)
        if key is not None:
            if key in matched_truth:
                duplicate_true_evidence += 1
                continue
            matched_truth.add(key)
            true_events += 1
            family_counts[sample.family]["tp"] += 1
            latencies_ms.append(sample.decision_timestamp_ms - float(sample.crossing_event_ms))
            continue
        false_events += 1
        family_counts[sample.family]["fp"] += 1
        if len(failures) < 30:
            failures.append(
                {
                    "kind": "false_boundary_event",
                    "world_id": sample.world_id,
                    "family": sample.family,
                    "camera_role": sample.camera_role,
                    "boundary": sample.boundary,
                    "direction": _predicted_direction(
                        camera_role=sample.camera_role,
                        boundary=sample.boundary,
                    ),
                    "local_track_id": sample.local_track_id,
                    "decision_timestamp_ms": sample.decision_timestamp_ms,
                    "sequence_steps": int(sample.features.shape[0]),
                }
            )

    for key, representative in truth_events.items():
        if key in matched_truth:
            continue
        family_counts[representative.family]["fn"] += 1
        if len(failures) < 30:
            failures.append(
                {
                    "kind": "missed_observable_event",
                    "world_id": representative.world_id,
                    "family": representative.family,
                    "camera_role": representative.camera_role,
                    "boundary": representative.boundary,
                    "direction": representative.crossing_direction,
                    "crossing_event_ms": representative.crossing_event_ms,
                }
            )

    false_negatives = len(truth_events) - len(matched_truth)
    precision = true_events / (true_events + false_events) if true_events + false_events else 0.0
    recall = true_events / len(truth_events) if truth_events else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "observable_truth_events": len(truth_events),
        "predicted_events": true_events + false_events,
        "duplicate_true_boundary_evidence": duplicate_true_evidence,
        "confusion": {"tp": true_events, "fp": false_events, "fn": false_negatives},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "latency_ms": {
            "p50": _quantile(latencies_ms, 0.50),
            "p95": _quantile(latencies_ms, 0.95),
            "min": min(latencies_ms) if latencies_ms else None,
            "max": max(latencies_ms) if latencies_ms else None,
            "early_predictions": sum(value < 0.0 for value in latencies_ms),
        },
        "by_family": {family: dict(counts) for family, counts in sorted(family_counts.items())},
        "failure_preview": failures,
    }


def train_model(
    train_samples: Sequence[TrackSample],
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> PassageTrackGRU:
    if not train_samples:
        raise ValueError("training dataset is empty")
    torch.manual_seed(seed)
    model = PassageTrackGRU(hidden_size=32).to(device)
    label_counts = Counter(sample.label for sample in train_samples)
    if set(label_counts) != {0, 1}:
        raise RuntimeError(f"training requires both classes, got {dict(label_counts)}")
    total = float(len(train_samples))
    class_weights = torch.tensor(
        [total / (2.0 * label_counts[index]) for index in range(2)],
        dtype=torch.float32,
        device=device,
    )
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    for epoch in range(epochs):
        model.train()
        for batch in _batches(
            train_samples,
            batch_size=batch_size,
            shuffle_seed=seed + epoch,
        ):
            padded, lengths, labels = _collate(batch, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(padded, lengths), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
    return model


def run_experiment(
    *,
    scale: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device_name: str,
    camera_pitch_sensitivity: bool,
) -> tuple[PassageTrackGRU, dict[str, Any]]:
    counts = DEFAULT_COUNTS.scaled(scale)
    train = build_dataset(
        split="track-sequence-train",
        counts=counts,
        base_seed=20260916,
        camera_pitch_sensitivity=camera_pitch_sensitivity,
    )
    evaluation = build_dataset(
        split="track-sequence-eval",
        counts=counts,
        base_seed=20260917,
        camera_pitch_sensitivity=camera_pitch_sensitivity,
    )
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    model = train_model(
        train.samples,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
    )
    sample_metrics, predicted_rows = _sample_metrics(
        model,
        evaluation.samples,
        device=device,
        batch_size=batch_size,
    )
    event_metrics = _event_metrics(predicted_rows)
    report = {
        "schema_version": 4,
        "mode": "simple_per_track_bbox_pose_gru",
        "model": {
            "hidden_size": model.hidden_size,
            "parameters": parameter_count(model),
            "input_dim": TRACK_STEP_DIM,
            "classes": list(PassageTrackGRU.CLASS_NAMES),
        },
        "features": list(TRACK_STEP_FEATURES),
        "sequence": {
            "sample_hz": DEFAULT_SAMPLE_HZ,
            "max_history_seconds": DEFAULT_HISTORY_SECONDS,
            "start_observe_seconds": DEFAULT_START_OBSERVE_SECONDS,
            "minimum_steps": DEFAULT_MIN_SEQUENCE_STEPS,
            "cadence_profile": SyntheticCadenceProfile().name,
            "cadence_note": (
                "bounded pre-SFSORT camera-update gaps stress tracker continuity and preserve real timing without stitching tracker IDs"
            ),
        },
        "camera_geometry": {
            "pitch_sensitivity_enabled": camera_pitch_sensitivity,
            "note": (
                "uncalibrated broad pitch sensitivity is opt-in and is not part of the default training distribution"
            ),
        },
        "label_rule": {
            "description": (
                "at most one bounded start window and one bounded end window per camera-local tracker episode; "
                "start labels destination emergence and end labels source departure near boundary-frame actor truth"
            ),
            "event_association_ms": DEFAULT_EVENT_ASSOCIATION_MS,
            "direction_mapping": {
                "start_inside": "entry",
                "start_outside": "exit",
                "end_inside": "exit",
                "end_outside": "entry",
            },
            "source_end_may_predict_blind_gap_crossing": True,
            "mixed_actor_tracks": (
                "retained as contaminated numeric history; synthetic actor truth is used only at the decision frame"
            ),
            "identical_start_end_windows": "collapsed to one sample and counted",
        },
        "training": {
            "scale": scale,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "device": str(device),
            "train_worlds": train.worlds,
            "train_samples": len(train.samples),
            "train_label_counts": dict(Counter(sample.label for sample in train.samples)),
            "train_mixed_actor_tracks_observed": train.mixed_actor_tracks,
            "train_insufficient_observation_tracks": train.insufficient_observation_tracks,
            "train_identical_boundaries_collapsed": train.collapsed_identical_boundaries,
        },
        "evaluation_dataset": {
            "worlds": evaluation.worlds,
            "samples": len(evaluation.samples),
            "label_counts": dict(Counter(sample.label for sample in evaluation.samples)),
            "mixed_actor_tracks_observed": evaluation.mixed_actor_tracks,
            "insufficient_observation_tracks": evaluation.insufficient_observation_tracks,
            "identical_boundaries_collapsed": evaluation.collapsed_identical_boundaries,
            "truth_events": evaluation.truth_events,
            "observable_truth_events": evaluation.observable_truth_events,
            "observation_ceiling_recall": (
                evaluation.observable_truth_events / evaluation.truth_events
                if evaluation.truth_events
                else 0.0
            ),
            "unobservable_truth_preview": evaluation.unobservable_truth_preview,
        },
        "evaluation": {
            "event": event_metrics,
            "lifecycle_sample": sample_metrics,
        },
        "notes": [
            "This is a development baseline, not production qualification.",
            "Argmax is the only decision rule; no confidence-threshold search is performed.",
            "PassageNet is evaluated at track lifecycle boundaries in this baseline, not continuously on every prefix.",
            "There is no semantic minimum sequence duration; minimum_steps=2 is only the observability floor for motion.",
            "The 5 s history and 1 s start horizon are development bounds, not tuned product thresholds.",
            "Source-end positives can precede physical crossing in the camera blind gap; signed latency is reported explicitly.",
            "Pose noise defaults are a provisional robustness envelope until real pose telemetry is fitted.",
        ],
    }
    return model, report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage train", description=__doc__,
    )
    parser.add_argument("--scale", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--pitch-sensitivity",
        action="store_true",
        help="opt into broad uncalibrated camera-pitch sensitivity; not used by default",
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args(argv)

    model, report = run_experiment(
        scale=args.scale,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device_name=args.device,
        camera_pitch_sensitivity=args.pitch_sensitivity,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    if args.model is not None:
        args.model.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema_version": 1,
                "mode": report["mode"],
                "input_dim": TRACK_STEP_DIM,
                "hidden_size": model.hidden_size,
                "classes": list(PassageTrackGRU.CLASS_NAMES),
                "features": list(TRACK_STEP_FEATURES),
                "state_dict": model.cpu().state_dict(),
            },
            args.model,
        )


if __name__ == "__main__":
    main()
