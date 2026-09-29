"""Synthetic-only training for the continuous joint scene crossing model."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from smartcampus.passage.scene_crossing import (
    BASE_PERSON_DIM,
    CAMERA_META_DIM,
    CAMERA_ROLES,
    CHECKPOINT_VERSION,
    DECODER_POLICY,
    DECISION_DELAY_MS,
    DIRECTIONS,
    EVENT_LANES,
    MAX_CAMERA_AGE_MS,
    MAX_PEOPLE,
    MAX_TRACK_STATES_PER_SLOT,
    MOTION_DIM,
    MOTION_HORIZONS_MS,
    MOTION_HISTORY_MAX_STATES,
    MOTION_MAX_GAP_MS,
    EVENT_LANE_REUSE_MS,
    OUTPUT_CONTRACT,
    PEAK_REFRACTORY_MS,
    PERSON_EMBED_DIM,
    PERSON_DIM,
    PERSON_POOLING,
    PERSON_SET_SLOTS,
    SAMPLE_HZ,
    SAMPLE_POLICY,
    TEMPORAL_NORMALIZATION,
    SceneCrossingDecoder,
    SceneCrossingFeatureStream,
    SceneCrossingModel,
)
from smartcampus.passage.settlement import SettledEvent

from .curriculum import DEFAULT_COUNTS, CurriculumCounts, build_curriculum
from .runtime_replay import replay_runtime_tape
from .synthetic_runtime_evaluation import _truth_events
from .train import (
    DEFAULT_EVENT_ASSOCIATION_MS,
    TruthEvent,
    _score_settled_events,
    samples_for_world,
)

EVENT_FOCAL_GAMMA = 2.0
EVENT_HEATMAP_NEGATIVE_BETA = 4.0
EVENT_HEATMAP_SIGMA_MS = 75.0
EVENT_HEATMAP_RADIUS_MS = 225.0
HARD_NEGATIVE_SEQUENCE_WEIGHT = 2.0
EXAMPLE_CACHE_SCHEMA_VERSION = 6
_REPO_ROOT = Path(__file__).resolve().parents[5]
_TRAIN_SOURCE_PATH = "pipeline/src/smartcampus/passage/training/train.py"
_EXAMPLE_CACHE_SOURCE_PATHS = (
    "pipeline/src/smartcampus/passage/training/crowded_worlds.py",
    "pipeline/src/smartcampus/passage/training/curriculum.py",
    "pipeline/src/smartcampus/passage/training/geometry.py",
    "pipeline/src/smartcampus/passage/training/motion.py",
    "pipeline/src/smartcampus/passage/training/physical_worlds.py",
    "pipeline/src/smartcampus/passage/training/runtime_replay.py",
    "pipeline/src/smartcampus/passage/training/runtime_tape.py",
    "pipeline/src/smartcampus/passage/training/synthetic.py",
    "pipeline/src/smartcampus/passage/training/timing.py",
    "pipeline/src/smartcampus/passage/training/worlds.py",
    "pipeline/src/smartcampus/passage/scene_boundary.py",
    "pipeline/src/smartcampus/person/sfsort_adapter.py",
    "pipeline/src/smartcampus/person/vendor/sfsort.py",
)


@dataclass(frozen=True, slots=True)
class SceneCrossingExample:
    world_id: str
    family: str
    timestamps_ms: torch.Tensor
    people: torch.Tensor
    people_mask: torch.Tensor
    camera_meta: torch.Tensor
    event_labels: torch.Tensor
    truth_events: tuple[TruthEvent, ...]
    observable_event_keys: frozenset[tuple[str, str, str, float]]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _train_generation_contract_sha256() -> str:
    """Hash only the train.py source that can affect scene feature generation.

    Scene-crossing examples call ``samples_for_world`` directly. Event scoring,
    reporting, calibration, and CLI code below ``build_dataset`` cannot change
    the cached observation tensors, so those edits should not invalidate
    multi-gigabyte feature caches.
    """

    source = (_REPO_ROOT / _TRAIN_SOURCE_PATH).read_text(encoding="utf-8")
    marker = "\ndef build_dataset("
    prefix, separator, _rest = source.partition(marker)
    if not separator:
        raise RuntimeError("could not locate train.py scene-generation cache boundary")
    return hashlib.sha256(prefix.encode()).hexdigest()


def _example_cache_binding(
    *,
    split: str,
    counts: CurriculumCounts,
    seed: int,
) -> dict[str, Any]:
    local_contract = inspect.getsource(SceneCrossingFeatureStream)
    return {
        "schema_version": EXAMPLE_CACHE_SCHEMA_VERSION,
        "split": str(split),
        "counts": asdict(counts),
        "seed": int(seed),
        "data_policy": "synthetic_only",
        "sample_hz": SAMPLE_HZ,
        "sample_policy": SAMPLE_POLICY,
        "person_dim": PERSON_DIM,
        "local_contract_sha256": hashlib.sha256(local_contract.encode()).hexdigest(),
        "train_generation_contract_sha256": _train_generation_contract_sha256(),
        "source_sha256": {
            relative: _sha256_file(_REPO_ROOT / relative)
            for relative in _EXAMPLE_CACHE_SOURCE_PATHS
        },
    }


def _example_cache_path(binding: Mapping[str, Any]) -> Path:
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    return _REPO_ROOT / "output" / "passage" / "scene-crossing-datasets" / f"{key}.pt"


def _example_to_cache(example: SceneCrossingExample) -> dict[str, Any]:
    return {
        "world_id": example.world_id,
        "family": example.family,
        "timestamps_ms": example.timestamps_ms,
        "people": example.people,
        "people_mask": example.people_mask,
        "camera_meta": example.camera_meta,
        "truth_events": [
            (
                event.world_id,
                event.family,
                event.actor_id,
                event.direction,
                float(event.timestamp_ms),
            )
            for event in example.truth_events
        ],
        "observable_event_keys": [tuple(key) for key in example.observable_event_keys],
    }


def _example_from_cache(row: Mapping[str, Any]) -> SceneCrossingExample:
    truth_events = tuple(TruthEvent(*values) for values in row["truth_events"])
    return SceneCrossingExample(
        world_id=str(row["world_id"]),
        family=str(row["family"]),
        timestamps_ms=row["timestamps_ms"],
        people=row["people"],
        people_mask=row["people_mask"],
        camera_meta=row["camera_meta"],
        event_labels=_event_targets_for(row["timestamps_ms"], truth_events),
        truth_events=truth_events,
        observable_event_keys=frozenset(tuple(key) for key in row["observable_event_keys"]),
    )


class _FeatureCollector:
    """Replay target that exposes the exact production joint feature clock."""

    settle_ms = 0.0

    def __init__(self) -> None:
        self.features = SceneCrossingFeatureStream()
        self.frames = []

    def observe_stream(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_index: int,
        frame_size: tuple[int, int],
        person_tracks,
        tracker_lifecycle: Mapping[str, Any],
    ) -> None:
        del frame_index
        self.features.observe_stream(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            frame_size=frame_size,
            person_tracks=person_tracks,
            tracker_lifecycle=tracker_lifecycle,
        )

    def advance(self, timestamp_ms: float) -> None:
        frame = self.features.advance(timestamp_ms)
        if frame is not None:
            self.frames.append(frame)

    def snapshot(self) -> dict[str, Any]:
        return {"events": []}


def _event_targets_for(
    timestamps_ms: torch.Tensor,
    truth_events: Sequence[TruthEvent],
) -> torch.Tensor:
    """Render event centers as narrow temporal heatmaps on reusable lanes."""

    labels = torch.zeros(
        (len(timestamps_ms), len(DIRECTIONS), len(EVENT_LANES)),
        dtype=torch.float32,
    )
    timestamps = [float(value) for value in timestamps_ms.tolist()]
    for direction_index, direction in enumerate(DIRECTIONS):
        direction_truth = sorted(
            (truth for truth in truth_events if str(truth.direction) == direction),
            key=lambda truth: float(truth.timestamp_ms),
        )
        last_target_ms = [-float("inf")] * len(EVENT_LANES)
        for truth in direction_truth:
            truth_ms = float(truth.timestamp_ms)
            target_ms = truth_ms + DECISION_DELAY_MS
            index = next(
                (
                    i
                    for i, timestamp in enumerate(timestamps)
                    if timestamp >= target_ms - 1e-9
                ),
                None,
            )
            if index is None:
                continue
            reusable = [
                lane_index
                for lane_index, last_ms in enumerate(last_target_ms)
                if target_ms - last_ms >= EVENT_LANE_REUSE_MS - 1e-9
            ]
            if reusable:
                lane_index = reusable[0]
            else:
                lane_index = min(
                    range(len(EVENT_LANES)),
                    key=lambda candidate: last_target_ms[candidate],
                )
            center_ms = timestamps[index]
            for heatmap_index, timestamp in enumerate(timestamps):
                distance_ms = abs(timestamp - center_ms)
                if distance_ms > EVENT_HEATMAP_RADIUS_MS + 1e-9:
                    continue
                value = math.exp(-0.5 * (distance_ms / EVENT_HEATMAP_SIGMA_MS) ** 2)
                labels[heatmap_index, direction_index, lane_index] = max(
                    float(labels[heatmap_index, direction_index, lane_index].item()),
                    float(value),
                )
            labels[index, direction_index, lane_index] = 1.0
            last_target_ms[lane_index] = target_ms
    return labels


def _labels_for(
    timestamps_ms: torch.Tensor,
    truth_events: Sequence[TruthEvent],
) -> torch.Tensor:
    return _event_targets_for(timestamps_ms, truth_events)


def _example_for_item(item) -> SceneCrossingExample:
    build = samples_for_world(item, start_observe_seconds=1.0)
    if build.tape is None:
        raise RuntimeError("scene crossing training world did not retain runtime tape")
    collector = _FeatureCollector()
    replay_runtime_tape(collector, build.tape, flush_ms=0.0)
    if not collector.frames:
        raise RuntimeError("scene crossing feature clock emitted no frames")
    timestamps = torch.tensor(
        [float(frame.timestamp_ms) for frame in collector.frames], dtype=torch.float64
    )
    people = torch.stack([frame.people for frame in collector.frames])
    people_mask = torch.stack([frame.people_mask for frame in collector.frames])
    camera_meta = torch.stack([frame.camera_meta for frame in collector.frames])
    truth = _truth_events(item)
    event_labels = _event_targets_for(timestamps, truth)
    return SceneCrossingExample(
        world_id=str(item.world.world_id),
        family=str(item.family),
        timestamps_ms=timestamps,
        people=people,
        people_mask=people_mask,
        camera_meta=camera_meta,
        event_labels=event_labels,
        truth_events=truth,
        observable_event_keys=frozenset(build.observable_event_keys),
    )


def build_examples(
    *,
    split: str,
    scale: float,
    seed: int,
    multi_crossing: int,
    continuous_stream: int,
    local_multiplicity: int,
    handoff_robustness: int,
    dataset_workers: int,
) -> list[SceneCrossingExample]:
    counts: CurriculumCounts = DEFAULT_COUNTS.scaled(scale)
    if multi_crossing:
        counts = replace(counts, multi_crossing=int(multi_crossing))
    if continuous_stream:
        counts = replace(counts, continuous_stream=int(continuous_stream))
    if local_multiplicity:
        counts = replace(counts, local_multiplicity=int(local_multiplicity))
    if handoff_robustness:
        counts = replace(counts, handoff_robustness=int(handoff_robustness))
    if dataset_workers < 1:
        raise ValueError("dataset_workers must be positive")
    started = time.perf_counter()
    binding = _example_cache_binding(split=split, counts=counts, seed=seed)
    cache_path = _example_cache_path(binding)
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if isinstance(payload, Mapping) and payload.get("binding") == binding:
            rows = payload.get("examples")
            if isinstance(rows, Sequence):
                examples = [_example_from_cache(row) for row in rows]
                print(
                    json.dumps(
                        {
                            "phase": "build_cache_hit",
                            "split": split,
                            "worlds": len(examples),
                            "seconds": round(time.perf_counter() - started, 3),
                            "cache": str(cache_path),
                        }
                    ),
                    flush=True,
                )
                return examples
    items = build_curriculum(split=split, counts=counts, base_seed=seed)
    if dataset_workers > 1 and len(items) > 1:
        with ProcessPoolExecutor(max_workers=dataset_workers) as executor:
            examples = list(executor.map(_example_for_item, items, chunksize=1))
    else:
        examples = [_example_for_item(item) for item in items]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "binding": binding,
            "examples": [_example_to_cache(example) for example in examples],
        },
        cache_path,
    )
    print(
        json.dumps(
            {
                "phase": "build",
                "split": split,
                "worlds": len(examples),
                "seconds": round(time.perf_counter() - started, 3),
                "cache": str(cache_path),
            }
        ),
        flush=True,
    )
    return examples


class _SequenceDataset(Dataset):
    def __init__(self, examples: Sequence[SceneCrossingExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> SceneCrossingExample:
        return self.examples[index]


def _collate(batch: Sequence[SceneCrossingExample]):
    max_steps = max(len(example.timestamps_ms) for example in batch)
    batch_size = len(batch)
    people = torch.zeros(
        (batch_size, max_steps, len(CAMERA_ROLES), MAX_PEOPLE, PERSON_DIM),
        dtype=torch.float32,
    )
    people_mask = torch.zeros(
        (batch_size, max_steps, len(CAMERA_ROLES), MAX_PEOPLE), dtype=torch.bool
    )
    camera_meta = torch.zeros(
        (batch_size, max_steps, len(CAMERA_ROLES), CAMERA_META_DIM), dtype=torch.float32
    )
    event_labels = torch.zeros(
        (batch_size, max_steps, len(DIRECTIONS), len(EVENT_LANES)),
        dtype=torch.float32,
    )
    valid = torch.zeros((batch_size, max_steps), dtype=torch.bool)
    train_weights = torch.ones((batch_size, max_steps), dtype=torch.float32)
    for batch_index, example in enumerate(batch):
        length = len(example.timestamps_ms)
        people[batch_index, :length] = example.people
        people_mask[batch_index, :length] = example.people_mask
        camera_meta[batch_index, :length] = example.camera_meta
        event_labels[batch_index, :length] = example.event_labels
        valid[batch_index, :length] = True
        if not example.truth_events:
            train_weights[batch_index, :length] = HARD_NEGATIVE_SEQUENCE_WEIGHT
    return (
        people,
        people_mask,
        camera_meta,
        event_labels,
        valid,
        train_weights,
    )


def _event_positive_weights(
    examples: Sequence[SceneCrossingExample],
) -> torch.Tensor:
    positives = torch.ones(
        (len(DIRECTIONS), len(EVENT_LANES)), dtype=torch.float64
    )
    total_ticks = 2.0
    for example in examples:
        positives += example.event_labels.sum(dim=0, dtype=torch.float64)
        total_ticks += float(len(example.event_labels))
    negatives = torch.full_like(positives, total_ticks) - positives
    return torch.sqrt(negatives / positives).clamp(min=1.0, max=18.0).to(torch.float32)


def _event_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    positive_weights: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """CenterNet-style temporal heatmap focal loss for event centers."""

    probabilities = torch.sigmoid(logits)
    positive = targets >= 1.0 - 1e-6
    negative = ~positive
    positive_loss = -(
        torch.nn.functional.logsigmoid(logits)
        * (1.0 - probabilities).pow(EVENT_FOCAL_GAMMA)
        * positive.to(logits.dtype)
        * positive_weights
    )
    negative_loss = -(
        torch.nn.functional.logsigmoid(-logits)
        * probabilities.pow(EVENT_FOCAL_GAMMA)
        * (1.0 - targets).pow(EVENT_HEATMAP_NEGATIVE_BETA)
        * negative.to(logits.dtype)
    )
    loss = positive_loss + negative_loss
    if sample_weights is not None:
        loss = loss * sample_weights
    return loss.mean()


@torch.inference_mode()
def _dataset_focal_loss(
    model: SceneCrossingModel,
    examples: Sequence[SceneCrossingExample],
    *,
    positive_weights: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    loader = DataLoader(
        _SequenceDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate,
    )
    loss_sum = 0.0
    valid_sum = 0
    for people, people_mask, camera_meta, event_labels, valid, _train_weights in loader:
        event_logits = model(
            people.to(device),
            people_mask.to(device),
            camera_meta.to(device),
        )
        event_labels = event_labels.to(device)
        valid = valid.to(device)
        focal_loss = _event_focal_loss(
            event_logits[valid],
            event_labels[valid],
            positive_weights=positive_weights,
        )
        count = int(valid.sum().item())
        loss_sum += float(focal_loss.item()) * count
        valid_sum += count
    return loss_sum / max(1, valid_sum)


def train_model(
    examples: Sequence[SceneCrossingExample],
    dev_examples: Sequence[SceneCrossingExample],
    *,
    model_seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> tuple[SceneCrossingModel, int, float, list[dict[str, float | int]]]:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(model_seed)
    random.seed(model_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(model_seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    model = SceneCrossingModel().to(device)
    positive_weights = _event_positive_weights(examples).to(device)
    loader = DataLoader(
        _SequenceDataset(examples),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate,
        generator=torch.Generator().manual_seed(model_seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    print(
        json.dumps(
            {
                "phase": "train_setup",
                "examples": len(examples),
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "positive_weights": positive_weights.cpu().tolist(),
                "model_seed": model_seed,
            }
        ),
        flush=True,
    )
    best_epoch = 0
    best_dev_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epoch_metrics: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        valid_sum = 0
        for (
            people,
            people_mask,
            camera_meta,
            event_labels,
            valid,
            train_weights,
        ) in loader:
            event_logits = model(
                people.to(device),
                people_mask.to(device),
                camera_meta.to(device),
            )
            event_labels = event_labels.to(device)
            valid = valid.to(device)
            train_weights = train_weights.to(device)
            loss = _event_focal_loss(
                event_logits[valid],
                event_labels[valid],
                positive_weights=positive_weights,
                sample_weights=train_weights[valid, None, None],
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            count = int(valid.sum().item())
            loss_sum += float(loss.item()) * count
            valid_sum += count
        train_loss = loss_sum / max(1, valid_sum)
        dev_loss = _dataset_focal_loss(
            model,
            dev_examples,
            positive_weights=positive_weights,
            batch_size=batch_size,
            device=device,
        )
        epoch_row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_loss": dev_loss,
        }
        epoch_metrics.append(epoch_row)
        if dev_loss < best_dev_loss - 1e-12:
            best_epoch = epoch
            best_dev_loss = dev_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        print(
            json.dumps(
                {
                    "phase": "train",
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "dev_loss": dev_loss,
                    "best_epoch": best_epoch,
                    "best_dev_loss": best_dev_loss,
                }
            ),
            flush=True,
        )
    if best_state is None:
        raise RuntimeError("scene crossing training did not select an epoch")
    model.load_state_dict(best_state)
    return model.eval(), best_epoch, best_dev_loss, epoch_metrics


@torch.inference_mode()
def _logits_for_examples(
    model: SceneCrossingModel,
    examples: Sequence[SceneCrossingExample],
    *,
    device: torch.device,
) -> list[torch.Tensor]:
    model.eval()
    output: list[torch.Tensor] = []
    for example in examples:
        event_logits = model(
            example.people.unsqueeze(0).to(device),
            example.people_mask.unsqueeze(0).to(device),
            example.camera_meta.unsqueeze(0).to(device),
        )
        output.append(event_logits[0].cpu())
    return output


def _events_for_logits(
    example: SceneCrossingExample,
    event_logits: torch.Tensor,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> tuple[SettledEvent, ...]:
    decoders = tuple(
        SceneCrossingDecoder(
            tuple(float(value) for value in lane_thresholds),
            peak_prominence=float(peak_prominence),
        )
        for lane_thresholds in thresholds
    )
    output: list[SettledEvent] = []
    event_index = 0
    for index, timestamp in enumerate(example.timestamps_ms.tolist()):
        for lane_index, decoder in enumerate(decoders):
            for decoded in decoder.observe(
                float(timestamp),
                event_logits[index, :, lane_index],
            ):
                output.append(
                    SettledEvent(
                        stream_id=example.world_id,
                        direction=decoded.direction,  # type: ignore[arg-type]
                        emitted_at_ms=decoded.decision_timestamp_ms,
                        evidence_ids=(
                            f"{example.world_id}:{EVENT_LANES[lane_index]}:{event_index}",
                        ),
                        evidence_timestamps_ms=(decoded.evidence_timestamp_ms,),
                        settlement="joint_scene",  # type: ignore[arg-type]
                    )
                )
                event_index += 1
    return tuple(output)


def _evaluate_logits(
    examples: Sequence[SceneCrossingExample],
    logits_rows: Sequence[torch.Tensor],
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
) -> dict[str, Any]:
    if len(examples) != len(logits_rows):
        raise ValueError("scene crossing example/logit counts differ")
    events = []
    truth = []
    observable = set()
    family_by_stream: dict[str, str] = {}
    for example, event_logits in zip(examples, logits_rows, strict=True):
        events.extend(
            _events_for_logits(
                example,
                event_logits,
                thresholds=thresholds,
                peak_prominence=peak_prominence,
            )
        )
        truth.extend(example.truth_events)
        observable.update(example.observable_event_keys)
        family_by_stream[example.world_id] = example.family
    return _score_settled_events(
        events,
        truth_events=truth,
        observable_event_keys=observable,
        family_by_stream=family_by_stream,
        event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )


@torch.inference_mode()
def evaluate(
    model: SceneCrossingModel,
    examples: Sequence[SceneCrossingExample],
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
    device: torch.device,
) -> dict[str, Any]:
    logits_rows = _logits_for_examples(model, examples, device=device)
    return _evaluate_logits(
        examples,
        logits_rows,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
    )


def select_decoder(
    model: SceneCrossingModel,
    examples: Sequence[SceneCrossingExample],
    *,
    device: torch.device,
) -> tuple[tuple[tuple[float, float], ...], float, list[dict[str, Any]]]:
    logits_rows = _logits_for_examples(model, examples, device=device)
    rows: list[dict[str, Any]] = []
    primary_options = (0.45, 0.55, 0.65, 0.75)
    overflow_options = (0.35, 0.45, 0.55, 0.65, 0.75)
    prominence_options = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)

    for primary_threshold in primary_options:
        for overflow_threshold in overflow_options:
            thresholds = (
                (primary_threshold, primary_threshold),
                (overflow_threshold, overflow_threshold),
            )
            for peak_prominence in prominence_options:
                metrics = _evaluate_logits(
                    examples,
                    logits_rows,
                    thresholds=thresholds,
                    peak_prominence=peak_prominence,
                )
                confusion = metrics["confusion"]
                rows.append(
                    {
                        "primary_threshold": primary_threshold,
                        "overflow_threshold": overflow_threshold,
                        "peak_prominence": peak_prominence,
                        "tp": int(confusion["tp"]),
                        "fp": int(confusion["fp"]),
                        "fn": int(confusion["fn"]),
                        "duplicates": int(metrics["duplicates"]),
                        "wrong_direction": int(metrics["wrong_direction"]),
                        "precision": float(metrics["precision"]),
                        "recall": float(metrics["recall"]),
                        "f1": float(metrics["f1"]),
                        "latency_ms": dict(metrics.get("latency_ms") or {}),
                        "early_predictions": int(
                            (metrics.get("latency_ms") or {}).get(
                                "early_predictions", 0
                            )
                        ),
                        "by_family": metrics["by_family"],
                    }
                )

    def selection_key(row: Mapping[str, Any]) -> tuple[int, int, int, int, float]:
        return (
            int(row["fp"]) + int(row["fn"]),
            int(row["early_predictions"]),
            int(row["wrong_direction"]),
            int(row["duplicates"]),
            -float(row["f1"]),
        )

    best = min(rows, key=selection_key)
    thresholds = (
        (float(best["primary_threshold"]), float(best["primary_threshold"])),
        (float(best["overflow_threshold"]), float(best["overflow_threshold"])),
    )
    print(json.dumps({"phase": "dev_decoder_selected", **best}), flush=True)
    return thresholds, float(best["peak_prominence"]), rows


def _summary(examples: Sequence[SceneCrossingExample]) -> dict[str, Any]:
    family_counts = Counter(example.family for example in examples)
    peak_targets = {
        lane: {direction: 0 for direction in DIRECTIONS} for lane in EVENT_LANES
    }
    for example in examples:
        for lane_index, lane in enumerate(EVENT_LANES):
            for direction_index, direction in enumerate(DIRECTIONS):
                peak_targets[lane][direction] += int(
                    (
                        example.event_labels[:, direction_index, lane_index]
                        >= 1.0 - 1e-6
                    )
                    .sum()
                    .item()
                )
    return {
        "worlds": len(examples),
        "ticks": sum(len(example.timestamps_ms) for example in examples),
        "truth_events": sum(len(example.truth_events) for example in examples),
        "families": dict(sorted(family_counts.items())),
        "peak_targets": peak_targets,
    }


def _load_weights_for_decoder_recalibration(
    path: Path,
) -> tuple[SceneCrossingModel, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("scene crossing recalibration source must be a mapping")
    training = payload.get("training")
    if not isinstance(training, Mapping) or training.get("data_policy") != "synthetic_only":
        raise ValueError("scene crossing recalibration requires synthetic-only source weights")
    architecture = payload.get("architecture")
    if not isinstance(architecture, Mapping):
        raise ValueError("scene crossing recalibration source is missing architecture metadata")
    expected = {
        "camera_roles": list(CAMERA_ROLES),
        "base_person_dim": BASE_PERSON_DIM,
        "motion_dim": MOTION_DIM,
        "motion_horizons_ms": list(MOTION_HORIZONS_MS),
        "motion_history_max_states": MOTION_HISTORY_MAX_STATES,
        "person_dim": PERSON_DIM,
        "person_embed_dim": PERSON_EMBED_DIM,
        "person_set_slots": PERSON_SET_SLOTS,
        "person_pooling": PERSON_POOLING,
        "event_lanes": list(EVENT_LANES),
        "event_lane_reuse_ms": EVENT_LANE_REUSE_MS,
        "max_people": MAX_PEOPLE,
        "camera_meta_dim": CAMERA_META_DIM,
        "sample_hz": SAMPLE_HZ,
        "sample_policy": SAMPLE_POLICY,
        "max_camera_age_ms": MAX_CAMERA_AGE_MS,
        "decision_delay_ms": DECISION_DELAY_MS,
        "output_contract": OUTPUT_CONTRACT,
        "temporal_normalization": TEMPORAL_NORMALIZATION,
        "motion_max_gap_ms": MOTION_MAX_GAP_MS,
        "max_track_states_per_slot": MAX_TRACK_STATES_PER_SLOT,
        "dilations": list(SceneCrossingModel.DILATIONS),
    }
    mismatches = {
        key: {"expected": value, "actual": architecture.get(key)}
        for key, value in expected.items()
        if architecture.get(key) != value
    }
    if mismatches:
        raise ValueError(f"scene crossing recalibration architecture mismatch: {mismatches}")
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("scene crossing recalibration source is missing state_dict")
    model = SceneCrossingModel()
    model.load_state_dict(state_dict)
    model.eval()
    return model, dict(payload)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="dev.ps1 validate passage train-scene-crossing",
        description=(
            "Train a continuous anonymous two-camera crossing detector on production-shaped "
            "synthetic SFSORT/pose observations only."
        ),
    )
    parser.add_argument("--train-scale", type=float, default=0.08)
    parser.add_argument("--dev-scale", type=float, default=0.03)
    parser.add_argument("--train-seed", type=int, default=20261201)
    parser.add_argument("--dev-seed", type=int, default=20261202)
    parser.add_argument("--train-multi-crossing", type=int, default=96)
    parser.add_argument("--dev-multi-crossing", type=int, default=36)
    parser.add_argument("--train-continuous-stream", type=int, default=0)
    parser.add_argument("--dev-continuous-stream", type=int, default=0)
    parser.add_argument("--train-local-multiplicity", type=int, default=0)
    parser.add_argument("--dev-local-multiplicity", type=int, default=0)
    parser.add_argument("--train-handoff-robustness", type=int, default=0)
    parser.add_argument("--dev-handoff-robustness", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--dataset-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--load-model",
        type=Path,
        help=(
            "skip weight training and recalibrate this synthetic-only scene-crossing "
            "checkpoint on the requested synthetic dev population"
        ),
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.train_scale <= 0.0 or args.dev_scale <= 0.0:
        parser.error("train/dev scale must be positive")
    if min(args.train_multi_crossing, args.dev_multi_crossing) < 0:
        parser.error("multi-crossing counts must be non-negative")
    if min(args.train_continuous_stream, args.dev_continuous_stream) < 0:
        parser.error("continuous-stream counts must be non-negative")
    if min(args.train_local_multiplicity, args.dev_local_multiplicity) < 0:
        parser.error("local-multiplicity counts must be non-negative")
    if min(args.train_handoff_robustness, args.dev_handoff_robustness) < 0:
        parser.error("handoff-robustness counts must be non-negative")
    if args.epochs < 1 or args.batch_size < 1 or args.dataset_workers < 1:
        parser.error("epochs, batch-size and dataset-workers must be positive")
    device = torch.device(args.device)
    started = time.perf_counter()
    train_examples: list[SceneCrossingExample] = []
    source_training: dict[str, Any] | None = None
    selected_epoch: int | None = None
    selected_dev_loss: float | None = None
    epoch_metrics: list[dict[str, float | int]] = []
    if args.load_model is None:
        train_examples = build_examples(
            split="scene-crossing-train",
            scale=args.train_scale,
            seed=args.train_seed,
            multi_crossing=args.train_multi_crossing,
            continuous_stream=args.train_continuous_stream,
            local_multiplicity=args.train_local_multiplicity,
            handoff_robustness=args.train_handoff_robustness,
            dataset_workers=args.dataset_workers,
        )
    dev_examples = build_examples(
        split="scene-crossing-dev",
        scale=args.dev_scale,
        seed=args.dev_seed,
        multi_crossing=args.dev_multi_crossing,
        continuous_stream=args.dev_continuous_stream,
        local_multiplicity=args.dev_local_multiplicity,
        handoff_robustness=args.dev_handoff_robustness,
        dataset_workers=args.dataset_workers,
    )
    print(
        json.dumps(
            {
                "phase": "dataset",
                "train": None if not train_examples else _summary(train_examples),
                "dev": _summary(dev_examples),
                "device": str(device),
            }
        ),
        flush=True,
    )
    if args.load_model is None:
        model, selected_epoch, selected_dev_loss, epoch_metrics = train_model(
            train_examples,
            dev_examples,
            model_seed=args.train_seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device=device,
        )
    else:
        model, source_metadata = _load_weights_for_decoder_recalibration(args.load_model)
        source_training = dict(source_metadata.get("training") or {})
        model = model.to(device)
    thresholds, peak_prominence, threshold_rows = select_decoder(
        model,
        dev_examples,
        device=device,
    )
    if args.load_model is None:
        training_metadata: dict[str, Any] = {
            "data_policy": "synthetic_only",
            "window_policy": "production_joint_feature_clock",
            "source_model": None,
            "source_training": None,
            "train_seed": args.train_seed,
            "dev_seed": args.dev_seed,
            "train_scale": args.train_scale,
            "dev_scale": args.dev_scale,
            "train_multi_crossing": args.train_multi_crossing,
            "dev_multi_crossing": args.dev_multi_crossing,
            "train_continuous_stream": args.train_continuous_stream,
            "dev_continuous_stream": args.dev_continuous_stream,
            "train_local_multiplicity": args.train_local_multiplicity,
            "dev_local_multiplicity": args.dev_local_multiplicity,
            "train_handoff_robustness": args.train_handoff_robustness,
            "dev_handoff_robustness": args.dev_handoff_robustness,
            "epochs": args.epochs,
            "model_seed": args.train_seed,
            "epoch_selection": "minimum_synthetic_dev_focal_loss",
            "selected_epoch": selected_epoch,
            "selected_dev_loss": selected_dev_loss,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "event_loss": "reusable_two_lane_temporal_heatmap_focal_hard_negative_weighted",
            "event_lane_target_policy": "oldest_reusable_lane_then_oldest_lane",
            "event_lane_reuse_ms": EVENT_LANE_REUSE_MS,
            "event_focal_gamma": EVENT_FOCAL_GAMMA,
            "event_heatmap_negative_beta": EVENT_HEATMAP_NEGATIVE_BETA,
            "event_heatmap_sigma_ms": EVENT_HEATMAP_SIGMA_MS,
            "event_heatmap_radius_ms": EVENT_HEATMAP_RADIUS_MS,
            "hard_negative_sequence_weight": HARD_NEGATIVE_SEQUENCE_WEIGHT,
            "decoder_selection": "minimum_dev_fp_plus_fn_then_early_wrong_duplicate",
            "decoder_calibration_only": False,
        }
    else:
        training_metadata = {
            "data_policy": str(source_training.get("data_policy", "synthetic_only")),
            "window_policy": str(
                source_training.get("window_policy", "production_joint_feature_clock")
            ),
            "source_model": str(args.load_model),
            "source_training": source_training,
            "decoder_calibration_only": True,
            "decoder_calibration_dev_seed": args.dev_seed,
            "decoder_calibration_dev_scale": args.dev_scale,
            "decoder_calibration_dev_multi_crossing": args.dev_multi_crossing,
            "decoder_calibration_dev_continuous_stream": args.dev_continuous_stream,
            "decoder_calibration_dev_local_multiplicity": args.dev_local_multiplicity,
            "decoder_calibration_dev_handoff_robustness": args.dev_handoff_robustness,
            "decoder_selection": "minimum_dev_fp_plus_fn_then_early_wrong_duplicate",
        }
    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "state_dict": model.cpu().state_dict(),
        "thresholds": list(thresholds),
        "architecture": {
            "camera_roles": list(CAMERA_ROLES),
            "base_person_dim": BASE_PERSON_DIM,
            "motion_dim": MOTION_DIM,
            "motion_horizons_ms": list(MOTION_HORIZONS_MS),
            "motion_history_max_states": MOTION_HISTORY_MAX_STATES,
            "person_dim": PERSON_DIM,
            "person_embed_dim": PERSON_EMBED_DIM,
            "person_set_slots": PERSON_SET_SLOTS,
            "person_pooling": PERSON_POOLING,
            "event_lanes": list(EVENT_LANES),
            "event_lane_reuse_ms": EVENT_LANE_REUSE_MS,
            "max_people": MAX_PEOPLE,
            "camera_meta_dim": CAMERA_META_DIM,
            "sample_hz": SAMPLE_HZ,
            "sample_policy": SAMPLE_POLICY,
            "max_camera_age_ms": MAX_CAMERA_AGE_MS,
            "decision_delay_ms": DECISION_DELAY_MS,
            "output_contract": OUTPUT_CONTRACT,
            "temporal_normalization": TEMPORAL_NORMALIZATION,
            "decoder_policy": DECODER_POLICY,
            "motion_max_gap_ms": MOTION_MAX_GAP_MS,
            "max_track_states_per_slot": MAX_TRACK_STATES_PER_SLOT,
            "peak_refractory_ms": PEAK_REFRACTORY_MS,
            "peak_prominence": peak_prominence,
            "dilations": list(SceneCrossingModel.DILATIONS),
        },
        "training": training_metadata,
    }
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.checkpoint)
    report = {
        "schema_version": 1,
        "checkpoint": str(args.checkpoint),
        "architecture": checkpoint["architecture"],
        "training": checkpoint["training"],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train": None if not train_examples else _summary(train_examples),
        "dev": _summary(dev_examples),
        "selected_thresholds": list(thresholds),
        "selected_peak_prominence": peak_prominence,
        "epoch_metrics": epoch_metrics,
        "dev_thresholds": threshold_rows,
        "timing_seconds": time.perf_counter() - started,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "phase": "done",
                "checkpoint": str(args.checkpoint),
                "report": str(args.report),
                "thresholds": list(thresholds),
                "peak_prominence": peak_prominence,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
