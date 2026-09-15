"""Causal scene-level entry/exit/no-event learner for synthetic passage data.

The model deliberately does not choose a person. At each decision tick it sees
only production-available Camera A/B tracker observations summarized into
permutation-invariant spatial grids, then emits one of ``no_event``, ``entry``
or ``exit``. Synthetic actor identity is never consumed by the model.

Training uses exact synthetic crossing times only to place delayed supervision
pulses. The default dense sampler trains on every causal decision tick so the
synthetic event prior matches runtime rather than an event-heavy sampled set.
Evaluation likewise runs densely over the whole world and counts every
non-no-event tick as an emitted event, so duplicate or invented pulses fail
closed rather than being hidden behind a score threshold or post-hoc NMS.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import copy
from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from smartcampus.continuity import ContinuityOwner, ContinuityStream
from smartcampus.passage.features import (
    SCENE_FEATURE_SCHEMA_VERSION,
    SceneFeatureConfig,
    SceneFrame,
    SceneFeatureSample,
    SceneFeatureStream,
    scene_frame_from_continuity,
)
from smartcampus.types import PersonTrack


CLASS_NAMES = ("no_event", "entry", "exit")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    sample_hz: float = 15.0
    history_ms: float = 4000.0
    decision_delay_ms: float = 1000.0
    grid_rows: int = 4
    grid_cols: int = 4
    count_scale: float = 4.0
    velocity_scale_per_second: float = 2.0
    scale_change_scale_per_second: float = 2.0
    track_age_scale_ms: float = 4_000.0
    missing_age_scale_ms: float = 2_000.0
    source_age_scale_ms: float = 100.0
    include_track_memory: bool = True
    adjacent_negative_radius: int = 2
    regular_negative_anchors: int = 4

    @property
    def history_steps(self) -> int:
        return int(math.ceil(self.history_ms * self.sample_hz / 1000.0)) + 1

    @property
    def cell_count(self) -> int:
        return self.scene_feature_config.cell_count

    @property
    def scene_feature_config(self) -> SceneFeatureConfig:
        return SceneFeatureConfig(
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            count_scale=self.count_scale,
            velocity_scale_per_second=self.velocity_scale_per_second,
            scale_change_scale_per_second=self.scale_change_scale_per_second,
            track_age_scale_ms=self.track_age_scale_ms,
            missing_age_scale_ms=self.missing_age_scale_ms,
            source_age_scale_ms=self.source_age_scale_ms,
            include_track_memory=self.include_track_memory,
        )

    @property
    def feature_count(self) -> int:
        return self.scene_feature_config.feature_count


@dataclass(frozen=True, slots=True)
class CacheData:
    manifest: Mapping[str, Any]
    runtime_records: Sequence[Mapping[str, Any]]
    label_records: Sequence[Mapping[str, Any]]


class CausalResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.left_padding = 2 * dilation
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            dilation=dilation,
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        padded = F.pad(values, (self.left_padding, 0))
        update = self.conv(padded).transpose(1, 2)
        update = F.relu(self.norm(update)).transpose(1, 2)
        return values + update


class SceneEventTCN(nn.Module):
    def __init__(self, *, input_size: int, hidden_size: int = 32) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.blocks = nn.ModuleList(
            CausalResidualBlock(hidden_size, dilation)
            for dilation in (1, 2, 4, 8, 16)
        )
        self.head = nn.Linear(hidden_size, len(CLASS_NAMES))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # [batch, time, feature] -> [batch, time, class]
        values = F.relu(self.input_projection(features)).transpose(1, 2)
        for block in self.blocks:
            values = block(values)
        return self.head(values.transpose(1, 2))


def _content_sha256(lines: Sequence[bytes]) -> str:
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line)
    return digest.hexdigest()


def _read_jsonl_gzip(path: Path, expected_sha256: str) -> list[Mapping[str, Any]]:
    with gzip.open(path, "rb") as handle:
        lines = list(handle)
    actual = _content_sha256(lines)
    if actual != expected_sha256:
        raise RuntimeError(f"cache content hash mismatch for {path}: {actual} != {expected_sha256}")
    return [json.loads(line) for line in lines]


def load_cache(cache_dir: Path) -> CacheData:
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    schema_version = manifest.get("schema_version")
    if schema_version not in {1, 2, 3}:
        raise RuntimeError(f"unsupported cache schema: {schema_version!r}")
    boundary = manifest.get("runtime_boundary", {})
    if boundary.get("synthetic_ids_or_truth") is not False:
        raise RuntimeError("cache does not assert a truth-free runtime boundary")
    runtime_info = manifest["files"]["runtime"]
    label_info = manifest["files"]["labels"]
    runtime_records = _read_jsonl_gzip(
        cache_dir / runtime_info["path"], runtime_info["content_sha256"]
    )
    label_records = _read_jsonl_gzip(
        cache_dir / label_info["path"], label_info["content_sha256"]
    )
    if schema_version == 3:
        for record in runtime_records:
            runtime = record.get("runtime", {})
            frame_count = int(runtime.get("frame_count", -1))
            source_timestamps = runtime.get("camera_source_timestamps_ms")
            if not isinstance(source_timestamps, Mapping) or set(source_timestamps) != {"inside", "outside"}:
                raise RuntimeError("schema-3 cache must provide inside+outside camera source timestamps")
            for role in ("inside", "outside"):
                values = source_timestamps[role]
                if not isinstance(values, list) or len(values) != frame_count:
                    raise RuntimeError(
                        f"schema-3 {role} source timestamps must match frame_count"
                    )
                if any(not math.isfinite(float(value)) for value in values):
                    raise RuntimeError(f"schema-3 {role} source timestamps must be finite")
    if [row["sample_id"] for row in runtime_records] != [row["sample_id"] for row in label_records]:
        raise RuntimeError("runtime and label cache records are not aligned")
    return CacheData(manifest, runtime_records, label_records)


def runtime_camera_source_pair_complete(runtime_record: Mapping[str, Any]) -> bool:
    """Return whether both fixed cameras contributed one source tick per runtime frame."""

    runtime = runtime_record.get("runtime", {})
    frame_count = int(runtime.get("frame_count", -1))
    source_timestamps = runtime.get("camera_source_timestamps_ms")
    if frame_count <= 0 or not isinstance(source_timestamps, Mapping):
        return False
    if set(source_timestamps) != {"inside", "outside"}:
        return False
    for role in ("inside", "outside"):
        values = source_timestamps[role]
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            return False
        if len(values) != frame_count:
            return False
        if any(not math.isfinite(float(value)) for value in values):
            return False
    return True


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _sampled_frame_indices(frame_count: int, fps: float, sample_hz: float) -> list[int]:
    if frame_count <= 0 or fps <= 0.0 or sample_hz <= 0.0:
        raise ValueError("frame_count, fps and sample_hz must be positive")
    duration_seconds = (frame_count - 1) / fps
    sample_count = int(math.floor(duration_seconds * sample_hz)) + 1
    indices = [min(frame_count - 1, int(math.floor(index * fps / sample_hz))) for index in range(sample_count)]
    return list(dict.fromkeys(indices))


def scene_timestamps(
    runtime_record: Mapping[str, Any],
    *,
    config: FeatureConfig,
) -> np.ndarray:
    """Return the model decision clock without constructing scene features."""

    runtime = runtime_record["runtime"]
    fps = float(runtime["fps"])
    frame_indices = _sampled_frame_indices(
        int(runtime["frame_count"]),
        fps,
        config.sample_hz,
    )
    return np.asarray(
        [frame_index * 1000.0 / fps for frame_index in frame_indices],
        dtype=np.float32,
    )


def _runtime_tracks_by_frame(
    runtime: Mapping[str, Any],
) -> dict[tuple[str, int], tuple[tuple[int, int], tuple[PersonTrack, ...]]]:
    """Rehydrate only the production tracker contract from cached observations."""

    grouped: dict[tuple[str, int], list[PersonTrack]] = defaultdict(list)
    frame_sizes: dict[tuple[str, int], tuple[int, int]] = {}
    for observation in runtime["observations"]:
        role = str(observation["camera_role"])
        frame_index = int(observation["frame_index"])
        key = (role, frame_index)
        width, height = (int(value) for value in observation["frame_size"])
        if width <= 0 or height <= 0:
            raise RuntimeError("synthetic runtime observation has invalid frame size")
        frame_size = (width, height)
        previous_size = frame_sizes.setdefault(key, frame_size)
        if previous_size != frame_size:
            raise RuntimeError("synthetic runtime frame contains inconsistent frame sizes")

        association = observation.get("association", {})
        cost = association.get("cost")
        margin = association.get("margin")
        reciprocal = association.get("reciprocal")
        grouped[key].append(
            PersonTrack(
                track_id=int(observation["local_track_id"]),
                bbox=tuple(int(value) for value in observation["bbox"]),  # type: ignore[arg-type]
                confidence=_clip(float(observation["detection_confidence"]), 0.0, 1.0),
                association_stage=(
                    None if association.get("stage") is None else str(association["stage"])
                ),
                association_cost=(
                    None if cost is None or not math.isfinite(float(cost)) else float(cost)
                ),
                association_margin=(
                    None if margin is None or not math.isfinite(float(margin)) else float(margin)
                ),
                association_reciprocal=(
                    reciprocal if isinstance(reciprocal, bool) else None
                ),
            )
        )
    return {
        key: (frame_sizes[key], tuple(tracks))
        for key, tracks in grouped.items()
    }


def build_scene_frames(
    runtime_record: Mapping[str, Any],
) -> tuple[SceneFrame, ...]:
    """Build shared anonymous causal scene frames from cached synthetic tracker rows."""

    runtime = runtime_record["runtime"]
    fps = float(runtime["fps"])
    frame_count = int(runtime["frame_count"])
    if frame_count <= 0 or fps <= 0.0:
        raise ValueError("synthetic runtime frame_count and fps must be positive")
    by_frame_role = _runtime_tracks_by_frame(runtime)
    source_timestamps = runtime.get("camera_source_timestamps_ms")
    continuity = ContinuityOwner(run_id=f"synthetic:{runtime_record['sample_id']}")
    frames: list[SceneFrame] = []
    role_slots = {"inside": "A", "outside": "B"}
    for frame_index in range(frame_count):
        decision_timestamp_ms = frame_index * 1_000.0 / fps
        streams: list[ContinuityStream] = []
        for role in ("inside", "outside"):
            source_timestamp_ms = decision_timestamp_ms
            if isinstance(source_timestamps, Mapping):
                role_timestamps = source_timestamps.get(role)
                if isinstance(role_timestamps, Sequence) and not isinstance(
                    role_timestamps, (str, bytes)
                ):
                    source_timestamp_ms = float(role_timestamps[frame_index])
            frame_size, tracks = by_frame_role.get((role, frame_index), ((1, 1), ()))
            streams.append(
                ContinuityStream(
                    slot_id=role_slots[role],
                    camera_role=role,  # type: ignore[arg-type]
                    frame_index=frame_index,
                    timestamp_ms=source_timestamp_ms,
                    frame_size=frame_size,
                    tracks=tracks,
                )
            )
        update = continuity.observe(streams)
        frames.append(
            scene_frame_from_continuity(update, timestamp_ms=decision_timestamp_ms)
        )
    return tuple(frames)


def build_scene_feature_samples(
    runtime_record: Mapping[str, Any],
    *,
    config: FeatureConfig,
) -> tuple[SceneFeatureSample, ...]:
    """Build the shared causal feature samples from cached synthetic tracker rows."""

    feature_stream = SceneFeatureStream(
        sample_hz=config.sample_hz,
        history_ms=config.history_ms,
        config=config.scene_feature_config,
    )
    samples: list[SceneFeatureSample] = []
    for frame in build_scene_frames(runtime_record):
        sample = feature_stream.observe(frame)
        if sample is not None:
            samples.append(sample)
    return tuple(samples)


def build_scene_features(
    runtime_record: Mapping[str, Any],
    *,
    config: FeatureConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact feature-v2 bytes and clock from shared synthetic samples."""

    samples = build_scene_feature_samples(runtime_record, config=config)
    return (
        np.asarray([sample.values for sample in samples], dtype=np.float32).reshape(
            (-1, config.feature_count)
        ),
        np.asarray([sample.timestamp_ms for sample in samples], dtype=np.float32),
    )


def build_dense_targets(
    timestamps_ms: np.ndarray,
    label_record: Mapping[str, Any],
    *,
    config: FeatureConfig,
) -> tuple[np.ndarray, dict[int, int]]:
    targets = np.zeros(len(timestamps_ms), dtype=np.int64)
    event_target_steps: dict[int, int] = {}
    timestamp_list = timestamps_ms.tolist()
    for event_index, event in enumerate(label_record["labels"]["events"]):
        decision_ms = float(event["timestamp_ms"]) + config.decision_delay_ms
        step = bisect_left(timestamp_list, decision_ms)
        if step >= len(targets):
            raise RuntimeError(
                f"event decision time falls outside runtime sequence: {label_record['sample_id']}:{event_index}"
            )
        target = CLASS_TO_INDEX[str(event["direction"])]
        if targets[step] != 0:
            raise RuntimeError(
                f"multiple synthetic events collapse onto one decision tick: {label_record['sample_id']}:{step}"
            )
        targets[step] = target
        event_target_steps[event_index] = step
    return targets, event_target_steps


def _window_ending_at(features: np.ndarray, step: int, history_steps: int) -> np.ndarray:
    start = step - history_steps + 1
    if start >= 0:
        return features[start : step + 1]
    result = np.zeros((history_steps, features.shape[1]), dtype=np.float32)
    result[-(step + 1) :] = features[: step + 1]
    return result


def _regular_negative_steps(targets: np.ndarray, count: int, warmup: int) -> list[int]:
    candidates = np.flatnonzero(targets == 0)
    candidates = candidates[candidates >= min(warmup, max(0, len(targets) - 1))]
    if len(candidates) == 0 or count <= 0:
        return []
    if len(candidates) <= count:
        return candidates.tolist()
    positions = np.linspace(0, len(candidates) - 1, num=count, dtype=int)
    return sorted({int(candidates[position]) for position in positions})


def _selected_training_steps(
    dense_targets: np.ndarray,
    event_steps: Mapping[int, int],
    *,
    config: FeatureConfig,
) -> tuple[list[tuple[int, int]], Counter[str]]:
    selected: dict[int, int] = {}
    stats: Counter[str] = Counter()
    for step in event_steps.values():
        selected[step] = int(dense_targets[step])
        stats["positive_examples"] += 1
        for delta in range(-config.adjacent_negative_radius, config.adjacent_negative_radius + 1):
            if delta == 0:
                continue
            neighbor = step + delta
            if 0 <= neighbor < len(dense_targets) and dense_targets[neighbor] == 0:
                if neighbor not in selected:
                    stats["adjacent_negative_examples"] += 1
                selected[neighbor] = 0
    for step in _regular_negative_steps(
        dense_targets,
        config.regular_negative_anchors,
        warmup=max(0, config.history_steps // 2),
    ):
        if step not in selected:
            stats["regular_negative_examples"] += 1
        selected.setdefault(step, 0)
    return sorted(selected.items()), stats


class SceneWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Store each world's scene sequence once and slice histories lazily."""

    def __init__(
        self,
        cache: CacheData,
        *,
        config: FeatureConfig,
        sampling: str = "dense",
    ) -> None:
        if sampling not in {"dense", "sparse"}:
            raise ValueError(f"unsupported training sampling: {sampling}")
        self.config = config
        self.sampling = sampling
        self.world_features: list[np.ndarray] = []
        self.examples: list[tuple[int, int, int]] = []
        self.stats: Counter[str] = Counter()
        class_counts: Counter[str] = Counter()
        for world_index, (runtime_record, label_record) in enumerate(
            zip(cache.runtime_records, cache.label_records)
        ):
            features, timestamps = build_scene_features(runtime_record, config=config)
            dense_targets, event_steps = build_dense_targets(timestamps, label_record, config=config)
            self.world_features.append(features)
            if sampling == "dense":
                selected = list(enumerate(int(target) for target in dense_targets))
                self.stats["positive_examples"] += len(event_steps)
                self.stats["dense_no_event_examples"] += int(np.count_nonzero(dense_targets == 0))
            else:
                selected, world_stats = _selected_training_steps(
                    dense_targets,
                    event_steps,
                    config=config,
                )
                self.stats.update(world_stats)
            for step, target in selected:
                self.examples.append((world_index, step, target))
                class_counts[CLASS_NAMES[target]] += 1
        if not self.examples:
            raise RuntimeError("training cache produced no scene windows")
        self.stats["worlds"] = len(cache.runtime_records)
        self.stats["examples"] = len(self.examples)
        self.class_counts = dict(class_counts)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        world_index, step, target = self.examples[index]
        window = _window_ending_at(
            self.world_features[world_index],
            step,
            self.config.history_steps,
        )
        return torch.from_numpy(window), torch.tensor(target, dtype=torch.int64)

    def summary(self) -> dict[str, Any]:
        return {
            "worlds": int(self.stats["worlds"]),
            "examples": int(self.stats["examples"]),
            "positive_examples": int(self.stats["positive_examples"]),
            "adjacent_negative_examples": int(self.stats["adjacent_negative_examples"]),
            "regular_negative_examples": int(self.stats["regular_negative_examples"]),
            "dense_no_event_examples": int(self.stats["dense_no_event_examples"]),
            "class_counts": self.class_counts,
            "sampling": self.sampling,
            "stored_scene_bytes": int(sum(features.nbytes for features in self.world_features)),
        }


def build_training_dataset(
    cache: CacheData,
    *,
    config: FeatureConfig,
    sampling: str = "dense",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Materialize training windows for small diagnostics and regression tests."""

    dataset = SceneWindowDataset(cache, config=config, sampling=sampling)
    windows: list[np.ndarray] = []
    targets_out: list[int] = []
    for index in range(len(dataset)):
        window, target = dataset[index]
        windows.append(window.numpy())
        targets_out.append(int(target))
    array_targets = np.asarray(targets_out, dtype=np.int64)
    return np.stack(windows).astype(np.float32), array_targets, dataset.summary()


def train_model(
    cache: CacheData,
    *,
    config: FeatureConfig,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    sampling: str = "dense",
) -> tuple[SceneEventTCN, dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dataset = SceneWindowDataset(cache, config=config, sampling=sampling)
    dataset_stats = dataset.summary()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    model = SceneEventTCN(input_size=config.feature_count)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()
    losses: list[float] = []
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        rows = 0
        for batch_features, batch_targets in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)[:, -1, :]
            loss = loss_function(logits, batch_targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_targets)
            rows += len(batch_targets)
        epoch_loss = total_loss / max(1, rows)
        losses.append(epoch_loss)
        print(
            f"scene event training: epoch {epoch + 1}/{epochs} loss={epoch_loss:.6f}",
            file=sys.stderr,
            flush=True,
        )
    return model, {
        "dataset": dataset_stats,
        "epoch_losses": losses,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }


def _match_world_events(
    truth_events: Sequence[Mapping[str, Any]],
    predicted_events: Sequence[Mapping[str, Any]],
    *,
    tolerance_ms: float,
) -> dict[str, Any]:
    matched_predictions: set[int] = set()
    matches = 0
    matched_truth_indices: set[int] = set()
    for truth_index, truth in enumerate(truth_events):
        candidates = [
            (abs(float(prediction["timestamp_ms"]) - float(truth["timestamp_ms"])), index)
            for index, prediction in enumerate(predicted_events)
            if index not in matched_predictions
            and prediction["direction"] == truth["direction"]
            and abs(float(prediction["timestamp_ms"]) - float(truth["timestamp_ms"])) <= tolerance_ms
        ]
        if candidates:
            _gap, prediction_index = min(candidates)
            matched_predictions.add(prediction_index)
            matched_truth_indices.add(truth_index)
            matches += 1

    wrong_direction = 0
    duplicate = 0
    invented = 0
    for prediction_index, prediction in enumerate(predicted_events):
        if prediction_index in matched_predictions:
            continue
        nearby = [
            (truth_index, truth)
            for truth_index, truth in enumerate(truth_events)
            if abs(float(prediction["timestamp_ms"]) - float(truth["timestamp_ms"])) <= tolerance_ms
        ]
        # In a simultaneous-opposite crowd, one repeated prediction can be
        # close to both the already matched same-direction truth and the other
        # person's opposite-direction truth.  It is still a duplicate of the
        # same-direction event, not evidence that the model reversed direction.
        # Give that concrete explanation precedence before the weaker
        # "opposite truth happened nearby" classification.
        if any(
            truth_index in matched_truth_indices and truth["direction"] == prediction["direction"]
            for truth_index, truth in nearby
        ):
            duplicate += 1
        elif any(truth["direction"] != prediction["direction"] for _index, truth in nearby):
            wrong_direction += 1
        else:
            invented += 1
    return {
        "correct": matches,
        "missed": len(truth_events) - matches,
        "predicted": len(predicted_events),
        "wrong_direction": wrong_direction,
        "duplicate": duplicate,
        "invented": invented,
    }


def evaluate_model(
    model: SceneEventTCN,
    cache: CacheData,
    *,
    config: FeatureConfig,
    tolerance_ms: float = 1500.0,
) -> dict[str, Any]:
    model.eval()
    totals = Counter()
    confusion = [[0 for _ in CLASS_NAMES] for _ in CLASS_NAMES]
    world_rows: list[dict[str, Any]] = []
    family_totals: dict[str, Counter[str]] = defaultdict(Counter)
    with torch.no_grad():
        for runtime_record, label_record in zip(cache.runtime_records, cache.label_records):
            features, timestamps = build_scene_features(runtime_record, config=config)
            dense_targets, _event_steps = build_dense_targets(timestamps, label_record, config=config)
            logits = model(torch.from_numpy(features).unsqueeze(0))[0]
            predictions = torch.argmax(logits, dim=1).cpu().numpy()
            for target, prediction in zip(dense_targets.tolist(), predictions.tolist()):
                confusion[target][prediction] += 1
            predicted_events = [
                {
                    "direction": CLASS_NAMES[int(prediction)],
                    "timestamp_ms": float(timestamps[step]) - config.decision_delay_ms,
                }
                for step, prediction in enumerate(predictions.tolist())
                if int(prediction) != CLASS_TO_INDEX["no_event"]
            ]
            truth_events = label_record["labels"]["events"]
            score = _match_world_events(
                truth_events,
                predicted_events,
                tolerance_ms=tolerance_ms,
            )
            totals.update(score)
            family = str((label_record.get("diagnostics") or {}).get("family", "unknown"))
            family_totals[family].update(score)
            family_totals[family]["worlds"] += 1
            family_totals[family]["truth"] += len(truth_events)
            world_rows.append(
                {
                    "sample_id": runtime_record["sample_id"],
                    "truth_events": len(truth_events),
                    **score,
                }
            )
    unsafe = totals["wrong_direction"] + totals["duplicate"] + totals["invented"]
    family_scores = {
        family: {
            "worlds": values["worlds"],
            "truth": values["truth"],
            "correct": values["correct"],
            "missed": values["missed"],
            "predicted": values["predicted"],
            "wrong_direction": values["wrong_direction"],
            "duplicate": values["duplicate"],
            "invented": values["invented"],
        }
        for family, values in sorted(family_totals.items())
    }
    return {
        "worlds": len(cache.runtime_records),
        "events": {
            "truth": totals["correct"] + totals["missed"],
            "correct": totals["correct"],
            "missed": totals["missed"],
            "predicted": totals["predicted"],
            "precision": totals["correct"] / max(1, totals["predicted"]),
            "recall": totals["correct"] / max(1, totals["correct"] + totals["missed"]),
        },
        "safety": {
            "wrong_person_events": 0,
            "wrong_person_possible_by_model_contract": False,
            "wrong_direction_events": totals["wrong_direction"],
            "duplicate_events": totals["duplicate"],
            "invented_events": totals["invented"],
            "unsafe_event_count": unsafe,
            "passes_zero_unsafe_event_gate": unsafe == 0,
        },
        "confusion_matrix": {
            "labels": list(CLASS_NAMES),
            "rows_true_columns_predicted": confusion,
        },
        "matching_tolerance_ms": tolerance_ms,
        "identity_attribution": "none",
        "family_scores": family_scores,
        "world_scores": world_rows,
    }


def _model_metadata_path(model_path: Path) -> Path:
    return model_path.with_suffix(f"{model_path.suffix}.json")


def save_model(
    model: SceneEventTCN,
    model_path: Path,
    *,
    config: FeatureConfig,
    train_cache: CacheData,
    train_stats: Mapping[str, Any],
) -> dict[str, Any]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    feature_names = config.scene_feature_config.feature_names
    feature_names_sha256 = hashlib.sha256(
        "\n".join(feature_names).encode("utf-8")
    ).hexdigest()
    metadata = {
        "schema_version": 2,
        "architecture": "causal_scene_grid_tcn_v2",
        "feature_config": asdict(config),
        "input_size": config.feature_count,
        "feature_schema": {
            "version": SCENE_FEATURE_SCHEMA_VERSION,
            "feature_count": config.feature_count,
            "feature_names_sha256": feature_names_sha256,
        },
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "train_cache": {
            "split": train_cache.manifest["split"],
            "runtime_content_sha256": train_cache.manifest["files"]["runtime"]["content_sha256"],
            "labels_content_sha256": train_cache.manifest["files"]["labels"]["content_sha256"],
        },
        "train_stats": train_stats,
        "runtime_contract": [
            "exactly two fixed cameras",
            "local continuity IDs are used only to derive causal visible/missing/birth/loss state, never as numeric model inputs",
            "synthetic actor IDs are not model inputs",
            "model emits occurrence+direction only; identity attribution is separate and fail-closed",
            "dense argmax emission uses no tuned probability threshold or NMS",
        ],
    }
    _model_metadata_path(model_path).write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def load_model(model_path: Path) -> tuple[SceneEventTCN, Mapping[str, Any], FeatureConfig]:
    metadata = json.loads(_model_metadata_path(model_path).read_text(encoding="utf-8"))
    config = FeatureConfig(**metadata["feature_config"])
    schema = metadata.get("feature_schema") or {}
    expected_names_sha256 = hashlib.sha256(
        "\n".join(config.scene_feature_config.feature_names).encode("utf-8")
    ).hexdigest()
    if (
        int(schema.get("version", -1)) != SCENE_FEATURE_SCHEMA_VERSION
        or int(schema.get("feature_count", -1)) != config.feature_count
        or str(schema.get("feature_names_sha256", "")) != expected_names_sha256
    ):
        raise RuntimeError(
            "scene model feature schema does not match the current production feature contract"
        )
    model = SceneEventTCN(input_size=int(metadata["input_size"]))
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model, metadata, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train")
    train.add_argument("--cache", type=Path, required=True)
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--batch-size", type=int, default=128)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=20260914)
    train.add_argument("--sampling", choices=("dense", "sparse"), default="dense")

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--cache", type=Path, required=True)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--tolerance-ms", type=float, default=1500.0)
    evaluate.add_argument("--include-world-scores", action="store_true")

    args = parser.parse_args()
    if args.command == "train":
        cache = load_cache(args.cache)
        config = FeatureConfig()
        model, train_stats = train_model(
            cache,
            config=config,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            sampling=args.sampling,
        )
        metadata = save_model(
            model,
            args.model,
            config=config,
            train_cache=cache,
            train_stats=train_stats,
        )
        print(json.dumps({"model": metadata, "training": train_stats}, indent=2, sort_keys=True))
        return

    model, metadata, config = load_model(args.model)
    cache = load_cache(args.cache)
    score = evaluate_model(model, cache, config=config, tolerance_ms=args.tolerance_ms)
    payload = {
        "model": {
            "path": str(args.model),
            "architecture": metadata["architecture"],
            "train_cache": metadata["train_cache"],
        },
        "score_cache": {
            "split": cache.manifest["split"],
            "runtime_content_sha256": cache.manifest["files"]["runtime"]["content_sha256"],
            "labels_content_sha256": cache.manifest["files"]["labels"]["content_sha256"],
        },
        "score": score,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    stdout_payload = payload
    if not args.include_world_scores:
        stdout_payload = copy.deepcopy(payload)
        stdout_payload["score"].pop("world_scores", None)
        if args.output is not None:
            stdout_payload["detailed_output"] = str(args.output)
    print(json.dumps(stdout_payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
