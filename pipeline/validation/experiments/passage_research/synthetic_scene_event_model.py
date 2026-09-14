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
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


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
    adjacent_negative_radius: int = 2
    regular_negative_anchors: int = 4

    @property
    def history_steps(self) -> int:
        return int(math.ceil(self.history_ms * self.sample_hz / 1000.0)) + 1

    @property
    def cell_count(self) -> int:
        return self.grid_rows * self.grid_cols

    @property
    def feature_count(self) -> int:
        # Per camera: 8 channels per spatial cell plus 4 global channels.
        return 2 * (self.cell_count * 8 + 4)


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


def _observation_vectors(runtime: Mapping[str, Any], config: FeatureConfig) -> dict[tuple[str, int], list[tuple[int, list[float]]]]:
    last_by_track: dict[tuple[str, int], tuple[float, float, float]] = {}
    by_frame_role: dict[tuple[str, int], list[tuple[int, list[float]]]] = defaultdict(list)
    observations = sorted(
        runtime["observations"],
        key=lambda row: (float(row["timestamp_ms"]), str(row["camera_role"]), int(row["local_track_id"])),
    )
    for observation in observations:
        role = str(observation["camera_role"])
        track_id = int(observation["local_track_id"])
        timestamp_ms = float(observation["timestamp_ms"])
        x1, y1, x2, y2 = (float(value) for value in observation["bbox"])
        width, height = (float(value) for value in observation["frame_size"])
        cx = _clip((x1 + x2) * 0.5 / width, 0.0, 1.0)
        cy = _clip((y1 + y2) * 0.5 / height, 0.0, 1.0)
        box_height = _clip((y2 - y1) / height, 0.0, 1.0)
        area = _clip((x2 - x1) * (y2 - y1) / (width * height), 0.0, 1.0)
        previous = last_by_track.get((role, track_id))
        velocity_x = 0.0
        velocity_y = 0.0
        if previous is not None and timestamp_ms > previous[0]:
            delta_seconds = (timestamp_ms - previous[0]) / 1000.0
            velocity_x = (cx - previous[1]) / delta_seconds
            velocity_y = (cy - previous[2]) / delta_seconds
        last_by_track[(role, track_id)] = (timestamp_ms, cx, cy)
        association = observation.get("association", {})
        margin = association.get("margin")
        reciprocal = association.get("reciprocal")
        vector = [
            cx,
            cy,
            _clip(float(observation["detection_confidence"]), 0.0, 1.0),
            area,
            box_height,
            _clip(velocity_x / config.velocity_scale_per_second, -1.0, 1.0),
            _clip(velocity_y / config.velocity_scale_per_second, -1.0, 1.0),
            1.0 if reciprocal is True else 0.0,
            0.0 if margin is None or not math.isfinite(float(margin)) else _clip(float(margin), 0.0, 1.0),
        ]
        by_frame_role[(role, int(observation["frame_index"]))].append((track_id, vector))
    return dict(by_frame_role)


def _camera_frame_features(
    items: Sequence[tuple[int, list[float]]],
    previous_track_ids: set[int],
    config: FeatureConfig,
) -> tuple[list[float], set[int]]:
    cell_values: list[list[list[float]]] = [[] for _ in range(config.cell_count)]
    current_track_ids: set[int] = set()
    confidence_sum = 0.0
    for track_id, vector in items:
        current_track_ids.add(track_id)
        cx, cy, confidence, area, box_height, velocity_x, velocity_y, reciprocal, margin = vector
        row = min(config.grid_rows - 1, int(cy * config.grid_rows))
        col = min(config.grid_cols - 1, int(cx * config.grid_cols))
        cell_values[row * config.grid_cols + col].append(
            [confidence, area, box_height, velocity_x, velocity_y, reciprocal, margin]
        )
        confidence_sum += confidence

    features: list[float] = []
    for values in cell_values:
        if not values:
            features.extend([0.0] * 8)
            continue
        matrix = np.asarray(values, dtype=np.float32)
        features.append(_clip(len(values) / config.count_scale, 0.0, 1.0))
        features.extend(float(value) for value in matrix.mean(axis=0))

    births = current_track_ids - previous_track_ids
    losses = previous_track_ids - current_track_ids
    features.extend(
        [
            _clip(len(current_track_ids) / config.count_scale, 0.0, 1.0),
            _clip(len(births) / config.count_scale, 0.0, 1.0),
            _clip(len(losses) / config.count_scale, 0.0, 1.0),
            confidence_sum / max(1, len(items)),
        ]
    )
    return features, current_track_ids


def build_scene_features(
    runtime_record: Mapping[str, Any],
    *,
    config: FeatureConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a causal, identity-free scene sequence from runtime observations."""

    runtime = runtime_record["runtime"]
    fps = float(runtime["fps"])
    frame_count = int(runtime["frame_count"])
    by_frame_role = _observation_vectors(runtime, config)
    frame_indices = _sampled_frame_indices(frame_count, fps, config.sample_hz)
    timestamps = scene_timestamps(runtime_record, config=config)
    features = np.zeros((len(frame_indices), config.feature_count), dtype=np.float32)
    previous_tracks = {"inside": set(), "outside": set()}
    for sample_index, frame_index in enumerate(frame_indices):
        cursor = 0
        for role in ("inside", "outside"):
            camera_features, current_tracks = _camera_frame_features(
                by_frame_role.get((role, frame_index), ()),
                previous_tracks[role],
                config,
            )
            features[sample_index, cursor : cursor + len(camera_features)] = camera_features
            cursor += len(camera_features)
            previous_tracks[role] = current_tracks
    return features, timestamps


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
        if any(truth["direction"] != prediction["direction"] for _index, truth in nearby):
            wrong_direction += 1
        elif any(
            truth_index in matched_truth_indices and truth["direction"] == prediction["direction"]
            for truth_index, truth in nearby
        ):
            duplicate += 1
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
    metadata = {
        "schema_version": 1,
        "architecture": "causal_scene_grid_tcn_v1",
        "feature_config": asdict(config),
        "input_size": config.feature_count,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "train_cache": {
            "split": train_cache.manifest["split"],
            "runtime_content_sha256": train_cache.manifest["files"]["runtime"]["content_sha256"],
            "labels_content_sha256": train_cache.manifest["files"]["labels"]["content_sha256"],
        },
        "train_stats": train_stats,
        "runtime_contract": [
            "exactly two fixed cameras",
            "local track IDs are used only to derive causal motion/birth/loss features, never as numeric model inputs",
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
