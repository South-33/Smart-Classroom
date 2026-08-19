"""Historical training tool for the retired learned passage-motion model.

Production passage is model-free. Keep this only to reproduce the old research
path or inspect why it was rejected; new passage work should use the current
handoff detector/replay harness.

This tool deliberately refuses to train on a single pool of frames. Adjacent
temporal windows from one crossing are almost identical, so splitting frames
would report a misleadingly high score. Keep whole episodes in exactly one of
the train, validation, or final-test partitions.

The resulting report is a *local-motion* report, not proof that cross-camera
entry detection is safe. Authoritative passage use still requires a separately
labelled real-camera event evaluation.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import log
from pathlib import Path
import random
from typing import Iterable, Sequence

import numpy as np

from smartcampus.edge.motion import (
    FEATURE_SIZE,
    FEATURE_VERSION,
    MOTION_LABELS,
    TrackFeatureBuffer,
)
from smartcampus.edge.passage import TrackObservation


@dataclass(frozen=True, slots=True)
class EpisodeSamples:
    """All model windows from one independent recorded or simulated episode."""

    episode_id: str
    features: np.ndarray
    labels: np.ndarray


def load_episode_samples(episodes: Iterable[dict[str, object]]) -> list[EpisodeSamples]:
    """Create windows while retaining the episode boundary for honest splits."""
    output: list[EpisodeSamples] = []
    label_index = {label: index for index, label in enumerate(MOTION_LABELS)}
    for index, episode in enumerate(episodes):
        windows: list[np.ndarray] = []
        labels: list[int] = []
        cameras = {
            str(camera["slot_id"]): camera
            for camera in episode.get("cameras", [])  # type: ignore[union-attr]
            if isinstance(camera, dict) and "slot_id" in camera
        }
        streams = episode.get("streams", {})
        if not isinstance(streams, dict):
            continue
        buffers: dict[str, TrackFeatureBuffer] = {}
        for slot_id, frames in streams.items():
            camera = cameras.get(str(slot_id))
            if camera is None or not isinstance(frames, list):
                continue
            resolution = camera.get("resolution")
            if not isinstance(resolution, (list, tuple)) or len(resolution) != 2:
                continue
            frame_size = tuple(int(value) for value in resolution)
            role = str(camera.get("role") or "")
            if role not in {"inside", "outside"}:
                continue
            buffer = buffers.setdefault(str(slot_id), TrackFeatureBuffer())
            for frame in frames:
                if not isinstance(frame, dict):
                    continue
                tracks = frame.get("tracks", [])
                if not isinstance(tracks, list):
                    continue
                for track in tracks:
                    if not isinstance(track, dict):
                        continue
                    state = str(track.get("motion_state") or "uncertain")
                    if state not in label_index:
                        continue
                    bbox = track.get("bbox")
                    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                        continue
                    pose = tuple(
                        tuple(float(value) for value in point)
                        for point in track.get("pose_keypoints", [])
                        if isinstance(point, (list, tuple)) and len(point) >= 3
                    )
                    try:
                        observation = TrackObservation(
                            slot_id=str(slot_id),
                            camera_role=role,  # type: ignore[arg-type]
                            track_id=int(track["track_id"]),
                            timestamp_ms=float(frame["captured_at_ms"]),
                            frame_index=int(frame["frame_index"]),
                            bbox=tuple(int(round(float(value))) for value in bbox),  # type: ignore[arg-type]
                            frame_size=frame_size,  # type: ignore[arg-type]
                            pose_keypoints=pose or None,
                            pose_direction=str(track.get("pose_direction") or "UNCERTAIN"),
                            doorway_position=(
                                None
                                if track.get("doorway_position") is None
                                else float(track["doorway_position"])
                            ),
                        )
                    except (KeyError, TypeError, ValueError):
                        continue
                    windows.append(buffer.observe(observation))
                    labels.append(label_index[state])
        if windows:
            output.append(
                EpisodeSamples(
                    episode_id=str(episode.get("episode_id") or f"episode-{index:06d}"),
                    features=np.stack(windows),
                    labels=np.asarray(labels, dtype=np.int64),
                )
            )
    if not output:
        raise ValueError("No usable motion samples found")
    return output


def load_samples(episodes: Iterable[dict[str, object]]) -> tuple[np.ndarray, np.ndarray]:
    """Compatibility helper for inspection and focused feature tests."""
    samples = load_episode_samples(episodes)
    return _combine(samples)


def split_episodes(
    episodes: Sequence[EpisodeSamples],
    *,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 7,
) -> dict[str, list[EpisodeSamples]]:
    """Return disjoint whole-episode train/validation/test partitions."""
    if len(episodes) < 5:
        raise ValueError("At least five independent episodes are required for holdout evaluation")
    if validation_fraction <= 0 or test_fraction <= 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction and test_fraction must be positive and sum below one")
    shuffled = list(episodes)
    random.Random(seed).shuffle(shuffled)
    test_count = max(1, round(len(shuffled) * test_fraction))
    validation_count = max(1, round(len(shuffled) * validation_fraction))
    train_count = len(shuffled) - test_count - validation_count
    if train_count < 1:
        raise ValueError("Episode split leaves no training episodes")
    return {
        "train": shuffled[:train_count],
        "validation": shuffled[train_count : train_count + validation_count],
        "test": shuffled[train_count + validation_count :],
    }


def load_jsonl(paths: Iterable[Path]) -> list[dict[str, object]]:
    episodes: list[dict[str, object]] = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    payload = json.loads(line)
                    if isinstance(payload, dict):
                        episodes.append(payload)
    return episodes


def train(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
):
    import torch
    from torch import nn

    class TemporalMotionNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.body = nn.Sequential(
                nn.Conv1d(FEATURE_SIZE, 32, kernel_size=3, padding=2, dilation=2),
                nn.ReLU(),
                nn.Conv1d(32, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(32, len(MOTION_LABELS), kernel_size=1),
            )

        def forward(self, values):
            return self.body(values.transpose(1, 2))[:, :, -1]

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemporalMotionNet().to(device)
    x = torch.from_numpy(features).to(device)
    y = torch.from_numpy(labels).to(device)
    frequencies = np.bincount(labels, minlength=len(MOTION_LABELS)).astype(np.float32)
    weights = frequencies.sum() / np.maximum(1.0, frequencies)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()
    indices = torch.arange(len(x), device=device)
    for _epoch in range(epochs):
        shuffled = indices[torch.randperm(len(indices), device=device)]
        for start in range(0, len(shuffled), batch_size):
            batch = shuffled[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
    return model.cpu().eval()


def predict_logits(model, features: np.ndarray, *, batch_size: int = 1_024) -> np.ndarray:
    """Run deterministic CPU evaluation without keeping a second GPU model alive."""
    import torch

    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            values = torch.from_numpy(features[start : start + batch_size])
            outputs.append(model(values).numpy())
    return np.concatenate(outputs, axis=0)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit one held-out temperature by NLL grid search; no SciPy dependency."""
    candidates = np.exp(np.linspace(log(0.25), log(4.0), 121))
    losses = [_negative_log_likelihood(logits / temperature, labels) for temperature in candidates]
    return float(candidates[int(np.argmin(losses))])


def evaluation_report(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    temperature: float,
) -> dict[str, object]:
    probabilities = _softmax(logits / temperature)
    predicted = np.argmax(probabilities, axis=1)
    class_rows: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    recalls: list[float] = []
    for index, label in enumerate(MOTION_LABELS):
        true_positive = int(np.sum((labels == index) & (predicted == index)))
        false_positive = int(np.sum((labels != index) & (predicted == index)))
        false_negative = int(np.sum((labels == index) & (predicted != index)))
        support = int(np.sum(labels == index))
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
        if support:
            f1_values.append(f1)
            recalls.append(recall)
        class_rows[label] = {
            "support": support,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    confidence = np.max(probabilities, axis=1)
    correct = predicted == labels
    return {
        "samples": int(len(labels)),
        "accuracy": round(float(np.mean(correct)), 4),
        "balanced_accuracy": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "macro_f1": round(float(np.mean(f1_values)) if f1_values else 0.0, 4),
        "negative_log_likelihood": round(_negative_log_likelihood(logits / temperature, labels), 4),
        "expected_calibration_error": round(_expected_calibration_error(confidence, correct), 4),
        "classes": class_rows,
        "confusion_matrix": [
            [int(np.sum((labels == actual) & (predicted == predicted_label))) for predicted_label in range(len(MOTION_LABELS))]
            for actual in range(len(MOTION_LABELS))
        ],
        "confusion_matrix_labels": list(MOTION_LABELS),
    }


def export(
    model,
    output: Path,
    sequence_length: int,
    *,
    temperature: float,
    evaluation: dict[str, object],
) -> None:
    import torch

    output.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros((1, sequence_length, FEATURE_SIZE), dtype=torch.float32)
    torch.onnx.export(
        model,
        sample,
        str(output),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "feature_version": FEATURE_VERSION,
                "feature_size": FEATURE_SIZE,
                "sequence_length": sequence_length,
                "labels": list(MOTION_LABELS),
                "temperature": round(temperature, 6),
                "evaluation": evaluation,
                "deployment_gate": {
                    "status": "blocked",
                    "reason": "Local motion metrics do not validate cross-camera passage events; run labelled real-camera event evaluation before enabling passage.",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _combine(episodes: Sequence[EpisodeSamples]) -> tuple[np.ndarray, np.ndarray]:
    if not episodes:
        raise ValueError("Split contains no usable samples")
    return np.concatenate([item.features for item in episodes]), np.concatenate(
        [item.labels for item in episodes]
    )


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent, axis=1, keepdims=True)


def _negative_log_likelihood(logits: np.ndarray, labels: np.ndarray) -> float:
    probabilities = _softmax(logits)
    chosen = probabilities[np.arange(len(labels)), labels]
    return float(-np.mean(np.log(np.clip(chosen, 1e-8, 1.0))))


def _expected_calibration_error(confidence: np.ndarray, correct: np.ndarray) -> float:
    error = 0.0
    for lower in np.linspace(0.0, 0.9, 10):
        upper = lower + 0.1
        members = (confidence >= lower) & (
            confidence <= upper if upper == 1.0 else confidence < upper
        )
        if np.any(members):
            error += abs(float(np.mean(correct[members])) - float(np.mean(confidence[members]))) * float(np.mean(members))
    return error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    samples = load_episode_samples(load_jsonl(args.episodes))
    partitions = split_episodes(
        samples,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    train_features, train_labels = _combine(partitions["train"])
    validation_features, validation_labels = _combine(partitions["validation"])
    test_features, test_labels = _combine(partitions["test"])
    model = train(
        train_features,
        train_labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    validation_logits = predict_logits(model, validation_features)
    temperature = fit_temperature(validation_logits, validation_labels)
    report = {
        "feature_version": FEATURE_VERSION,
        "split_unit": "episode",
        "seed": args.seed,
        "partitions": {
            name: {
                "episodes": [item.episode_id for item in items],
                "episode_count": len(items),
                "samples": int(sum(len(item.labels) for item in items)),
                "classes": Counter(
                    int(label) for item in items for label in item.labels.tolist()
                ),
            }
            for name, items in partitions.items()
        },
        "temperature": round(temperature, 6),
        "validation": evaluation_report(
            validation_logits, validation_labels, temperature=temperature
        ),
        "test": evaluation_report(
            predict_logits(model, test_features), test_labels, temperature=temperature
        ),
        "deployment_gate": {
            "status": "blocked",
            "reason": "This report measures local state labels only. It cannot approve passage without a separate real dual-camera event test.",
        },
    }
    export(
        model,
        args.output,
        train_features.shape[1],
        temperature=temperature,
        evaluation=report,
    )
    report_path = args.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, default=int) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, default=int))


if __name__ == "__main__":
    main()
