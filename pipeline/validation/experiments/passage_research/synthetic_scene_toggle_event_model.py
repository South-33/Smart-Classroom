"""Dense state-transition passage learner for the two fixed cameras.

Sparse event pulses are converted into a persistent five-state target. The
state starts ``initial``. Every truth crossing toggles a parity bit and carries
the latest direction, so repeated same-direction crossings remain distinct:
``initial -> odd_entry -> even_entry``. Runtime emits an event only when the
predicted parity changes. No score threshold, cooldown, or temporal NMS is used.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import copy
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from .synthetic_scene_event_model import (
    CacheData,
    FeatureConfig,
    _match_world_events,
    build_scene_features,
    load_cache,
)


ARCHITECTURE = "stateful_scene_toggle_gru_v1"
STATE_NAMES = ("initial", "odd_entry", "odd_exit", "even_entry", "even_exit")
STATE_TO_INDEX = {name: index for index, name in enumerate(STATE_NAMES)}


def _legal_transition_mask() -> np.ndarray:
    mask = np.zeros((len(STATE_NAMES), len(STATE_NAMES)), dtype=bool)
    mask[STATE_TO_INDEX["initial"], [
        STATE_TO_INDEX["initial"],
        STATE_TO_INDEX["odd_entry"],
        STATE_TO_INDEX["odd_exit"],
    ]] = True
    for source in (STATE_TO_INDEX["odd_entry"], STATE_TO_INDEX["odd_exit"]):
        mask[source, [source, STATE_TO_INDEX["even_entry"], STATE_TO_INDEX["even_exit"]]] = True
    for source in (STATE_TO_INDEX["even_entry"], STATE_TO_INDEX["even_exit"]):
        mask[source, [source, STATE_TO_INDEX["odd_entry"], STATE_TO_INDEX["odd_exit"]]] = True
    return mask


def estimate_transition_matrix(
    cache: CacheData,
    *,
    config: FeatureConfig,
) -> np.ndarray:
    """Estimate the causal toggle-state transition prior from training labels.

    Add-one smoothing is applied only to semantically legal transitions so the
    decoder supports unseen future toggles without inventing illegal state jumps.
    """

    legal = _legal_transition_mask()
    counts = np.zeros_like(legal, dtype=np.float64)
    for runtime_record, label_record in zip(cache.runtime_records, cache.label_records):
        _features, timestamps = build_scene_features(runtime_record, config=config)
        targets = build_toggle_targets(timestamps, label_record, config=config)
        for source, destination in zip(targets[:-1], targets[1:]):
            source_index = int(source)
            destination_index = int(destination)
            if not legal[source_index, destination_index]:
                raise RuntimeError(
                    f"synthetic toggle target used illegal transition "
                    f"{STATE_NAMES[source_index]}->{STATE_NAMES[destination_index]}"
                )
            counts[source_index, destination_index] += 1.0
    smoothed = np.where(legal, counts + 1.0, 0.0)
    return smoothed / smoothed.sum(axis=1, keepdims=True)


def _state_index(parity: int, direction: str) -> int:
    return STATE_TO_INDEX[f"{'odd' if parity else 'even'}_{direction}"]


def _state_payload(index: int) -> tuple[int | None, str | None]:
    name = STATE_NAMES[int(index)]
    if name == "initial":
        return None, None
    parity_name, direction = name.split("_", maxsplit=1)
    return (1 if parity_name == "odd" else 0), direction


def build_toggle_targets(
    timestamps_ms: np.ndarray,
    label_record: Mapping[str, Any],
    *,
    config: FeatureConfig,
) -> np.ndarray:
    targets = np.zeros(len(timestamps_ms), dtype=np.int64)
    timestamp_list = timestamps_ms.tolist()
    events = sorted(
        label_record["labels"]["events"],
        key=lambda event: float(event["timestamp_ms"]),
    )
    parity = 0
    previous_step = 0
    current_state = STATE_TO_INDEX["initial"]
    for event_index, event in enumerate(events):
        decision_ms = float(event["timestamp_ms"]) + config.decision_delay_ms
        step = bisect_left(timestamp_list, decision_ms)
        if step >= len(targets):
            raise RuntimeError(
                f"toggle event falls outside runtime sequence: {label_record['sample_id']}:{event_index}"
            )
        if step < previous_step:
            raise RuntimeError("toggle event order moved backwards")
        targets[previous_step:step] = current_state
        parity ^= 1
        current_state = _state_index(parity, str(event["direction"]))
        previous_step = step
    targets[previous_step:] = current_state
    return targets


class ToggleSceneGRU(nn.Module):
    def __init__(self, *, input_size: int, hidden_size: int = 48) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, len(STATE_NAMES))

    def forward(
        self,
        features: torch.Tensor,
        *,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        values = self.input_norm(features)
        if lengths is None:
            recurrent, _hidden = self.gru(values)
        else:
            packed = pack_padded_sequence(
                values,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            recurrent_packed, _hidden = self.gru(packed)
            recurrent, _ = pad_packed_sequence(
                recurrent_packed,
                batch_first=True,
                total_length=features.shape[1],
            )
        return self.head(recurrent)


class ToggleWorldDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, cache: CacheData, *, config: FeatureConfig) -> None:
        self.rows: list[tuple[np.ndarray, np.ndarray]] = []
        state_counts: Counter[str] = Counter()
        scene_bytes = 0
        for runtime_record, label_record in zip(cache.runtime_records, cache.label_records):
            features, timestamps = build_scene_features(runtime_record, config=config)
            targets = build_toggle_targets(timestamps, label_record, config=config)
            self.rows.append((features, targets))
            scene_bytes += features.nbytes
            for index, count in enumerate(np.bincount(targets, minlength=len(STATE_NAMES))):
                state_counts[STATE_NAMES[index]] += int(count)
        self.stats = {
            "worlds": len(self.rows),
            "ticks": int(sum(len(targets) for _features, targets in self.rows)),
            "state_counts": dict(state_counts),
            "stored_scene_bytes": int(scene_bytes),
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        features, targets = self.rows[index]
        return torch.from_numpy(features), torch.from_numpy(targets)


def _collate_worlds(
    rows: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([len(targets) for _features, targets in rows], dtype=torch.int64)
    max_length = int(lengths.max())
    feature_count = int(rows[0][0].shape[1])
    features = torch.zeros((len(rows), max_length, feature_count), dtype=torch.float32)
    targets = torch.full((len(rows), max_length), -100, dtype=torch.int64)
    for row_index, (row_features, row_targets) in enumerate(rows):
        length = len(row_targets)
        features[row_index, :length] = row_features
        targets[row_index, :length] = row_targets
    return features, targets, lengths


def decode_toggle_events(
    logits: torch.Tensor,
    timestamps_ms: np.ndarray,
    *,
    decision_delay_ms: float,
    transition_matrix: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    if transition_matrix is None:
        states = torch.argmax(logits, dim=-1).cpu().tolist()
    else:
        emissions = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
        matrix = np.asarray(transition_matrix, dtype=np.float64)
        expected_shape = (len(STATE_NAMES), len(STATE_NAMES))
        if matrix.shape != expected_shape:
            raise ValueError(f"transition matrix must have shape {expected_shape}, got {matrix.shape}")
        posterior = np.zeros(len(STATE_NAMES), dtype=np.float64)
        posterior[STATE_TO_INDEX["initial"]] = 1.0
        filtered_states: list[int] = []
        for emission in emissions:
            posterior = (posterior @ matrix) * emission
            normalizer = float(posterior.sum())
            if normalizer <= 0.0 or not np.isfinite(normalizer):
                raise RuntimeError("toggle state filter produced an invalid posterior")
            posterior /= normalizer
            filtered_states.append(int(np.argmax(posterior)))
        states = filtered_states
    events: list[dict[str, Any]] = []
    previous_parity: int | None = 0
    for step, state_index in enumerate(states):
        parity, direction = _state_payload(int(state_index))
        if parity is None:
            continue
        if parity != previous_parity:
            events.append(
                {
                    "direction": str(direction),
                    "timestamp_ms": float(timestamps_ms[step]) - decision_delay_ms,
                }
            )
        previous_parity = parity
    return events


def train_model(
    cache: CacheData,
    *,
    config: FeatureConfig,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    hidden_size: int = 48,
) -> tuple[ToggleSceneGRU, dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dataset = ToggleWorldDataset(cache, config=config)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=_collate_worlds,
    )
    model = ToggleSceneGRU(input_size=config.feature_count, hidden_size=hidden_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss(ignore_index=-100)
    losses: list[float] = []
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        ticks = 0
        for features, targets, lengths in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, lengths=lengths)
            loss = loss_function(logits.reshape(-1, len(STATE_NAMES)), targets.reshape(-1))
            loss.backward()
            optimizer.step()
            valid_ticks = int(lengths.sum())
            total_loss += float(loss.detach()) * valid_ticks
            ticks += valid_ticks
        epoch_loss = total_loss / max(1, ticks)
        losses.append(epoch_loss)
        print(
            f"toggle GRU epoch {epoch + 1}/{epochs}: loss={epoch_loss:.8f}",
            file=sys.stderr,
            flush=True,
        )
    return model, {
        "dataset": dataset.stats,
        "epoch_losses": losses,
        "loss": "state_cross_entropy",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }


def evaluate_model(
    model: ToggleSceneGRU,
    cache: CacheData,
    *,
    config: FeatureConfig,
    tolerance_ms: float = 1500.0,
    transition_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    model.eval()
    totals = Counter()
    family_totals: dict[str, Counter[str]] = defaultdict(Counter)
    world_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for runtime_record, label_record in zip(cache.runtime_records, cache.label_records):
            features, timestamps = build_scene_features(runtime_record, config=config)
            logits = model(torch.from_numpy(features).unsqueeze(0))[0]
            predicted_events = decode_toggle_events(
                logits,
                timestamps,
                decision_delay_ms=config.decision_delay_ms,
                transition_matrix=transition_matrix,
            )
            truth_events = list(label_record["labels"]["events"])
            score = _match_world_events(truth_events, predicted_events, tolerance_ms=tolerance_ms)
            totals.update(score)
            family = str(label_record.get("diagnostics", {}).get("family", "unknown"))
            family_totals[family]["worlds"] += 1
            family_totals[family]["truth"] += len(truth_events)
            for key in ("correct", "missed", "predicted", "wrong_direction", "duplicate", "invented"):
                family_totals[family][key] += int(score[key])
            world_rows.append({"sample_id": runtime_record["sample_id"], **score})
    unsafe = totals["wrong_direction"] + totals["duplicate"] + totals["invented"]
    truth_count = totals["correct"] + totals["missed"]
    predicted_count = totals["predicted"]
    return {
        "worlds": len(cache.runtime_records),
        "events": {
            "truth": truth_count,
            "correct": totals["correct"],
            "missed": totals["missed"],
            "predicted": predicted_count,
            "recall": totals["correct"] / truth_count if truth_count else None,
            "precision": totals["correct"] / predicted_count if predicted_count else None,
        },
        "safety": {
            "wrong_direction_events": totals["wrong_direction"],
            "wrong_person_events": 0,
            "duplicate_events": totals["duplicate"],
            "invented_events": totals["invented"],
            "unsafe_event_count": unsafe,
            "passes_zero_unsafe_event_gate": unsafe == 0,
            "wrong_person_possible_by_model_contract": False,
        },
        "identity_attribution": "none",
        "matching_tolerance_ms": tolerance_ms,
        "decoder": "causal_transition_filtered_parity_change" if transition_matrix is not None else "parity_change",
        "family_scores": {
            family: dict(sorted(counts.items())) for family, counts in sorted(family_totals.items())
        },
        "world_scores": world_rows,
    }


def _metadata_path(model_path: Path) -> Path:
    return model_path.with_suffix(f"{model_path.suffix}.json")


def save_model(
    model: ToggleSceneGRU,
    model_path: Path,
    *,
    config: FeatureConfig,
    train_cache: CacheData,
    train_stats: Mapping[str, Any],
) -> dict[str, Any]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    transition_matrix = estimate_transition_matrix(train_cache, config=config)
    metadata = {
        "schema_version": 1,
        "architecture": ARCHITECTURE,
        "feature_config": asdict(config),
        "input_size": config.feature_count,
        "hidden_size": int(model.gru.hidden_size),
        "state_names": list(STATE_NAMES),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "train_cache": {
            "split": train_cache.manifest["split"],
            "runtime_content_sha256": train_cache.manifest["files"]["runtime"]["content_sha256"],
            "labels_content_sha256": train_cache.manifest["files"]["labels"]["content_sha256"],
        },
        "train_stats": train_stats,
        "state_transition_model": {
            "method": "training_label_counts_add_one_on_legal_transitions",
            "matrix": transition_matrix.tolist(),
        },
        "runtime_contract": [
            "exactly two fixed cameras",
            "synthetic actor IDs are never model inputs",
            "crossings are decoded only from predicted parity changes",
            "same-direction crossings remain representable because parity toggles on every event",
            "causal state persistence is estimated from training-label transition counts",
            "no score threshold, cooldown, dwell threshold, or temporal NMS is used",
        ],
    }
    _metadata_path(model_path).write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def load_model(model_path: Path) -> tuple[ToggleSceneGRU, Mapping[str, Any], FeatureConfig]:
    metadata = json.loads(_metadata_path(model_path).read_text(encoding="utf-8"))
    if metadata.get("architecture") != ARCHITECTURE:
        raise RuntimeError(f"unexpected model architecture: {metadata.get('architecture')!r}")
    config = FeatureConfig(**metadata["feature_config"])
    model = ToggleSceneGRU(
        input_size=int(metadata["input_size"]),
        hidden_size=int(metadata["hidden_size"]),
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    return model, metadata, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train")
    train.add_argument("--cache", type=Path, required=True)
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=20260914)
    train.add_argument("--hidden-size", type=int, default=48)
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
            hidden_size=args.hidden_size,
        )
        metadata = save_model(model, args.model, config=config, train_cache=cache, train_stats=train_stats)
        print(json.dumps({"model": metadata, "training": train_stats}, indent=2, sort_keys=True))
        return

    model, metadata, config = load_model(args.model)
    cache = load_cache(args.cache)
    transition_payload = metadata.get("state_transition_model")
    transition_matrix = None
    if transition_payload is not None:
        transition_matrix = np.asarray(transition_payload["matrix"], dtype=np.float64)
    score = evaluate_model(
        model,
        cache,
        config=config,
        tolerance_ms=args.tolerance_ms,
        transition_matrix=transition_matrix,
    )
    payload = {
        "model": {"path": str(args.model), "architecture": metadata["architecture"], "train_cache": metadata["train_cache"]},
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
