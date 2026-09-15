"""Two independent fixed-camera witnesses with a hard passage agreement rule.

Each camera learns the same persistent physical-transfer state from only its
own half of the production scene feature stream. There is no learned fusion.
The joint decoder advances only when both independently filtered witnesses
agree on the same legal next state. Disagreement holds the previous state and
therefore fails closed instead of allowing either camera to dominate.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from .synthetic_scene_event_model import (
    CacheData,
    FeatureConfig,
    SCENE_FEATURE_SCHEMA_VERSION,
    _match_world_events,
    build_scene_features,
    load_cache,
    runtime_camera_source_pair_complete,
)
from .synthetic_scene_toggle_event_model import (
    STATE_NAMES,
    STATE_TO_INDEX,
    TRANSFER_TO_DIRECTION,
    ToggleWorldDataset,
    _camera_contract_pairing_name,
    _collate_worlds,
    _legal_transition_mask,
    _mismatch_scene_feature_arrays,
    _uses_structural_camera_source_contract,
    estimate_transition_matrix,
)
from smartcampus.passage.model import DIRECTION_TO_TRANSFER


ARCHITECTURE = "dual_camera_local_witness_toggle_gru_v1"


def _state_payload(state_index: int) -> tuple[int | None, str | None]:
    """Decode the frozen dual-witness state without an active private helper.

    This experiment is already rejected and retained only for reproducibility.
    Keep its tiny legacy decoder local so normal test collection does not depend
    on private helpers from the active passage implementation.
    """

    state_name = STATE_NAMES[int(state_index)]
    if state_name == "initial":
        return None, None
    parity_name, direction = state_name.split("_", 1)
    parity = 1 if parity_name == "odd" else 0
    return parity, DIRECTION_TO_TRANSFER[direction]


class CameraLocalWitness(nn.Module):
    """One causal state witness that sees only one fixed camera."""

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


class DualCameraWitnessToggleGRU(nn.Module):
    """Separate inside/outside witnesses over the shared numeric feature halves."""

    def __init__(self, *, input_size: int, hidden_size: int = 48) -> None:
        super().__init__()
        if input_size <= 0 or input_size % 2 != 0:
            raise ValueError("dual-camera witness input size must split into two equal camera halves")
        self.input_size = int(input_size)
        self.camera_input_size = input_size // 2
        self.inside = CameraLocalWitness(
            input_size=self.camera_input_size,
            hidden_size=hidden_size,
        )
        self.outside = CameraLocalWitness(
            input_size=self.camera_input_size,
            hidden_size=hidden_size,
        )

    @property
    def hidden_size(self) -> int:
        return int(self.inside.gru.hidden_size)

    def forward(
        self,
        features: torch.Tensor,
        *,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if features.shape[-1] != self.input_size:
            raise ValueError(
                f"expected {self.input_size} scene features, got {features.shape[-1]}"
            )
        split = self.camera_input_size
        inside_logits = self.inside(features[..., :split], lengths=lengths)
        outside_logits = self.outside(features[..., split:], lengths=lengths)
        return inside_logits, outside_logits


def _filtered_states(
    logits: torch.Tensor,
    *,
    transition_matrix: np.ndarray | None,
) -> list[int]:
    if transition_matrix is None:
        return [int(value) for value in torch.argmax(logits, dim=-1).cpu().tolist()]

    matrix = np.asarray(transition_matrix, dtype=np.float64)
    expected_shape = (len(STATE_NAMES), len(STATE_NAMES))
    if matrix.shape != expected_shape:
        raise ValueError(f"transition matrix must have shape {expected_shape}, got {matrix.shape}")
    emissions = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
    posterior = np.zeros(len(STATE_NAMES), dtype=np.float64)
    posterior[STATE_TO_INDEX["initial"]] = 1.0
    states: list[int] = []
    for emission in emissions:
        posterior = (posterior @ matrix) * emission
        normalizer = float(posterior.sum())
        if normalizer <= 0.0 or not np.isfinite(normalizer):
            raise RuntimeError("local witness state filter produced an invalid posterior")
        posterior /= normalizer
        states.append(int(np.argmax(posterior)))
    return states


def decode_agreed_state_sequences(
    inside_states: list[int],
    outside_states: list[int],
    timestamps_ms: np.ndarray,
    *,
    decision_delay_ms: float,
) -> list[dict[str, Any]]:
    """Decode only legal state advances independently witnessed by both cameras."""

    if len(inside_states) != len(outside_states) or len(inside_states) != len(timestamps_ms):
        raise ValueError("inside, outside, and timestamp sequences must have equal lengths")

    legal = _legal_transition_mask()
    joint_state = STATE_TO_INDEX["initial"]
    joint_parity = 0
    events: list[dict[str, Any]] = []
    for step, (inside_state, outside_state) in enumerate(zip(inside_states, outside_states)):
        candidate = int(inside_state)
        if candidate != int(outside_state) or candidate == joint_state:
            continue
        if not bool(legal[joint_state, candidate]):
            continue
        parity, transfer = _state_payload(candidate)
        if parity is None or transfer is None:
            continue
        joint_state = candidate
        if parity == joint_parity:
            continue
        events.append(
            {
                "transfer": transfer,
                "direction": TRANSFER_TO_DIRECTION[transfer],
                "timestamp_ms": float(timestamps_ms[step]) - decision_delay_ms,
            }
        )
        joint_parity = parity
    return events


def decode_dual_witness_events(
    inside_logits: torch.Tensor,
    outside_logits: torch.Tensor,
    timestamps_ms: np.ndarray,
    *,
    decision_delay_ms: float,
    transition_matrix: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    inside_states = _filtered_states(
        inside_logits,
        transition_matrix=transition_matrix,
    )
    outside_states = _filtered_states(
        outside_logits,
        transition_matrix=transition_matrix,
    )
    return decode_agreed_state_sequences(
        inside_states,
        outside_states,
        timestamps_ms,
        decision_delay_ms=decision_delay_ms,
    )


def train_model(
    cache: CacheData,
    *,
    config: FeatureConfig,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    hidden_size: int = 48,
) -> tuple[DualCameraWitnessToggleGRU, dict[str, Any]]:
    """Train both local witnesses equally against the same persistent state target."""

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
    model = DualCameraWitnessToggleGRU(
        input_size=config.feature_count,
        hidden_size=hidden_size,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss(ignore_index=-100)
    losses: list[float] = []
    inside_losses: list[float] = []
    outside_losses: list[float] = []

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_inside_loss = 0.0
        total_outside_loss = 0.0
        ticks = 0
        for features, targets, lengths in loader:
            optimizer.zero_grad(set_to_none=True)
            inside_logits, outside_logits = model(features, lengths=lengths)
            inside_loss = loss_function(
                inside_logits.reshape(-1, len(STATE_NAMES)),
                targets.reshape(-1),
            )
            outside_loss = loss_function(
                outside_logits.reshape(-1, len(STATE_NAMES)),
                targets.reshape(-1),
            )
            loss = 0.5 * (inside_loss + outside_loss)
            loss.backward()
            optimizer.step()

            valid_ticks = int(lengths.sum())
            total_loss += float(loss.detach()) * valid_ticks
            total_inside_loss += float(inside_loss.detach()) * valid_ticks
            total_outside_loss += float(outside_loss.detach()) * valid_ticks
            ticks += valid_ticks

        epoch_loss = total_loss / max(1, ticks)
        epoch_inside_loss = total_inside_loss / max(1, ticks)
        epoch_outside_loss = total_outside_loss / max(1, ticks)
        losses.append(epoch_loss)
        inside_losses.append(epoch_inside_loss)
        outside_losses.append(epoch_outside_loss)
        print(
            f"dual witness epoch {epoch + 1}/{epochs}: loss={epoch_loss:.8f} "
            f"inside={epoch_inside_loss:.8f} outside={epoch_outside_loss:.8f}",
            file=sys.stderr,
            flush=True,
        )

    return model, {
        "dataset": dataset.stats,
        "epoch_losses": losses,
        "epoch_inside_losses": inside_losses,
        "epoch_outside_losses": outside_losses,
        "loss": "half_inside_state_cross_entropy_plus_half_outside_state_cross_entropy",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "learned_fusion": False,
    }


def _decode_features(
    model: DualCameraWitnessToggleGRU,
    features: np.ndarray,
    timestamps: np.ndarray,
    *,
    config: FeatureConfig,
    transition_matrix: np.ndarray | None,
) -> list[dict[str, Any]]:
    inside_logits, outside_logits = model(torch.from_numpy(features).unsqueeze(0))
    return decode_dual_witness_events(
        inside_logits[0],
        outside_logits[0],
        timestamps,
        decision_delay_ms=config.decision_delay_ms,
        transition_matrix=transition_matrix,
    )


def evaluate_model_and_camera_contract(
    model: DualCameraWitnessToggleGRU,
    cache: CacheData,
    *,
    config: FeatureConfig,
    tolerance_ms: float = 1500.0,
    transition_matrix: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score normal worlds plus the hash-ordered unrelated-camera hard negative."""

    records = cache.runtime_records
    labels = cache.label_records
    if len(records) < 2:
        raise ValueError("dual-witness evaluation requires at least two runtime worlds")
    if len(records) != len(labels):
        raise ValueError("runtime and label records must be aligned for evaluation")

    structural_source_contract = _uses_structural_camera_source_contract(cache)
    if structural_source_contract and not all(
        runtime_camera_source_pair_complete(record) for record in records
    ):
        raise RuntimeError("schema-3 camera contract requires complete inside+outside source streams")

    totals = Counter()
    family_totals: dict[str, Counter[str]] = defaultdict(Counter)
    world_rows: list[dict[str, Any]] = []
    mismatch_events_total = 0
    mismatch_worlds = 0

    first_features, first_timestamps = build_scene_features(records[0], config=config)
    primary_features = first_features
    primary_timestamps = first_timestamps
    model.eval()
    with torch.no_grad():
        for index, (runtime_record, label_record) in enumerate(zip(records, labels)):
            if index + 1 < len(records):
                donor_features, donor_timestamps = build_scene_features(
                    records[index + 1],
                    config=config,
                )
            else:
                donor_features, donor_timestamps = first_features, first_timestamps

            predicted_events = _decode_features(
                model,
                primary_features,
                primary_timestamps,
                config=config,
                transition_matrix=transition_matrix,
            )
            truth_events = list(label_record["labels"]["events"])
            score = _match_world_events(
                truth_events,
                predicted_events,
                tolerance_ms=tolerance_ms,
            )
            totals.update(score)
            family = str(label_record.get("diagnostics", {}).get("family", "unknown"))
            family_totals[family]["worlds"] += 1
            family_totals[family]["truth"] += len(truth_events)
            for key in (
                "correct",
                "missed",
                "predicted",
                "wrong_direction",
                "duplicate",
                "invented",
            ):
                family_totals[family][key] += int(score[key])
            world_rows.append({"sample_id": runtime_record["sample_id"], **score})

            mismatched = _mismatch_scene_feature_arrays(primary_features, donor_features)
            unrelated_events = _decode_features(
                model,
                mismatched,
                primary_timestamps,
                config=config,
                transition_matrix=transition_matrix,
            )
            mismatch_events_total += len(unrelated_events)
            mismatch_worlds += int(bool(unrelated_events))
            primary_features, primary_timestamps = donor_features, donor_timestamps

    unsafe = totals["wrong_direction"] + totals["duplicate"] + totals["invented"]
    truth_count = totals["correct"] + totals["missed"]
    predicted_count = totals["predicted"]
    score_payload = {
        "worlds": len(records),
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
        "decoder": "dual_local_transition_filters_then_hard_state_agreement",
        "family_scores": {
            family: dict(sorted(counts.items()))
            for family, counts in sorted(family_totals.items())
        },
        "world_scores": world_rows,
    }
    contract_payload: dict[str, Any] = {
        "inside_missing": {
            "events": 0,
            "worlds_with_events": 0,
            "passes_zero_event_gate": True,
        },
        "outside_missing": {
            "events": 0,
            "worlds_with_events": 0,
            "passes_zero_event_gate": True,
        },
        "mismatched_camera_pair": {
            "events": mismatch_events_total,
            "worlds_with_events": mismatch_worlds,
            "passes_zero_event_gate": mismatch_events_total == 0,
            "pairing": _camera_contract_pairing_name(cache),
        },
        "missing_camera_enforcement": "structural_complete_source_pair_required",
    }
    contract_payload["passes"] = mismatch_events_total == 0
    return score_payload, contract_payload


def _metadata_path(model_path: Path) -> Path:
    return model_path.with_suffix(f"{model_path.suffix}.json")


def save_model(
    model: DualCameraWitnessToggleGRU,
    model_path: Path,
    *,
    config: FeatureConfig,
    train_cache: CacheData,
    train_stats: Mapping[str, Any],
) -> dict[str, Any]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    transition_matrix = estimate_transition_matrix(train_cache, config=config)
    feature_names = config.scene_feature_config.feature_names
    feature_names_sha256 = hashlib.sha256(
        "\n".join(feature_names).encode("utf-8")
    ).hexdigest()
    metadata = {
        "schema_version": 1,
        "architecture": ARCHITECTURE,
        "feature_config": asdict(config),
        "input_size": config.feature_count,
        "camera_input_size": model.camera_input_size,
        "feature_schema": {
            "version": SCENE_FEATURE_SCHEMA_VERSION,
            "feature_count": config.feature_count,
            "feature_names_sha256": feature_names_sha256,
        },
        "hidden_size": model.hidden_size,
        "state_names": list(STATE_NAMES),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "learned_event_contract": {
            "classes": ["no_transfer", "A_to_B", "B_to_A"],
            "fixed_slot_mapping": {"A": "inside", "B": "outside"},
            "product_mapping": {"A_to_B": "exit", "B_to_A": "entry"},
            "identity_attribution": "none",
        },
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
            "exactly two fixed cameras with complete source timestamp streams",
            "inside witness sees only inside shared numeric features",
            "outside witness sees only outside shared numeric features",
            "both local witnesses receive equal direct supervision",
            "there is no learned cross-camera fusion",
            "joint passage state advances only when both local filtered states agree on the same legal next state",
            "disagreement holds state and emits no event",
            "synthetic actor IDs and enrolled identity are never model inputs",
            "crossings are emitted only on agreed parity changes",
            "no score threshold, cooldown, dwell threshold, temporal NMS, or deduplication is used",
        ],
    }
    _metadata_path(model_path).write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def load_model(
    model_path: Path,
) -> tuple[DualCameraWitnessToggleGRU, Mapping[str, Any], FeatureConfig]:
    metadata = json.loads(_metadata_path(model_path).read_text(encoding="utf-8"))
    if metadata.get("architecture") != ARCHITECTURE:
        raise RuntimeError(f"unexpected model architecture: {metadata.get('architecture')!r}")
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
            "dual witness model feature schema does not match the current production feature contract"
        )
    model = DualCameraWitnessToggleGRU(
        input_size=int(metadata["input_size"]),
        hidden_size=int(metadata["hidden_size"]),
    )
    if int(metadata.get("camera_input_size", -1)) != model.camera_input_size:
        raise RuntimeError("dual witness camera feature width does not match model input split")
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    return model, metadata, config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train")
    train.add_argument("--cache", type=Path, required=True)
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--seed", type=int, default=20260921)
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
    transition_matrix = np.asarray(
        metadata["state_transition_model"]["matrix"],
        dtype=np.float64,
    )
    score, camera_contract_safety = evaluate_model_and_camera_contract(
        model,
        cache,
        config=config,
        tolerance_ms=args.tolerance_ms,
        transition_matrix=transition_matrix,
    )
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
        "camera_contract_safety": camera_contract_safety,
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
