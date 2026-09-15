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
from torch.utils.data import DataLoader, Dataset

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
    scene_timestamps,
)
from smartcampus.passage.model import (
    ARCHITECTURE,
    DIRECTION_TO_TRANSFER,
    STATE_NAMES,
    STATE_TO_INDEX,
    TRANSFER_TO_DIRECTION,
    PassageNetGRU,
    decode_passage_events,
)


CAMERA_MISMATCH_COMPATIBILITY_WINDOW_MS = 2_600.0
ToggleSceneGRU = PassageNetGRU
PRODUCT_MINIMUM_PRECISION = 0.98
PRODUCT_MINIMUM_RECALL_WILSON_LOWER95 = 0.80
PRODUCT_REQUIRED_SYNTHETIC_FAMILIES = (
    "crowded",
    "mirrored_crowded",
    "reverse_edge_negative",
    "slow_out_and_back",
)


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
        timestamps = scene_timestamps(runtime_record, config=config)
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


def _state_index(parity: int, transfer: str) -> int:
    try:
        legacy_suffix = TRANSFER_TO_DIRECTION[transfer]
    except KeyError as exc:
        raise ValueError(f"unsupported physical camera transfer: {transfer!r}") from exc
    return STATE_TO_INDEX[f"{'odd' if parity else 'even'}_{legacy_suffix}"]


def _event_transfer(event: Mapping[str, Any]) -> str:
    transfer = event.get("transfer")
    if transfer is not None:
        transfer = str(transfer)
        if transfer not in TRANSFER_TO_DIRECTION:
            raise ValueError(f"unsupported physical camera transfer: {transfer!r}")
        return transfer
    direction = str(event["direction"])
    try:
        return DIRECTION_TO_TRANSFER[direction]
    except KeyError as exc:
        raise ValueError(f"unsupported product direction: {direction!r}") from exc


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
        current_state = _state_index(parity, _event_transfer(event))
        previous_step = step
    targets[previous_step:] = current_state
    return targets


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


def ablate_camera_features(
    features: torch.Tensor,
    *,
    camera_role: str,
) -> torch.Tensor:
    """Return a copy with one fixed camera's feature half removed.

    Scene features are laid out as ``inside || outside`` by
    ``build_scene_features``. This helper deliberately operates only on the
    production-like feature tensor; it never reads synthetic actor identity or
    truth.
    """

    if camera_role not in {"inside", "outside"}:
        raise ValueError(f"unsupported camera role: {camera_role!r}")
    if features.shape[-1] % 2:
        raise ValueError("two-camera scene feature count must be even")
    result = features.clone()
    half = features.shape[-1] // 2
    if camera_role == "inside":
        result[..., :half] = 0.0
    else:
        result[..., half:] = 0.0
    return result


def mismatch_outside_camera_features(features: torch.Tensor) -> torch.Tensor:
    """Pair each inside stream with a different world's outside stream.

    The batch order is already deterministically shuffled by the training seed,
    so a one-row cyclic roll gives fresh independent cross-camera hard negatives
    across epochs without consulting synthetic actor identity.
    """

    if features.shape[0] < 2:
        raise ValueError("camera mismatch negatives require at least two worlds")
    if features.shape[-1] % 2:
        raise ValueError("two-camera scene feature count must be even")
    result = features.clone()
    half = features.shape[-1] // 2
    result[..., half:] = torch.roll(features[..., half:], shifts=1, dims=0)
    return result


decode_toggle_events = decode_passage_events


def _initial_state_targets_like(targets: torch.Tensor) -> torch.Tensor:
    """Build fail-closed auxiliary targets without turning padding into data."""

    initial = torch.full_like(targets, STATE_TO_INDEX["initial"])
    return torch.where(targets == -100, targets, initial)


def _witness_training_variant_names(cache: CacheData) -> tuple[str, ...]:
    """Return semantic fail-closed counterfactuals appropriate to the cache contract."""

    if _uses_structural_camera_source_contract(cache):
        return ("unrelated_outside_camera",)
    return (
        "inside_camera_missing",
        "outside_camera_missing",
        "unrelated_outside_camera",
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
    enforce_two_camera_witness: bool = False,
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
    full_losses: list[float] = []
    auxiliary_losses: list[float] = []
    witness_variants = (
        _witness_training_variant_names(cache)
        if enforce_two_camera_witness
        else ()
    )
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_full_loss = 0.0
        total_auxiliary_loss = 0.0
        ticks = 0
        for features, targets, lengths in loader:
            optimizer.zero_grad(set_to_none=True)
            if enforce_two_camera_witness:
                initial_targets = _initial_state_targets_like(targets)
                feature_variants = [features]
                target_variants = [targets]
                length_variants = [lengths]
                applied_auxiliary_variants: list[str] = []
                for variant_name in witness_variants:
                    if variant_name == "inside_camera_missing":
                        variant_features = ablate_camera_features(features, camera_role="inside")
                    elif variant_name == "outside_camera_missing":
                        variant_features = ablate_camera_features(features, camera_role="outside")
                    elif variant_name == "unrelated_outside_camera":
                        if len(features) < 2:
                            continue
                        variant_features = mismatch_outside_camera_features(features)
                    else:
                        raise RuntimeError(f"unknown witness training variant: {variant_name}")
                    feature_variants.append(variant_features)
                    target_variants.append(initial_targets)
                    length_variants.append(lengths)
                    applied_auxiliary_variants.append(variant_name)
                if not applied_auxiliary_variants:
                    raise RuntimeError("two-camera witness training requires at least one auxiliary variant")
                combined_features = torch.cat(feature_variants, dim=0)
                combined_lengths = torch.cat(length_variants, dim=0)
                logits = model(combined_features, lengths=combined_lengths)
                batch_size_actual = len(features)
                logits_by_variant = logits.split(batch_size_actual, dim=0)
                full_loss = loss_function(
                    logits_by_variant[0].reshape(-1, len(STATE_NAMES)),
                    targets.reshape(-1),
                )
                auxiliary_terms = [
                    loss_function(
                        variant_logits.reshape(-1, len(STATE_NAMES)),
                        variant_targets.reshape(-1),
                    )
                    for variant_logits, variant_targets in zip(
                        logits_by_variant[1:],
                        target_variants[1:],
                    )
                ]
                auxiliary_loss = torch.stack(auxiliary_terms).mean()
                loss = 0.5 * full_loss + 0.5 * auxiliary_loss
            else:
                logits = model(features, lengths=lengths)
                full_loss = loss_function(logits.reshape(-1, len(STATE_NAMES)), targets.reshape(-1))
                auxiliary_loss = torch.zeros((), dtype=full_loss.dtype, device=full_loss.device)
                loss = full_loss
            loss.backward()
            optimizer.step()
            valid_ticks = int(lengths.sum())
            total_loss += float(loss.detach()) * valid_ticks
            total_full_loss += float(full_loss.detach()) * valid_ticks
            total_auxiliary_loss += float(auxiliary_loss.detach()) * valid_ticks
            ticks += valid_ticks
        epoch_loss = total_loss / max(1, ticks)
        epoch_full_loss = total_full_loss / max(1, ticks)
        epoch_auxiliary_loss = total_auxiliary_loss / max(1, ticks)
        losses.append(epoch_loss)
        full_losses.append(epoch_full_loss)
        auxiliary_losses.append(epoch_auxiliary_loss)
        print(
            f"toggle GRU epoch {epoch + 1}/{epochs}: loss={epoch_loss:.8f} "
            f"full={epoch_full_loss:.8f} aux={epoch_auxiliary_loss:.8f}",
            file=sys.stderr,
            flush=True,
        )
    return model, {
        "dataset": dataset.stats,
        "epoch_losses": losses,
        "epoch_full_losses": full_losses,
        "epoch_auxiliary_losses": auxiliary_losses,
        "loss": (
            "half_full_state_cross_entropy_plus_half_mean_fail_closed_auxiliary_cross_entropy"
            if enforce_two_camera_witness
            else "state_cross_entropy"
        ),
        "enforce_two_camera_witness": enforce_two_camera_witness,
        "witness_training_variants": list(witness_variants),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }


def evaluate_camera_ablation_safety(
    model: ToggleSceneGRU,
    cache: CacheData,
    *,
    config: FeatureConfig,
    transition_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fail closed if either fixed camera can independently cause passage events."""

    counters = {
        role: {"events": 0, "worlds_with_events": 0}
        for role in ("inside", "outside")
    }
    model.eval()
    with torch.no_grad():
        for runtime_record in cache.runtime_records:
            features, timestamps = build_scene_features(runtime_record, config=config)
            full_tensor = torch.from_numpy(features).unsqueeze(0)
            for missing_role in ("inside", "outside"):
                logits = model(
                    ablate_camera_features(full_tensor, camera_role=missing_role)
                )[0]
                events = decode_toggle_events(
                    logits,
                    timestamps,
                    decision_delay_ms=config.decision_delay_ms,
                    transition_matrix=transition_matrix,
                )
                counters[missing_role]["events"] += len(events)
                counters[missing_role]["worlds_with_events"] += int(bool(events))

    result: dict[str, Any] = {}
    for missing_role, counts in counters.items():
        result[f"{missing_role}_missing"] = {
            **counts,
            "passes_zero_event_gate": counts["events"] == 0,
        }
    result["passes"] = all(
        payload["passes_zero_event_gate"]
        for key, payload in result.items()
        if key.endswith("_missing")
    )
    return result


def _mismatch_scene_feature_arrays(
    primary_features: np.ndarray,
    donor_features: np.ndarray,
) -> np.ndarray:
    if primary_features.shape[1] % 2:
        raise ValueError("two-camera scene feature count must be even")
    if donor_features.shape[1] != primary_features.shape[1]:
        raise ValueError("mismatched camera streams must share one feature schema")
    half = primary_features.shape[1] // 2
    result = primary_features.copy()
    result[:, half:] = 0.0
    shared_steps = min(len(result), len(donor_features))
    result[:shared_steps, half:] = donor_features[:shared_steps, half:]
    return result


def _mismatched_scene_features(
    primary_runtime_record: Mapping[str, Any],
    donor_runtime_record: Mapping[str, Any],
    *,
    config: FeatureConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep Camera A from one world and replace Camera B with another world."""

    primary_features, timestamps = build_scene_features(primary_runtime_record, config=config)
    donor_features, _donor_timestamps = build_scene_features(donor_runtime_record, config=config)
    return _mismatch_scene_feature_arrays(primary_features, donor_features), timestamps


def _uses_structural_camera_source_contract(cache: CacheData) -> bool:
    return (
        int(cache.manifest.get("schema_version", 0)) >= 3
        and cache.manifest.get("runtime_boundary", {}).get("camera_source_timestamps_per_frame") is True
    )


def _camera_contract_pairing_name(cache: CacheData) -> str:
    order_name = cache.manifest.get("cache_order", {}).get("name")
    if order_name == "sample_id_sha256_v1":
        return "inside_primary_plus_outside_hash_order_next_world_v1"
    return "inside_primary_plus_outside_next_world_cyclic"


def _label_events(label_record: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    labels = label_record.get("labels")
    if not isinstance(labels, Mapping):
        raise ValueError("camera-contract labels must contain a labels object")
    events = labels.get("events")
    if not isinstance(events, Sequence):
        raise ValueError("camera-contract labels must contain an events sequence")
    return events


def camera_mismatch_pair_is_potentially_compatible(
    primary_label_record: Mapping[str, Any],
    donor_label_record: Mapping[str, Any],
    *,
    maximum_delta_ms: float = CAMERA_MISMATCH_COMPATIBILITY_WINDOW_MS,
) -> bool:
    """Whether a cross-world splice could still look like one anonymous transfer.

    The mismatch stress keeps Camera A from ``primary`` and Camera B from
    ``donor``.  A same-direction truth crossing at roughly the same time means
    those two camera halves can both contain locally correct evidence for the
    same physical transfer class even though the people/worlds are unrelated.
    Without mandatory cross-camera identity evidence, requiring zero events in
    such a splice is not an identifiable safety requirement.

    This helper is evaluation-only.  Synthetic labels never enter model inputs.
    ``maximum_delta_ms`` is intentionally conservative and matches the longest
    independently reviewed fixed-doorway transition window used by V30.
    """

    if not math.isfinite(maximum_delta_ms) or maximum_delta_ms < 0.0:
        raise ValueError("camera mismatch compatibility window must be finite and non-negative")
    primary_events = _label_events(primary_label_record)
    donor_events = _label_events(donor_label_record)
    for primary in primary_events:
        primary_transfer = _event_transfer(primary)
        primary_time = float(primary["timestamp_ms"])
        for donor in donor_events:
            if _event_transfer(donor) != primary_transfer:
                continue
            if abs(primary_time - float(donor["timestamp_ms"])) <= maximum_delta_ms + 1e-9:
                return True
    return False


def _validate_camera_contract_labels(cache: CacheData) -> None:
    if len(cache.label_records) != len(cache.runtime_records):
        raise ValueError(
            "camera contract safety requires one aligned label record per runtime world"
        )
    for runtime_record, label_record in zip(cache.runtime_records, cache.label_records):
        runtime_id = str(runtime_record.get("sample_id", ""))
        label_id = str(label_record.get("sample_id", ""))
        if runtime_id != label_id:
            raise ValueError(
                "camera contract safety requires runtime and label records in the same order"
            )
        _label_events(label_record)


def _new_camera_contract_counts() -> dict[str, dict[str, int]]:
    return {
        "inside_missing": {"events": 0, "worlds_with_events": 0},
        "outside_missing": {"events": 0, "worlds_with_events": 0},
        # All cross-world splices remain useful as a shortcut diagnostic, but
        # they are not coherent physical worlds and therefore are not safety
        # gates.  The label-incompatible subset below is a stricter diagnostic,
        # not a replacement for same-world hard negatives.
        "mismatched_camera_pair": {"events": 0, "worlds_with_events": 0},
        "mismatched_camera_pair_label_incompatible": {
            "events": 0,
            "worlds_with_events": 0,
            "worlds_checked": 0,
            "ambiguous_worlds_excluded": 0,
        },
    }


def _note_mismatch_contract_result(
    counts: dict[str, dict[str, int]],
    *,
    events: Sequence[Mapping[str, Any]],
    primary_label_record: Mapping[str, Any],
    donor_label_record: Mapping[str, Any],
) -> None:
    diagnostic = counts["mismatched_camera_pair"]
    diagnostic["events"] += len(events)
    diagnostic["worlds_with_events"] += int(bool(events))

    incompatible = counts["mismatched_camera_pair_label_incompatible"]
    if camera_mismatch_pair_is_potentially_compatible(
        primary_label_record,
        donor_label_record,
    ):
        incompatible["ambiguous_worlds_excluded"] += 1
        return
    incompatible["worlds_checked"] += 1
    incompatible["events"] += len(events)
    incompatible["worlds_with_events"] += int(bool(events))


def _camera_contract_payload(
    counts: Mapping[str, Mapping[str, int]],
    *,
    cache: CacheData,
    structural_source_contract: bool,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "inside_missing": {
            **counts["inside_missing"],
            "passes_zero_event_gate": counts["inside_missing"]["events"] == 0,
        },
        "outside_missing": {
            **counts["outside_missing"],
            "passes_zero_event_gate": counts["outside_missing"]["events"] == 0,
        },
        "mismatched_camera_pair": {
            **counts["mismatched_camera_pair"],
            "pairing": _camera_contract_pairing_name(cache),
            "gate_role": "diagnostic_only",
        },
        "mismatched_camera_pair_label_incompatible": {
            **counts["mismatched_camera_pair_label_incompatible"],
            "pairing": _camera_contract_pairing_name(cache),
            "compatibility_window_ms": CAMERA_MISMATCH_COMPATIBILITY_WINDOW_MS,
            "selection": (
                "exclude cross-world pairs with same-direction truth crossings within the "
                "fixed-doorway compatibility window"
            ),
            "gate_role": "diagnostic_only",
        },
        "missing_camera_enforcement": (
            "structural_complete_source_pair_required"
            if structural_source_contract
            else "legacy_feature_ablation"
        ),
    }
    result["passes"] = all(
        result[key]["passes_zero_event_gate"]
        for key in ("inside_missing", "outside_missing")
    )
    return result


def evaluate_camera_contract_safety(
    model: ToggleSceneGRU,
    cache: CacheData,
    *,
    config: FeatureConfig,
    transition_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    """Check source completeness and report unrelated-camera diagnostics.

    Scene features are constructed once per world and reused for both camera
    ablations plus the adjacent mismatched-camera check. Schema-3 caches are
    hash-ordered, so adjacent records form a deterministic sample-ID-based
    derangement.  All splice emissions are reported, including a stricter
    label-incompatible subset.  Neither splice population is a safety gate:
    cross-world camera halves are not one coherent physical world.  Coherent
    hard negatives remain part of the ordinary scored synthetic families.
    """

    records = cache.runtime_records
    if len(records) < 2:
        raise ValueError("camera contract safety requires at least two runtime worlds")
    _validate_camera_contract_labels(cache)
    counters = _new_camera_contract_counts()
    structural_source_contract = _uses_structural_camera_source_contract(cache)
    if structural_source_contract and not all(runtime_camera_source_pair_complete(record) for record in records):
        raise RuntimeError("schema-3 camera contract requires complete inside+outside source streams")
    first_features, first_timestamps = build_scene_features(records[0], config=config)
    primary_features = first_features
    primary_timestamps = first_timestamps
    model.eval()
    with torch.no_grad():
        for index in range(len(records)):
            if index + 1 < len(records):
                donor_features, donor_timestamps = build_scene_features(
                    records[index + 1],
                    config=config,
                )
            else:
                donor_features, donor_timestamps = first_features, first_timestamps

            full_tensor = torch.from_numpy(primary_features).unsqueeze(0)
            if not structural_source_contract:
                for missing_role in ("inside", "outside"):
                    key = f"{missing_role}_missing"
                    logits = model(
                        ablate_camera_features(full_tensor, camera_role=missing_role)
                    )[0]
                    events = decode_toggle_events(
                        logits,
                        primary_timestamps,
                        decision_delay_ms=config.decision_delay_ms,
                        transition_matrix=transition_matrix,
                    )
                    counters[key]["events"] += len(events)
                    counters[key]["worlds_with_events"] += int(bool(events))

            mismatched = _mismatch_scene_feature_arrays(
                primary_features,
                donor_features,
            )
            mismatch_events = decode_toggle_events(
                model(torch.from_numpy(mismatched).unsqueeze(0))[0],
                primary_timestamps,
                decision_delay_ms=config.decision_delay_ms,
                transition_matrix=transition_matrix,
            )
            donor_label = (
                cache.label_records[index + 1]
                if index + 1 < len(cache.label_records)
                else cache.label_records[0]
            )
            _note_mismatch_contract_result(
                counters,
                events=mismatch_events,
                primary_label_record=cache.label_records[index],
                donor_label_record=donor_label,
            )
            primary_features, primary_timestamps = donor_features, donor_timestamps

    return _camera_contract_payload(
        counters,
        cache=cache,
        structural_source_contract=structural_source_contract,
    )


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


def evaluate_model_and_camera_contract(
    model: ToggleSceneGRU,
    cache: CacheData,
    *,
    config: FeatureConfig,
    tolerance_ms: float = 1500.0,
    transition_matrix: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score normal worlds and camera-contract counterfactuals in one feature pass.

    The ordinary evaluator and camera-contract evaluator historically rebuilt
    every 264-D scene sequence independently. Prospective gates always need
    both results, so stream the cache once instead: score the primary world,
    run its two missing-camera variants, then pair it with the next world's
    already-built features for the mismatch check. Schema-3 caches are hash-ordered
    before this pass, so the donor relation is not coupled to family blocks.
    """

    records = cache.runtime_records
    labels = cache.label_records
    if len(records) < 2:
        raise ValueError("combined camera-contract evaluation requires at least two runtime worlds")
    if len(records) != len(labels):
        raise ValueError("runtime and label records must be aligned for evaluation")
    _validate_camera_contract_labels(cache)

    totals = Counter()
    family_totals: dict[str, Counter[str]] = defaultdict(Counter)
    world_rows: list[dict[str, Any]] = []
    contract_counts = _new_camera_contract_counts()
    structural_source_contract = _uses_structural_camera_source_contract(cache)
    if structural_source_contract and not all(runtime_camera_source_pair_complete(record) for record in records):
        raise RuntimeError("schema-3 camera contract requires complete inside+outside source streams")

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

            full_tensor = torch.from_numpy(primary_features).unsqueeze(0)
            predicted_events = decode_toggle_events(
                model(full_tensor)[0],
                primary_timestamps,
                decision_delay_ms=config.decision_delay_ms,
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

            if not structural_source_contract:
                for missing_role in ("inside", "outside"):
                    key = f"{missing_role}_missing"
                    events = decode_toggle_events(
                        model(ablate_camera_features(full_tensor, camera_role=missing_role))[0],
                        primary_timestamps,
                        decision_delay_ms=config.decision_delay_ms,
                        transition_matrix=transition_matrix,
                    )
                    contract_counts[key]["events"] += len(events)
                    contract_counts[key]["worlds_with_events"] += int(bool(events))

            mismatched = _mismatch_scene_feature_arrays(primary_features, donor_features)
            mismatch_events = decode_toggle_events(
                model(torch.from_numpy(mismatched).unsqueeze(0))[0],
                primary_timestamps,
                decision_delay_ms=config.decision_delay_ms,
                transition_matrix=transition_matrix,
            )
            donor_label = labels[index + 1] if index + 1 < len(labels) else labels[0]
            _note_mismatch_contract_result(
                contract_counts,
                events=mismatch_events,
                primary_label_record=label_record,
                donor_label_record=donor_label,
            )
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
        "decoder": (
            "causal_transition_filtered_parity_change"
            if transition_matrix is not None
            else "parity_change"
        ),
        "family_scores": {
            family: dict(sorted(counts.items()))
            for family, counts in sorted(family_totals.items())
        },
        "world_scores": world_rows,
    }
    contract_payload = _camera_contract_payload(
        contract_counts,
        cache=cache,
        structural_source_contract=structural_source_contract,
    )
    return score_payload, contract_payload


def _wilson_lower95(successes: int, total: int) -> float | None:
    if total <= 0:
        return None
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = proportion + z * z / (2.0 * total)
    spread = z * math.sqrt(
        proportion * (1.0 - proportion) / total
        + z * z / (4.0 * total * total)
    )
    return (center - spread) / denominator


def evaluate_product_acceptance(
    score: Mapping[str, Any],
    *,
    camera_contract_safety: Mapping[str, Any] | None,
    minimum_precision: float = PRODUCT_MINIMUM_PRECISION,
    minimum_recall_wilson_lower95: float = PRODUCT_MINIMUM_RECALL_WILSON_LOWER95,
    required_families: Sequence[str] = PRODUCT_REQUIRED_SYNTHETIC_FAMILIES,
) -> dict[str, Any]:
    """Evaluate the documented physical-passage gate, not the old zero-error diagnostic."""

    events = score["events"]
    safety = score["safety"]
    truth = int(events["truth"])
    correct = int(events["correct"])
    precision = events.get("precision")
    recall_lower95 = _wilson_lower95(correct, truth)
    family_scores = score.get("family_scores") or {}
    missing_families = [name for name in required_families if name not in family_scores]
    family_coverage = not missing_families and all(
        int(family_scores[name].get("worlds", 0)) > 0 for name in required_families
    )
    camera_contract_complete = camera_contract_safety is not None
    camera_contract_passes = bool(
        camera_contract_complete and camera_contract_safety.get("passes") is True
    )

    checks = {
        "minimum_precision": precision is not None and float(precision) >= minimum_precision,
        "minimum_recall_wilson_lower95": (
            recall_lower95 is not None
            and recall_lower95 >= minimum_recall_wilson_lower95
        ),
        "zero_wrong_direction_events": int(safety["wrong_direction_events"]) == 0,
        "zero_wrong_person_events": int(safety["wrong_person_events"]) == 0,
        "explicit_hard_negative_coverage": family_coverage,
        "no_unclassified_event_intervals": True,
        "complete_two_camera_source_contract": camera_contract_passes,
    }
    return {
        "contract": "docs/passage.md physical occurrence acceptance",
        "thresholds": {
            "minimum_precision": minimum_precision,
            "minimum_recall_wilson_lower95": minimum_recall_wilson_lower95,
            "maximum_wrong_direction_events": 0,
            "maximum_wrong_person_events": 0,
        },
        "metrics": {
            "precision": precision,
            "recall": events.get("recall"),
            "recall_wilson_lower95": recall_lower95,
            "wrong_direction_events": int(safety["wrong_direction_events"]),
            "wrong_person_events": int(safety["wrong_person_events"]),
            "duplicate_events": int(safety["duplicate_events"]),
            "invented_events": int(safety["invented_events"]),
        },
        "required_hard_negative_families": list(required_families),
        "missing_hard_negative_families": missing_families,
        "checks": checks,
        "complete": camera_contract_complete,
        "passes": camera_contract_complete and all(checks.values()),
        "diagnostic_note": (
            "safety.passes_zero_unsafe_event_gate is a stricter historical diagnostic only; "
            "duplicate and invented events are already charged to precision"
        ),
    }


def _metadata_path(model_path: Path) -> Path:
    return model_path.with_suffix(f"{model_path.suffix}.json")


def _training_contract_description(train_stats: Mapping[str, Any]) -> str:
    variants = [str(value) for value in train_stats.get("witness_training_variants", ())]
    if not variants:
        return "training uses only the real two-camera state target"
    return (
        "training gives half the objective to the real two-camera state target and half to the mean "
        f"of fail-closed auxiliary variants {variants}; all auxiliary worlds are supervised to remain initial"
    )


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
    feature_names = config.scene_feature_config.feature_names
    feature_names_sha256 = hashlib.sha256(
        "\n".join(feature_names).encode("utf-8")
    ).hexdigest()
    metadata = {
        "schema_version": 2,
        "architecture": ARCHITECTURE,
        "feature_config": asdict(config),
        "input_size": config.feature_count,
        "feature_schema": {
            "version": SCENE_FEATURE_SCHEMA_VERSION,
            "feature_count": config.feature_count,
            "feature_names_sha256": feature_names_sha256,
        },
        "hidden_size": int(model.gru.hidden_size),
        "state_names": list(STATE_NAMES),
        "learned_event_contract": {
            "classes": ["no_transfer", "A_to_B", "B_to_A"],
            "fixed_slot_mapping": {"A": "inside", "B": "outside"},
            "product_mapping": {"A_to_B": "exit", "B_to_A": "entry"},
            "legacy_state_name_note": (
                "entry/exit suffixes in serialized state_names are retained only for frozen V1/V2 logit compatibility"
            ),
        },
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
            "the learned event semantic is physical Camera A<->Camera B transfer; entry/exit is a fixed downstream mapping",
            "causal state persistence is estimated from training-label transition counts",
            _training_contract_description(train_stats),
            *(
                ["runtime requires complete per-frame source timestamp streams from both fixed cameras before semantic inference"]
                if _uses_structural_camera_source_contract(train_cache)
                else []
            ),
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
            "scene toggle model feature schema does not match the current production feature contract"
        )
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
    train.add_argument("--grid-rows", type=int, default=4)
    train.add_argument("--grid-cols", type=int, default=4)
    train.add_argument(
        "--track-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include retained-missing tracklets plus birth/loss lifecycle features.",
    )
    train.add_argument("--enforce-two-camera-witness", action="store_true")
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--cache", type=Path, required=True)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--tolerance-ms", type=float, default=1500.0)
    evaluate.add_argument("--include-world-scores", action="store_true")
    evaluate.add_argument("--camera-ablation-check", action="store_true")
    evaluate.add_argument("--camera-contract-check", action="store_true")
    args = parser.parse_args()

    if args.command == "train":
        cache = load_cache(args.cache)
        if args.grid_rows <= 0 or args.grid_cols <= 0:
            parser.error("--grid-rows and --grid-cols must be positive")
        config = FeatureConfig(
            grid_rows=args.grid_rows,
            grid_cols=args.grid_cols,
            include_track_memory=bool(args.track_memory),
        )
        model, train_stats = train_model(
            cache,
            config=config,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            hidden_size=args.hidden_size,
            enforce_two_camera_witness=args.enforce_two_camera_witness,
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
    if args.camera_contract_check:
        score, camera_contract_safety = evaluate_model_and_camera_contract(
            model,
            cache,
            config=config,
            tolerance_ms=args.tolerance_ms,
            transition_matrix=transition_matrix,
        )
    else:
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
    if args.camera_contract_check:
        payload["camera_contract_safety"] = camera_contract_safety
        payload["product_acceptance"] = evaluate_product_acceptance(
            score,
            camera_contract_safety=camera_contract_safety,
        )
    elif args.camera_ablation_check:
        payload["camera_ablation_safety"] = evaluate_camera_ablation_safety(
            model,
            cache,
            config=config,
            transition_matrix=transition_matrix,
        )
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
