"""Anonymous two-camera parity GRU with a compact PersonViT witness.

This successor keeps the scene-level occurrence formulation that can represent
one-sided/occluded evidence, then appends only cosine/gallery summaries from
the existing sparse PersonViT runtime path. Raw embeddings, synthetic actor
IDs, Market person IDs, and person assignment never enter the neural model.

Training uses one structural camera-contract auxiliary: Camera A from each
world is paired with Camera B from the next hash-ordered world, including both
its scene features and its appearance witness, and the state is supervised to
remain initial. No score threshold, cooldown, dwell gate, NMS, or deduplication
is used.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from .synthetic_appearance_sidecar import AppearanceSidecar, load_appearance_sidecar
from .synthetic_appearance_witness import (
    AppearanceWitnessConfig,
    WITNESS_FEATURE_DIM,
    WITNESS_FEATURE_NAMES,
    assert_sidecar_matches_cache,
    build_mismatched_witness_sequence,
    build_witness_sequence,
)
from .synthetic_scene_event_model import (
    CacheData,
    FeatureConfig,
    _match_world_events,
    build_scene_features,
    load_cache,
    runtime_camera_source_pair_complete,
)
from .synthetic_scene_toggle_event_model import (
    STATE_NAMES,
    STATE_TO_INDEX,
    ToggleSceneGRU,
    _camera_contract_pairing_name,
    _mismatch_scene_feature_arrays,
    build_toggle_targets,
    decode_toggle_events,
    estimate_transition_matrix,
)


ARCHITECTURE = "stateful_scene_appearance_witness_toggle_gru_v1"
OBJECTIVE = "half_full_state_cross_entropy_plus_half_unrelated_camera_initial_cross_entropy"


@dataclass(frozen=True, slots=True)
class WitnessWorldRow:
    normal: np.ndarray
    mismatch: np.ndarray
    targets: np.ndarray
    timestamps_ms: np.ndarray


def _sidecar_provenance(sidecar: AppearanceSidecar) -> dict[str, Any]:
    manifest = sidecar.manifest
    return {
        "source_cache": dict(manifest["source_cache"]),
        "measured_appearance_bank": dict(manifest["measured_appearance_bank"]),
        "scheduler": dict(manifest["scheduler"]),
        "runtime_boundary": dict(manifest["runtime_boundary"]),
        "files": dict(manifest["files"]),
    }


def _fused_features(
    runtime_record: Mapping[str, Any],
    sidecar: AppearanceSidecar,
    sample_index: int,
    *,
    scene_config: FeatureConfig,
    witness_config: AppearanceWitnessConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scene, timestamps = build_scene_features(runtime_record, config=scene_config)
    witness = build_witness_sequence(
        sidecar,
        sample_index,
        timestamps,
        config=witness_config,
    )
    return np.concatenate([scene, witness], axis=1), scene, timestamps


class AppearanceWitnessDataset(Dataset[WitnessWorldRow]):
    def __init__(
        self,
        cache: CacheData,
        sidecar: AppearanceSidecar,
        *,
        scene_config: FeatureConfig,
        witness_config: AppearanceWitnessConfig,
    ) -> None:
        if int(cache.manifest.get("schema_version", 0)) != 3:
            raise RuntimeError("appearance-witness training requires a schema-3 cache")
        if len(cache.runtime_records) < 2:
            raise ValueError("appearance-witness training requires at least two worlds")
        if not all(runtime_camera_source_pair_complete(row) for row in cache.runtime_records):
            raise RuntimeError("schema-3 appearance-witness training requires complete source streams")
        assert_sidecar_matches_cache(sidecar, cache.runtime_records)

        scenes: list[np.ndarray] = []
        timestamps_by_world: list[np.ndarray] = []
        witnesses: list[np.ndarray] = []
        for index, runtime_record in enumerate(cache.runtime_records):
            scene, timestamps = build_scene_features(runtime_record, config=scene_config)
            scenes.append(scene)
            timestamps_by_world.append(timestamps)
            witnesses.append(
                build_witness_sequence(
                    sidecar,
                    index,
                    timestamps,
                    config=witness_config,
                )
            )

        self.rows: list[WitnessWorldRow] = []
        state_counts: Counter[str] = Counter()
        stored_bytes = 0
        witness_nonzero_ticks = 0
        witness_cross_available_ticks = 0
        cross_pair_index = WITNESS_FEATURE_NAMES.index("cross_track_pair_count")
        for index, (runtime_record, label_record) in enumerate(
            zip(cache.runtime_records, cache.label_records, strict=True)
        ):
            donor_index = (index + 1) % len(cache.runtime_records)
            timestamps = timestamps_by_world[index]
            targets = build_toggle_targets(timestamps, label_record, config=scene_config)
            normal = np.concatenate([scenes[index], witnesses[index]], axis=1).astype(
                np.float32, copy=False
            )
            mismatch_scene = _mismatch_scene_feature_arrays(scenes[index], scenes[donor_index])
            mismatch_witness = build_mismatched_witness_sequence(
                sidecar,
                index,
                donor_index,
                timestamps,
                timestamps_by_world[donor_index],
                config=witness_config,
            )
            mismatch = np.concatenate([mismatch_scene, mismatch_witness], axis=1).astype(
                np.float32, copy=False
            )
            self.rows.append(
                WitnessWorldRow(
                    normal=normal,
                    mismatch=mismatch,
                    targets=targets,
                    timestamps_ms=timestamps,
                )
            )
            stored_bytes += normal.nbytes + mismatch.nbytes
            witness_slice = normal[:, scene_config.feature_count :]
            witness_nonzero_ticks += int(np.count_nonzero(np.any(witness_slice != 0.0, axis=1)))
            witness_cross_available_ticks += int(
                np.count_nonzero(witness_slice[:, cross_pair_index] > 0.0)
            )
            for state_index, count in enumerate(np.bincount(targets, minlength=len(STATE_NAMES))):
                state_counts[STATE_NAMES[state_index]] += int(count)

        self.stats = {
            "worlds": len(self.rows),
            "ticks": int(sum(len(row.targets) for row in self.rows)),
            "state_counts": dict(state_counts),
            "input_size": scene_config.feature_count + WITNESS_FEATURE_DIM,
            "scene_feature_dim": scene_config.feature_count,
            "appearance_witness_dim": WITNESS_FEATURE_DIM,
            "appearance_witness_nonzero_ticks": witness_nonzero_ticks,
            "appearance_cross_pair_available_ticks": witness_cross_available_ticks,
            "stored_feature_bytes": stored_bytes,
            "mismatch_pairing": _camera_contract_pairing_name(cache),
        }

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> WitnessWorldRow:
        return self.rows[index]


def _collate_rows(rows: Sequence[WitnessWorldRow]) -> dict[str, torch.Tensor]:
    lengths = torch.tensor([len(row.targets) for row in rows], dtype=torch.int64)
    max_length = int(lengths.max())
    input_size = int(rows[0].normal.shape[1])
    normal = torch.zeros((len(rows), max_length, input_size), dtype=torch.float32)
    mismatch = torch.zeros_like(normal)
    targets = torch.full((len(rows), max_length), -100, dtype=torch.int64)
    for row_index, row in enumerate(rows):
        length = len(row.targets)
        normal[row_index, :length] = torch.from_numpy(row.normal)
        mismatch[row_index, :length] = torch.from_numpy(row.mismatch)
        targets[row_index, :length] = torch.from_numpy(row.targets)
    return {
        "normal": normal,
        "mismatch": mismatch,
        "targets": targets,
        "lengths": lengths,
    }


def _initial_targets_like(targets: torch.Tensor) -> torch.Tensor:
    initial = torch.full_like(targets, STATE_TO_INDEX["initial"])
    return torch.where(targets == -100, targets, initial)


def train_model(
    cache: CacheData,
    sidecar: AppearanceSidecar,
    *,
    scene_config: FeatureConfig,
    witness_config: AppearanceWitnessConfig,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    hidden_size: int,
) -> tuple[ToggleSceneGRU, dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dataset = AppearanceWitnessDataset(
        cache,
        sidecar,
        scene_config=scene_config,
        witness_config=witness_config,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=_collate_rows,
    )
    model = ToggleSceneGRU(input_size=int(dataset.stats["input_size"]), hidden_size=hidden_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss(ignore_index=-100)
    history: list[dict[str, float]] = []
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_full = 0.0
        total_mismatch = 0.0
        ticks = 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            combined = torch.cat([batch["normal"], batch["mismatch"]], dim=0)
            combined_lengths = torch.cat([batch["lengths"], batch["lengths"]], dim=0)
            logits = model(combined, lengths=combined_lengths)
            batch_worlds = len(batch["normal"])
            normal_logits, mismatch_logits = logits.split(batch_worlds, dim=0)
            full_loss = loss_function(
                normal_logits.reshape(-1, len(STATE_NAMES)),
                batch["targets"].reshape(-1),
            )
            mismatch_loss = loss_function(
                mismatch_logits.reshape(-1, len(STATE_NAMES)),
                _initial_targets_like(batch["targets"]).reshape(-1),
            )
            loss = 0.5 * full_loss + 0.5 * mismatch_loss
            loss.backward()
            optimizer.step()
            valid_ticks = int(batch["lengths"].sum())
            total_loss += float(loss.detach()) * valid_ticks
            total_full += float(full_loss.detach()) * valid_ticks
            total_mismatch += float(mismatch_loss.detach()) * valid_ticks
            ticks += valid_ticks
        row = {
            "epoch": float(epoch + 1),
            "loss": total_loss / max(1, ticks),
            "full_loss": total_full / max(1, ticks),
            "mismatch_loss": total_mismatch / max(1, ticks),
        }
        history.append(row)
        print(
            f"appearance witness toggle epoch {epoch + 1}/{epochs}: "
            f"loss={row['loss']:.8f} full={row['full_loss']:.8f} "
            f"mismatch={row['mismatch_loss']:.8f}",
            file=sys.stderr,
            flush=True,
        )
    return model, {
        "dataset": dataset.stats,
        "history": history,
        "loss": OBJECTIVE,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }


def _score_payload(
    cache: CacheData,
    *,
    predicted_by_world: Sequence[Sequence[Mapping[str, Any]]],
    tolerance_ms: float,
) -> dict[str, Any]:
    totals = Counter()
    family_totals: dict[str, Counter[str]] = defaultdict(Counter)
    world_rows: list[dict[str, Any]] = []
    for runtime_record, label_record, predicted_events in zip(
        cache.runtime_records,
        cache.label_records,
        predicted_by_world,
        strict=True,
    ):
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
        "decoder": "causal_transition_filtered_parity_change",
        "family_scores": {
            family: dict(sorted(counts.items()))
            for family, counts in sorted(family_totals.items())
        },
        "world_scores": world_rows,
    }


def _evaluation_sequences(
    cache: CacheData,
    sidecar: AppearanceSidecar,
    *,
    scene_config: FeatureConfig,
    witness_config: AppearanceWitnessConfig,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    assert_sidecar_matches_cache(sidecar, cache.runtime_records)
    scenes: list[np.ndarray] = []
    witnesses: list[np.ndarray] = []
    timestamps_by_world: list[np.ndarray] = []
    for index, runtime_record in enumerate(cache.runtime_records):
        scene, timestamps = build_scene_features(runtime_record, config=scene_config)
        scenes.append(scene)
        timestamps_by_world.append(timestamps)
        witnesses.append(
            build_witness_sequence(
                sidecar,
                index,
                timestamps,
                config=witness_config,
            )
        )
    return scenes, witnesses, timestamps_by_world


def evaluate_model_and_camera_contract(
    model: ToggleSceneGRU,
    cache: CacheData,
    sidecar: AppearanceSidecar,
    *,
    scene_config: FeatureConfig,
    witness_config: AppearanceWitnessConfig,
    transition_matrix: np.ndarray,
    tolerance_ms: float = 1500.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if int(cache.manifest.get("schema_version", 0)) != 3:
        raise RuntimeError("appearance-witness evaluation requires a schema-3 cache")
    if len(cache.runtime_records) < 2:
        raise ValueError("camera-contract evaluation requires at least two worlds")
    if not all(runtime_camera_source_pair_complete(row) for row in cache.runtime_records):
        raise RuntimeError("schema-3 evaluation requires complete inside+outside source streams")
    scenes, witnesses, timestamps_by_world = _evaluation_sequences(
        cache,
        sidecar,
        scene_config=scene_config,
        witness_config=witness_config,
    )
    predicted_by_world: list[list[dict[str, Any]]] = []
    mismatch_events = 0
    mismatch_worlds = 0
    model.eval()
    with torch.no_grad():
        for index in range(len(cache.runtime_records)):
            donor_index = (index + 1) % len(cache.runtime_records)
            normal_features = np.concatenate([scenes[index], witnesses[index]], axis=1)
            normal_logits = model(torch.from_numpy(normal_features).unsqueeze(0))[0]
            normal_events = decode_toggle_events(
                normal_logits,
                timestamps_by_world[index],
                decision_delay_ms=scene_config.decision_delay_ms,
                transition_matrix=transition_matrix,
            )
            predicted_by_world.append(normal_events)

            mismatch_scene = _mismatch_scene_feature_arrays(scenes[index], scenes[donor_index])
            mismatch_witness = build_mismatched_witness_sequence(
                sidecar,
                index,
                donor_index,
                timestamps_by_world[index],
                timestamps_by_world[donor_index],
                config=witness_config,
            )
            mismatch_features = np.concatenate([mismatch_scene, mismatch_witness], axis=1)
            mismatch_predicted = decode_toggle_events(
                model(torch.from_numpy(mismatch_features).unsqueeze(0))[0],
                timestamps_by_world[index],
                decision_delay_ms=scene_config.decision_delay_ms,
                transition_matrix=transition_matrix,
            )
            mismatch_events += len(mismatch_predicted)
            mismatch_worlds += int(bool(mismatch_predicted))
    score = _score_payload(
        cache,
        predicted_by_world=predicted_by_world,
        tolerance_ms=tolerance_ms,
    )
    contract = {
        "inside_missing": {"events": 0, "worlds_with_events": 0, "passes_zero_event_gate": True},
        "outside_missing": {"events": 0, "worlds_with_events": 0, "passes_zero_event_gate": True},
        "mismatched_camera_pair": {
            "events": mismatch_events,
            "worlds_with_events": mismatch_worlds,
            "passes_zero_event_gate": mismatch_events == 0,
            "pairing": _camera_contract_pairing_name(cache),
        },
        "missing_camera_enforcement": "structural_complete_source_pair_required",
        "passes": mismatch_events == 0,
    }
    return score, contract


def _metadata_path(model_path: Path) -> Path:
    return model_path.with_suffix(f"{model_path.suffix}.json")


def save_model(
    model: ToggleSceneGRU,
    model_path: Path,
    *,
    scene_config: FeatureConfig,
    witness_config: AppearanceWitnessConfig,
    train_cache: CacheData,
    train_sidecar: AppearanceSidecar,
    train_stats: Mapping[str, Any],
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    hidden_size: int,
) -> dict[str, Any]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    transition_matrix = estimate_transition_matrix(train_cache, config=scene_config)
    metadata = {
        "schema_version": 1,
        "architecture": ARCHITECTURE,
        "scene_feature_config": asdict(scene_config),
        "appearance_witness_config": asdict(witness_config),
        "appearance_witness_feature_names": list(WITNESS_FEATURE_NAMES),
        "scene_feature_dim": scene_config.feature_count,
        "appearance_witness_dim": WITNESS_FEATURE_DIM,
        "input_size": scene_config.feature_count + WITNESS_FEATURE_DIM,
        "hidden_size": hidden_size,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "train_cache": {
            "split": train_cache.manifest["split"],
            "runtime_content_sha256": train_cache.manifest["files"]["runtime"]["content_sha256"],
            "labels_content_sha256": train_cache.manifest["files"]["labels"]["content_sha256"],
        },
        "train_appearance_sidecar": _sidecar_provenance(train_sidecar),
        "exact_recipe": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "hidden_size": hidden_size,
            "objective": OBJECTIVE,
            "mismatch_pairing": _camera_contract_pairing_name(train_cache),
        },
        "train_stats": dict(train_stats),
        "state_transition_model": {
            "method": "training_label_counts_add_one_on_legal_transitions",
            "matrix": transition_matrix.tolist(),
        },
        "runtime_contract": [
            "exactly two fixed cameras",
            "passage occurrence and direction are anonymous; the model does not select a person",
            "synthetic actor IDs and Market person IDs are never model inputs",
            "raw PersonViT embedding coordinates are never model inputs; only cosine/gallery summaries are used",
            "appearance absence is a soft input state and not a mandatory gate",
            "camera-local raw track IDs are grouping keys only and numeric values are not model features",
            "schema-3 camera absence fails structurally before inference",
            "unrelated hash-ordered camera pairs replace both Camera B scene and Camera B appearance streams and are supervised to remain initial",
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
) -> tuple[ToggleSceneGRU, Mapping[str, Any], FeatureConfig, AppearanceWitnessConfig]:
    metadata = json.loads(_metadata_path(model_path).read_text(encoding="utf-8"))
    if metadata.get("architecture") != ARCHITECTURE:
        raise RuntimeError(f"unexpected model architecture: {metadata.get('architecture')!r}")
    scene_config = FeatureConfig(**metadata["scene_feature_config"])
    witness_config = AppearanceWitnessConfig(**metadata["appearance_witness_config"])
    model = ToggleSceneGRU(
        input_size=int(metadata["input_size"]),
        hidden_size=int(metadata["hidden_size"]),
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    return model, metadata, scene_config, witness_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--cache", type=Path, required=True)
    train_parser.add_argument("--appearance-sidecar", type=Path, required=True)
    train_parser.add_argument("--appearance-manifest", type=Path, required=True)
    train_parser.add_argument("--model", type=Path, required=True)
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--batch-size", type=int, default=8)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--seed", type=int, default=20260919)
    train_parser.add_argument("--hidden-size", type=int, default=48)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--cache", type=Path, required=True)
    evaluate.add_argument("--appearance-sidecar", type=Path, required=True)
    evaluate.add_argument("--appearance-manifest", type=Path, required=True)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--tolerance-ms", type=float, default=1500.0)
    args = parser.parse_args()

    cache = load_cache(args.cache)
    sidecar = load_appearance_sidecar(args.appearance_sidecar, args.appearance_manifest)
    if args.command == "train":
        scene_config = FeatureConfig()
        witness_config = AppearanceWitnessConfig()
        model, train_stats = train_model(
            cache,
            sidecar,
            scene_config=scene_config,
            witness_config=witness_config,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            hidden_size=args.hidden_size,
        )
        metadata = save_model(
            model,
            args.model,
            scene_config=scene_config,
            witness_config=witness_config,
            train_cache=cache,
            train_sidecar=sidecar,
            train_stats=train_stats,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            hidden_size=args.hidden_size,
        )
        print(json.dumps({"model": metadata, "training": train_stats}, indent=2, sort_keys=True))
        return

    model, metadata, scene_config, witness_config = load_model(args.model)
    transition_matrix = np.asarray(metadata["state_transition_model"]["matrix"], dtype=np.float64)
    score, contract = evaluate_model_and_camera_contract(
        model,
        cache,
        sidecar,
        scene_config=scene_config,
        witness_config=witness_config,
        transition_matrix=transition_matrix,
        tolerance_ms=args.tolerance_ms,
    )
    payload = {
        "model": {
            "path": str(args.model),
            "architecture": metadata["architecture"],
            "train_cache": metadata["train_cache"],
            "exact_recipe": metadata["exact_recipe"],
        },
        "score_cache": {
            "split": cache.manifest["split"],
            "runtime_content_sha256": cache.manifest["files"]["runtime"]["content_sha256"],
            "labels_content_sha256": cache.manifest["files"]["labels"]["content_sha256"],
        },
        "score_appearance_sidecar": _sidecar_provenance(sidecar),
        "score": score,
        "camera_contract_safety": contract,
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        compact = dict(payload)
        compact["score"] = {key: value for key, value in score.items() if key != "world_scores"}
        print(json.dumps(compact, indent=2, sort_keys=True))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
