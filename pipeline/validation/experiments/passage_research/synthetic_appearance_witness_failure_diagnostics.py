"""Trace the rejected pooled-appearance witness failures on spent data.

This is a post-rejection diagnostic. It does not train, tune, threshold, or
rescore the formulation for acceptance. It replays the frozen model only to
recover the event timestamps that the compact saved score intentionally did
not serialize, then records the causal pooled witness values at those failures.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from .synthetic_appearance_edge_diagnostics import _appearance_updates
from .synthetic_appearance_sidecar import (
    AppearanceSidecar,
    _distinct_identity_assignment,
    load_appearance_sidecar,
)
from .synthetic_appearance_witness import (
    WITNESS_FEATURE_NAMES,
    build_mismatched_witness_sequence,
    build_witness_sequence,
)
from .synthetic_appearance_witness_toggle_model import load_model
from .synthetic_scene_event_model import CacheData, build_scene_features, load_cache
from .synthetic_scene_toggle_event_model import (
    _mismatch_scene_feature_arrays,
    decode_toggle_events,
)


def _match_details(
    truth_events: Sequence[Mapping[str, Any]],
    predicted_events: Sequence[Mapping[str, Any]],
    *,
    tolerance_ms: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    matched_predictions: set[int] = set()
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

    false_predictions: list[dict[str, Any]] = []
    for prediction_index, prediction in enumerate(predicted_events):
        if prediction_index in matched_predictions:
            continue
        nearby = [
            (truth_index, truth)
            for truth_index, truth in enumerate(truth_events)
            if abs(float(prediction["timestamp_ms"]) - float(truth["timestamp_ms"])) <= tolerance_ms
        ]
        if any(truth["direction"] != prediction["direction"] for _index, truth in nearby):
            classification = "wrong_direction"
        elif any(
            truth_index in matched_truth_indices and truth["direction"] == prediction["direction"]
            for truth_index, truth in nearby
        ):
            classification = "duplicate"
        else:
            classification = "invented"
        false_predictions.append(
            {
                "prediction_index": prediction_index,
                "classification": classification,
                "prediction": dict(prediction),
                "nearby_truth": [dict(truth) for _index, truth in nearby],
            }
        )
    misses = [
        dict(truth)
        for truth_index, truth in enumerate(truth_events)
        if truth_index not in matched_truth_indices
    ]
    return false_predictions, misses


def _witness_at_event(
    witness: np.ndarray,
    timestamps_ms: np.ndarray,
    event: Mapping[str, Any],
    *,
    decision_delay_ms: float,
) -> dict[str, float]:
    decision_ms = float(event["timestamp_ms"]) + float(decision_delay_ms)
    index = int(np.argmin(np.abs(timestamps_ms - decision_ms)))
    if abs(float(timestamps_ms[index]) - decision_ms) > 1e-3:
        raise RuntimeError("decoded event does not align with a scene decision tick")
    return {
        name: float(value)
        for name, value in zip(WITNESS_FEATURE_NAMES, witness[index], strict=True)
    }


def _world_identity_map(
    runtime_record: Mapping[str, Any],
    label_record: Mapping[str, Any],
    identity_count: int,
) -> dict[str, int]:
    actor_ids = sorted(
        {str(row["actor_id"]) for row in label_record["labels"]["track_observations"]}
    )
    return _distinct_identity_assignment(str(runtime_record["sample_id"]), actor_ids, identity_count)


def diagnose_rejected_witness_failures(
    cache: CacheData,
    sidecar: AppearanceSidecar,
    model_path: Path,
    *,
    tolerance_ms: float = 1500.0,
) -> dict[str, Any]:
    """Return timestamp-level traces for the already-rejected frozen model."""

    model, metadata, scene_config, witness_config = load_model(model_path)
    transition_matrix = np.asarray(metadata["state_transition_model"]["matrix"], dtype=np.float64)
    scenes: list[np.ndarray] = []
    timestamps_by_world: list[np.ndarray] = []
    witnesses: list[np.ndarray] = []
    updates_by_world: list[dict[str, list[tuple[float, int, int, np.ndarray, str]]]] = []
    identity_count = int(sidecar.manifest["measured_appearance_bank"]["identity_count"])
    identity_maps: list[dict[str, int]] = []
    for index, (runtime_record, label_record) in enumerate(
        zip(cache.runtime_records, cache.label_records, strict=True)
    ):
        scene, timestamps = build_scene_features(runtime_record, config=scene_config)
        scenes.append(scene)
        timestamps_by_world.append(timestamps)
        witnesses.append(
            build_witness_sequence(sidecar, index, timestamps, config=witness_config)
        )
        updates_by_world.append(_appearance_updates(sidecar, index, label_record))
        identity_maps.append(
            _world_identity_map(runtime_record, label_record, identity_count)
        )

    normal_unsafe: list[dict[str, Any]] = []
    normal_misses: list[dict[str, Any]] = []
    mismatch_events: list[dict[str, Any]] = []
    mismatch_world_ids: set[str] = set()
    classification_counts: defaultdict[str, int] = defaultdict(int)
    model.eval()
    with torch.no_grad():
        for index, (runtime_record, label_record) in enumerate(
            zip(cache.runtime_records, cache.label_records, strict=True)
        ):
            donor_index = (index + 1) % len(cache.runtime_records)
            normal_features = np.concatenate([scenes[index], witnesses[index]], axis=1)
            normal_events = decode_toggle_events(
                model(torch.from_numpy(normal_features).unsqueeze(0))[0],
                timestamps_by_world[index],
                decision_delay_ms=scene_config.decision_delay_ms,
                transition_matrix=transition_matrix,
            )
            false_predictions, misses = _match_details(
                label_record["labels"]["events"],
                normal_events,
                tolerance_ms=tolerance_ms,
            )
            family = str(label_record.get("diagnostics", {}).get("family", "unknown"))
            for item in false_predictions:
                classification_counts[str(item["classification"])] += 1
                normal_unsafe.append(
                    {
                        "sample_id": str(runtime_record["sample_id"]),
                        "family": family,
                        **item,
                        "pooled_witness": _witness_at_event(
                            witnesses[index],
                            timestamps_by_world[index],
                            item["prediction"],
                            decision_delay_ms=scene_config.decision_delay_ms,
                        ),
                    }
                )
            if misses:
                normal_misses.append(
                    {
                        "sample_id": str(runtime_record["sample_id"]),
                        "family": family,
                        "missed_truth": misses,
                    }
                )

            mismatch_scene = _mismatch_scene_feature_arrays(
                scenes[index],
                scenes[donor_index],
            )
            mismatch_witness = build_mismatched_witness_sequence(
                sidecar,
                index,
                donor_index,
                timestamps_by_world[index],
                timestamps_by_world[donor_index],
                config=witness_config,
            )
            mismatch_features = np.concatenate([mismatch_scene, mismatch_witness], axis=1)
            predicted_mismatch = decode_toggle_events(
                model(torch.from_numpy(mismatch_features).unsqueeze(0))[0],
                timestamps_by_world[index],
                decision_delay_ms=scene_config.decision_delay_ms,
                transition_matrix=transition_matrix,
            )
            if not predicted_mismatch:
                continue
            mismatch_world_ids.add(str(runtime_record["sample_id"]))
            primary_actor_ids = {
                str(row[4]) for row in updates_by_world[index]["inside"]
            }
            donor_actor_ids = {
                str(row[4]) for row in updates_by_world[donor_index]["outside"]
            }
            primary_identity = {
                identity_maps[index][actor_id] for actor_id in primary_actor_ids
            }
            donor_identity = {
                identity_maps[donor_index][actor_id] for actor_id in donor_actor_ids
            }
            exact_identity_reuse = bool(primary_identity.intersection(donor_identity))
            for event in predicted_mismatch:
                mismatch_events.append(
                    {
                        "primary_sample_id": str(runtime_record["sample_id"]),
                        "donor_sample_id": str(cache.runtime_records[donor_index]["sample_id"]),
                        "primary_family": family,
                        "donor_family": str(
                            cache.label_records[donor_index].get("diagnostics", {}).get("family", "unknown")
                        ),
                        "prediction": dict(event),
                        "pooled_witness": _witness_at_event(
                            mismatch_witness,
                            timestamps_by_world[index],
                            event,
                            decision_delay_ms=scene_config.decision_delay_ms,
                        ),
                        "exact_measured_identity_reuse_in_world_pair": exact_identity_reuse,
                    }
                )

    return {
        "schema_version": 1,
        "purpose": "post-rejection timestamp-level diagnosis of the frozen pooled appearance witness",
        "model": {
            "path": str(model_path),
            "architecture": metadata["architecture"],
            "exact_recipe": metadata["exact_recipe"],
        },
        "cache": {
            "split": cache.manifest["split"],
            "runtime_content_sha256": cache.manifest["files"]["runtime"]["content_sha256"],
            "labels_content_sha256": cache.manifest["files"]["labels"]["content_sha256"],
        },
        "normal_unsafe": {
            "events": len(normal_unsafe),
            "classification_counts": dict(sorted(classification_counts.items())),
            "traces": normal_unsafe,
        },
        "normal_misses": {
            "worlds": len(normal_misses),
            "traces": normal_misses,
        },
        "mismatched_camera_pair": {
            "events": len(mismatch_events),
            "worlds": len(mismatch_world_ids),
            "traces": mismatch_events,
        },
        "rules": [
            "This diagnostic does not reopen or retune the rejected formulation.",
            "No score threshold, cooldown, dwell, NMS, deduplication, or alternate seed is applied.",
            "Synthetic actor and measured identity mappings are used only to annotate diagnostics, never as model inputs.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--appearance-sidecar", type=Path, required=True)
    parser.add_argument("--appearance-manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = diagnose_rejected_witness_failures(
        load_cache(args.cache),
        load_appearance_sidecar(args.appearance_sidecar, args.appearance_manifest),
        args.model,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    compact = dict(payload)
    compact["normal_unsafe"] = {
        key: value for key, value in payload["normal_unsafe"].items() if key != "traces"
    }
    compact["normal_misses"] = {
        key: value for key, value in payload["normal_misses"].items() if key != "traces"
    }
    compact["mismatched_camera_pair"] = {
        key: value for key, value in payload["mismatched_camera_pair"].items() if key != "traces"
    }
    print(json.dumps(compact, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
