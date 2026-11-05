"""Train one P065 exit-only challenger on dense merge/split observations.

Reviewed real evidence chooses the failure mechanism only. All optimization,
epoch selection, threshold calibration and pre-real acceptance use fresh
synthetic populations. P065 entry weights, entry thresholds and peak
prominence remain exact. A candidate that passes independent synthetic dev is
frozen before the reviewed-real benchmark is opened.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.resource_policy import configure_development_environment

configure_development_environment()

import torch

from pipeline.passage import scene_crossing as live
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.resource_policy import exclusive_heavy_job, recommended_dataset_workers
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "pipeline/passage/scene_crossing_p065_frozen_direction_heads.pt"
REAL_MANIFEST = ROOT / "pipeline/passage/review/labels/passage_current_real_benchmark.json"
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/dense-merge-split-exit-challenger-v6-freeze-20261105.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/dense-merge-split-exit-challenger-v6-result-20261105.json"
RUN_STATE = ROOT / "pipeline/passage/benchmark/receipts/dense-merge-split-exit-challenger-v6-run-state-20261105.json"
CANDIDATE = ROOT / "pipeline/passage/output/tmp/dense-merge-split-exit-challenger-v6-20261105.pt"
CANDIDATE_FREEZE = ROOT / "pipeline/passage/benchmark/receipts/dense-merge-split-exit-challenger-v6-candidate-freeze-20261105.json"

PROTOCOL = {
    "train_seed": 2026122861,
    "validation_seed": 2026122862,
    "independent_dev_seed": 2026122863,
    "model_seed": 2026122864,
    "epochs": 8,
    "batch_size": 16,
    "learning_rate": 2e-4,
    "epoch_selection": "fixed_p065_decoder_dense_error_then_overall_runtime_v1",
    "candidate_feature_contract": "v56_retired_fragment_memory",
    "baseline_feature_contract": "v46_lost_only",
    "source_fps": [15.0, 20.0, 30.0],
    "dense_control_policy": "balanced_1_to_1_requested_crossing_vs_no_crossing_turnback_v1",
    "train": {
        "scale": 0.01,
        "multi_crossing": 32,
        "continuous_stream": 12,
        "local_multiplicity": 48,
        "handoff_robustness": 0,
        "dense_crowd": 96,
        "tangential_edge_transfer": 16,
    },
    "validation": {
        "scale": 0.005,
        "multi_crossing": 16,
        "continuous_stream": 6,
        "local_multiplicity": 24,
        "handoff_robustness": 0,
        "dense_crowd": 48,
        "tangential_edge_transfer": 8,
    },
    "independent_dev": {
        "scale": 0.005,
        "multi_crossing": 16,
        "continuous_stream": 6,
        "local_multiplicity": 24,
        "handoff_robustness": 0,
        "dense_crowd": 48,
        "tangential_edge_transfer": 8,
    },
    "exit_primary_thresholds": [0.35, 0.45, 0.55, 0.65],
    "exit_overflow_thresholds": [0.25, 0.35, 0.45, 0.55],
}

SYNTHETIC_ACCEPTANCE = {
    "overall_error_reduction_min": 2,
    "dense_error_reduction_min": 2,
    "exit_fn_reduction_min": 2,
    "exit_fp_increase_max": 1,
    "entry_fn_increase_max": 0,
    "entry_fp_increase_max": 0,
    "overall_precision_regression_max": 0.01,
    "overall_recall_regression_max": 0.0,
    "dense_fp_increase_max": 1,
    "local_error_increase_max": 1,
    "multi_error_increase_max": 1,
    "duplicate_increase_max": 1,
    "wrong_direction_increase_max": 1,
}

REAL_ACCEPTANCE = {
    "tp_gain_min": 2,
    "fn_reduction_min": 2,
    "fp_increase_max": 0,
    "duplicate_increase_max": 0,
    "wrong_direction_increase_max": 0,
    "precision_regression_max": 0.0,
    "recall_gain_min": 1e-9,
}

SOURCE_PATHS = (
    "pipeline/passage/scene_crossing.py",
    "pipeline/passage/features.py",
    "pipeline/passage/settlement.py",
    "pipeline/passage/training/crowded_worlds.py",
    "pipeline/passage/training/curriculum.py",
    "pipeline/passage/training/physical_worlds.py",
    "pipeline/passage/training/runtime_replay.py",
    "pipeline/passage/training/runtime_tape.py",
    "pipeline/passage/training/scene_crossing.py",
    "pipeline/passage/training/synthetic.py",
    "pipeline/passage/training/train.py",
    "pipeline/tracking/tracktrack.yaml",
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _write_run_state(stage: str, **extra: Any) -> None:
    _write_json(
        RUN_STATE,
        {
            "schema_version": 1,
            "kind": "passage_dense_merge_split_exit_challenger_v6_run_state",
            "date": "2026-11-05",
            "stage": stage,
            "helper_sha256": sha256_file(Path(__file__)),
            **{key: int(value) for key, value in PROTOCOL.items() if key.endswith("seed")},
            **extra,
        },
    )


def _freeze_payload() -> dict[str, Any]:
    if not SOURCE.is_file() or not REAL_MANIFEST.is_file():
        raise FileNotFoundError("P065 source and current reviewed-real manifest are required")
    return {
        "schema_version": 1,
        "kind": "passage_dense_merge_split_exit_challenger_v6_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_fresh_train_validation_or_dev_generation",
        "question": (
            "Can the balanced dense exit adaptation recover crowded/close exits when the model "
            "receives the runtime's bounded V56 retired-fragment memory, so a merge/split does "
            "not erase the previous local fragment before the exit expert can use it?"
        ),
        "reviewed_real_used": False,
        "failure_mechanism_source": "reviewed dense/close failures; labels choose mechanism only",
        "synthetic_observation_receipt": "pipeline/passage/benchmark/receipts/dense-merge-split-observation-reproduction-v1-20261105.json",
        "production_action": "none_P065_retained",
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": sha256_file(SOURCE)},
        "real_manifest_reserved_for_one_shot_comparison": {
            "path": str(REAL_MANIFEST.relative_to(ROOT)),
            "sha256": sha256_file(REAL_MANIFEST),
        },
        "protocol": PROTOCOL,
        "synthetic_acceptance": SYNTHETIC_ACCEPTANCE,
        "real_acceptance": REAL_ACCEPTANCE,
        "entry_contract": "P065 entry weights, entry thresholds and peak prominence remain exact",
        "entry_behavior_contract": "On untouched paired synthetic dev, V56 entry FP and FN may not exceed the exact P065 V46 baseline",
        "exit_input_contract": "Every exact-zero raw person-input column in the P065 exit expert remains zero during optimization",
        "feature_contract": (
            "Candidate training/validation/dev uses SceneCrossingFeatureStream retain_retired_tracklets=True. "
            "The paired dev baseline uses the same physical worlds and truth under legacy V46 retain_retired_tracklets=False. "
            "Retired fragments only fill unused person slots and expire at the runtime V56 bound. "
            "The directional V56 policy masks retired (-2) tokens from entry, so only the exit expert receives retired memory."
        ),
        "epoch_selection_contract": (
            "Epoch 0 through 8 are ranked on synthetic validation using fixed P065 thresholds and peak prominence. "
            "Selection is lexicographic: dense FP+FN, overall FP+FN, overall FP, wrong direction, duplicates, then F1. "
            "Exit thresholds are calibrated only after the epoch is fixed."
        ),
        "threshold_contract": "Only exit primary/overflow thresholds are selected, on synthetic validation only; independent dev is untouched until selection is complete",
        "if_synthetic_fails": "Reject before reviewed-real replay; do not tune this candidate on independent dev.",
        "if_real_fails": "Reject this frozen candidate; reviewed-real result is final for this candidate and cannot be used to retune it.",
        "owner_sources": {path: sha256_file(ROOT / path) for path in SOURCE_PATHS},
        "helper_sha256": sha256_file(Path(__file__)),
    }


def freeze() -> dict[str, Any]:
    if FREEZE.exists():
        raise FileExistsError(f"refusing to overwrite {FREEZE}")
    if RUN_STATE.exists() or RESULT.exists() or CANDIDATE.exists() or CANDIDATE_FREEZE.exists():
        raise RuntimeError("refusing to freeze after fresh challenger science started")
    payload = _freeze_payload()
    _write_json(FREEZE, payload)
    return payload


def _require_freeze() -> dict[str, Any]:
    if not FREEZE.is_file():
        raise FileNotFoundError("freeze the challenger protocol before running science")
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    if payload.get("helper_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("frozen helper hash changed; do not run fresh science")
    if payload.get("owner_sources") != {path: sha256_file(ROOT / path) for path in SOURCE_PATHS}:
        raise RuntimeError("frozen Passage owner sources changed; refreeze with fresh seeds")
    if payload.get("real_manifest_reserved_for_one_shot_comparison", {}).get("sha256") != sha256_file(REAL_MANIFEST):
        raise RuntimeError("reviewed-real manifest changed after freeze")
    return payload


def _build_examples(
    split: str,
    seed: int,
    config: Mapping[str, Any],
    *,
    retain_retired_tracklets: bool,
):
    return training.build_examples(
        split=split,
        scale=float(config["scale"]),
        seed=int(seed),
        multi_crossing=int(config["multi_crossing"]),
        continuous_stream=int(config["continuous_stream"]),
        local_multiplicity=int(config["local_multiplicity"]),
        handoff_robustness=int(config["handoff_robustness"]),
        dense_crowd=int(config["dense_crowd"]),
        tangential_edge_transfer=int(config["tangential_edge_transfer"]),
        source_fps_values=tuple(float(value) for value in PROTOCOL["source_fps"]),
        dataset_workers=recommended_dataset_workers(),
        retain_retired_tracklets=retain_retired_tracklets,
        supervision_policy=training.DEFAULT_SUPERVISION_POLICY,
    )


def _retired_token_count(examples) -> int:
    return sum(
        int(
            (
                example.people_mask
                & (example.people[..., live.BASE_PERSON_DIM] == -2.0)
            ).sum().item()
        )
        for example in examples
    )


def _assert_paired_examples(baseline, candidate) -> None:
    if len(baseline) != len(candidate):
        raise RuntimeError("paired V46/V56 example counts differ")
    for left, right in zip(baseline, candidate, strict=True):
        if left.world_id != right.world_id or left.family != right.family:
            raise RuntimeError("paired V46/V56 worlds differ")
        if left.truth_events != right.truth_events:
            raise RuntimeError(f"paired V46/V56 truth differs: {left.world_id}")
        if left.observable_event_keys != right.observable_event_keys:
            raise RuntimeError(f"paired V46/V56 observability differs: {left.world_id}")
        for name in (
            "timestamps_ms",
            "camera_meta",
            "event_labels",
            "event_supervision_mask",
        ):
            if not torch.equal(getattr(left, name), getattr(right, name)):
                raise RuntimeError(f"paired V46/V56 {name} differs: {left.world_id}")


def _entry_state(model: live.SceneCrossingDirectionalModel) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if not name.startswith("exit_expert.")
    }


def _source_zero_columns(model: live.SceneCrossingDirectionalModel) -> tuple[int, ...]:
    weight = model.exit_expert.person[0].weight.detach()
    return tuple(
        index
        for index in range(weight.shape[1])
        if float(weight[:, index].abs().max().item()) == 0.0
    )


def _prepare_exit_only(model: live.SceneCrossingDirectionalModel, zero_columns: Sequence[int]):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("exit_expert."))
    weight = model.exit_expert.person[0].weight
    columns = tuple(int(value) for value in zero_columns)

    def keep_exclusions(gradient: torch.Tensor) -> torch.Tensor:
        gradient = gradient.clone()
        gradient[:, columns] = 0.0
        return gradient

    return weight.register_hook(keep_exclusions)


def _entry_exact(model: live.SceneCrossingDirectionalModel, expected: Mapping[str, torch.Tensor]) -> bool:
    actual = model.state_dict()
    return all(torch.equal(actual[name].detach().cpu(), value) for name, value in expected.items())


def _zero_columns_exact(model: live.SceneCrossingDirectionalModel, columns: Sequence[int]) -> bool:
    weight = model.exit_expert.person[0].weight.detach().cpu()
    return all(float(weight[:, int(index)].abs().max().item()) == 0.0 for index in columns)


def _family_error(metrics: Mapping[str, Any], family: str) -> int:
    row = (metrics.get("by_family") or {}).get(family) or {}
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


@torch.inference_mode()
def _direction_metrics(
    model: live.SceneCrossingDirectionalModel,
    examples,
    *,
    direction: str,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
    device: torch.device,
) -> dict[str, Any]:
    logits_rows = training._logits_for_examples(model, examples, device=device)
    events = []
    truth = []
    observable = set()
    family_by_stream: dict[str, str] = {}
    for example, logits in zip(examples, logits_rows, strict=True):
        events.extend(
            event
            for event in training._events_for_logits(
                example,
                logits,
                thresholds=thresholds,
                peak_prominence=peak_prominence,
            )
            if event.direction == direction
        )
        truth.extend(event for event in example.truth_events if event.direction == direction)
        observable.update(example.observable_event_keys)
        family_by_stream[example.world_id] = example.family
    return training._score_settled_events(
        events,
        truth_events=truth,
        observable_event_keys=observable,
        family_by_stream=family_by_stream,
        event_association_ms=training.DEFAULT_EVENT_ASSOCIATION_MS,
    )


def _settled_epoch_selection_key(
    model: live.SceneCrossingDirectionalModel,
    examples,
    *,
    thresholds: tuple[tuple[float, float], ...],
    peak_prominence: float,
    device: torch.device,
) -> tuple[float, ...]:
    metrics = training.evaluate(
        model,
        examples,
        thresholds=thresholds,
        peak_prominence=peak_prominence,
        device=device,
    )
    confusion = metrics["confusion"]
    return (
        float(_family_error(metrics, "dense_crowd")),
        float(int(confusion["fp"]) + int(confusion["fn"])),
        float(confusion["fp"]),
        float(metrics["wrong_direction"]),
        float(metrics["duplicates"]),
        -float(metrics["f1"]),
    )


def _calibrate_exit(
    model: live.SceneCrossingDirectionalModel,
    examples,
    *,
    source_thresholds: tuple[tuple[float, float], ...],
    source_prominence: float,
    device: torch.device,
) -> tuple[tuple[tuple[float, float], ...], list[dict[str, Any]]]:
    logits_rows = training._logits_for_examples(model, examples, device=device)
    frames_rows = [training._calibration_frames(example) for example in examples]
    probability_rows = [torch.sigmoid(logits).tolist() for logits in logits_rows]
    support_steps_rows = [
        training._calibration_support_steps(example, frames)
        for example, frames in zip(examples, frames_rows, strict=True)
    ]
    rows: list[dict[str, Any]] = []
    for primary in PROTOCOL["exit_primary_thresholds"]:
        for overflow in PROTOCOL["exit_overflow_thresholds"]:
            thresholds = (
                (float(source_thresholds[0][0]), float(primary)),
                (float(source_thresholds[1][0]), float(overflow)),
            )
            metrics = training._evaluate_logits(
                examples,
                logits_rows,
                thresholds=thresholds,
                peak_prominence=source_prominence,
                frames_rows=frames_rows,
                probability_rows=probability_rows,
                support_steps_rows=support_steps_rows,
            )
            confusion = metrics["confusion"]
            rows.append(
                {
                    "exit_primary_threshold": float(primary),
                    "exit_overflow_threshold": float(overflow),
                    "tp": int(confusion["tp"]),
                    "fp": int(confusion["fp"]),
                    "fn": int(confusion["fn"]),
                    "precision": float(metrics["precision"]),
                    "recall": float(metrics["recall"]),
                    "f1": float(metrics["f1"]),
                    "duplicates": int(metrics["duplicates"]),
                    "wrong_direction": int(metrics["wrong_direction"]),
                    "dense_error": _family_error(metrics, "dense_crowd"),
                }
            )

    def key(row: Mapping[str, Any]) -> tuple[int, int, int, int, int, float]:
        return (
            int(row["fp"]) + int(row["fn"]),
            int(row["dense_error"]),
            int(row["fp"]),
            int(row["wrong_direction"]),
            int(row["duplicates"]),
            -float(row["f1"]),
        )

    selected = min(rows, key=key)
    return (
        (
            (float(source_thresholds[0][0]), float(selected["exit_primary_threshold"])),
            (float(source_thresholds[1][0]), float(selected["exit_overflow_threshold"])),
        ),
        rows,
    )


def _synthetic_acceptance(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    baseline_entry: Mapping[str, Any],
    candidate_entry: Mapping[str, Any],
    baseline_exit: Mapping[str, Any],
    candidate_exit: Mapping[str, Any],
) -> dict[str, Any]:
    b = baseline["confusion"]
    c = candidate["confusion"]
    dense_b = (baseline.get("by_family") or {}).get("dense_crowd") or {}
    dense_c = (candidate.get("by_family") or {}).get("dense_crowd") or {}
    entry_b = baseline_entry["confusion"]
    entry_c = candidate_entry["confusion"]
    exit_b = baseline_exit["confusion"]
    exit_c = candidate_exit["confusion"]
    checks = {
        "overall_error_reduction": (
            int(b["fp"]) + int(b["fn"]) - int(c["fp"]) - int(c["fn"])
            >= int(SYNTHETIC_ACCEPTANCE["overall_error_reduction_min"])
        ),
        "dense_error_reduction": (
            int(dense_b.get("fp", 0)) + int(dense_b.get("fn", 0))
            - int(dense_c.get("fp", 0)) - int(dense_c.get("fn", 0))
            >= int(SYNTHETIC_ACCEPTANCE["dense_error_reduction_min"])
        ),
        "overall_precision": float(candidate["precision"]) >= float(baseline["precision"]) - float(SYNTHETIC_ACCEPTANCE["overall_precision_regression_max"]),
        "overall_recall": float(candidate["recall"]) >= float(baseline["recall"]) - float(SYNTHETIC_ACCEPTANCE["overall_recall_regression_max"]),
        "dense_fp": int(dense_c.get("fp", 0)) <= int(dense_b.get("fp", 0)) + int(SYNTHETIC_ACCEPTANCE["dense_fp_increase_max"]),
        "exit_fn_reduction": int(exit_b["fn"]) - int(exit_c["fn"]) >= int(SYNTHETIC_ACCEPTANCE["exit_fn_reduction_min"]),
        "exit_fp": int(exit_c["fp"]) <= int(exit_b["fp"]) + int(SYNTHETIC_ACCEPTANCE["exit_fp_increase_max"]),
        "entry_fn": int(entry_c["fn"]) <= int(entry_b["fn"]) + int(SYNTHETIC_ACCEPTANCE["entry_fn_increase_max"]),
        "entry_fp": int(entry_c["fp"]) <= int(entry_b["fp"]) + int(SYNTHETIC_ACCEPTANCE["entry_fp_increase_max"]),
        "local_error": _family_error(candidate, "local_multiplicity") <= _family_error(baseline, "local_multiplicity") + int(SYNTHETIC_ACCEPTANCE["local_error_increase_max"]),
        "multi_error": _family_error(candidate, "multi_crossing") <= _family_error(baseline, "multi_crossing") + int(SYNTHETIC_ACCEPTANCE["multi_error_increase_max"]),
        "duplicates": int(candidate["duplicates"]) <= int(baseline["duplicates"]) + int(SYNTHETIC_ACCEPTANCE["duplicate_increase_max"]),
        "wrong_direction": int(candidate["wrong_direction"]) <= int(baseline["wrong_direction"]) + int(SYNTHETIC_ACCEPTANCE["wrong_direction_increase_max"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _compact_direction(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "confusion": dict(metrics["confusion"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
    }


def _compact_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    families = {}
    for family in ("dense_crowd", "local_multiplicity", "multi_crossing", "handoff_robustness", "tangential_edge_transfer"):
        if family in (metrics.get("by_family") or {}):
            families[family] = dict(metrics["by_family"][family])
    return {
        "confusion": dict(metrics["confusion"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "duplicates": int(metrics["duplicates"]),
        "wrong_direction": int(metrics["wrong_direction"]),
        "by_family": families,
    }


def _save_candidate(
    model: live.SceneCrossingDirectionalModel,
    source_payload: Mapping[str, Any],
    *,
    thresholds: tuple[tuple[float, float], ...],
    prominence: float,
    selected_epoch: int,
    selected_dev_loss: float,
    zero_columns: Sequence[int],
) -> None:
    payload = deepcopy(dict(source_payload))
    payload["state_dict"] = model.cpu().state_dict()
    payload["thresholds"] = [list(row) for row in thresholds]
    payload["checkpoint_version"] = live.RETIRED_MEMORY_CHECKPOINT_VERSION
    architecture = dict(payload["architecture"])
    architecture["peak_prominence"] = float(prominence)
    architecture["lost_tracklet_policy"] = live.RETIRED_MEMORY_TRACKLET_POLICY
    architecture["lost_tracklet_max_age_ms"] = live.LOST_TRACKLET_MAX_AGE_MS
    architecture["retired_tracklet_max_age_ms"] = live.RETIRED_TRACKLET_MAX_AGE_MS
    architecture["retired_memory_direction_policy"] = live.RETIRED_MEMORY_DIRECTIONAL_EXIT_ONLY
    payload["architecture"] = architecture
    payload["training"] = {
        "data_policy": "synthetic_only",
        "source_model": str(SOURCE.relative_to(ROOT)),
        "source_model_sha256": sha256_file(SOURCE),
        "adaptation": {
            "kind": "exit_expert_only_retired_fragment_memory_v1",
            "epoch_selection": str(PROTOCOL["epoch_selection"]),
            "feature_contract": str(PROTOCOL["candidate_feature_contract"]),
        },
        "entry_weights": "exact_frozen_P065",
        "entry_behavior": "paired synthetic V46/V56 nonregression required before reviewed real",
        "entry_decoder": "exact_frozen_P065",
        "peak_prominence": "exact_frozen_P065",
        "exit_zero_input_columns_preserved": [int(value) for value in zero_columns],
        "protocol": PROTOCOL,
        "selected_epoch": int(selected_epoch),
        "selected_validation_loss": float(selected_dev_loss),
        "decoder_selection": "synthetic_validation_exit_thresholds_only",
        "training_data_policy": "synthetic_only",
    }
    payload["training_data_policy"] = "synthetic_only"
    CANDIDATE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, CANDIDATE)
    loaded, metadata, _digest = live.load_scene_crossing_checkpoint(CANDIDATE)
    if not isinstance(loaded, live.SceneCrossingDirectionalModel):
        raise RuntimeError("saved V56 candidate did not reload as a directional model")
    if metadata.get("checkpoint_version") != live.RETIRED_MEMORY_CHECKPOINT_VERSION:
        raise RuntimeError("saved candidate did not bind the V56 retired-memory feature contract")
    if not loaded.entry_excludes_retired_tracklets:
        raise RuntimeError("saved V56 candidate did not preserve the exit-only retired-memory policy")


def _candidate_freeze_payload(
    *,
    synthetic_baseline: Mapping[str, Any],
    synthetic_candidate: Mapping[str, Any],
    acceptance: Mapping[str, Any],
    selected_epoch: int,
    selected_validation_loss: float,
    thresholds: tuple[tuple[float, float], ...],
    zero_columns: Sequence[int],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "passage_dense_merge_split_exit_challenger_v6_candidate_freeze",
        "date": "2026-11-05",
        "status": "frozen_before_reviewed_real_scoring",
        "candidate": {"path": str(CANDIDATE.relative_to(ROOT)), "sha256": sha256_file(CANDIDATE)},
        "checkpoint_version": live.RETIRED_MEMORY_CHECKPOINT_VERSION,
        "candidate_feature_contract": str(PROTOCOL["candidate_feature_contract"]),
        "source_p065": {"path": str(SOURCE.relative_to(ROOT)), "sha256": sha256_file(SOURCE)},
        "protocol_freeze": {"path": str(FREEZE.relative_to(ROOT)), "sha256": sha256_file(FREEZE)},
        "real_manifest": {"path": str(REAL_MANIFEST.relative_to(ROOT)), "sha256": sha256_file(REAL_MANIFEST)},
        "selected_epoch": int(selected_epoch),
        "selected_validation_loss": float(selected_validation_loss),
        "thresholds": [list(row) for row in thresholds],
        "peak_prominence": float(live.load_scene_crossing_checkpoint(SOURCE)[1]["architecture"]["peak_prominence"]),
        "exit_zero_input_columns_preserved": [int(value) for value in zero_columns],
        "independent_dev_baseline": dict(synthetic_baseline),
        "independent_dev_candidate": dict(synthetic_candidate),
        "synthetic_acceptance": dict(acceptance),
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "helper_sha256": sha256_file(Path(__file__)),
    }


def _real_acceptance(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    b = baseline["overall"]
    c = candidate["overall"]
    checks = {
        "tp_gain": int(c["tp"]) >= int(b["tp"]) + int(REAL_ACCEPTANCE["tp_gain_min"]),
        "fn_reduction": int(c["fn"]) <= int(b["fn"]) - int(REAL_ACCEPTANCE["fn_reduction_min"]),
        "fp": int(c["fp"]) <= int(b["fp"]) + int(REAL_ACCEPTANCE["fp_increase_max"]),
        "duplicates": int(c["duplicates"]) <= int(b["duplicates"]) + int(REAL_ACCEPTANCE["duplicate_increase_max"]),
        "wrong_direction": int(c["wrong_direction"]) <= int(b["wrong_direction"]) + int(REAL_ACCEPTANCE["wrong_direction_increase_max"]),
        "precision": float(c["precision_on_reviewed_event_coverage"]) >= float(b["precision_on_reviewed_event_coverage"]) - float(REAL_ACCEPTANCE["precision_regression_max"]),
        "recall": float(c["recall"]) >= float(b["recall"]) + float(REAL_ACCEPTANCE["recall_gain_min"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


def run() -> dict[str, Any]:
    freeze_payload = _require_freeze()
    if RESULT.exists() or CANDIDATE_FREEZE.exists() or CANDIDATE.exists() or RUN_STATE.exists():
        raise RuntimeError("fresh challenger run artifacts already exist; do not reuse consumed seeds")

    with exclusive_heavy_job(ROOT, action="dense-merge-split-exit-challenger-v6"):
        _write_run_state("building_train")
        train_examples = _build_examples(
            "dense-merge-split-exit-train-v6",
            PROTOCOL["train_seed"],
            PROTOCOL["train"],
            retain_retired_tracklets=True,
        )
        train_retired_tokens = _retired_token_count(train_examples)
        if train_retired_tokens <= 0:
            raise RuntimeError("V56 training population did not exercise retired-fragment memory")
        _write_run_state("building_validation", train_worlds=len(train_examples))
        validation_examples = _build_examples(
            "dense-merge-split-exit-validation-v6",
            PROTOCOL["validation_seed"],
            PROTOCOL["validation"],
            retain_retired_tracklets=True,
        )
        validation_retired_tokens = _retired_token_count(validation_examples)
        if validation_retired_tokens <= 0:
            raise RuntimeError("V56 validation population did not exercise retired-fragment memory")

        source_model, source_metadata, source_sha = live.load_scene_crossing_checkpoint(SOURCE)
        if source_sha != freeze_payload["source_p065"]["sha256"]:
            raise RuntimeError("P065 source hash changed after freeze")
        if not isinstance(source_model, live.SceneCrossingDirectionalModel):
            raise TypeError("P065 must be a directional model for exit-only adaptation")
        source_model.entry_excludes_retired_tracklets = True
        source_payload = torch.load(SOURCE, map_location="cpu", weights_only=True)
        source_thresholds = tuple(tuple(float(value) for value in row) for row in source_payload["thresholds"])
        source_prominence = float(source_payload["architecture"]["peak_prominence"])
        entry_before = _entry_state(source_model)
        zero_columns = _source_zero_columns(source_model)
        if not zero_columns:
            raise RuntimeError("P065 exit expert no longer has exact-zero raw input exclusions")
        hook = _prepare_exit_only(source_model, zero_columns)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _write_run_state(
            "training",
            train_worlds=len(train_examples),
            validation_worlds=len(validation_examples),
            train_retired_tokens=train_retired_tokens,
            validation_retired_tokens=validation_retired_tokens,
            zero_columns=list(zero_columns),
        )
        candidate_model, selected_epoch, selected_dev_loss, epoch_metrics = training.train_model(
            train_examples,
            validation_examples,
            model_seed=int(PROTOCOL["model_seed"]),
            epochs=int(PROTOCOL["epochs"]),
            batch_size=int(PROTOCOL["batch_size"]),
            learning_rate=float(PROTOCOL["learning_rate"]),
            device=device,
            initial_model=source_model,
            source_preservation_weight=0.0,
            selection_key_fn=lambda model: _settled_epoch_selection_key(
                model,
                validation_examples,
                thresholds=source_thresholds,
                peak_prominence=source_prominence,
                device=device,
            ),
        )
        hook.remove()
        if not isinstance(candidate_model, live.SceneCrossingDirectionalModel):
            raise TypeError("exit-only adaptation returned the wrong model type")
        if not _entry_exact(candidate_model, entry_before):
            raise RuntimeError("P065 entry function changed during exit-only optimization")
        if not _zero_columns_exact(candidate_model, zero_columns):
            raise RuntimeError("P065 exit input exclusions regrew during optimization")
        selected_runtime_key = _settled_epoch_selection_key(
            candidate_model,
            validation_examples,
            thresholds=source_thresholds,
            peak_prominence=source_prominence,
            device=device,
        )

        _write_run_state(
            "calibrating_exit",
            selected_epoch=int(selected_epoch),
            selected_runtime_key=list(selected_runtime_key),
        )
        thresholds, calibration_rows = _calibrate_exit(
            candidate_model,
            validation_examples,
            source_thresholds=source_thresholds,
            source_prominence=source_prominence,
            device=device,
        )

        _write_run_state("building_independent_dev", selected_epoch=int(selected_epoch))
        independent_dev = _build_examples(
            "dense-merge-split-exit-independent-dev-v6",
            PROTOCOL["independent_dev_seed"],
            PROTOCOL["independent_dev"],
            retain_retired_tracklets=True,
        )
        independent_dev_baseline = _build_examples(
            "dense-merge-split-exit-independent-dev-v6",
            PROTOCOL["independent_dev_seed"],
            PROTOCOL["independent_dev"],
            retain_retired_tracklets=False,
        )
        _assert_paired_examples(independent_dev_baseline, independent_dev)
        independent_retired_tokens = _retired_token_count(independent_dev)
        if independent_retired_tokens <= 0:
            raise RuntimeError("V56 independent dev did not exercise retired-fragment memory")
        source_model_eval, _source_meta_eval, _source_sha_eval = live.load_scene_crossing_checkpoint(SOURCE)
        baseline_metrics = training.evaluate(
            source_model_eval,
            independent_dev_baseline,
            thresholds=source_thresholds,
            peak_prominence=source_prominence,
            device=device,
        )
        candidate_metrics = training.evaluate(
            candidate_model,
            independent_dev,
            thresholds=thresholds,
            peak_prominence=source_prominence,
            device=device,
        )
        baseline_entry = _direction_metrics(
            source_model_eval,
            independent_dev_baseline,
            direction="entry",
            thresholds=source_thresholds,
            peak_prominence=source_prominence,
            device=device,
        )
        candidate_entry = _direction_metrics(
            candidate_model,
            independent_dev,
            direction="entry",
            thresholds=thresholds,
            peak_prominence=source_prominence,
            device=device,
        )
        baseline_exit = _direction_metrics(
            source_model_eval,
            independent_dev_baseline,
            direction="exit",
            thresholds=source_thresholds,
            peak_prominence=source_prominence,
            device=device,
        )
        candidate_exit = _direction_metrics(
            candidate_model,
            independent_dev,
            direction="exit",
            thresholds=thresholds,
            peak_prominence=source_prominence,
            device=device,
        )
        compact_baseline = _compact_metrics(baseline_metrics)
        compact_candidate = _compact_metrics(candidate_metrics)
        compact_baseline_entry = _compact_direction(baseline_entry)
        compact_candidate_entry = _compact_direction(candidate_entry)
        compact_baseline_exit = _compact_direction(baseline_exit)
        compact_candidate_exit = _compact_direction(candidate_exit)
        synthetic_gate = _synthetic_acceptance(
            baseline_metrics,
            candidate_metrics,
            baseline_entry=baseline_entry,
            candidate_entry=candidate_entry,
            baseline_exit=baseline_exit,
            candidate_exit=candidate_exit,
        )

        if not synthetic_gate["pass"]:
            result = {
                "schema_version": 1,
                "kind": "passage_dense_merge_split_exit_challenger_v6_result",
                "date": "2026-11-05",
                "decision": "reject_before_reviewed_real",
                "synthetic_only": True,
                "reviewed_real_used": False,
                "selected_epoch": int(selected_epoch),
                "selected_validation_loss": float(selected_dev_loss),
                "selected_validation_runtime_key": list(selected_runtime_key),
                "thresholds": [list(row) for row in thresholds],
                "zero_columns_preserved": list(zero_columns),
                "entry_weights_exact": True,
                "independent_dev_baseline": compact_baseline,
                "independent_dev_candidate": compact_candidate,
                "independent_dev_by_direction": {
                    "baseline": {"entry": compact_baseline_entry, "exit": compact_baseline_exit},
                    "candidate": {"entry": compact_candidate_entry, "exit": compact_candidate_exit},
                },
                "synthetic_acceptance": synthetic_gate,
                "calibration_rows": calibration_rows,
                "epoch_metrics": epoch_metrics,
                "population": {
                    "train_worlds": len(train_examples),
                    "validation_worlds": len(validation_examples),
                    "independent_dev_worlds": len(independent_dev),
                    "train_retired_tokens": train_retired_tokens,
                    "validation_retired_tokens": validation_retired_tokens,
                    "independent_dev_retired_tokens": independent_retired_tokens,
                },
                "production_action": "none_P065_retained",
                "helper_sha256": sha256_file(Path(__file__)),
                "seed_disposition": "train/validation/independent-dev/model seeds consumed; do not reuse",
            }
            _write_json(RESULT, result)
            _write_run_state("completed", decision=result["decision"])
            return result

        _save_candidate(
            candidate_model,
            source_payload,
            thresholds=thresholds,
            prominence=source_prominence,
            selected_epoch=selected_epoch,
            selected_dev_loss=selected_dev_loss,
            zero_columns=zero_columns,
        )
        frozen_candidate = _candidate_freeze_payload(
            synthetic_baseline=compact_baseline,
            synthetic_candidate=compact_candidate,
            acceptance=synthetic_gate,
            selected_epoch=selected_epoch,
            selected_validation_loss=selected_dev_loss,
            thresholds=thresholds,
            zero_columns=zero_columns,
        )
        _write_json(CANDIDATE_FREEZE, frozen_candidate)

        # Real truth is first opened only after the candidate artifact and its
        # synthetic acceptance are immutable on disk.
        from pipeline.passage.training.installed_benchmark import (
            benchmark_installed_scene_crossing_suite,
        )

        _write_run_state("reviewed_real_baseline", candidate_sha256=sha256_file(CANDIDATE))
        baseline_real = benchmark_installed_scene_crossing_suite(
            manifest_path=REAL_MANIFEST,
            model_path=SOURCE,
            max_sessions=4096,
        )
        _write_run_state("reviewed_real_candidate", candidate_sha256=sha256_file(CANDIDATE))
        candidate_real = benchmark_installed_scene_crossing_suite(
            manifest_path=REAL_MANIFEST,
            model_path=CANDIDATE,
            max_sessions=4096,
        )
        real_gate = _real_acceptance(baseline_real, candidate_real)
        decision = "keep_for_fresh_review_confirmation" if real_gate["pass"] else "reject_after_one_shot_reviewed_real"
        result = {
            "schema_version": 1,
            "kind": "passage_dense_merge_split_exit_challenger_v6_result",
            "date": "2026-11-05",
            "decision": decision,
            "synthetic_only_training_and_calibration": True,
            "reviewed_real_used_once_after_freeze": True,
            "candidate": frozen_candidate["candidate"],
            "selected_epoch": int(selected_epoch),
            "selected_validation_loss": float(selected_dev_loss),
            "selected_validation_runtime_key": list(selected_runtime_key),
            "thresholds": [list(row) for row in thresholds],
            "entry_weights_exact": True,
            "zero_columns_preserved": list(zero_columns),
            "independent_dev_baseline": compact_baseline,
            "independent_dev_candidate": compact_candidate,
            "independent_dev_by_direction": {
                "baseline": {"entry": compact_baseline_entry, "exit": compact_baseline_exit},
                "candidate": {"entry": compact_candidate_entry, "exit": compact_candidate_exit},
            },
            "synthetic_acceptance": synthetic_gate,
            "reviewed_real_baseline": {
                "manifest": baseline_real["manifest"],
                "session_count": baseline_real["session_count"],
                "aggregate_session_count": baseline_real["aggregate_session_count"],
                "overall": baseline_real["overall"],
                "by_split": baseline_real["by_split"],
            },
            "reviewed_real_candidate": {
                "manifest": candidate_real["manifest"],
                "session_count": candidate_real["session_count"],
                "aggregate_session_count": candidate_real["aggregate_session_count"],
                "overall": candidate_real["overall"],
                "by_split": candidate_real["by_split"],
            },
            "real_acceptance": real_gate,
            "candidate_freeze_sha256": sha256_file(CANDIDATE_FREEZE),
            "production_action": "none_P065_retained_pending_fresh_review" if real_gate["pass"] else "none_P065_retained",
            "helper_sha256": sha256_file(Path(__file__)),
            "seed_disposition": "train/validation/independent-dev/model seeds consumed; do not reuse",
        }
        _write_json(RESULT, result)
        _write_run_state("completed", decision=decision, candidate_sha256=sha256_file(CANDIDATE))
        return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args(argv)
    if args.freeze:
        print(json.dumps(freeze(), indent=2, sort_keys=True))
        return
    result = run()
    print(
        json.dumps(
            {
                "decision": result.get("decision"),
                "selected_epoch": result.get("selected_epoch"),
                "synthetic_acceptance": result.get("synthetic_acceptance"),
                "real_acceptance": result.get("real_acceptance"),
                "result": str(RESULT),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
