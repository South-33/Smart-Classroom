"""Fresh, recall-protected calibration of the causal event ownership readout.

The v1 model ranked proposals well, but a preregistered coarse threshold grid
could not remove false events safely. This is a *different frozen protocol* on
entirely new synthetic worlds: calibrate a cutoff strictly above every valid
eligible event score on fresh validation, then test once on an independent
population. It never opens or adjusts the consumed v1 validation data.

No model is promoted or attached to production; an accepted result needs a
separate incremental runtime integration and reviewed-real veto.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as base
from pipeline.passage.experiment.causal_event_owner import run as previous
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "causal-event-owner-calibrated-v1-freeze-20261108.json"
RESULT = RECEIPTS / "causal-event-owner-calibrated-v1-result-20261108.json"
RUN_STATE = RECEIPTS / "causal-event-owner-calibrated-v1-run-state-20261108.json"
MODEL = ROOT / "pipeline/passage/experiment/causal_event_owner/output/calibrated-v1-selected.pt"
DATE = "2026-11-08"
PRIOR = previous.RESULT
ELIGIBILITY_INDEX = previous.FEATURES.index("prior_same_direction_count_3s")
PROTOCOL = {
    "train_broad_seed": 2026133801,
    "validation_broad_seed": 2026133802,
    "independent_broad_seed": 2026133803,
    "train_echo_seed": 2026133811,
    "validation_echo_seed": 2026133812,
    "independent_echo_seed": 2026133813,
    "model_seed": previous.PROTOCOL["model_seed"],
    "train_broad_counts": dict(previous.PROTOCOL["train_broad_counts"]),
    "validation_broad_counts": dict(previous.PROTOCOL["validation_broad_counts"]),
    "independent_broad_counts": dict(previous.PROTOCOL["independent_broad_counts"]),
    "echo_train_worlds": previous.PROTOCOL["echo_train_worlds"],
    "echo_validation_worlds": previous.PROTOCOL["echo_validation_worlds"],
    "echo_independent_worlds": previous.PROTOCOL["echo_independent_worlds"],
    "min_train_negative_proposals": previous.PROTOCOL["min_train_negative_proposals"],
    "min_validation_negative_proposals": previous.PROTOCOL["min_validation_negative_proposals"],
    "dev_auc_min": previous.PROTOCOL["auxiliary_dev_auc_min"],
    "required_dev_fp_reduction": 2,
    "required_dev_duplicates_reduction": 2,
    "required_independent_fp_reduction": 2,
    "required_independent_duplicates_reduction": 1,
    "required_dev_echo_ghost_fp_reduction": 1,
    "required_independent_echo_ghost_fp_reduction": 1,
    "minimum_eligible_true_validation_proposals": 5,
    "eligibility": "later_same_direction_proposal_within_3000ms",
    "calibration": "strictly_greater_than_maximum_validation_matched_eligible_exit_reject_probability",
    "required_tp_loss": 0,
}


def _sources() -> dict[str, Path]:
    return {
        "launcher": Path(__file__),
        "v1_helper": Path(previous.__file__),
        "v1_freeze": previous.FREEZE,
        "v1_rejection": PRIOR,
        "source_p065": base.SOURCE,
        "training_evaluator": ROOT / "pipeline/passage/training/scene_crossing.py",
    }


def _write(path: Path, data: Mapping[str, Any]) -> None:
    base._write_json(path, data)


def _verify() -> dict:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["protocol"] != PROTOCOL or frozen["eligible_feature_name"] != previous.FEATURES[ELIGIBILITY_INDEX]:
        raise RuntimeError("calibrated ownership protocol changed after freeze")
    for name, path in _sources().items():
        if frozen["sources"].get(name) != sha256_file(path):
            raise RuntimeError(f"calibrated ownership source changed: {name}")
    return frozen


def _eligible(row: dict, index: int) -> bool:
    return (
        row["events"][index].direction == "exit"
        and float(row["features"][index, ELIGIBILITY_INDEX]) > 0.0
    )


def _mask_scores(cache: Sequence[dict], scores: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    result = []
    for row, values in zip(cache, scores, strict=True):
        values = values.clone()
        for i in range(len(row["events"])):
            if not _eligible(row, i):
                values[i] = 0.0
        result.append(values)
    return result


def _calibrate(cache: Sequence[dict], scores: Sequence[torch.Tensor]) -> dict:
    true_scores = [
        float(values[index])
        for row, values in zip(cache, scores, strict=True)
        for index in range(len(row["events"]))
        if _eligible(row, index) and float(row["labels"][index]) == 0.0
    ]
    false_scores = [
        float(values[index])
        for row, values in zip(cache, scores, strict=True)
        for index in range(len(row["events"]))
        if _eligible(row, index) and float(row["labels"][index]) > 0.5
    ]
    if len(true_scores) < PROTOCOL["minimum_eligible_true_validation_proposals"]:
        return {"valid": False, "reason": "too_few_eligible_true_events", "true_count": len(true_scores), "false_count": len(false_scores)}
    # A structural guarantee, measured exclusively from the *new* synthetic
    # validation labels: no event that matched truth can be vetoed on that split.
    cutoff = math.nextafter(max(true_scores), math.inf)
    return {
        "valid": True, "threshold": cutoff,
        "true_count": len(true_scores), "false_count": len(false_scores),
        "max_valid_probability": max(true_scores),
        "eligible_false_above_cutoff": sum(value >= cutoff for value in false_scores),
    }


def _ghost_fp_reduction(cache, scores, threshold):
    families = ("echo_local_exit_single_confuser_ghost", "echo_local_double_exit_ghost")
    removed = 0
    for family in families:
        baseline = previous._score(cache, None, None, family=family)
        candidate = previous._score(cache, scores, threshold, family=family)
        removed += int(baseline["confusion"]["fp"]) - int(candidate["confusion"]["fp"])
    return removed


def _safety(cache, scores, threshold, *, independent: bool) -> dict:
    required_fp = PROTOCOL["required_independent_fp_reduction"] if independent else PROTOCOL["required_dev_fp_reduction"]
    required_duplicates = PROTOCOL["required_independent_duplicates_reduction"] if independent else PROTOCOL["required_dev_duplicates_reduction"]
    required_echo = PROTOCOL["required_independent_echo_ghost_fp_reduction"] if independent else PROTOCOL["required_dev_echo_ghost_fp_reduction"]
    evaluation = previous._comparison(cache, scores, threshold=threshold,
                                      required_fp=required_fp, required_duplicates=required_duplicates)
    echo_gain = _ghost_fp_reduction(cache, scores, threshold)
    evaluation["echo_ghost_fp_removed"] = echo_gain
    evaluation["checks"]["echo_ghost_fp_reduction"] = echo_gain >= required_echo
    evaluation["pass"] = all(evaluation["checks"].values())
    return evaluation


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, MODEL)):
        raise RuntimeError("calibrated owner experiment already started")
    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    if prior.get("decision") != "close_direct_event_owner_unsafe_on_fresh_validation":
        raise RuntimeError("v1 ownership rejection not verified")
    if prior.get("independent_generated") is not False:
        raise RuntimeError("v1 independent set was unexpectedly opened")
    if tuple(previous.PROTOCOL["decision_thresholds"]) != (0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.995):
        raise RuntimeError("original coarse grid changed")
    # Technical calibration test uses invented numbers, not consumed data.
    true_max, false_val = 0.55, 0.70
    cutoff = math.nextafter(true_max, math.inf)
    if not (cutoff > true_max and cutoff < false_val):
        raise RuntimeError("strict float cutoff cannot separate technical example")
    payload = {
        "kind": "passage_causal_event_owner_calibrated_v1_freeze", "schema_version": 1,
        "date": DATE, "status": "frozen_before_new_synthetic_generation",
        "question": "Does recall-protected fresh-split calibration permit the same causal event owner to reject actual false duplicate exits, without introducing true-crossing loss?",
        "new_decision_mechanism": "Only repeat exit proposals with an earlier same-direction proposal in the previous 3 seconds are veto eligible. Fit the exact frozen v1 MLP on wholly new train worlds. On the new validation set choose one strict threshold above its maximum matched eligible exit false-event probability. Open independent worlds only if all event gates pass.",
        "no_retuning_policy": "No v1 train/dev world is reused, no v1 probability or threshold is read, and independent remains unopened until a single frozen validation rule succeeds.",
        "protocol": PROTOCOL,
        "eligible_feature_name": previous.FEATURES[ELIGIBILITY_INDEX],
        "architecture": "Identical v1 32->48->24->1 event ownership MLP with unchanged causal inputs, loss, epoch selection, and model seed; only the threshold selection policy changes.",
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
    }
    _write(FREEZE, payload)
    return payload


def run() -> dict:
    _verify()
    if any(path.exists() for path in (RESULT, RUN_STATE, MODEL)):
        raise RuntimeError("calibrated owner already started")
    if not torch.cuda.is_available():
        raise RuntimeError("laptop CUDA is required")
    configure_development_environment()
    lower_current_process_priority()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(PROTOCOL["model_seed"])
    torch.manual_seed(PROTOCOL["model_seed"])
    torch.cuda.manual_seed_all(PROTOCOL["model_seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    with exclusive_heavy_job(ROOT, action="causal-event-owner-calibrated-v1"):
        _write(RUN_STATE, {"date": DATE, "stage": "building_new_train_validation"})
        train, train_info = previous._split(
            "calibrated-owner-v1-train", PROTOCOL["train_broad_seed"], PROTOCOL["train_echo_seed"],
            PROTOCOL["train_broad_counts"], PROTOCOL["echo_train_worlds"],
        )
        dev, dev_info = previous._split(
            "calibrated-owner-v1-validation", PROTOCOL["validation_broad_seed"], PROTOCOL["validation_echo_seed"],
            PROTOCOL["validation_broad_counts"], PROTOCOL["echo_validation_worlds"],
        )
        _verify()
        baseline, metadata, digest = base._source_model()
        thresholds = tuple(tuple(map(float, row)) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        _write(RUN_STATE, {"date": DATE, "stage": "capturing_new_event_proposals", "train_info": train_info, "validation_info": dev_info})
        train_cache, train_population = previous._cache(baseline.to(device), train, thresholds=thresholds, prominence=prominence, device=device)
        dev_cache, dev_population = previous._cache(baseline, dev, thresholds=thresholds, prominence=prominence, device=device)
        result: dict[str, Any] = {
            "kind": "passage_causal_event_owner_calibrated_v1_result", "schema_version": 1,
            "date": DATE, "freeze_sha256": sha256_file(FREEZE),
            "source_p065_sha256": digest, "train_info": train_info, "validation_info": dev_info,
            "train_population": train_population, "validation_population": dev_population,
            "data_policy": "synthetic-only; independent unopened until validation acceptance; reviewed real untouched",
            "production_action": "none_P065_retained",
        }
        if train_population["exit_false"] < PROTOCOL["min_train_negative_proposals"] or dev_population["exit_false"] < PROTOCOL["min_validation_negative_proposals"]:
            result.update(decision="reject_new_event_proposal_population", independent_generated=False)
            _write(RESULT, result)
            _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
            return result
        _write(RUN_STATE, {"date": DATE, "stage": "fitting_frozen_causal_owner"})
        verifier, fit = previous._fit(train_cache, dev_cache, device=device)
        result["fit"] = fit
        if fit["dev_auc"] < PROTOCOL["dev_auc_min"]:
            result.update(decision="reject_new_causal_owner_auc", independent_generated=False)
            _write(RESULT, result)
            _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
            return result
        raw_dev_scores = previous._probabilities(verifier, dev_cache)
        calibration = _calibrate(dev_cache, raw_dev_scores)
        result["calibration"] = calibration
        if not calibration["valid"]:
            result.update(decision="reject_insufficient_valid_eligible_proposals", independent_generated=False)
            _write(RESULT, result)
            _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
            return result
        threshold = float(calibration["threshold"])
        dev_scores = _mask_scores(dev_cache, raw_dev_scores)
        validation = _safety(dev_cache, dev_scores, threshold, independent=False)
        result["validation_gate"] = validation
        if not validation["pass"]:
            result.update(decision="reject_calibrated_owner_on_new_validation", independent_generated=False,
                          next_action="Close calibration approach; do not select another cutoff on this validation set")
            _write(RESULT, result)
            _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
            return result

        _write(RUN_STATE, {"date": DATE, "stage": "building_unopened_independent_dev", "validation_threshold": threshold})
        independent, independent_info = previous._split(
            "calibrated-owner-v1-independent", PROTOCOL["independent_broad_seed"], PROTOCOL["independent_echo_seed"],
            PROTOCOL["independent_broad_counts"], PROTOCOL["echo_independent_worlds"],
        )
        control, _meta, control_digest = base._source_model()
        if control_digest != digest:
            raise RuntimeError("P065 changed before independent calibration replay")
        independent_cache, independent_population = previous._cache(
            control.to(device), independent, thresholds=thresholds, prominence=prominence, device=device,
        )
        independent_scores = _mask_scores(independent_cache, previous._probabilities(verifier, independent_cache))
        gate = _safety(independent_cache, independent_scores, threshold, independent=True)
        accepted = gate["pass"]
        result.update(
            decision="supports_calibrated_owner_for_incremental_runtime" if accepted else "reject_calibrated_owner_on_independent",
            independent_generated=True,
            independent_info=independent_info, independent_population=independent_population,
            independent_gate=gate,
            next_action="If accepted: freeze verifier, prove causal incremental parity, then reviewed-real regression; never deploy from synthetic alone. If rejected: close without tuning on independent.",
        )
        if accepted:
            MODEL.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": verifier.state_dict(), "feature_names": previous.FEATURES,
                        "threshold": threshold, "freeze_sha256": sha256_file(FREEZE)}, MODEL)
            result["model_path"] = str(MODEL.relative_to(ROOT)).replace("\\", "/")
            result["model_sha256"] = sha256_file(MODEL)
        _write(RESULT, result)
        _write(RUN_STATE, {"date": DATE, "stage": "completed", "decision": result["decision"]})
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else run(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
