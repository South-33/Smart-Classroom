"""Fresh gate-aligned structural verifier trial.

V1 failed before validation because its classifier was fit on candidates that
the runtime structural gate would always reject. A training-only diagnosis on
that same fresh split showed strict separation once fitting was restricted to
the runtime-eligible domain. V2 freezes that alignment before new data.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.experiment.handoff_candidate_hidden_verifier_trial import run as trial
from pipeline.passage.experiment.handoff_candidate_structural_gate import run as v1
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
DATE = "2026-11-08"
INFORMATION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-structural-gated-training-domain-information-v1-result-20261108.json"
)
V1_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-structural-gated-verifier-v1-result-20261108.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-structural-gated-verifier-v2-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-structural-gated-verifier-v2-result-20261108.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-structural-gated-verifier-v2-run-state-20261108.json"
)
SELECTED_STATE = ROOT / (
    "pipeline/passage/output/tmp/"
    "handoff-candidate-structural-gated-verifier-v2-selected-20261108.pt"
)
BRANCH = ROOT / (
    "pipeline/passage/output/tmp/"
    "handoff-candidate-structural-gated-verifier-v2-20261108.pt"
)

GATE_ID = "single_recent_loss"
PROTOCOL = deepcopy(v1.PROTOCOL)
PROTOCOL.update(
    {
        "train_seed": 2026132001,
        "validation_seed": 2026132002,
        "independent_dev_seed": 2026132003,
        "model_seed": 2026132004,
    }
)
PROTOCOL["train"] = deepcopy(PROTOCOL["train"])
PROTOCOL["train"]["handoff_decoy"] = 96

TRAIN_POPULATION_GATE = {
    "positive_candidates_min": 12,
    "negative_candidates_min": 40,
    "strict_linear_separation_required": True,
}


def _portable_sha256(path: Path) -> str:
    return hashlib.sha256(
        path.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _write_state(stage: str, **extra: Any) -> None:
    _write_json(
        RUN_STATE,
        {
            "schema_version": 1,
            "kind": "passage_handoff_candidate_structural_gated_verifier_v2_run_state",
            "date": DATE,
            "stage": stage,
            "train_seed": PROTOCOL["train_seed"],
            "validation_seed": PROTOCOL["validation_seed"],
            "independent_dev_seed": PROTOCOL["independent_dev_seed"],
            "model_seed": PROTOCOL["model_seed"],
            "helper_sha256": _portable_sha256(Path(__file__)),
            **extra,
        },
    )


def _eligible(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [record for record in records if int(record["recent_inside_losses"]) == 1]


def _fit_gate_training_only(
    records: Sequence[Mapping[str, Any]], *, seed: int
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    rows = trial._labeled(records)
    features = torch.stack([record["features"] for record in rows]).float()
    labels = torch.tensor([record["label"] for record in rows], dtype=torch.float32)
    positive = int(labels.sum().item())
    negative = int(len(labels) - positive)
    if positive < int(TRAIN_POPULATION_GATE["positive_candidates_min"]):
        raise RuntimeError(f"gate-aligned training positives too small: {positive}")
    if negative < int(TRAIN_POPULATION_GATE["negative_candidates_min"]):
        raise RuntimeError(f"gate-aligned training negatives too small: {negative}")

    mean = features.mean(dim=0)
    std = features.std(dim=0).clamp(min=1e-4)
    torch.manual_seed(int(seed))
    classifier = torch.nn.Linear(features.shape[-1], 1)
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=float(PROTOCOL["classifier_learning_rate"]),
        weight_decay=float(PROTOCOL["classifier_weight_decay"]),
    )
    positive_weight = torch.tensor([negative / positive], dtype=torch.float32)
    standardized = (features - mean) / std
    for _step in range(int(PROTOCOL["classifier_steps"])):
        logits = classifier(standardized).squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=positive_weight
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        logits = classifier(standardized).squeeze(-1)
    positive_logits = logits[labels > 0.5]
    negative_logits = logits[labels <= 0.5]
    minimum_positive = float(positive_logits.min().item())
    maximum_negative = float(negative_logits.max().item())
    separated = minimum_positive > maximum_negative
    metrics = {
        "positive": positive,
        "negative": negative,
        "strict_linear_separation": separated,
        "min_positive_logit": minimum_positive,
        "max_negative_logit": maximum_negative,
        "training_margin_logit": minimum_positive - maximum_negative,
        "selected_threshold_logit": minimum_positive,
        "selected_threshold_probability": float(
            torch.sigmoid(torch.tensor(minimum_positive)).item()
        ),
    }
    if bool(TRAIN_POPULATION_GATE["strict_linear_separation_required"]) and not separated:
        raise RuntimeError(
            f"gate-aligned fresh training did not strictly separate: {metrics}"
        )
    state = {
        "mean": mean.detach().cpu(),
        "std": std.detach().cpu(),
        "weight": classifier.weight.detach().cpu().clone(),
        "bias": classifier.bias.detach().cpu().clone(),
        # Conservative cutoff frozen from training only. Strict runtime `>`
        # deliberately sacrifices the minimum training positive.
        "threshold_logit": torch.tensor(minimum_positive, dtype=torch.float32),
    }
    return state, metrics


def _robustness_errors(bundle: Mapping[str, Any]) -> int:
    row = bundle["broad"]["by_family"].get(
        "handoff_robustness", {"fp": 0, "fn": 0}
    )
    return int(row.get("fp", 0)) + int(row.get("fn", 0))


def _gate(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    candidate_stats: Mapping[str, Any],
    *,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    result = trial._gate(
        baseline, candidate, candidate_stats, contract=contract
    )
    robustness_ok = _robustness_errors(candidate) <= _robustness_errors(baseline)
    result = deepcopy(result)
    result["checks"]["broad_handoff_robustness_error"] = robustness_ok
    result["pass"] = bool(result["pass"] and robustness_ok)
    return result


def _save_state(
    state: Mapping[str, torch.Tensor],
    train_metrics: Mapping[str, Any],
    source_digest: str,
) -> str:
    SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "passage_handoff_candidate_structural_gated_verifier_v2_selected_state",
            "source_p065_sha256": source_digest,
            "protocol": PROTOCOL,
            "gate_id": GATE_ID,
            "train_population_gate": TRAIN_POPULATION_GATE,
            "threshold_rule": "fresh_gate_aligned_train_min_positive_logit_strict_gt",
            "state": {
                key: value.detach().cpu().clone() for key, value in state.items()
            },
            "train_metrics": dict(train_metrics),
            "helper_sha256": _portable_sha256(Path(__file__)),
        },
        SELECTED_STATE,
    )
    return sha256_file(SELECTED_STATE)


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen.get("helper_sha256") != _portable_sha256(Path(__file__)):
        raise RuntimeError("v2 helper changed after freeze")
    if frozen.get("base_v1_helper_sha256") != _portable_sha256(Path(v1.__file__)):
        raise RuntimeError("v1 helper dependency changed after freeze")
    if frozen.get("protocol") != PROTOCOL:
        raise RuntimeError("v2 protocol changed after freeze")
    if frozen.get("gate_id") != GATE_ID:
        raise RuntimeError("v2 structural gate changed after freeze")
    if frozen.get("train_population_gate") != TRAIN_POPULATION_GATE:
        raise RuntimeError("v2 train population gate changed after freeze")
    if frozen.get("validation_gate") != trial.VALIDATION_GATE:
        raise RuntimeError("v2 validation gate changed after freeze")
    if frozen.get("independent_dev_gate") != trial.INDEPENDENT_DEV_GATE:
        raise RuntimeError("v2 independent-dev gate changed after freeze")
    if frozen.get("evidence", {}).get("training_domain_sha256") != sha256_file(INFORMATION):
        raise RuntimeError("v2 training-domain evidence changed after freeze")
    if frozen.get("evidence", {}).get("v1_result_sha256") != sha256_file(V1_RESULT):
        raise RuntimeError("v2 v1-result evidence changed after freeze")
    if frozen.get("source_p065", {}).get("sha256") != sha256_file(trial.SOURCE):
        raise RuntimeError("P065 changed after freeze")
    return frozen


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("structural-gated verifier v2 artifacts already exist")
    information = json.loads(INFORMATION.read_text(encoding="utf-8"))
    v1_result = json.loads(V1_RESULT.read_text(encoding="utf-8"))
    if information.get("decision") != "supports_fresh_gate_aligned_training_trial":
        raise RuntimeError("training-domain diagnosis does not authorize v2")
    if v1_result.get("decision") != "reject_before_validation":
        raise RuntimeError("v1 was not rejected before validation as expected")
    source, metadata, digest = trial._source_model()
    del source
    payload = {
        "schema_version": 1,
        "kind": "passage_handoff_candidate_structural_gated_verifier_v2_freeze",
        "date": DATE,
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Can gate-aligned verifier training preserve the single-recent-loss "
            "zero-safety-debt recall gain on fresh validation and independent dev?"
        ),
        "protocol": PROTOCOL,
        "gate_id": GATE_ID,
        "gate_rule": "recent_inside_losses == 1",
        "classifier": "Linear(96,1) on frozen P065 exit hidden state",
        "training_domain": "only runtime candidates satisfying the structural gate",
        "train_population_gate": TRAIN_POPULATION_GATE,
        "training_negative_strengthening": (
            "handoff_decoy train worlds increased from 48 to 96 before fresh generation; "
            "validation and independent-dev populations unchanged"
        ),
        "threshold_rule": (
            "fresh gated-training minimum positive classifier logit; runtime accepts only "
            "scores strictly greater than the frozen cutoff"
        ),
        "validation_gate": trial.VALIDATION_GATE,
        "independent_dev_gate": trial.INDEPENDENT_DEV_GATE,
        "additional_gate": (
            "handoff_robustness broad-family FP+FN may not increase on validation or independent dev"
        ),
        "rescue_policy": (
            "For an eligible accepted candidate only, raise P065 primary-exit logit to at "
            "least the verifier logit; entry, overflow, thresholds, prominence, support and "
            "settlement remain unchanged."
        ),
        "source_p065": {
            "path": str(trial.SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
        },
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "evidence": {
            "training_domain_path": str(INFORMATION.relative_to(ROOT)).replace("\\", "/"),
            "training_domain_sha256": sha256_file(INFORMATION),
            "v1_result_path": str(V1_RESULT.relative_to(ROOT)).replace("\\", "/"),
            "v1_result_sha256": sha256_file(V1_RESULT),
        },
        "data_policy": {
            "synthetic_training_selection_only": True,
            "fresh_validation_generated_only_after_classifier_and_cutoff_frozen": True,
            "independent_dev_generated_only_if_validation_passes": True,
            "reviewed_real_used": False,
            "v1_validation_seed_reused": False,
            "v1_independent_dev_seed_reused": False,
        },
        "production_action": "none_P065_retained",
        "helper_sha256": _portable_sha256(Path(__file__)),
        "base_v1_helper_sha256": _portable_sha256(Path(v1.__file__)),
    }
    _write_json(FREEZE, payload)
    return payload


def _evaluate_split(
    split_name: str,
    seed: int,
    config: Mapping[str, Any],
    state: Mapping[str, torch.Tensor],
    *,
    source,
    thresholds,
    prominence: float,
    device: torch.device,
):
    return v1._evaluate_split(
        split_name,
        seed,
        config,
        state,
        source=source,
        thresholds=thresholds,
        prominence=prominence,
        device=device,
    )


def run() -> dict[str, Any]:
    _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("structural-gated verifier v2 fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("structural-gated verifier v2 requires CUDA")
    device = torch.device("cuda")

    with exclusive_heavy_job(ROOT, action="handoff-candidate-structural-gated-verifier-v2"):
        _write_state("building_train")
        train_broad, train_gap, train_decoy, _patterns, _arms = trial.population._build_split(
            "structural-gated-verifier-v2-train",
            int(PROTOCOL["train_seed"]),
            PROTOCOL["train"],
        )
        _require_freeze()
        source, metadata, source_digest = trial._source_model()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_examples = [*train_broad, *train_gap, *train_decoy]
        train_records, _ = trial._candidate_records(
            train_examples, source, thresholds, device=device
        )
        gated_train_records = _eligible(train_records)
        try:
            state, train_metrics = _fit_gate_training_only(
                gated_train_records, seed=int(PROTOCOL["model_seed"])
            )
        except RuntimeError as exc:
            result = {
                "schema_version": 1,
                "kind": "passage_handoff_candidate_structural_gated_verifier_v2_result",
                "date": DATE,
                "decision": "reject_before_validation",
                "failure_stage": "fresh_gate_aligned_training",
                "reason": str(exc),
                "train_candidate_population": trial._population(train_records),
                "train_structural_candidate_population": trial._population(gated_train_records),
                "validation_generated": False,
                "independent_dev_generated": False,
                "reviewed_real_used": False,
                "production_action": "none_P065_retained",
                "seed_disposition": (
                    "fresh train/model seeds consumed; validation and independent-dev seeds unopened"
                ),
                "helper_sha256": _portable_sha256(Path(__file__)),
            }
            _write_json(RESULT, result)
            _write_state("completed", decision=result["decision"])
            return result

        selected_sha = _save_state(state, train_metrics, source_digest)
        _write_state(
            "classifier_frozen_before_validation",
            train_worlds=len(train_examples),
            train_candidate_population=trial._population(train_records),
            train_structural_candidate_population=trial._population(gated_train_records),
            train_metrics=train_metrics,
            selected_state_sha256=selected_sha,
        )
        _require_freeze()

        _write_state(
            "building_validation",
            train_worlds=len(train_examples),
            train_metrics=train_metrics,
            selected_state_sha256=selected_sha,
        )
        validation_baseline, validation_candidate, validation_stats = _evaluate_split(
            "structural-gated-verifier-v2-validation",
            int(PROTOCOL["validation_seed"]),
            PROTOCOL["validation"],
            state,
            source=source,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        _require_freeze()
        validation_gate = _gate(
            validation_baseline,
            validation_candidate,
            validation_stats,
            contract=trial.VALIDATION_GATE,
        )
        common = {
            "schema_version": 1,
            "kind": "passage_handoff_candidate_structural_gated_verifier_v2_result",
            "date": DATE,
            "gate_id": GATE_ID,
            "train_candidate_population": trial._population(train_records),
            "train_structural_candidate_population": trial._population(gated_train_records),
            "train_metrics": train_metrics,
            "selected_state": {
                "path": str(SELECTED_STATE.relative_to(ROOT)).replace("\\", "/"),
                "sha256": selected_sha,
            },
            "validation_candidate_stats": validation_stats,
            "validation_baseline": validation_baseline,
            "validation_candidate": validation_candidate,
            "validation_gate": validation_gate,
            "synthetic_only": True,
            "reviewed_real_used": False,
            "production_action": "none_P065_retained",
            "helper_sha256": _portable_sha256(Path(__file__)),
        }
        if not validation_gate["pass"]:
            result = {
                **common,
                "decision": "reject_before_independent_dev",
                "independent_dev_generated": False,
                "seed_disposition": (
                    "train/validation/model seeds consumed; independent-dev seed remains unopened"
                ),
            }
            _write_json(RESULT, result)
            _write_state("completed", decision=result["decision"])
            return result

        _write_state(
            "building_independent_dev",
            selected_state_sha256=selected_sha,
            validation_gate=validation_gate,
        )
        independent_baseline, independent_candidate, independent_stats = _evaluate_split(
            "structural-gated-verifier-v2-independent-dev",
            int(PROTOCOL["independent_dev_seed"]),
            PROTOCOL["independent_dev"],
            state,
            source=source,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        _require_freeze()
        acceptance = _gate(
            independent_baseline,
            independent_candidate,
            independent_stats,
            contract=trial.INDEPENDENT_DEV_GATE,
        )
        branch_payload = None
        if acceptance["pass"]:
            torch.save(
                {
                    "kind": "passage_handoff_candidate_structural_gated_verifier_v2_branch",
                    "source_p065_sha256": source_digest,
                    "protocol": PROTOCOL,
                    "gate_id": GATE_ID,
                    "threshold_rule": "fresh_gate_aligned_train_min_positive_logit_strict_gt",
                    "selected_state_sha256": selected_sha,
                    "state": {
                        key: value.detach().cpu().clone() for key, value in state.items()
                    },
                    "helper_sha256": _portable_sha256(Path(__file__)),
                },
                BRANCH,
            )
            branch_payload = {
                "path": str(BRANCH.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(BRANCH),
            }
        result = {
            **common,
            "decision": (
                "integrate_runtime_and_freeze_before_reviewed_real"
                if acceptance["pass"]
                else "reject_before_reviewed_real"
            ),
            "independent_dev_candidate_stats": independent_stats,
            "independent_dev_baseline": independent_baseline,
            "independent_dev_candidate": independent_candidate,
            "synthetic_acceptance": acceptance,
            "branch": branch_payload,
            "seed_disposition": (
                "train/validation/independent-dev/model seeds consumed; do not reuse"
            ),
        }
        _write_json(RESULT, result)
        _write_state("completed", decision=result["decision"])
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    payload = freeze() if args.freeze else run()
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
