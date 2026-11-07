"""Fresh structural-gated hidden verifier trial.

This is the fresh-seed follow-up authorized by the consumed-validation
structural-gate diagnosis. P065 stays frozen. A Linear(96, 1) verifier is fit
on fresh synthetic training candidates only. Runtime acceptance additionally
requires exactly one recent inside-loss edge.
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
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
DATE = "2026-11-08"
INFORMATION = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-structural-gate-information-v1-result-20261108.json"
)
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-structural-gated-verifier-v1-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-structural-gated-verifier-v1-result-20261108.json"
)
RUN_STATE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-structural-gated-verifier-v1-run-state-20261108.json"
)
SELECTED_STATE = ROOT / (
    "pipeline/passage/output/tmp/"
    "handoff-candidate-structural-gated-verifier-v1-selected-20261108.pt"
)
BRANCH = ROOT / (
    "pipeline/passage/output/tmp/"
    "handoff-candidate-structural-gated-verifier-v1-20261108.pt"
)

PROTOCOL = deepcopy(trial.PROTOCOL)
PROTOCOL.update(
    {
        "train_seed": 2026131901,
        "validation_seed": 2026131902,
        "independent_dev_seed": 2026131903,
        "model_seed": 2026131904,
    }
)
GATE_ID = "single_recent_loss"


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
            "kind": "passage_handoff_candidate_structural_gated_verifier_v1_run_state",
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


def _source_model():
    return trial._source_model()


def _eligible(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [record for record in records if int(record["recent_inside_losses"]) == 1]


def _candidate_population(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return trial._population(records)


def _save_state(
    state: Mapping[str, torch.Tensor],
    train_metrics: Mapping[str, Any],
    source_digest: str,
) -> str:
    SELECTED_STATE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "passage_handoff_candidate_structural_gated_verifier_v1_selected_state",
            "source_p065_sha256": source_digest,
            "protocol": PROTOCOL,
            "gate_id": GATE_ID,
            "threshold_rule": "fresh_train_min_positive_logit_strict_gt",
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
        raise RuntimeError("structural-gated verifier helper changed after freeze")
    if frozen.get("protocol") != PROTOCOL:
        raise RuntimeError("structural-gated verifier protocol changed after freeze")
    if frozen.get("gate_id") != GATE_ID:
        raise RuntimeError("structural gate changed after freeze")
    if frozen.get("validation_gate") != trial.VALIDATION_GATE:
        raise RuntimeError("validation gate changed after freeze")
    if frozen.get("independent_dev_gate") != trial.INDEPENDENT_DEV_GATE:
        raise RuntimeError("independent-dev gate changed after freeze")
    if frozen.get("evidence", {}).get("sha256") != sha256_file(INFORMATION):
        raise RuntimeError("structural-gate evidence changed after freeze")
    if frozen.get("source_p065", {}).get("sha256") != sha256_file(trial.SOURCE):
        raise RuntimeError("P065 changed after freeze")
    return frozen


def freeze() -> dict[str, Any]:
    if any(path.exists() for path in (FREEZE, RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("structural-gated verifier artifacts already exist")
    information = json.loads(INFORMATION.read_text(encoding="utf-8"))
    if information.get("decision") != "supports_fresh_structural_gate_trial":
        raise RuntimeError("structural diagnosis does not authorize a fresh trial")
    if information.get("selected_gate") != GATE_ID:
        raise RuntimeError("structural diagnosis selected a different gate")
    source, metadata, digest = _source_model()
    del source
    payload = {
        "schema_version": 1,
        "kind": "passage_handoff_candidate_structural_gated_verifier_v1_freeze",
        "date": DATE,
        "status": "frozen_before_fresh_synthetic_generation",
        "question": (
            "Can the consumed-validation winning single-recent-loss gate make the "
            "fresh hidden-state rescue improve recall with zero settled-event safety debt?"
        ),
        "protocol": PROTOCOL,
        "gate_id": GATE_ID,
        "gate_rule": "recent_inside_losses == 1",
        "classifier": "Linear(96,1) on frozen P065 exit hidden state",
        "classifier_fit": "fresh synthetic training only; same optimizer and fit as verifier v2",
        "threshold_rule": (
            "replace the fit midpoint cutoff with the fresh-training minimum positive "
            "classifier logit; runtime accepts only score strictly greater than cutoff"
        ),
        "validation_gate": trial.VALIDATION_GATE,
        "independent_dev_gate": trial.INDEPENDENT_DEV_GATE,
        "train_population_gate": trial.TRAIN_POPULATION_GATE,
        "rescue_policy": (
            "For a structurally eligible accepted candidate only, raise the P065 primary-exit "
            "logit to at least the verifier logit; entry, overflow, thresholds, prominence, "
            "support and settlement remain unchanged."
        ),
        "source_p065": {
            "path": str(trial.SOURCE.relative_to(ROOT)).replace("\\", "/"),
            "sha256": digest,
        },
        "source_thresholds": metadata["thresholds"],
        "source_peak_prominence": float(metadata["architecture"]["peak_prominence"]),
        "evidence": {
            "path": str(INFORMATION.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(INFORMATION),
            "selected_consumed_validation_gate": information["selected_gate"],
            "consumed_validation_handoff_tp_gain": information["gates"][GATE_ID][
                "validation_gate"
            ]["handoff_tp_gain"],
            "consumed_validation_overall_error_reduction": information["gates"][GATE_ID][
                "validation_gate"
            ]["overall_error_reduction"],
        },
        "data_policy": {
            "synthetic_training_selection_only": True,
            "fresh_validation_generated_only_after_classifier_and_cutoff_frozen": True,
            "independent_dev_generated_only_if_validation_passes": True,
            "reviewed_real_used": False,
        },
        "production_action": "none_P065_retained",
        "helper_sha256": _portable_sha256(Path(__file__)),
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
    broad, gap, decoy, _patterns, gap_by_arm = trial.population._build_split(
        split_name, seed, config
    )
    examples = [*broad, *gap, *decoy]
    records, tensors = trial._candidate_records(
        examples, source, thresholds, device=device
    )
    eligible = _eligible(records)
    baseline_logits = [tensors[str(example.world_id)][0] for example in examples]
    candidate_logits, candidate_stats = trial._apply_verifier(
        examples,
        eligible,
        tensors,
        state,
        thresholds=thresholds,
        prominence=prominence,
    )
    baseline = trial._bundle(
        broad,
        gap,
        decoy,
        gap_by_arm,
        baseline_logits,
        thresholds=thresholds,
        prominence=prominence,
    )
    candidate = trial._bundle(
        broad,
        gap,
        decoy,
        gap_by_arm,
        candidate_logits,
        thresholds=thresholds,
        prominence=prominence,
    )
    candidate_stats["population"] = _candidate_population(eligible)
    candidate_stats["all_runtime_candidate_population"] = _candidate_population(records)
    candidate_stats["structural_gate_id"] = GATE_ID
    return baseline, candidate, candidate_stats


def run() -> dict[str, Any]:
    frozen = _require_freeze()
    if any(path.exists() for path in (RESULT, RUN_STATE, SELECTED_STATE, BRANCH)):
        raise RuntimeError("structural-gated verifier fresh artifacts already exist")
    if not torch.cuda.is_available():
        raise RuntimeError("structural-gated verifier trial requires CUDA")
    device = torch.device("cuda")

    with exclusive_heavy_job(ROOT, action="handoff-candidate-structural-gated-verifier-v1"):
        _write_state("building_train")
        train_broad, train_gap, train_decoy, _patterns, _arms = trial.population._build_split(
            "structural-gated-verifier-v1-train",
            int(PROTOCOL["train_seed"]),
            PROTOCOL["train"],
        )
        _require_freeze()
        source, metadata, source_digest = _source_model()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        train_examples = [*train_broad, *train_gap, *train_decoy]
        train_records, _ = trial._candidate_records(
            train_examples, source, thresholds, device=device
        )
        state, train_metrics = trial._fit_training_only(
            train_records, seed=int(PROTOCOL["model_seed"])
        )
        cutoff = float(train_metrics["min_positive_logit"])
        state = {key: value.detach().cpu().clone() for key, value in state.items()}
        state["threshold_logit"] = torch.tensor(cutoff, dtype=torch.float32)
        selected_sha = _save_state(state, train_metrics, source_digest)
        _write_state(
            "classifier_frozen_before_validation",
            train_worlds=len(train_examples),
            train_candidate_population=_candidate_population(train_records),
            train_structural_candidate_population=_candidate_population(_eligible(train_records)),
            train_metrics=train_metrics,
            selected_threshold_logit=cutoff,
            selected_state_sha256=selected_sha,
        )
        _require_freeze()

        _write_state(
            "building_validation",
            train_worlds=len(train_examples),
            selected_threshold_logit=cutoff,
            selected_state_sha256=selected_sha,
        )
        validation_baseline, validation_candidate, validation_stats = _evaluate_split(
            "structural-gated-verifier-v1-validation",
            int(PROTOCOL["validation_seed"]),
            PROTOCOL["validation"],
            state,
            source=source,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        _require_freeze()
        validation_gate = trial._gate(
            validation_baseline,
            validation_candidate,
            validation_stats,
            contract=trial.VALIDATION_GATE,
        )
        common = {
            "schema_version": 1,
            "kind": "passage_handoff_candidate_structural_gated_verifier_v1_result",
            "date": DATE,
            "gate_id": GATE_ID,
            "selected_threshold_logit": cutoff,
            "train_candidate_population": _candidate_population(train_records),
            "train_structural_candidate_population": _candidate_population(_eligible(train_records)),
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
            selected_threshold_logit=cutoff,
            selected_state_sha256=selected_sha,
            validation_gate=validation_gate,
        )
        independent_baseline, independent_candidate, independent_stats = _evaluate_split(
            "structural-gated-verifier-v1-independent-dev",
            int(PROTOCOL["independent_dev_seed"]),
            PROTOCOL["independent_dev"],
            state,
            source=source,
            thresholds=thresholds,
            prominence=prominence,
            device=device,
        )
        _require_freeze()
        acceptance = trial._gate(
            independent_baseline,
            independent_candidate,
            independent_stats,
            contract=trial.INDEPENDENT_DEV_GATE,
        )
        branch_payload = None
        if acceptance["pass"]:
            torch.save(
                {
                    "kind": "passage_handoff_candidate_structural_gated_verifier_v1_branch",
                    "source_p065_sha256": source_digest,
                    "protocol": PROTOCOL,
                    "gate_id": GATE_ID,
                    "threshold_rule": "fresh_train_min_positive_logit_strict_gt",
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
