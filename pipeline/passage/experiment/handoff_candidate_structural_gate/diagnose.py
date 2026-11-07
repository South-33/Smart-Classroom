"""Consumed v2 diagnosis for a small causal candidate ambiguity gate.

The classifier, train/model seeds, and validation population are already
consumed. The score cutoff is derived from training only. Three nested gates
were frozen before this diagnosis. No independent-dev or reviewed-real data is
opened.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.experiment.handoff_candidate_hidden_verifier_trial import run as trial
from pipeline.passage.training.resource_policy import exclusive_heavy_job


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-structural-gate-information-v1-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-structural-gate-information-v1-result-20261108.json"
)

GATE_ORDER = (
    "single_recent_loss",
    "single_recent_loss_single_outside_person",
    "single_recent_loss_sparse_pair",
)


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


def _require_freeze() -> dict[str, Any]:
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if tuple(frozen.get("selection_order", ())) != GATE_ORDER:
        raise RuntimeError("structural gate selection order changed")
    if frozen.get("validation_contract") != (
        "unchanged handoff-candidate-hidden-verifier-v2 validation gate"
    ):
        raise RuntimeError("structural gate validation contract changed")
    return frozen


def _with_runtime_counts(
    records: Sequence[Mapping[str, Any]],
    examples: Sequence[Any],
) -> list[dict[str, Any]]:
    by_world = {str(example.world_id): example for example in examples}
    inside = trial.live.CAMERA_ROLES.index("inside")
    outside = trial.live.CAMERA_ROLES.index("outside")
    output: list[dict[str, Any]] = []
    for record in records:
        row = dict(record)
        example = by_world[str(record["world_id"])]
        tick = int(record["tick"])
        row["inside_people"] = int(example.people_mask[tick, inside].sum().item())
        row["outside_people"] = int(example.people_mask[tick, outside].sum().item())
        output.append(row)
    return output


def _eligible(record: Mapping[str, Any], gate_id: str) -> bool:
    single_loss = int(record["recent_inside_losses"]) == 1
    if gate_id == "single_recent_loss":
        return single_loss
    single_outside = int(record["outside_people"]) == 1
    if gate_id == "single_recent_loss_single_outside_person":
        return single_loss and single_outside
    if gate_id == "single_recent_loss_sparse_pair":
        return (
            single_loss
            and single_outside
            and int(record["inside_people"]) <= 1
        )
    raise ValueError(gate_id)


def _candidate_summary(
    records: Sequence[Mapping[str, Any]],
    state: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    threshold = float(state["threshold_logit"].item())
    scored = [
        (record, float(trial._score(state, record["features"]).item()))
        for record in records
    ]
    accepted = [(record, score) for record, score in scored if score > threshold]
    return {
        "eligible": len(records),
        "accepted": len(accepted),
        "accepted_positive": sum(record["label"] == 1 for record, _ in accepted),
        "accepted_negative": sum(record["label"] == 0 for record, _ in accepted),
        "accepted_ambiguous": sum(record["label"] is None for record, _ in accepted),
        "accepted_by_family": {
            family: sum(str(record["family"]) == family for record, _ in accepted)
            for family in sorted({str(record["family"]) for record, _ in accepted})
        },
    }


def main() -> None:
    frozen = _require_freeze()
    if RESULT.exists():
        raise RuntimeError(f"result already exists: {RESULT}")
    if not torch.cuda.is_available():
        raise RuntimeError("structural gate diagnosis requires CUDA")

    with exclusive_heavy_job(ROOT, action="handoff-candidate-structural-gate-information-v1"):
        source, metadata, digest = trial._source_model()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        device = torch.device("cuda")

        train_broad, train_gap, train_decoy, _patterns, _arms = trial.population._build_split(
            "hidden-verifier-v2-train",
            int(trial.PROTOCOL["train_seed"]),
            trial.PROTOCOL["train"],
        )
        train_examples = [*train_broad, *train_gap, *train_decoy]
        train_records, _train_tensors = trial._candidate_records(
            train_examples, source, thresholds, device=device
        )
        state, train_metrics = trial._fit_training_only(
            train_records, seed=int(trial.PROTOCOL["model_seed"])
        )
        cutoff = float(train_metrics["min_positive_logit"])
        state = {key: value.clone() for key, value in state.items()}
        state["threshold_logit"] = torch.tensor(cutoff, dtype=torch.float32)

        broad, gap, decoy, _patterns, gap_by_arm = trial.population._build_split(
            "hidden-verifier-v2-validation",
            int(trial.PROTOCOL["validation_seed"]),
            trial.PROTOCOL["validation"],
        )
        examples = [*broad, *gap, *decoy]
        validation_records, tensors = trial._candidate_records(
            examples, source, thresholds, device=device
        )
        validation_records = _with_runtime_counts(validation_records, examples)
        baseline_logits = [tensors[str(example.world_id)][0] for example in examples]
        baseline = trial._bundle(
            broad,
            gap,
            decoy,
            gap_by_arm,
            baseline_logits,
            thresholds=thresholds,
            prominence=prominence,
        )

        gate_results: dict[str, Any] = {}
        selected: str | None = None
        for gate_id in GATE_ORDER:
            eligible = [
                record for record in validation_records if _eligible(record, gate_id)
            ]
            candidate_logits, candidate_stats = trial._apply_verifier(
                examples,
                eligible,
                tensors,
                state,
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
            gate = trial._gate(
                baseline,
                candidate,
                candidate_stats,
                contract=trial.VALIDATION_GATE,
            )
            gate_results[gate_id] = {
                "population": _candidate_summary(eligible, state),
                "validation_gate": gate,
                "overall_baseline": baseline["overall"],
                "overall_candidate": candidate["overall"],
                "broad_baseline": baseline["broad"],
                "broad_candidate": candidate["broad"],
                "handoff_baseline": baseline["handoff"],
                "handoff_candidate": candidate["handoff"],
                "decoy_baseline": baseline["decoy"],
                "decoy_candidate": candidate["decoy"],
            }
            if selected is None and gate["pass"]:
                selected = gate_id

        payload = {
            "schema_version": 1,
            "kind": "passage_handoff_candidate_structural_gate_information_v1_result",
            "date": "2026-11-08",
            "decision": (
                "supports_fresh_structural_gate_trial"
                if selected is not None
                else "close_structural_gate_mechanism"
            ),
            "selected_gate": selected,
            "question": frozen["question"],
            "data_policy": frozen["data_policy"],
            "candidate_score_rule": frozen["candidate_score_rule"],
            "train_metrics": train_metrics,
            "selected_cutoff_logit": cutoff,
            "gates": gate_results,
            "source_p065_sha256": digest,
            "helper_sha256": _portable_sha256(Path(__file__)),
            "production_action": "none_P065_retained",
            "next_action": (
                "Freeze a fresh-seed structural-gated verifier trial with the selected gate and the same training-only cutoff rule before generating new data."
                if selected is not None
                else "Do not tune these structural gates further on consumed validation."
            ),
        }
        _write_json(RESULT, payload)
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
