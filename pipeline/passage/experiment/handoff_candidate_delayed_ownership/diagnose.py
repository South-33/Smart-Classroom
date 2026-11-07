"""Consumed-validation diagnosis for P065-first delayed verifier rescue.

This is not a candidate-selection run. It replays the already-consumed hidden
verifier v2 validation split and asks one frozen mechanism question: does a
500 ms ownership delay remove the exact +1 FP/+1 duplicate debt observed at
verifier logit cutoff 6 while retaining all seven handoff TP gains?
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.experiment.handoff_candidate_hidden_verifier_trial import run as trial
from pipeline.passage.training.resource_policy import exclusive_heavy_job
from pipeline.passage.training.source_binding import sha256_file


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-delayed-ownership-information-v1-freeze-20261108.json"
)
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-delayed-ownership-information-v1-result-20261108.json"
)
V2_RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-verifier-v2-result-20261108.json"
)
THRESHOLD_DIAGNOSIS = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "handoff-candidate-hidden-verifier-v2-threshold-diagnosis-20261108.json"
)
PRIOR_DEFERRED = ROOT / (
    "pipeline/passage/benchmark/receipts/deferred-endpoint-rescue-rejection-20261103.json"
)

CUTOFF = 6.0
DELAY_MS = 500.0
OWNER_WINDOW_MS = 3000.0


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
    if float(frozen["candidate_source"]["verifier_logit_cutoff_strict_gt"]) != CUTOFF:
        raise RuntimeError("delayed ownership cutoff changed after freeze")
    delayed = frozen["delayed_ownership"]
    if float(delayed["delay_ms"]) != DELAY_MS or float(delayed["owner_window_ms"]) != OWNER_WINDOW_MS:
        raise RuntimeError("delayed ownership timing changed after freeze")
    for name, path in (
        ("verifier_v2", V2_RESULT),
        ("threshold_diagnosis", THRESHOLD_DIAGNOSIS),
        ("prior_deferred_ownership", PRIOR_DEFERRED),
    ):
        expected = frozen["antecedents"][name]["sha256"]
        if sha256_file(path) != expected:
            raise RuntimeError(f"delayed ownership antecedent changed: {name}")
    return frozen


def _accepted_rows(frozen: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = json.loads(V2_RESULT.read_text(encoding="utf-8"))
    rows = [
        dict(row)
        for row in result["validation_candidate_stats"]["accepted_rows"]
        if float(row["score_logit"]) > CUTOFF
    ]
    expected = frozen["candidate_source"]
    duplicate_worlds = len(rows) - len({str(row["world_id"]) for row in rows})
    counts = {
        "expected_candidates": len(rows),
        "expected_positive_handoff_candidates": sum(row["label"] == 1 for row in rows),
        "expected_ambiguous_broad_candidates": sum(row["label"] is None for row in rows),
        "expected_labeled_negative_candidates": sum(row["label"] == 0 for row in rows),
        "expected_duplicate_world_ids": duplicate_worlds,
    }
    for key, actual in counts.items():
        if int(expected[key]) != int(actual):
            raise RuntimeError(
                f"delayed ownership accepted population changed: {key} {actual} != {expected[key]}"
            )
    return rows


def _tick_at_or_after(timestamps_ms: torch.Tensor, target_ms: float) -> int | None:
    indexes = torch.nonzero(timestamps_ms >= float(target_ms) - 1e-9, as_tuple=False).flatten()
    return int(indexes[0].item()) if len(indexes) else None


def _baseline_owns_candidate(events, candidate_ms: float, scheduled_ms: float) -> bool:
    for event in events:
        if event.direction != "exit" or float(event.emitted_at_ms) > scheduled_ms + 1e-9:
            continue
        if any(
            abs(float(evidence_ms) - float(candidate_ms)) <= OWNER_WINDOW_MS + 1e-9
            for evidence_ms in event.evidence_timestamps_ms
        ):
            return True
    return False


def _apply(
    examples: Sequence[Any],
    tensors: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    rows: Sequence[Mapping[str, Any]],
    *,
    thresholds,
    prominence: float,
    delay_ms: float,
    p065_first_owner: bool,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    by_world = {str(row["world_id"]): row for row in rows}
    exit_index = trial.live.DIRECTIONS.index("exit")
    output: list[torch.Tensor] = []
    applied: list[dict[str, Any]] = []
    skipped_owner: list[dict[str, Any]] = []
    skipped_no_tick: list[dict[str, Any]] = []

    for example in examples:
        world_id = str(example.world_id)
        logits = tensors[world_id][0].clone()
        row = by_world.get(world_id)
        if row is None:
            output.append(logits)
            continue
        candidate_ms = float(row["timestamp_ms"])
        target_ms = candidate_ms + float(delay_ms)
        tick = _tick_at_or_after(example.timestamps_ms, target_ms)
        if tick is None:
            skipped_no_tick.append({"world_id": world_id, "candidate_ms": candidate_ms})
            output.append(logits)
            continue
        scheduled_ms = float(example.timestamps_ms[tick].item())
        if p065_first_owner:
            baseline_events = trial.training._events_for_logits(
                example,
                tensors[world_id][0],
                thresholds=thresholds,
                peak_prominence=prominence,
            )
            if _baseline_owns_candidate(baseline_events, candidate_ms, scheduled_ms):
                skipped_owner.append(
                    {
                        "world_id": world_id,
                        "family": str(row["family"]),
                        "candidate_ms": candidate_ms,
                        "scheduled_ms": scheduled_ms,
                        "score_logit": float(row["score_logit"]),
                    }
                )
                output.append(logits)
                continue
        score = float(row["score_logit"])
        logits[tick, exit_index, 0] = max(float(logits[tick, exit_index, 0].item()), score)
        applied.append(
            {
                "world_id": world_id,
                "family": str(row["family"]),
                "candidate_ms": candidate_ms,
                "scheduled_ms": scheduled_ms,
                "delay_ms": scheduled_ms - candidate_ms,
                "score_logit": score,
            }
        )
        output.append(logits)
    return output, {
        "eligible": len(rows),
        "applied": len(applied),
        "skipped_normal_owner": len(skipped_owner),
        "skipped_no_future_tick": len(skipped_no_tick),
        "applied_rows": applied,
        "skipped_owner_rows": skipped_owner,
        "skipped_no_tick_rows": skipped_no_tick,
    }


def _delta(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, int]:
    bc = base["confusion"]
    cc = candidate["confusion"]
    return {
        "tp": int(cc["tp"]) - int(bc["tp"]),
        "fp": int(cc["fp"]) - int(bc["fp"]),
        "fn": int(cc["fn"]) - int(bc["fn"]),
        "duplicates": int(candidate["duplicates"]) - int(base["duplicates"]),
        "wrong_direction": int(candidate["wrong_direction"]) - int(base["wrong_direction"]),
        "error_reduction": (
            int(bc["fp"]) + int(bc["fn"]) - int(cc["fp"]) - int(cc["fn"])
        ),
    }


def _summary(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "overall": _delta(base["overall"], candidate["overall"]),
        "broad": _delta(base["broad"], candidate["broad"]),
        "handoff": _delta(base["handoff"], candidate["handoff"]),
        "decoy": _delta(base["decoy"], candidate["decoy"]),
        "handoff_arms": {
            arm: _delta(base["handoff_arms"][arm], candidate["handoff_arms"][arm])
            for arm in sorted(base["handoff_arms"])
        },
        "candidate_metrics": candidate,
    }


def _integrity_pass(frozen: Mapping[str, Any], summary: Mapping[str, Any]) -> bool:
    expected = frozen["integrity_reproduction"]
    return (
        int(summary["handoff"]["tp"]) == int(expected["expected_handoff_tp_gain"])
        and int(summary["overall"]["fp"]) == int(expected["expected_overall_fp_delta"])
        and int(summary["overall"]["duplicates"]) == int(expected["expected_duplicate_delta"])
        and int(summary["overall"]["wrong_direction"]) == int(expected["expected_wrong_direction_delta"])
    )


def _gate(frozen: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Any]:
    contract = frozen["acceptance"]
    overall = summary["overall"]
    broad = summary["broad"]
    decoy = summary["decoy"]
    handoff = summary["handoff"]
    arms = summary["handoff_arms"]
    checks = {
        "handoff_tp_gain": int(handoff["tp"]) >= int(contract["handoff_tp_gain_min"]),
        "gap_600ms_tp_gain": int(arms["gap_600ms"]["tp"]) >= int(contract["gap_600ms_tp_gain_min"]),
        "gap_1200ms_tp_gain": int(arms["gap_1200ms"]["tp"]) >= int(contract["gap_1200ms_tp_gain_min"]),
        "overall_error_reduction": int(overall["error_reduction"]) >= int(contract["overall_error_reduction_min"]),
        "overall_fp": int(overall["fp"]) <= int(contract["overall_fp_increase_max"]),
        "duplicates": int(overall["duplicates"]) <= int(contract["duplicate_increase_max"]),
        "wrong_direction": int(overall["wrong_direction"]) <= int(contract["wrong_direction_increase_max"]),
        "broad_tp": int(broad["tp"]) >= -int(contract["broad_tp_regression_max"]),
        "broad_fp": int(broad["fp"]) <= int(contract["broad_fp_increase_max"]),
        "broad_duplicates": int(broad["duplicates"]) <= int(contract["broad_duplicate_increase_max"]),
        "broad_wrong_direction": int(broad["wrong_direction"]) <= int(contract["broad_wrong_direction_increase_max"]),
        "decoy_fp": int(decoy["fp"]) <= int(contract["decoy_fp_increase_max"]),
        "decoy_duplicates": int(decoy["duplicates"]) <= int(contract["decoy_duplicate_increase_max"]),
        "decoy_wrong_direction": int(decoy["wrong_direction"]) <= int(contract["decoy_wrong_direction_increase_max"]),
    }
    return {"pass": all(checks.values()), "checks": checks}


def main() -> None:
    frozen = _require_freeze()
    if RESULT.exists():
        raise RuntimeError(f"result already exists: {RESULT}")
    if not torch.cuda.is_available():
        raise RuntimeError("delayed ownership diagnosis requires CUDA")

    with exclusive_heavy_job(ROOT, action="handoff-candidate-delayed-ownership-information-v1"):
        rows = _accepted_rows(frozen)
        source, metadata, digest = trial._source_model()
        thresholds = tuple(
            tuple(float(value) for value in row) for row in metadata["thresholds"]
        )
        prominence = float(metadata["architecture"]["peak_prominence"])
        broad, gap, decoy, _patterns, gap_by_arm = trial.population._build_split(
            "hidden-verifier-v2-validation",
            int(trial.PROTOCOL["validation_seed"]),
            trial.PROTOCOL["validation"],
        )
        examples = [*broad, *gap, *decoy]
        _records, tensors = trial._candidate_records(
            examples, source, thresholds, device=torch.device("cuda")
        )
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

        immediate_logits, immediate_stats = _apply(
            examples,
            tensors,
            rows,
            thresholds=thresholds,
            prominence=prominence,
            delay_ms=0.0,
            p065_first_owner=False,
        )
        immediate = trial._bundle(
            broad,
            gap,
            decoy,
            gap_by_arm,
            immediate_logits,
            thresholds=thresholds,
            prominence=prominence,
        )
        immediate_summary = _summary(baseline, immediate)
        integrity = _integrity_pass(frozen, immediate_summary)

        delayed_logits, delayed_stats = _apply(
            examples,
            tensors,
            rows,
            thresholds=thresholds,
            prominence=prominence,
            delay_ms=DELAY_MS,
            p065_first_owner=True,
        )
        delayed = trial._bundle(
            broad,
            gap,
            decoy,
            gap_by_arm,
            delayed_logits,
            thresholds=thresholds,
            prominence=prominence,
        )
        delayed_summary = _summary(baseline, delayed)
        gate = _gate(frozen, delayed_summary) if integrity else {"pass": False, "checks": {"integrity_reproduction": False}}

        payload = {
            "schema_version": 1,
            "kind": "passage_handoff_candidate_delayed_ownership_information_v1_result",
            "date": "2026-11-08",
            "decision": (
                "supports_fresh_delayed_ownership_trial"
                if integrity and gate["pass"]
                else (
                    "invalid_consumed_validation_reproduction"
                    if not integrity
                    else "close_delayed_ownership_combination"
                )
            ),
            "question": frozen["question"],
            "data_policy": frozen["data_policy"],
            "candidate_source": frozen["candidate_source"],
            "delayed_ownership": frozen["delayed_ownership"],
            "source_p065_sha256": digest,
            "integrity_reproduction_pass": integrity,
            "immediate_stats": immediate_stats,
            "immediate_summary": immediate_summary,
            "delayed_stats": delayed_stats,
            "delayed_summary": delayed_summary,
            "delayed_gate": gate,
            "helper_sha256": _portable_sha256(Path(__file__)),
            "production_action": "none_P065_retained",
            "next_action": (
                "Freeze a fresh synthetic delayed-ownership candidate before opening any new validation or independent-dev seed."
                if integrity and gate["pass"]
                else "Do not tune cutoff or delay on this consumed validation split. Move to a distinct mechanism."
            ),
        }
        _write_json(RESULT, payload)
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
