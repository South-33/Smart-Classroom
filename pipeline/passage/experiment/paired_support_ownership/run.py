"""Does *paired* lifecycle provenance distinguish synthetic source echoes?

The short-source age veto removed four duplicates but lost three true exits.
The event-level MLP ranked mistakes but likewise failed zero-recall-loss gates.
This test poses one new, fixed structural question: a later P065 exit proposal
may be a detector echo if its source has a very short observed lifespan *and*
its destination support has no uniquely attached track birth. A real second
crossing should normally introduce a new destination birth, unlike the echo.

Use the unchanged P065 settlement to generate proposals and frozen causal
32-D event features. Filter *only* emitted exit proposals; do not alter the
model, settlement support accounting, thresholds, neural logits or production.
All source/arrival information is available before event emission. Actor IDs
only select fixed synthetic corruptions and never become runtime features.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from pipeline.passage.experiment.auxiliary_relation_event_path import run as baseline
from pipeline.passage.experiment.causal_event_owner import run as owner
from pipeline.passage.experiment.causal_event_owner import calibrated
from pipeline.passage.training import scene_crossing as training
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.resource_policy import (
    configure_development_environment, exclusive_heavy_job, lower_current_process_priority,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
FREEZE = RECEIPTS / "paired-support-ownership-information-v1-freeze-20261108.json"
RESULT = RECEIPTS / "paired-support-ownership-information-v1-result-20261108.json"
RUN_STATE = RECEIPTS / "paired-support-ownership-information-v1-run-state-20261108.json"
DATE = "2026-11-08"

PROTOCOL = {
    "echo_seed": 2026133901,
    "broad_seed": 2026133902,
    "echo_worlds": 192,
    "broad_counts": {
        "dense_crowd": 24, "local_multiplicity": 24, "multi_crossing": 12,
        "continuous_stream": 8, "handoff_robustness": 4,
        "tangential_edge_transfer": 8,
    },
    "broad_scale": 0.001,
    "fps": [15.0, 20.0, 30.0],
    "dataset_workers": 2,
    "echo_frames": 2,
    "source_max_observed_span_ms": 150.0,
    "recent_same_direction_proposal_ms": 2000.0,
    "require_destination_without_unique_birth": True,
    "require_source_with_unique_loss": True,
    "min_ghost_extra_duplicate_baseline": 3,
    "min_all_duplicate_reduction": 2,
    "min_all_fp_reduction": 2,
    "max_tp_loss": 0,
}


def _sources() -> dict[str, Path]:
    return {
        "launcher": Path(__file__),
        "event_feature_capture": Path(owner.__file__),
        "previous_source_veto_rejection": RECEIPTS / "source-track-ownership-information-v1-result-20261108.json",
        "previous_calibration_rejection": calibrated.RESULT,
        "p065": baseline.SOURCE,
        "evaluation": ROOT / "pipeline/passage/training/scene_crossing.py",
        "synthetic_generator": ROOT / "pipeline/passage/training/crowded_worlds.py",
    }


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    baseline._write_json(path, payload)


def _require_freeze() -> dict:
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    if payload["protocol"] != PROTOCOL:
        raise RuntimeError("paired support ownership protocol changed after freeze")
    for name, path in _sources().items():
        if payload["sources"].get(name) != sha256_file(path):
            raise RuntimeError(f"paired support ownership source changed: {name}")
    return payload


def _drop(features: torch.Tensor, direction: str) -> bool:
    """Exact fixed production-available source/destination conjunction."""
    if direction != "exit":
        return False
    def f(name: str) -> float:
        return float(features[owner.FEATURES.index(name)])
    return (
        f("source_snapshot") >= 0.5
        and f("destination_snapshot") < 0.5
        and f("source_span_3s") <= PROTOCOL["source_max_observed_span_ms"] / 3000.0
        and f("prior_same_direction_count_3s") > 0.0
        and f("prior_same_direction_gap_3s") <= PROTOCOL["recent_same_direction_proposal_ms"] / 3000.0
    )


def freeze() -> dict:
    if any(path.exists() for path in (FREEZE, RUN_STATE, RESULT)):
        raise RuntimeError("paired ownership trial already frozen or started")
    prior = json.loads(_sources()["previous_source_veto_rejection"].read_text(encoding="utf-8"))
    calibrated_prior = json.loads(_sources()["previous_calibration_rejection"].read_text(encoding="utf-8"))
    if prior.get("decision") != "close_short_source_age_ownership_rule" or calibrated_prior.get("decision") != "reject_calibrated_owner_on_new_validation":
        raise RuntimeError("prior failed ownership trials missing")
    if PROTOCOL["echo_frames"] != owner.PROTOCOL["echo_frames"]:
        raise RuntimeError("the source-echo corruption differs from qualified synthetic family")
    dummy = torch.zeros(len(owner.FEATURES))
    dummy[owner.FEATURES.index("source_snapshot")] = 1.0
    dummy[owner.FEATURES.index("source_span_3s")] = 0.01
    dummy[owner.FEATURES.index("prior_same_direction_count_3s")] = 0.25
    dummy[owner.FEATURES.index("prior_same_direction_gap_3s")] = 0.15
    if not _drop(dummy, "exit") or _drop(dummy, "entry"):
        raise RuntimeError("paired ownership technical control failed")
    for name in ("source_snapshot", "prior_same_direction_count_3s", "source_span_3s"):
        sample = dummy.clone()
        sample[owner.FEATURES.index(name)] = 0.0 if name != "source_span_3s" else .3
        if _drop(sample, "exit"):
            raise RuntimeError(f"paired ownership omission control failed: {name}")
    payload = {
        "kind": "passage_paired_support_ownership_information_v1_freeze",
        "schema_version": 1, "date": DATE,
        "status": "frozen_before_consumed_synthetic_generation",
        "question": "Does missing unique destination birth protect true close exits from the false suppression caused by a short-source-only veto?",
        "protocol": PROTOCOL,
        "rule": "Suppress only later same-direction settled exit proposals within 2 seconds of any preceding proposal whose source has a causal unique lifecycle snapshot with <=150 ms observed lifespan, but whose destination count-arrival support has no unique lifecycle birth snapshot.",
        "safety": "Any genuine TP loss closes the rule. Also require >=2 fewer false positives and duplicates, no protected-family FP+FN increase and no added wrong-direction events. No decoder, threshold, tracker or model changes.",
        "evidence_boundaries": "Synthetic information only; never train on synthetic actor IDs; independent fresh seeds and reviewed real remain unopened until a separately frozen candidate passes.",
        "technical_smoke": "satisfies fixed positive/negative feature controls",
        "production_action": "none_P065_retained",
        "sources": {name: sha256_file(path) for name, path in _sources().items()},
    }
    _write(FREEZE, payload)
    return payload


def _summarize(cache: Sequence[dict], mask: Sequence[torch.Tensor], *, family: str | None = None) -> dict:
    # owner._score uses production truth association and never changes support
    # or checkpoint inference; a 1.0 mask score means vetoed event.
    return owner._score(cache, mask, 0.5, family=family)


def run() -> dict:
    _require_freeze()
    if RESULT.exists() or RUN_STATE.exists():
        raise RuntimeError("paired ownership probe already started")
    configure_development_environment()
    lower_current_process_priority()
    with exclusive_heavy_job(ROOT, action="paired-support-ownership-information-v1"):
        _write(RUN_STATE, {"date": DATE, "stage": "building_fixed_synthetic_worlds"})
        broad = owner._broad(
            "paired-support-owner-info-v1-broad", PROTOCOL["broad_seed"],
            PROTOCOL["broad_counts"],
        )
        echo, info = owner._echo_examples(
            "paired-support-owner-info-v1-echo", PROTOCOL["echo_seed"], PROTOCOL["echo_worlds"],
        )
        examples = [*broad, *echo]
        if len({e.world_id for e in examples}) != len(examples):
            raise RuntimeError("paired ownership world streams overlap")
        _require_freeze()
        p065, metadata, digest = baseline._source_model()
        thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        _write(RUN_STATE, {"date": DATE, "stage": "capturing_p065_event_support", "worlds": len(examples)})
        cache, population = owner._cache(
            p065, examples, thresholds=thresholds,
            prominence=prominence, device=torch.device("cpu"),
        )
        masks = []
        removals: Counter[str] = Counter()
        for row in cache:
            decisions = torch.tensor([
                float(_drop(features, event.direction))
                for event, features in zip(row["events"], row["features"], strict=True)
            ])
            masks.append(decisions)
            removals[row["example"].family] += int(decisions.sum().item())
        before = owner._score(cache, None, None)
        after = _summarize(cache, masks)
        families = sorted({e.family for e in examples})
        fam = {
            name: {
                "baseline": baseline._compact(owner._score(cache, None, None, family=name)),
                "candidate": baseline._compact(_summarize(cache, masks, family=name)),
            }
            for name in families
        }
        def delta(before_result, after_result, field: str) -> int:
            if field in ("tp", "fp", "fn"):
                return int(after_result["confusion"][field]) - int(before_result["confusion"][field])
            return int(after_result[field]) - int(before_result[field])
        echo_baseline = sum(fam[name]["baseline"]["duplicates"] for name in fam if name.endswith("_ghost"))
        echo_clean = sum(fam[name]["baseline"]["duplicates"] for name in fam if name.endswith("_clean"))
        checks = {
            "ghost_duplicate_stress": echo_baseline - echo_clean >= PROTOCOL["min_ghost_extra_duplicate_baseline"],
            "fp_reduction": -delta(before, after, "fp") >= PROTOCOL["min_all_fp_reduction"],
            "duplicate_reduction": -delta(before, after, "duplicates") >= PROTOCOL["min_all_duplicate_reduction"],
            "no_true_crossing_loss": delta(before, after, "tp") >= -PROTOCOL["max_tp_loss"],
            "no_wrong_direction_increase": delta(before, after, "wrong_direction") <= 0,
            "protected_family_errors": all(
                (after_metrics["fp"] + after_metrics["fn"]) <= (prior_metrics["fp"] + prior_metrics["fn"])
                for prior_metrics, after_metrics in (
                    (pair["baseline"], pair["candidate"]) for pair in fam.values()
                )
            ),
        }
        gate = {
            "pass": all(checks.values()), "checks": checks,
            "tp_delta": delta(before, after, "tp"),
            "fp_delta": delta(before, after, "fp"),
            "fn_delta": delta(before, after, "fn"),
            "duplicate_delta": delta(before, after, "duplicates"),
            "wrong_direction_delta": delta(before, after, "wrong_direction"),
            "vetoed_proposals": sum(removals.values()),
            "ghost_extra_duplicate_baseline": echo_baseline - echo_clean,
        }
        result = {
            "kind": "passage_paired_support_ownership_information_v1_result", "schema_version": 1,
            "date": DATE, "freeze_sha256": sha256_file(FREEZE), "source_p065_sha256": digest,
            "decision": "supports_fresh_paired_ownership_trial" if gate["pass"] else "close_paired_support_ownership_rule",
            "broad_worlds": len(broad), "echo_examples": len(echo), "echo_info": info,
            "event_proposal_population": population,
            "baseline": baseline._compact(before), "counterfactual": baseline._compact(after),
            "family_comparison": fam, "vetoed_by_family": dict(sorted(removals.items())),
            "gate": gate, "data_policy": "consumed synthetic information only; no model update, no reviewed real",
            "production_action": "none_P065_retained",
            "next_action": "If passed, freeze fresh train/validation/independent synthetic splits then demonstrate incremental parity and reviewed-real regression before any rollout. If failed, close conjunction without changing this consumed seed or cutoff.",
        }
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
