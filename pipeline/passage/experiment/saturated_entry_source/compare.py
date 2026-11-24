"""Evaluate the previously specified settlement-only count intervention."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
from unittest.mock import patch

import torch

from pipeline.passage import scene_crossing as sc
from pipeline.passage.experiment.saturated_entry_source import probe as source
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file, source_bindings

P = source.P
FREEZE = P / "benchmark/receipts/saturated-entry-settlement-v1-freeze-20261124.json"
SOURCE = P / "benchmark/receipts/saturated-entry-source-v1-result-20261124.json"
PRIOR = P / "benchmark/receipts/settlement-count-saturation-v1-freeze-20261124.json"
OUTPUT = Path(__file__).parent / "output/settlement-v1.json"
ORIGINAL = sc.SceneCrossingSettlement._record_support


def alternate():
    code = textwrap.dedent(inspect.getsource(ORIGINAL))
    needle = "tuple(min(MAX_PEOPLE, value) for value in frame.live_counts)"
    if code.count(needle) != 1:
        raise ValueError("settlement implementation changed")
    namespace = vars(sc).copy()
    exec(compile(code.replace(needle, "tuple(frame.live_counts)"), str(__file__), "exec"), namespace)
    return namespace["_record_support"]


def bindings():
    return {"helper_sha256": sha256_file(Path(__file__)),
            "source_helper_sha256": sha256_file(Path(source.__file__)),
            "source_receipt_sha256": sha256_file(SOURCE),
            "prior_candidate_freeze_sha256": sha256_file(PRIOR),
            "model_sha256": sha256_file(source.MODEL),
            "runtime_source_sha256": source_bindings(scored_runtime_only=True)}


def freeze():
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    alternate()
    row = {"schema_version": 1, "kind": "passage_saturated_entry_settlement_development_freeze",
           "date": "2026-11-24", "decision": "freeze_unchanged_mechanism_on_consumed_source",
           "bindings": bindings(), "mechanism": "Same settlement-only min(MAX_PEOPLE, count) removal as earlier frozen development. Preserve model, input tensor, feature clock, thresholds, all other support rules.",
           "gate": {"witness_tp_gain_min": 2, "per_world_fp_nonincrease": True, "no_lost_baseline_matches": True,
                    "exact_neural_score_parity": True, "baseline_source_parity": True},
           "stop": "First FP increase or lost baseline match. Otherwise evaluate all 12 pairs' arms. Pass earns fresh synthetic holdout, not real transfer.",
           "scope": "consumed synthetic development only"}
    FREEZE.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8", newline="\n")


def measure(item, prepared, method):
    original_replay = source._replay_batched_scene
    digest = hashlib.sha256()

    def replay(runtime, tape, *, on_advance):
        def capture(at, snapshot):
            digest.update(json.dumps(snapshot.get("latest_scores"), sort_keys=True).encode())
            on_advance(at, snapshot)
        return original_replay(runtime, tape, on_advance=capture)

    # Both arms use the identical, once-prepared synthetic runtime tape.
    with patch.object(source, "_prepare_worlds", return_value=prepared), patch.object(source, "ORIGINAL", method), patch.object(source, "_replay_batched_scene", replay):
        result = source.measure(item)
    result["score_sha256"] = digest.hexdigest()
    return result


def save(report):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(OUTPUT)


def run():
    frozen = json.loads(FREEZE.read_text())
    if frozen["bindings"] != bindings():
        raise ValueError("frozen bindings changed")
    previous = json.loads(SOURCE.read_text())
    if previous["summary"]["witness_truths"] != 2 or len(previous["rows"]) != 12:
        raise ValueError("source not qualified")
    candidate = alternate()
    torch.set_num_threads(2)
    lower_current_process_priority()
    with exclusive_heavy_job(source.ROOT, action="saturated_entry_settlement"):
        report = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {"freeze_sha256": sha256_file(FREEZE), "rows": []}
        if report["freeze_sha256"] != sha256_file(FREEZE) or report.get("decision"):
            raise ValueError("stale or completed output")
        if [r["world_id"] for r in report["rows"]] != [r["world_id"] for r in previous["rows"][:len(report["rows"])]]:
            raise ValueError("resume identity mismatch")
        for old in previous["rows"][len(report["rows"]):]:
            item = source.make_item(old["pair"], old["arm"])
            physical_hash = hashlib.sha256(json.dumps(asdict(item.world), sort_keys=True).encode()).hexdigest()
            if physical_hash != old["physical_sha256"]:
                raise ValueError("physical source drift")
            prepared = source._prepare_worlds([item], dataset_workers=1, start_observe_seconds=source.DEFAULT_START_OBSERVE_SECONDS)
            a = measure(item, prepared, ORIGINAL)
            b = measure(item, prepared, candidate)
            for k in ("truth", "observable_truths", "tp", "fp", "fn", "inside_max", "samples", "inside_saturated_samples", "witnesses", "witness_truths"):
                if a[k] != old[k]:
                    raise ValueError(f"source parity failed: {old['world_id']} {k}")
            if a["score_sha256"] != b["score_sha256"] or a["hidden_rises"] != b["hidden_rises"]:
                raise ValueError("neural or input parity failed")
            row = {"world_id": old["world_id"], "arm": old["arm"], "physical_sha256": physical_hash,
                   "score_sha256": a["score_sha256"], "witness_truths": a["witness_truths"],
                   "baseline": {k: a[k] for k in ("tp", "fp", "fn")},
                   "candidate": {k: b[k] for k in ("tp", "fp", "fn")},
                   "candidate_support_decisions": b["support_decisions"],
                   "recovered_witnesses": min(a["witness_truths"], max(0, b["tp"] - a["tp"]))}
            if b["fp"] > a["fp"] or b["tp"] < a["tp"]:
                report["decision"] = "reject_synthetic_safety_regression"
            report["rows"].append(row)
            save(report)
            print(row["world_id"], row["baseline"], row["candidate"], "recovered", row["recovered_witnesses"], flush=True)
            if report.get("decision"):
                break
        rows = report["rows"]
        summary = {mode: {k: sum(r[mode][k] for r in rows) for k in ("tp", "fp", "fn")} for mode in ("baseline", "candidate")}
        summary.update(worlds=len(rows), planned_worlds=12, recovered_witnesses=sum(r["recovered_witnesses"] for r in rows))
        if not report.get("decision"):
            report["decision"] = "development_pass_requires_fresh_holdout" if summary["recovered_witnesses"] >= 2 else "reject_insufficient_gain"
        report["summary"] = summary
        save(report)
        print(report["decision"], summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    freeze() if args.action == "freeze" else run()
