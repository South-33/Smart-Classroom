"""Isolate settlement count clipping with unchanged P065 feature tensors."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import inspect
import json
from pathlib import Path
import textwrap
import time
from unittest.mock import patch

import torch

from pipeline.passage import scene_crossing as sc
from pipeline.passage.benchmark.installed_evaluation import _replay_batched_scene
from pipeline.passage.training.curriculum import CurriculumCounts, build_curriculum
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.runtime_replay import extend_bounded_snapshot_history, settled_events_from_snapshot
from pipeline.passage.training.source_binding import sha256_file, source_bindings
from pipeline.passage.training.synthetic_runtime_evaluation import _prepare_worlds
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, DEFAULT_START_OBSERVE_SECONDS, _match_events_to_truth

ROOT = Path(__file__).resolve().parents[4]
P = ROOT / "pipeline/passage"
MODEL = P / "scene_crossing_p065_frozen_direction_heads.pt"
FREEZE = P / "benchmark/receipts/settlement-count-saturation-v1-freeze-20261124.json"
OUTPUT = Path(__file__).parent / "output/v1.json"
SEED = 2026112487
COUNTS = CurriculumCounts(ordinary=8, crowded=8, mirrored_crowded=0,
                          reverse_edge_negative=8, slow_out_and_back=0,
                          archive_failure_per_pattern=0, dense_crowd=24)
SPLIT = "settlement-count-saturation-v1-development"
ORIGINAL = sc.SceneCrossingSettlement._record_support


def candidate_method():
    """Only replace the explicit cap in settlement; never edit model globals."""
    source = textwrap.dedent(inspect.getsource(ORIGINAL))
    needle = "tuple(min(MAX_PEOPLE, value) for value in frame.live_counts)"
    if source.count(needle) != 1:
        raise ValueError("settlement count implementation changed")
    namespace = vars(sc).copy()
    exec(compile(source.replace(needle, "tuple(frame.live_counts)"), str(__file__), "exec"), namespace)
    return namespace["_record_support"]


def bindings():
    return {"helper_sha256": sha256_file(Path(__file__)),
            "model_sha256": sha256_file(MODEL),
            "runtime_source_sha256": source_bindings(scored_runtime_only=True)}


def freeze():
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    candidate_method()
    payload = {"schema_version": 1, "kind": "settlement_count_saturation_v1_freeze",
               "date": "2026-11-24", "decision": "freeze_synthetic_development_before_scoring",
               "source": {"seed": SEED, "split": SPLIT, "counts": asdict(COUNTS)},
               "bindings": bindings(),
               "mechanism": "Replace settlement min(MAX_PEOPLE, count) only with the existing raw live count. Preserve P065 model, 8-token inputs, count-edge policy, all thresholds, peak decoder and clocks.",
               "historical_scope": "Two missing-destination expirations had raw rises hidden by the cap, one with reviewed subject birth. No proven real recoverability. Prior cap16 input-model experiments not this isolation.",
               "acceptance": {"minimum_recovered_saturation_witness_truths": 2, "minimum_saturated_negative_worlds": 2,
                              "per_world_fp_nonincrease": True, "no_lost_baseline_matched_truths": True,
                              "score_trace_exact_parity": True},
               "stop": "Stop on first per-world FP increase or lost matched truth. Otherwise finish all frozen worlds. Insufficient witnesses means source inadequate, not a transfer-qualified candidate.",
               "synthetic_only": True, "production_action": "none"}
    FREEZE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Frozen", FREEZE, flush=True)


def evaluate(world, method):
    """Return paired score and actual support evidence on a synthetic tape."""
    runtime = sc.SceneCrossingRuntime(checkpoint_path=MODEL, run_id=world.world_id)
    scores = hashlib.sha256()
    decisions, edges = [], []
    previous_decisions, previous_edges = [], []
    hidden = []
    previous = [0, 0]
    saturated = 0

    def record(self, frame):
        nonlocal saturated
        counts = frame.live_counts
        if counts is None:
            raise ValueError("expected raw live counts in synthetic runtime")
        for index, value in enumerate(counts):
            if value > sc.MAX_PEOPLE:
                saturated += 1
            if value > previous[index] and min(value, sc.MAX_PEOPLE) == min(previous[index], sc.MAX_PEOPLE):
                hidden.append({"role": sc.CAMERA_ROLES[index], "ms": frame.timestamp_ms,
                               "before": previous[index], "after": value})
            previous[index] = value
        return method(self, frame)

    def capture(_timestamp_ms, snapshot):
        nonlocal previous_decisions, previous_edges
        scores.update(json.dumps(snapshot.get("latest_scores"), sort_keys=True).encode())
        current_decisions = list(snapshot.get("recent_support_decisions") or ())
        current_edges = list(snapshot.get("recent_support_edges") or ())
        extend_bounded_snapshot_history(decisions, previous_decisions, current_decisions)
        extend_bounded_snapshot_history(edges, previous_edges, current_edges)
        previous_decisions, previous_edges = current_decisions, current_edges

    with patch.object(sc.SceneCrossingSettlement, "_record_support", record):
        snapshot = _replay_batched_scene(runtime, world.tape, on_advance=capture)
    events = settled_events_from_snapshot(snapshot, stream_id=world.world_id)
    _, _, matched = _match_events_to_truth(events, world.truth, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS)
    return {"tp": len(matched), "fp": len(events) - len(matched), "fn": len(world.truth) - len(matched),
            "matched": sorted(matched), "scores_sha256": scores.hexdigest(),
            "saturated_role_samples": saturated, "hidden_rises": hidden,
            "decisions": decisions, "edges": edges}


def witnesses(world, baseline):
    """Timing-compatible missed truth + expired proposal + hidden destination rise.

    No oracle claim of physical ownership: the rise may be another person.
    """
    result = set()
    for index, truth in enumerate(world.truth):
        if index in baseline["matched"]:
            continue
        dest = "inside" if truth.direction == "entry" else "outside"
        for decision in baseline["decisions"]:
            if decision["status"] != "expired" or decision["direction"] != truth.direction:
                continue
            evidence = decision["evidence_timestamp_ms"]
            if abs(evidence - truth.timestamp_ms) > DEFAULT_EVENT_ASSOCIATION_MS:
                continue
            lower = evidence - sc.EVENT_SUPPORT_ROLE_SLACK_MS - sc.EVENT_SUPPORT_ROLE_QUANTIZATION_MS
            upper = evidence + sc.EVENT_SUPPORT_MAX_DELAY_MS
            if any(e["role"] == dest and e["kind"] == "arrival" and lower <= e["timestamp_ms"] <= upper for e in baseline["edges"]):
                continue
            if any(h["role"] == dest and lower <= h["ms"] <= upper for h in baseline["hidden_rises"]):
                result.add(index)
    return sorted(result)


def write_report(report):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUTPUT)


def run():
    frozen = json.loads(FREEZE.read_text(encoding="utf-8"))
    if frozen["bindings"] != bindings() or frozen["source"] != {"seed": SEED, "split": SPLIT, "counts": asdict(COUNTS)}:
        raise ValueError("frozen source changed")
    if frozen["bindings"]["model_sha256"] != "77dd5dfa8ae9e2f34c614df9c659668f2cfdbee78c5c360da4d03056cb67faf3":
        raise ValueError("P065 model changed")
    alternate = candidate_method()
    lower_current_process_priority()
    torch.set_num_threads(2)
    with exclusive_heavy_job(ROOT, action="settlement_count_saturation"):
        if OUTPUT.exists():
            report = json.loads(OUTPUT.read_text(encoding="utf-8"))
            if report["freeze_sha256"] != sha256_file(FREEZE) or report.get("decision"):
                raise ValueError("stale or completed output")
        else:
            report = {"freeze_sha256": sha256_file(FREEZE), "rows": []}
        print("Preparing deterministic source", flush=True)
        items = build_curriculum(split=SPLIT, counts=COUNTS, base_seed=SEED, family_count=0)
        ids = [str(item.world.world_id) for item in items]
        if len(ids) != sum(asdict(COUNTS).values()) or len(ids) != len(set(ids)):
            raise ValueError("source population mismatch")
        if [r["world_id"] for r in report["rows"]] != ids[:len(report["rows"])]:
            raise ValueError("resume world order changed")
        for item in items[len(report["rows"]):]:
            started = time.perf_counter()
            world = _prepare_worlds([item], dataset_workers=1, start_observe_seconds=DEFAULT_START_OBSERVE_SECONDS)[0]
            baseline = evaluate(world, ORIGINAL)
            candidate = evaluate(world, alternate)
            if (baseline["scores_sha256"], baseline["hidden_rises"], baseline["saturated_role_samples"]) != (candidate["scores_sha256"], candidate["hidden_rises"], candidate["saturated_role_samples"]):
                raise ValueError("model/observation parity failed")
            target = witnesses(world, baseline)
            gained = set(candidate["matched"]) - set(baseline["matched"])
            lost = set(baseline["matched"]) - set(candidate["matched"])
            row = {"world_id": world.world_id, "family": world.family, "pattern": str(getattr(item.world, "pattern", "")),
                   "truth_count": len(world.truth), "saturated_role_samples": baseline["saturated_role_samples"],
                   "hidden_rises": len(baseline["hidden_rises"]), "score_trace_sha256": baseline["scores_sha256"],
                   "baseline": {k: baseline[k] for k in ("tp", "fp", "fn", "matched")},
                   "candidate": {k: candidate[k] for k in ("tp", "fp", "fn", "matched")},
                   "witness_misses": target, "gained": sorted(gained), "lost": sorted(lost),
                   "gained_witnesses": sorted(gained & set(target)), "seconds": time.perf_counter() - started}
            if lost or candidate["fp"] > baseline["fp"]:
                row["regression"] = True
                report["decision"] = "reject_synthetic_safety_regression"
            report["rows"].append(row)
            write_report(report)
            print(world.world_id, world.family, row["baseline"], row["candidate"],
                  "sat", row["saturated_role_samples"], "witness", target, flush=True)
            if report.get("decision"):
                break
        rows = report["rows"]
        summary = {mode: {k: sum(r[mode][k] for r in rows) for k in ("tp", "fp", "fn")} for mode in ("baseline", "candidate")}
        summary.update(worlds=len(rows), frozen_worlds=len(items),
                       witness_misses=sum(len(r["witness_misses"]) for r in rows),
                       recovered_witnesses=sum(len(r["gained_witnesses"]) for r in rows),
                       saturated_negative_worlds=sum(not r["truth_count"] and bool(r["saturated_role_samples"]) for r in rows),
                       saturated_worlds=sum(bool(r["saturated_role_samples"]) for r in rows))
        if not report.get("decision"):
            if summary["witness_misses"] < 2 or summary["saturated_negative_worlds"] < 2:
                report["decision"] = "source_inadequate"
            elif summary["recovered_witnesses"] < 2:
                report["decision"] = "reject_insufficient_gain"
            else:
                report["decision"] = "development_pass_requires_fresh_holdout"
        report["summary"] = summary
        write_report(report)
        print(report["decision"], json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
    else:
        run()
