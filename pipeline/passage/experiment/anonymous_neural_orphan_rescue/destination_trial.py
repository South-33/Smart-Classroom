"""Synthetic-only destination-arrival confirmation of frozen P065 neural orphans.

This rule cannot identify people across cameras and does not modify P065.
Require one anonymous destination count arrival near an otherwise unsupported
high-confidence peak. Five-second emission remains a known latency blocker.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json

import torch

from pipeline.passage.experiment.anonymous_neural_orphan_rescue.coverage_probe import (
    directional_edge_presence,
)
from pipeline.passage.experiment.anonymous_neural_orphan_rescue.run import (
    OUT, TEACHER, neural_peaks, orphan_rescues,
)
from pipeline.passage.scene_crossing import load_scene_crossing_checkpoint
from pipeline.passage.training.scene_crossing import (
    _batched_logits_for_examples, _calibration_frames,
    _calibration_support_steps, _events_for_logits, build_examples,
)
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth, _score_settled_events,
)


HOLDOUT_SEED = 2026111093
HOLDOUT_FPS = (10.0, 15.0, 20.0, 30.0)


def destination_orphans(baseline, decoded, steps, *, stream_id):
    """Retain frozen high-confidence proposals with an independent arrival."""
    proposals = orphan_rescues(baseline, decoded, stream_id=stream_id)
    peaks = {(peak.direction, peak.evidence_timestamp_ms): peak
             for _lane, peak in decoded}
    return tuple(
        event for event in proposals
        if directional_edge_presence(
            peaks[(event.direction, event.evidence_timestamps_ms[0])], steps,
        )["destination_arrival"]
    )


def compare(worlds, logits_rows, *, thresholds, prominence):
    originals, challengers, truths = [], [], []
    observable, families = set(), {}
    orphan_counts = Counter()
    lost_truths = 0
    for world, logits in zip(worlds, logits_rows, strict=True):
        baseline = _events_for_logits(world, logits, thresholds=thresholds,
                                      peak_prominence=prominence)
        decoded = neural_peaks(world, logits, thresholds=thresholds,
                               prominence=prominence)
        steps = _calibration_support_steps(world, _calibration_frames(world))
        original_proposals = orphan_rescues(baseline, decoded, stream_id=world.world_id)
        confirmed = destination_orphans(baseline, decoded, steps, stream_id=world.world_id)
        challenger = (*baseline, *confirmed)
        old_pairs, _, old_matched = _match_events_to_truth(
            baseline, world.truth_events, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        new_pairs, _, new_matched = _match_events_to_truth(
            challenger, world.truth_events, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        del old_pairs
        orphan_counts["original_high_confidence_proposals"] += len(original_proposals)
        orphan_counts["destination_confirmed_proposals"] += len(confirmed)
        orphan_counts["destination_confirmed_matched"] += sum(
            index >= len(baseline) for index, _truth in new_pairs)
        orphan_counts["destination_confirmed_unmatched"] += (
            len(confirmed) - sum(index >= len(baseline) for index, _ in new_pairs))
        lost_truths += len(old_matched - new_matched)
        originals.extend(baseline)
        challengers.extend(challenger)
        truths.extend(world.truth_events)
        observable.update(world.observable_event_keys)
        families[world.world_id] = world.family

    def metrics(events):
        result = _score_settled_events(
            events, truth_events=truths, observable_event_keys=frozenset(observable),
            family_by_stream=families,
        )
        return {**result["confusion"], "precision": result["precision"],
                "recall": result["recall"],
                "deadline_recall_ms": result["deadline_recall_ms"],
                "by_family": result["by_family"]}

    return {"baseline": metrics(originals), "candidate": metrics(challengers),
            "orphan_counts": dict(orphan_counts), "existing_matched_truths_lost": lost_truths}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.workers < 1:
        parser.error("Require laptop CUDA and positive worker count")
    path = OUT / "v5-destination-holdout-2026111093.json"
    if path.exists():
        parser.error("Refusing to overwrite frozen independent result")
    model, metadata, model_sha = load_scene_crossing_checkpoint(TEACHER)
    model = model.cuda().eval()
    examples = build_examples(
        split="destination-arrival-v5-independent", scale=.004, seed=HOLDOUT_SEED,
        multi_crossing=36, continuous_stream=36, local_multiplicity=36,
        handoff_robustness=0, dense_crowd=72, dataset_workers=args.workers,
        source_fps_values=HOLDOUT_FPS,
    )
    logits = _batched_logits_for_examples(model, examples, batch_size=24,
                                         device=torch.device("cuda"))
    thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
    result = compare(examples, logits, thresholds=thresholds,
                     prominence=float(metadata["architecture"]["peak_prominence"]))
    baseline, candidate = result["baseline"], result["candidate"]
    passed = (candidate["fp"] == baseline["fp"]
              and candidate["tp"] > baseline["tp"]
              and result["existing_matched_truths_lost"] == 0)
    report = {
        "kind": "passage_destination_arrival_orphan_v5_independent_synthetic_holdout",
        "data_origin": "synthetic_only", "worlds": len(examples),
        "seed": HOLDOUT_SEED, "source_fps_values": list(HOLDOUT_FPS),
        "p065_sha256": model_sha,
        "rule": "frozen 0.70 high-confidence v2 orphan, destination count arrival within +/-3000ms, five-second event delay",
        "results": result,
        "strict_synthetic_event_gate": passed,
        "precision_mechanism_coverage": (
            "both_true_and_false_orphans_observed" if result["orphan_counts"].get(
                "destination_confirmed_unmatched", 0) > 0
            else "no_confirmed_false_orphans_observed_cannot_prove_precision_safety"
        ),
        "decision": "candidate_synthetic_event_gate_passed" if passed else "holdout_rejection",
        "production_action": "none_P065_retained",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "holdout_result", "worlds": len(examples),
                      "baseline": {k: baseline[k] for k in ("tp", "fp", "fn")},
                      "candidate": {k: candidate[k] for k in ("tp", "fp", "fn")},
                      "orphans": report["results"]["orphan_counts"],
                      "decision": report["decision"]}), flush=True)


if __name__ == "__main__":
    main()
