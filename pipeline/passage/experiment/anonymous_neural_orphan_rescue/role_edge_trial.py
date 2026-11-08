"""Synthetic-only trial: require two independent role edges for neural orphans.

Camera-local count changes corroborate a strong neural pulse without claiming
physical ownership of either edge. This is deliberately not a production path.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json

import torch

from pipeline.passage.experiment.anonymous_neural_orphan_rescue.run import (
    OUT, Population, TEACHER, load_population, neural_peaks, orphan_rescues,
)
from pipeline.passage.scene_crossing import (
    EVENT_SUPPORT_MAX_DELAY_MS, load_scene_crossing_checkpoint,
)
from pipeline.passage.training.scene_crossing import (
    _batched_logits_for_examples, _calibration_frames,
    _calibration_support_steps, _events_for_logits,
)
from pipeline.passage.training.train import (
    _score_settled_events, DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth,
)


# The three-second observation interval comes from P065's existing causal
# settlement horizon, not from any reviewed-real outcome or measured peak.
ROLE_EDGE_HORIZON_MS = EVENT_SUPPORT_MAX_DELAY_MS


def has_directional_role_edges(peak, support_steps) -> bool:
    """Find independent ordered camera-local changes, not a person pairing.

    Count transitions are causal and not reused as inferred identity. Exclude
    fabricated zero-count data and unilateral churn with no other-camera edge.
    """
    source_role, destination_role = ((1, 0) if peak.direction == "entry" else (0, 1))
    lower = peak.evidence_timestamp_ms - ROLE_EDGE_HORIZON_MS
    upper = peak.evidence_timestamp_ms + ROLE_EDGE_HORIZON_MS
    departures = []
    arrivals = []
    for _frame_ms, transitions in support_steps:
        for edge in transitions:
            timestamp = float(edge["timestamp_ms"])
            if not lower <= timestamp <= upper or edge.get("masked_replacement"):
                continue
            if edge["kind"] == "departure" and edge["role_index"] == source_role:
                departures.append(timestamp)
            if edge["kind"] == "arrival" and edge["role_index"] == destination_role:
                arrivals.append(timestamp)
    return any(0 <= arrival - departure <= ROLE_EDGE_HORIZON_MS
               for departure in departures for arrival in arrivals)


def supported_orphans(baseline, decoded, support_steps, *, stream_id):
    """Apply the unchanged frozen high-confidence proposal gate, then support."""
    proposals = orphan_rescues(baseline, decoded, stream_id=stream_id)
    by_key = {
        (peak.direction, float(peak.evidence_timestamp_ms)): peak
        for _lane, peak in decoded
    }
    return tuple(event for event in proposals if has_directional_role_edges(
        by_key[(event.direction, float(event.evidence_timestamps_ms[0]))], support_steps,
    ))


def score(worlds, logits_rows, *, thresholds, prominence):
    baseline_events, candidate_events, truth_events = [], [], []
    observables, families = set(), {}
    extra, lost = 0, 0
    for world, logits in zip(worlds, logits_rows, strict=True):
        baseline = _events_for_logits(
            world, logits, thresholds=thresholds, peak_prominence=prominence,
        )
        steps = _calibration_support_steps(world, _calibration_frames(world))
        rescued = supported_orphans(
            baseline, neural_peaks(world, logits, thresholds=thresholds,
                                   prominence=prominence),
            steps, stream_id=world.world_id,
        )
        challenger = tuple(sorted((*baseline, *rescued), key=lambda event:
                                  (event.emitted_at_ms, event.direction, event.evidence_ids)))
        _, _, before_unmatched = _match_events_to_truth(
            baseline, world.truth_events, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        _, _, after_unmatched = _match_events_to_truth(
            challenger, world.truth_events, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        lost += len(before_unmatched - after_unmatched)
        extra += len(rescued)
        baseline_events.extend(baseline)
        candidate_events.extend(challenger)
        truth_events.extend(world.truth_events)
        observables.update(world.observable_event_keys)
        families[world.world_id] = world.family

    def metrics(events):
        report = _score_settled_events(
            events, truth_events=truth_events,
            observable_event_keys=frozenset(observables), family_by_stream=families,
        )
        return {**report["confusion"], "precision": report["precision"],
                "recall": report["recall"], "by_family": report["by_family"],
                "deadline_recall_ms": report["deadline_recall_ms"]}

    return {"baseline": metrics(baseline_events),
            "candidate": metrics(candidate_events),
            "extra_proposals": extra, "previously_matched_truths_lost": lost}


def population(name, seed, *, smoke):
    return Population(
        name=name, seed=seed, scale=.001 if smoke else .004,
        multi_crossing=10 if smoke else 30,
        continuous_stream=8 if smoke else 24,
        local_multiplicity=8 if smoke else 24,
        dense_crowd=36 if smoke else 96,
    )


def safety_gate(result):
    return (result["candidate"]["fp"] == result["baseline"]["fp"]
            and result["candidate"]["tp"] > result["baseline"]["tp"]
            and result["previously_matched_truths_lost"] == 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.workers < 1:
        parser.error("Trial requires development laptop CUDA and positive worker count")
    model, metadata, teacher_sha = load_scene_crossing_checkpoint(TEACHER)
    model = model.to("cuda").eval()
    thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    specs = (population("role-edges-v3-validation", 2026111071, smoke=args.smoke),
             population("role-edges-v3-holdout", 2026111072, smoke=args.smoke))

    def evaluate(spec):
        worlds = load_population(spec, workers=args.workers)
        logits = _batched_logits_for_examples(model, worlds, batch_size=24,
                                              device=torch.device("cuda"))
        return len(worlds), score(worlds, logits, thresholds=thresholds,
                                  prominence=prominence)

    count, first = evaluate(specs[0])
    passed = safety_gate(first)
    report = {
        "kind": "passage_anonymous_role_edge_neural_orphan_v3_synthetic_trial",
        "synthetic_only": True, "teacher_sha256": teacher_sha,
        "role_edge_horizon_ms": ROLE_EDGE_HORIZON_MS,
        "population": [asdict(spec) for spec in specs],
        "validation": {"worlds": count, **first},
        "holdout": "unopened", "decision": "validation_rejection",
        "production_action": "none_P065_retained",
    }
    print(json.dumps({"phase": "validation", "result": report["validation"],
                      "passed": passed}), flush=True)
    if passed:
        count, second = evaluate(specs[1])
        report["holdout"] = {"worlds": count, **second}
        report["decision"] = ("synthetic_gate_passed" if safety_gate(second)
                              else "independent_holdout_rejection")
    OUT.mkdir(parents=True, exist_ok=True)
    result_path = OUT / ("v3-role-edges-smoke.json" if args.smoke
                         else "v3-role-edges-full.json")
    if result_path.exists():
        parser.error("Refusing to overwrite a completed gate")
    result_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "result", "decision": report["decision"],
                      "output": str(result_path)}), flush=True)


if __name__ == "__main__":
    main()
