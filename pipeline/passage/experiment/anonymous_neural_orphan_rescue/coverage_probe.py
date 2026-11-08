"""Audit whether synthetic camera observations reproduce P065 orphan mechanisms.

This is a synthetic-only, non-selecting diagnostic. Real reviewed outcomes only
motivated the families; real footage, labels, and IDs never enter this program.
The output distinguishes *absence of test cases* from *candidate failure*.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from pipeline.passage.experiment.anonymous_neural_orphan_rescue.run import (
    TEACHER, Population, load_population, neural_peaks, orphan_rescues,
)
from pipeline.passage.scene_crossing import load_scene_crossing_checkpoint
from pipeline.passage.training.failure_reconstruction import load_family_specs
from pipeline.passage.training.scene_crossing import (
    _batched_logits_for_examples, _calibration_frames,
    _calibration_support_steps, _events_for_logits, build_examples,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import (
    DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth,
)


FAMILIES = (
    "p034_short_gap_entry_positive_control.json",
    "p034_short_gap_entry_observation_matched_negative.json",
    "p037_inside_camera_approach_then_exit_left.json",
    "p038_inside_camera_approach_return_left_control.json",
    "p036_outside_passby_independent_inside_emergence.json",
)
SPEC_DIR = Path("pipeline/passage/training/reconstructions")
PROXIMITY_MS = 3000.0  # existing P065 support horizon; not a tuned threshold


def directional_edge_presence(peak, support_steps) -> dict[str, bool]:
    """Describe two anonymous role edges; do not claim they share an actor."""
    source, destination = (1, 0) if peak.direction == "entry" else (0, 1)
    found = {"source_departure": False, "destination_arrival": False}
    for _frame_ms, transitions in support_steps:
        for edge in transitions:
            if abs(float(edge["timestamp_ms"]) - peak.evidence_timestamp_ms) > PROXIMITY_MS:
                continue
            if edge.get("masked_replacement"):
                continue
            if edge["role_index"] == source and edge["kind"] == "departure":
                found["source_departure"] = True
            if edge["role_index"] == destination and edge["kind"] == "arrival":
                found["destination_arrival"] = True
    return found


def audit_world(world, logits, *, thresholds, prominence) -> dict:
    baseline = _events_for_logits(world, logits, thresholds=thresholds,
                                  peak_prominence=prominence)
    decoded = neural_peaks(world, logits, thresholds=thresholds,
                           prominence=prominence)
    rescued = orphan_rescues(baseline, decoded, stream_id=world.world_id)
    added = (*baseline, *rescued)
    before, old_matched, old_truth = _match_events_to_truth(
        baseline, world.truth_events, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    after, new_matched, new_truth = _match_events_to_truth(
        added, world.truth_events, event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
    )
    del before, old_matched
    support_steps = _calibration_support_steps(world, _calibration_frames(world))
    matched_added = {event_index - len(baseline): truth_index for event_index, truth_index
                     in after if event_index >= len(baseline)}
    rows = []
    for index, event in enumerate(rescued):
        peak = next(peak for lane, peak in decoded
                    if peak.direction == event.direction
                    and peak.evidence_timestamp_ms == event.evidence_timestamps_ms[0]
                    and f":{lane}:{index}" in event.evidence_ids[0])
        rows.append({
            "direction": peak.direction,
            "timestamp_ms": round(peak.evidence_timestamp_ms, 3),
            "confidence": round(peak.confidence, 6),
            **directional_edge_presence(peak, support_steps),
            "matched_truth": index in matched_added,
        })
    return {
        "family": world.family,
        "truth_count": len(world.truth_events),
        "baseline_tp": len(old_truth),
        "baseline_fp": len(baseline) - len(old_truth),
        "new_truth_recovered": len(new_truth - old_truth),
        "new_fp": len(added) - len(new_matched) - (len(baseline) - len(old_truth)),
        "existing_truth_lost": len(old_truth - new_truth),
        "orphan_rows": rows,
    }


def summarize(rows) -> dict:
    counts = Counter()
    per_family = defaultdict(Counter)
    examples = []
    for item in rows:
        family = item["family"]
        for key in ("truth_count", "baseline_tp", "baseline_fp", "new_truth_recovered",
                    "new_fp", "existing_truth_lost"):
            counts[key] += item[key]
            per_family[family][key] += item[key]
        counts["worlds"] += 1
        per_family[family]["worlds"] += 1
        for event in item["orphan_rows"]:
            counts["orphan_proposals"] += 1
            per_family[family]["orphan_proposals"] += 1
            kind = "orphan_truth_match" if event["matched_truth"] else "orphan_unmatched"
            counts[kind] += 1
            per_family[family][kind] += 1
            for source in ("source_departure", "destination_arrival"):
                if event[source]:
                    counts[f"orphan_{source}"] += 1
                    per_family[family][f"orphan_{source}"] += 1
            if len(examples) < 30:
                examples.append({"family": family, **event})
    return {"counts": dict(counts), "by_family": {k: dict(v) for k, v in per_family.items()},
            "orphan_preview": examples}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026111091)
    parser.add_argument("--family-count", type=int, default=8)
    parser.add_argument("--spec", action="append", type=Path,
                        help="Override the built-in reconstruction families with an authored synthetic spec")
    parser.add_argument("--mixed", action="store_true",
                        help="Use broad independent synthetic activity and crowds instead of reconstructions")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.family_count < 1 or args.workers < 1 or not torch.cuda.is_available():
        parser.error("Require positive counts and laptop CUDA")
    if args.mixed and args.spec:
        parser.error("--mixed cannot be combined with reconstruction --spec")
    if args.output.exists():
        parser.error("Refusing to overwrite a completed diagnostic")
    paths = [] if args.mixed else (args.spec or [SPEC_DIR / name for name in FAMILIES])
    specs = load_family_specs(paths) if paths else []
    model, metadata, checkpoint_sha = load_scene_crossing_checkpoint(TEACHER)
    model = model.cuda().eval()
    if args.mixed:
        # New independent seeds test transfer, not fitted thresholds. Existing
        # P065 v3 independent samples show this shape can produce orphans.
        population = Population(
            f"orphan-coverage-mixed-{args.seed}", args.seed, .004,
            multi_crossing=36, continuous_stream=36,
            local_multiplicity=36, dense_crowd=72,
        )
        examples = load_population(population, workers=args.workers)
    else:
        # The small common curriculum is only a check that normal behavior
        # remains represented beside these physical reconstruction families.
        examples = build_examples(
            split=f"orphan-coverage-{args.seed}", scale=.0002, seed=args.seed,
            multi_crossing=0, continuous_stream=0, local_multiplicity=0,
            handoff_robustness=0, dense_crowd=0, dataset_workers=args.workers,
            family_specs=specs, family_count=args.family_count,
        )
    logits = _batched_logits_for_examples(model, examples, batch_size=24,
                                         device=torch.device("cuda"))
    thresholds = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    audited = [audit_world(world, values, thresholds=thresholds,
                           prominence=prominence)
               for world, values in zip(examples, logits, strict=True)]
    report = {
        "kind": "synthetic_p065_orphan_mechanism_coverage_probe",
        "selection": ("preselected mixed synthetic crowd families; diagnostic only"
                      if args.mixed else
                      "preselected physical reconstruction families; diagnostic only"),
        "synthetic_only": True, "seed": args.seed,
        "population_kind": "mixed" if args.mixed else "reconstruction",
        "family_count": args.family_count,
        "source_bound_specs": {path.name: sha256_file(path) for path in paths},
        "p065_sha256": checkpoint_sha,
        "coverage": summarize(audited),
        "production_action": "none_P065_retained",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "coverage_result", "result": report["coverage"]["counts"],
                      "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
