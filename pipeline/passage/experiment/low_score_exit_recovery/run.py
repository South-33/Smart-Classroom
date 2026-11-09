"""Synthetic-only threshold safety test for P065's supported low-score exits.

No new runtime route: require the exact P065 neural decoder + support settlement
to reject no-crossing controls. Only the exit threshold is allowed to change;
entry thresholds, peak prominence and the checkpoint remain untouched.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import torch

from pipeline.passage.scene_crossing import load_scene_crossing_checkpoint
from pipeline.passage.training.failure_reconstruction import load_family_specs
from pipeline.passage.training.scene_crossing import (
    _batched_logits_for_examples, _events_for_logits, build_examples,
)
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth


ROOT = Path("pipeline/passage")
OUT = ROOT / "experiment/low_score_exit_recovery/output"
SOURCE = ROOT / "scene_crossing_p065_frozen_direction_heads.pt"
SPECS = tuple(ROOT / "training/reconstructions" / name for name in (
    "p019_sep29_long_blind_exit.json",
    "p019_long_blind_retreat_control.json",
    "p034_short_gap_entry_positive_control.json",
    "p034_short_gap_entry_observation_matched_negative.json",
    "p037_inside_camera_approach_then_exit_left.json",
    "p038_inside_camera_approach_return_left_control.json",
    "persistent_outside_inside_emergence_negative.json",
    "persistent_outside_real_entry_positive.json",
))
EXIT_THRESHOLDS = ((0.35, 0.30), (0.30, 0.25), (0.25, 0.20))
SOURCE_FPS = (10.0, 15.0, 20.0, 30.0)


def worlds(seed, *, smoke, workers):
    return build_examples(
        split=f"supported-exit-threshold-{'smoke' if smoke else 'dev'}-{seed}",
        scale=.0002 if smoke else .001,
        seed=seed,
        multi_crossing=4 if smoke else 24,
        continuous_stream=4 if smoke else 24,
        local_multiplicity=4 if smoke else 24,
        dense_crowd=4 if smoke else 48,
        handoff_robustness=0,
        family_specs=load_family_specs(SPECS),
        family_count=2 if smoke else 16,
        source_fps_values=SOURCE_FPS,
        dataset_workers=workers,
    )


def score(examples, logits, *, threshold, prominence):
    counters = Counter()
    cases = defaultdict(Counter)
    matched_truth = {}
    events_by_world = {}
    for example, values in zip(examples, logits, strict=True):
        events = _events_for_logits(
            example, values, thresholds=threshold, peak_prominence=prominence,
        )
        pairs, matched_events, matched = _match_events_to_truth(
            events, example.truth_events,
            event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        del pairs
        family = example.family
        for owner in (counters, cases[family]):
            owner["worlds"] += 1
            owner["truths"] += len(example.truth_events)
            owner["tp"] += len(matched)
            owner["fp"] += len(events) - len(matched_events)
            owner["fn"] += len(example.truth_events) - len(matched)
            owner["exit_truths"] += sum(e.direction == "exit" for e in example.truth_events)
            owner["exit_tp"] += sum(example.truth_events[index].direction == "exit"
                                    for index in matched)
            owner["exit_fp"] += sum(i not in matched_events and e.direction == "exit"
                                    for i, e in enumerate(events))
        matched_truth[example.world_id] = set(matched)
        events_by_world[example.world_id] = events
    return {
        "overall": dict(counters),
        "by_family": {name: dict(row) for name, row in sorted(cases.items())},
    }, matched_truth, events_by_world


def compare(baseline, candidate, old_matches, new_matches, old_events, new_events):
    lost = sum(len(original - new_matches[world_id])
               for world_id, original in old_matches.items())
    newly_emitted = sum(max(0, len(new_events[world]) - len(old_events[world]))
                        for world in old_events)
    b, c = baseline["overall"], candidate["overall"]
    return {
        "tp_gain": c["tp"] - b["tp"],
        "fp_gain": c["fp"] - b["fp"],
        "exit_tp_gain": c["exit_tp"] - b["exit_tp"],
        "exit_fp_gain": c["exit_fp"] - b["exit_fp"],
        "previously_matched_truths_lost": lost,
        "world_level_net_new_emissions": newly_emitted,
        "eligible": lost == 0 and c["tp"] >= b["tp"] + 2
                    and c["fp"] <= b["fp"]
                    and c["exit_tp"] >= b["exit_tp"] + 2
                    and c["exit_fp"] <= b["exit_fp"],
    }


def candidate_thresholds(control, exit_thresholds):
    """Keep both entry lanes byte-for-byte at deployed P065 values."""
    if len(control) != 2 or any(len(row) != 2 for row in control):
        raise ValueError("Expected P065 lanes x directions thresholds")
    primary, overflow = exit_thresholds
    if not 0 < primary < control[0][1] or not 0 < overflow < control[1][1]:
        raise ValueError("Both exit thresholds must be strictly below P065")
    return ((control[0][0], float(primary)),
            (control[1][0], float(overflow)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or not torch.cuda.is_available():
        parser.error("Require laptop CUDA and a positive worker count")
    out = OUT / ("smoke.json" if args.smoke else "dev.json")
    if out.exists():
        parser.error("Refusing to overwrite a completed threshold experiment")
    model, metadata, sha = load_scene_crossing_checkpoint(SOURCE)
    model = model.cuda().eval()
    seed = 2026111271 if args.smoke else 2026111272
    examples = worlds(seed, smoke=args.smoke, workers=args.workers)
    logits = _batched_logits_for_examples(
        model, examples, batch_size=24, device=torch.device("cuda"),
    )
    control = tuple(tuple(float(value) for value in lane)
                    for lane in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    baseline, original, old_events = score(
        examples, logits, threshold=control, prominence=prominence,
    )
    print(json.dumps({"phase": "baseline", "seed": seed, "metrics": baseline["overall"]}), flush=True)
    trials = []
    for exits in EXIT_THRESHOLDS:
        thresholds = candidate_thresholds(control, exits)
        result, matched, new_events = score(
            examples, logits, threshold=thresholds, prominence=prominence,
        )
        difference = compare(baseline, result, original, matched, old_events, new_events)
        trials.append({"thresholds": thresholds, "counts": result["overall"],
                       "by_family": result["by_family"], "delta": difference})
        print(json.dumps({"phase": "candidate", "exits": exits,
                          "counts": result["overall"], "delta": difference}), flush=True)
    eligible = [trial for trial in trials if trial["delta"]["eligible"]]
    chosen = max(eligible, key=lambda row: (
        row["delta"]["exit_tp_gain"], -row["counts"]["fp"]
    )) if eligible else None
    report = {
        "kind": "p065_supported_subthreshold_exit_proposal_synthetic_only",
        "seed": seed, "smoke": args.smoke, "worlds": len(examples),
        "checkpoint_sha256": sha,
        "spec_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in SPECS},
        "source_fps": SOURCE_FPS,
        "baseline_thresholds": control,
        "baseline": baseline,
        "trials": trials,
        "chosen_exit_thresholds": chosen["thresholds"] if chosen else None,
        "decision": "development_safety_pass_holdout_unopened" if chosen
                    else "synthetic_development_safety_rejection",
        "production_action": "none_P065_retained",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"phase": "result", "decision": report["decision"],
                      "output": str(out)}), flush=True)


if __name__ == "__main__":
    main()
