"""Synthetic-only entry retraining against real-model false-orphan mechanisms.

P065 is the fixed deployment control.  Adapt its existing entry function rather
than adding event gates or claiming cross-camera identity.  Never touch real
footage or labels; score settled anonymous event outcomes on independent worlds.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch

from pipeline.passage.experiment.anonymous_neural_orphan_rescue.run import TEACHER
from pipeline.passage.scene_crossing import load_scene_crossing_checkpoint
from pipeline.passage.training.failure_reconstruction import load_family_specs
from pipeline.passage.training.scene_crossing import (
    _batched_logits_for_examples, _events_for_logits, build_examples, train_model,
)
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth


ROOT = Path("pipeline/passage")
OUT = ROOT / "experiment/orphan_negative_relearn/output"
NEGATIVE_SPEC = ROOT / "training/reconstructions/persistent_outside_inside_emergence_negative.json"
SOURCE_FPS = (10.0, 15.0, 20.0, 30.0)
TRAIN_SEED, DEV_SEED = 2026111101, 2026111102


def read_examples(seed: int, *, smoke: bool, workers: int):
    """Fresh physical-world folds with random FPS on both positive and negative."""
    is_train = seed == TRAIN_SEED
    return build_examples(
        split=f"orphan-negative-relearn-{'smoke' if smoke else 'full'}-{seed}",
        seed=seed,
        scale=.0002 if smoke else (.002 if is_train else .001),
        multi_crossing=4 if smoke else (24 if is_train else 16),
        continuous_stream=4 if smoke else (24 if is_train else 16),
        local_multiplicity=4 if smoke else (24 if is_train else 16),
        handoff_robustness=0,
        dense_crowd=4 if smoke else (48 if is_train else 32),
        family_specs=load_family_specs([NEGATIVE_SPEC]),
        family_count=8 if smoke else (80 if is_train else 48),
        dataset_workers=workers, source_fps_values=SOURCE_FPS,
    )


def score_events(examples, logits_rows, *, thresholds, prominence):
    """One outcome per anonymous P065 event; offline truths only for scoring."""
    total = Counter()
    broad = Counter()
    negative = Counter()
    matched_truth_by_world = {}
    for example, logits in zip(examples, logits_rows, strict=True):
        events = _events_for_logits(example, logits, thresholds=thresholds,
                                    peak_prominence=prominence)
        pairs, matched_events, matched_truth = _match_events_to_truth(
            events, example.truth_events,
            event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
        )
        del pairs
        totals = ("tp", len(matched_truth)), ("fp", len(events) - len(matched_events)), (
            "fn", len(example.truth_events) - len(matched_truth))
        owner = negative if example.family == (
            "reconstruction:persistent-outside-inside-emergence"
        ) else broad
        for name, count in totals:
            total[name] += count
            owner[name] += count
        owner["worlds"] += 1
        total["worlds"] += 1
        matched_truth_by_world[example.world_id] = set(matched_truth)
    return {"total": dict(total), "broad": dict(broad), "negative": dict(negative)}, matched_truth_by_world


def safe_gain(baseline, candidate, *, lost_truths: int, minimum_negative_fp_reduction: int):
    """Prevent gains in one adversary from hiding losses elsewhere."""
    return (
        lost_truths == 0
        and candidate["broad"]["tp"] >= baseline["broad"]["tp"]
        and candidate["broad"]["fp"] <= baseline["broad"]["fp"]
        and candidate["negative"]["fp"] <= (
            baseline["negative"]["fp"] - minimum_negative_fp_reduction
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.epochs < 1 or args.workers < 1:
        parser.error("Laptop CUDA and positive worker/epoch counts required")
    target_path = OUT / ("smoke.json" if args.smoke else "full.json")
    if target_path.exists():
        parser.error("Completed result already exists; do not overwrite a selection run")

    device = torch.device("cuda")
    teacher, metadata, teacher_sha = load_scene_crossing_checkpoint(TEACHER)
    if not hasattr(teacher, "exit_expert"):
        parser.error("P065 must have independent entry and exit experts")
    teacher = teacher.to(device).eval()
    train = read_examples(TRAIN_SEED, smoke=args.smoke, workers=args.workers)
    development = read_examples(DEV_SEED, smoke=args.smoke, workers=args.workers)
    threshold = tuple(tuple(float(x) for x in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    with torch.inference_mode():
        control_dev_logits = _batched_logits_for_examples(
            teacher, development, batch_size=24, device=device,
        )
    original, original_matches = score_events(
        development, control_dev_logits, thresholds=threshold, prominence=prominence,
    )
    print(json.dumps({"phase": "preflight", "train_worlds": len(train),
                      "dev_worlds": len(development), "baseline": original}), flush=True)
    if original["negative"]["fp"] == 0:
        parser.error("Negative preflight is not model-visible; do not train")
    improvement_required = 1 if args.smoke else max(2, original["negative"]["fp"] // 10)

    student = deepcopy(teacher)
    # Freeze the exit expert exactly; entry model owns only its already-existing
    # person, camera, temporal and readout parameters.
    student.exit_expert.requires_grad_(False)
    history = []

    def select(candidate):
        with torch.inference_mode():
            candidate_logits = _batched_logits_for_examples(
                candidate, development, batch_size=24, device=device,
            )
        measured, candidate_matches = score_events(
            development, candidate_logits, thresholds=threshold,
            prominence=prominence,
        )
        lost = sum(len(original_matches[world] - candidate_matches[world])
                   for world in original_matches)
        gain = original["negative"]["fp"] - measured["negative"]["fp"]
        accepted = safe_gain(original, measured, lost_truths=lost,
                             minimum_negative_fp_reduction=improvement_required)
        row = {"epoch_eval": len(history), "metrics": measured, "lost_truths": lost,
               "negative_fp_reduction": gain, "eligible": accepted}
        history.append(row)
        print(json.dumps({"phase": "event_selection", **row}), flush=True)
        # Require real paired improvement.  Original model always wins over
        # any epoch that fails hard precision or recall preservation gates.
        # Preserve exact epoch-zero P065 when every trained epoch fails the
        # safety gate, even if an unsafe epoch removes more negatives.
        rank = 0 if accepted else (1 if len(history) == 1 else 2)
        return (rank, -gain, -measured["broad"]["tp"],
                measured["broad"]["fp"])

    chosen, epoch, dev_loss, steps = train_model(
        train, development, model_seed=2026111103,
        epochs=args.epochs, batch_size=12 if args.smoke else 16,
        learning_rate=5e-5, device=device, initial_model=student,
        source_preservation_weight=.75, selection_key_fn=select,
    )
    del chosen, dev_loss
    selected = history[epoch]
    promoted = epoch > 0 and selected["eligible"]
    report = {
        "kind": "passage_orphan_false-entry_relearn_v1_synthetic_only",
        "p065_sha256": teacher_sha,
        "negative_spec_sha256": hashlib.sha256(NEGATIVE_SPEC.read_bytes()).hexdigest(),
        "configuration": {"train_seed": TRAIN_SEED, "dev_seed": DEV_SEED,
                          "source_fps": list(SOURCE_FPS), "learning_rate": 5e-5,
                          "source_preservation_weight": .75, "trainable": "entry_expert_only",
                          "epochs": args.epochs, "smoke": args.smoke,
                          "minimum_negative_fp_reduction": improvement_required},
        "baseline": original,
        "event_evaluations": history,
        "train_history": steps,
        "selected_epoch": epoch,
        "decision": "synthetic_development_pass_holdout_unopened" if promoted
                    else "development_safety_rejection",
        "production_action": "none_P065_retained",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "result", "decision": report["decision"],
                      "selected_epoch": epoch, "output": str(target_path)}), flush=True)


if __name__ == "__main__":
    main()
