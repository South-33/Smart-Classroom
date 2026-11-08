"""Train P065 entry on paired true/false independent-camera activity.

Synthetic-only.  One unchanged existing model, one training objective, one
settled-event safety gate.  No new runtime branch, threshold, or person identity.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json

import torch

from pipeline.passage.experiment.anonymous_neural_orphan_rescue.run import TEACHER
from pipeline.passage.experiment.orphan_negative_relearn.run import (
    NEGATIVE_SPEC, OUT, SOURCE_FPS, safe_gain, score_events,
)
from pipeline.passage.scene_crossing import load_scene_crossing_checkpoint
from pipeline.passage.training.failure_reconstruction import load_family_specs
from pipeline.passage.training.scene_crossing import (
    _batched_logits_for_examples, build_examples, train_model,
)


POSITIVE_SPEC = NEGATIVE_SPEC.with_name("persistent_outside_real_entry_positive.json")
TRAIN_SEED, DEV_SEED = 2026111131, 2026111132
EPOCHS = 10


def read_worlds(seed, *, smoke, workers):
    training = seed == TRAIN_SEED
    return build_examples(
        split=f"orphan-matched-pair-{'smoke' if smoke else 'full'}-{seed}",
        seed=seed, scale=.0002 if smoke else (.002 if training else .001),
        multi_crossing=4 if smoke else (24 if training else 16),
        continuous_stream=4 if smoke else (24 if training else 16),
        local_multiplicity=4 if smoke else (24 if training else 16),
        handoff_robustness=0,
        dense_crowd=4 if smoke else (48 if training else 32),
        family_specs=load_family_specs([NEGATIVE_SPEC, POSITIVE_SPEC]),
        family_count=4 if smoke else (80 if training else 48),
        dataset_workers=workers, source_fps_values=SOURCE_FPS,
    )


def source_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.workers < 1 or args.epochs < 1:
        parser.error("Laptop CUDA and positive workers and epochs required")
    name = "paired-smoke" if args.smoke else "paired-full"
    result_path = OUT / f"{name}.json"
    candidate_path = OUT / f"{name}.pt"
    if result_path.exists() or candidate_path.exists():
        parser.error("Existing synthetic result or checkpoint cannot be overwritten")
    teacher, md, teacher_sha = load_scene_crossing_checkpoint(TEACHER)
    teacher = teacher.cuda().eval()
    train = read_worlds(TRAIN_SEED, smoke=args.smoke, workers=args.workers)
    dev = read_worlds(DEV_SEED, smoke=args.smoke, workers=args.workers)
    thresholds = tuple(tuple(float(x) for x in row) for row in md["thresholds"])
    prominence = float(md["architecture"]["peak_prominence"])
    with torch.inference_mode():
        base_logits = _batched_logits_for_examples(teacher, dev, batch_size=24,
                                                  device=torch.device("cuda"))
    baseline, original_matches = score_events(
        dev, base_logits, thresholds=thresholds, prominence=prominence)
    if baseline["negative"]["fp"] < 2:
        raise RuntimeError("Matched no-crossing family did not reproduce enough P065 false events")
    matched_positive_truth = sum(
        len(world.truth_events) for world in dev
        if world.family == "reconstruction:persistent-outside-real-entry-control"
    )
    if matched_positive_truth < 4:
        raise RuntimeError("Matched positive family has inadequate crossing coverage")
    print(json.dumps({"phase": "paired_preflight", "train_worlds": len(train),
                      "dev_worlds": len(dev), "positive_truth_count": matched_positive_truth,
                      "baseline": baseline}), flush=True)

    student = deepcopy(teacher)
    student.exit_expert.requires_grad_(False)
    evaluations = []

    def select(model):
        with torch.inference_mode():
            prediction = _batched_logits_for_examples(model, dev, batch_size=24,
                                                      device=torch.device("cuda"))
        measured, candidate_matches = score_events(
            dev, prediction, thresholds=thresholds, prominence=prominence)
        lost = sum(len(original_matches[world] - candidate_matches[world])
                   for world in original_matches)
        reduction = baseline["total"]["fp"] - measured["total"]["fp"]
        # No recall loss, no broad FP increase, fewer false crossing lookalikes.
        eligible = (safe_gain(baseline, measured, lost_truths=lost,
                              minimum_negative_fp_reduction=1 if args.smoke else 2)
                    and reduction >= (1 if args.smoke else 4))
        row = {"epoch": len(evaluations), "metrics": measured,
               "lost_baseline_truths": lost, "total_fp_reduction": reduction,
               "eligible": eligible}
        evaluations.append(row)
        print(json.dumps({"phase": "paired_event_selection", **row}), flush=True)
        rank = 0 if eligible else (1 if len(evaluations) == 1 else 2)
        return rank, measured["negative"]["fp"], measured["total"]["fp"], -measured["total"]["tp"]

    chosen, selected_epoch, _dev_loss, train_history = train_model(
        train, dev, model_seed=2026111134, epochs=args.epochs,
        batch_size=12 if args.smoke else 16, learning_rate=5e-5,
        device=torch.device("cuda"), initial_model=student,
        source_preservation_weight=.75, selection_key_fn=select,
    )
    accepted = selected_epoch > 0 and evaluations[selected_epoch]["eligible"]
    if accepted:
        if not all(torch.equal(teacher.exit_expert.state_dict()[key], value)
                   for key, value in chosen.exit_expert.state_dict().items()):
            raise AssertionError("Frozen exit expert changed")
        payload = torch.load(TEACHER, map_location="cpu", weights_only=True)
        payload["state_dict"] = {k: v.cpu() for k, v in chosen.state_dict().items()}
        payload["research_origin"] = {"kind": "paired_entry_relearn",
                                      "qualification": "synthetic_dev_only"}
        torch.save(payload, candidate_path)
        _loaded, _metadata, resulting_hash = load_scene_crossing_checkpoint(candidate_path)
    else:
        resulting_hash = None

    result = {
        "kind": "passage_paired_true_false_entry_synthetic_v3",
        "synthetic_only": True,
        "train_seed": TRAIN_SEED, "dev_seed": DEV_SEED,
        "source_fps": list(SOURCE_FPS),
        "train_worlds": len(train), "dev_worlds": len(dev),
        "negative_spec_sha256": source_hash(NEGATIVE_SPEC),
        "positive_spec_sha256": source_hash(POSITIVE_SPEC),
        "p065_sha256": teacher_sha,
        "model_seed": 2026111134, "epochs": args.epochs,
        "baseline": baseline, "evaluations": evaluations,
        "train_history": train_history,
        "selected_epoch": selected_epoch,
        "candidate_sha256": resulting_hash,
        "decision": "synthetic_dev_pass_independent_holdout_unopened" if accepted
                    else "synthetic_development_safety_rejection",
        "production_action": "none_P065_retained",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"phase": "paired_result", "decision": result["decision"],
                      "selected_epoch": selected_epoch,
                      "candidate_sha256": resulting_hash}), flush=True)


if __name__ == "__main__":
    main()
