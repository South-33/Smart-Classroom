"""Freeze one adapted P065 entry epoch, then test on unseen synthetic worlds.

Epoch count is fixed from the consumed v1 mechanism diagnosis.  Independent
holdout is never opened during checkpoint fitting.  No production deployment.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch

from pipeline.passage.experiment.anonymous_neural_orphan_rescue.run import TEACHER
from pipeline.passage.experiment.orphan_negative_relearn.run import (
    NEGATIVE_SPEC, OUT, SOURCE_FPS, TRAIN_SEED, DEV_SEED, read_examples,
    score_events,
)
from pipeline.passage.scene_crossing import load_scene_crossing_checkpoint
from pipeline.passage.training.failure_reconstruction import load_family_specs
from pipeline.passage.training.scene_crossing import (
    _batched_logits_for_examples, build_examples, train_model,
)


CANDIDATE = OUT / "epoch-one-entry-candidate.pt"
FITTING_RECEIPT = OUT / "epoch-one-fitting.json"
HOLDOUT = OUT / "epoch-one-independent-holdout.json"
HOLDOUT_SEED = 2026111104


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_candidate(workers):
    if CANDIDATE.exists() or FITTING_RECEIPT.exists():
        raise ValueError("candidate is already fitted; do not overwrite")
    device = torch.device("cuda")
    teacher, metadata, teacher_sha = load_scene_crossing_checkpoint(TEACHER)
    teacher = teacher.to(device).eval()
    student = deepcopy(teacher)
    student.exit_expert.requires_grad_(False)
    train = read_examples(TRAIN_SEED, smoke=False, workers=workers)
    dev = read_examples(DEV_SEED, smoke=False, workers=workers)
    calls = 0

    def fixed_epoch_one(_model):
        nonlocal calls
        calls += 1
        return (1 if calls == 1 else 0,)

    chosen, epoch, loss, history = train_model(
        train, dev, model_seed=2026111103, epochs=1,
        batch_size=16, learning_rate=5e-5, device=device,
        initial_model=student, source_preservation_weight=.75,
        selection_key_fn=fixed_epoch_one,
    )
    if epoch != 1 or calls != 2:
        raise AssertionError("Fixed one-epoch adaptation not selected")
    if not all(torch.equal(teacher.exit_expert.state_dict()[key], value)
               for key, value in chosen.exit_expert.state_dict().items()):
        raise AssertionError("Frozen exit expert changed")
    ths = tuple(tuple(float(v) for v in row) for row in metadata["thresholds"])
    prominence = float(metadata["architecture"]["peak_prominence"])
    logits = _batched_logits_for_examples(chosen, dev, batch_size=24, device=device)
    report, _matches = score_events(dev, logits, thresholds=ths, prominence=prominence)
    # Deterministic parity with the consumed v1 epoch-one diagnostic; source
    # edits and training-policy changes must not silently change the candidate.
    expected = {"broad": {"tp": 112, "fp": 6},
                "negative": {"tp": 0, "fp": 24}}
    for scope, values in expected.items():
        if any(report[scope][k] != value for k, value in values.items()):
            raise AssertionError(f"epoch-one reproducibility failed: {scope}: {report[scope]}")
    payload = torch.load(TEACHER, map_location="cpu", weights_only=True)
    payload["state_dict"] = {k: value.detach().cpu()
                             for k, value in chosen.state_dict().items()}
    payload["research_origin"] = {
        "status": "synthetic_candidate_not_qualified",
        "teacher_sha256": teacher_sha, "training_seed": TRAIN_SEED,
        "epoch": 1, "selection": "fixed before new independent holdout",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(payload, CANDIDATE)
    # Verify that the installed loader accepts the candidate unchanged.
    loaded, _meta, checkpoint_sha = load_scene_crossing_checkpoint(CANDIDATE)
    if not all(torch.equal(value.cpu(), loaded.state_dict()[key])
               for key, value in chosen.state_dict().items()):
        raise AssertionError("Candidate checkpoint roundtrip changed weights")
    receipt = {
        "kind": "entry_only_fixed_one_epoch_v2_synthetic_fitting",
        "candidate_path": str(CANDIDATE), "candidate_sha256": checkpoint_sha,
        "teacher_sha256": teacher_sha,
        "negative_spec_sha256": sha(NEGATIVE_SPEC),
        "train_seed": TRAIN_SEED, "consumed_dev_seed": DEV_SEED,
        "trained_epochs": 1, "dev_reproduction": report,
        "dev_loss": loss, "fit_history": history,
        "independent_holdout": "unopened",
        "production_action": "none_P065_retained",
    }
    FITTING_RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "candidate_frozen", "candidate_sha256": checkpoint_sha,
                      "consumed_dev_reproduction": report}), flush=True)


def holdout_candidate(workers):
    if HOLDOUT.exists():
        raise ValueError("holdout already completed")
    freeze = Path("pipeline/passage/benchmark/receipts/p065-entry-relearn-epoch-one-v2-holdout-freeze-20261109.json")
    if not freeze.exists():
        raise ValueError("Independent holdout requires precommitted freeze")
    binding = json.loads(freeze.read_text(encoding="utf-8"))
    if sha(CANDIDATE) != binding["candidate_sha256"]:
        raise ValueError("Frozen candidate differs from file")
    device = torch.device("cuda")
    teacher, meta, original_sha = load_scene_crossing_checkpoint(TEACHER)
    candidate, candidate_meta, candidate_sha = load_scene_crossing_checkpoint(CANDIDATE)
    if original_sha != binding["frozen_teacher_sha256"] or candidate_sha != binding["candidate_sha256"]:
        raise ValueError("Original model or candidate changed")
    teacher, candidate = teacher.cuda().eval(), candidate.cuda().eval()
    # New physical worlds and new observation FPS, never used in optimization.
    worlds = build_examples(
        split="orphan-entry-one-epoch-independent", scale=.003,
        seed=HOLDOUT_SEED, multi_crossing=32, continuous_stream=32,
        local_multiplicity=32, handoff_robustness=0, dense_crowd=64,
        family_specs=load_family_specs([NEGATIVE_SPEC]), family_count=64,
        dataset_workers=workers, source_fps_values=SOURCE_FPS,
    )
    thresholds = tuple(tuple(float(v) for v in row) for row in meta["thresholds"])
    if candidate_meta["thresholds"] != meta["thresholds"]:
        raise AssertionError("Decoder thresholds drifted")
    prominence = float(meta["architecture"]["peak_prominence"])
    before_logits = _batched_logits_for_examples(teacher, worlds, batch_size=24,
                                                 device=device)
    after_logits = _batched_logits_for_examples(candidate, worlds, batch_size=24,
                                                device=device)
    original, original_matches = score_events(
        worlds, before_logits, thresholds=thresholds, prominence=prominence)
    result, matched = score_events(worlds, after_logits, thresholds=thresholds,
                                   prominence=prominence)
    lost = sum(len(original_matches[world] - matched[world])
               for world in original_matches)
    neg_before, neg_after = original["negative"]["fp"], result["negative"]["fp"]
    good = (lost == 0 and result["broad"]["tp"] >= original["broad"]["tp"]
            and result["broad"]["fp"] <= original["broad"]["fp"]
            and neg_after <= neg_before
            and result["total"]["fp"] <= original["total"]["fp"] - 3)
    report = {
        "kind": "passage_fixed_one_epoch_entry_adapter_independent_synthetic_holdout",
        "data_origin": "synthetic_only", "candidate_sha256": candidate_sha,
        "teacher_sha256": original_sha, "seed": HOLDOUT_SEED,
        "worlds": len(worlds), "baseline": original, "candidate": result,
        "previously_matched_truths_lost": lost,
        "strict_gate_passed": good,
        "decision": "synthetic_gate_passed_not_production_qualified" if good
                    else "independent_synthetic_safety_rejection",
        "production_action": "none_P065_retained",
    }
    HOLDOUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "independent_holdout", "baseline": original,
                      "candidate": result, "lost": lost,
                      "decision": report["decision"]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("fit", "holdout"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1 or not torch.cuda.is_available():
        parser.error("Development laptop CUDA and positive worker count required")
    if args.phase == "fit":
        train_candidate(args.workers)
    else:
        holdout_candidate(args.workers)


if __name__ == "__main__":
    main()
