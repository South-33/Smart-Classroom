"""Prove whether physically different crossings are observable to Passage.

This is a synthetic-only information test, not a model proposal. It aligns two
independently constructed physical worlds to one procedural camera seed, then
compares the *actual runtime-shaped observations* (not actors or truth labels).
An exact collision with conflicting physical truths cannot be solved by any
model that receives only those observations, regardless of training budget.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import torch

from pipeline.passage.scene_crossing import load_scene_crossing_checkpoint
from pipeline.passage.training.failure_reconstruction import generate_family, load_family_specs
from pipeline.passage.training.scene_crossing import (
    _batched_logits_for_examples, _events_for_logits, _example_for_item,
)
from pipeline.passage.training.train import DEFAULT_EVENT_ASSOCIATION_MS, _match_events_to_truth
from pipeline.passage.training.worlds import actor_state


ROOT = Path("pipeline/passage")
POSITIVE = ROOT / "training/reconstructions/p034_short_gap_entry_positive_control.json"
NEGATIVE = ROOT / "training/reconstructions/p034_short_gap_entry_observation_matched_negative.json"
SOURCE = ROOT / "scene_crossing_p065_frozen_direction_heads.pt"
TENSORS = ("timestamps_ms", "people", "people_mask", "camera_meta", "lifecycle_events")


def _fingerprint_tensor(hasher, value: torch.Tensor) -> None:
    array = value.detach().cpu().contiguous().numpy()
    hasher.update(str((str(array.dtype), array.shape)).encode("ascii"))
    hasher.update(array.tobytes())


def observation_digest(example) -> str:
    """Hash all model-visible frames plus tracker endpoint support, not truth."""
    digest = sha256()
    for name in TENSORS:
        digest.update(name.encode("ascii"))
        _fingerprint_tensor(digest, getattr(example, name))
    endpoints = [[asdict(edge) for edge in edges] for edges in example.endpoint_edges]
    digest.update(json.dumps(endpoints, sort_keys=True, separators=(",", ":")).encode())
    return digest.hexdigest()


def _crosses_partition(actor) -> bool:
    ys = [
        actor_state(actor, actor.start_ms + (actor.end_ms - actor.start_ms) * i / 256)[0][1]
        for i in range(257)
    ]
    return min(ys) < 0.0 < max(ys)


def paired_examples(*, seed: int, count: int):
    """Same camera stochastic seed; opposite physical continuity, no image/ID shortcut."""
    if count < 1:
        raise ValueError("count must be positive")
    positive, negative = load_family_specs((POSITIVE, NEGATIVE))
    negative = deepcopy(negative)
    # This only aligns the procedural random seed and camera world-ID. It does
    # not copy boxes, labels, tracklets, actors, or observations between worlds.
    negative["case_id"] = positive["case_id"]
    split = f"physical-observability-p034-{seed}"
    positives = generate_family(positive, count=count, split=split, base_seed=seed)
    negatives = generate_family(negative, count=count, split=split, base_seed=seed)
    for left, right in zip(positives, negatives, strict=True):
        if len(left.world.actors) != 2 or len(right.world.actors) != 3:
            raise AssertionError("P034 physical counterfactual no longer has independent actors")
        if sum(_crosses_partition(actor) for actor in left.world.actors) != 1:
            raise AssertionError("P034 positive control must have exactly one physical transfer")
        if any(_crosses_partition(actor) for actor in right.world.actors):
            raise AssertionError("P034 negative control crossed the physical partition")
        pos, neg = _example_for_item(left), _example_for_item(right)
        if len(pos.truth_events) != 1 or pos.truth_events[0].direction != "entry":
            raise AssertionError("P034 positive camera world lost its entry truth")
        if neg.truth_events:
            raise AssertionError("P034 no-crossing world generated crossing truth")
        yield pos, neg


def audit_pairs(*, seed: int, count: int, checkpoint: bool) -> dict:
    pairs = list(paired_examples(seed=seed, count=count))
    matches = []
    for index, (pos, neg) in enumerate(pairs):
        equal = {name: torch.equal(getattr(pos, name), getattr(neg, name))
                 for name in TENSORS}
        endpoints_equal = pos.endpoint_edges == neg.endpoint_edges
        pos_sha = observation_digest(pos)
        neg_sha = observation_digest(neg)
        if not all(equal.values()) or not endpoints_equal or pos_sha != neg_sha:
            raise AssertionError(f"Physically matched P034 observations diverged at pair {index}")
        matches.append({
            "pair_index": index,
            "positive_truths": len(pos.truth_events),
            "negative_truths": len(neg.truth_events),
            "frames": len(pos.timestamps_ms),
            "identical_tensors": equal,
            "identical_endpoint_lifecycles": endpoints_equal,
            "model_observation_sha256": pos_sha,
        })

    model_replay = None
    if checkpoint:
        if not torch.cuda.is_available():
            raise RuntimeError("P065 optional replay requires development laptop CUDA")
        model, metadata, checkpoint_sha = load_scene_crossing_checkpoint(SOURCE)
        model = model.cuda().eval()
        control = tuple(tuple(float(value) for value in row)
                        for row in metadata["thresholds"])
        prominence = float(metadata["architecture"]["peak_prominence"])
        # Once the complete model/settlement inputs collide, one forward pass
        # is sufficient. The two physical labels differ, never the prediction.
        examples = [pos for pos, _neg in pairs]
        logits = _batched_logits_for_examples(
            model, examples, batch_size=24, device=torch.device("cuda"),
        )
        emitted = 0
        pair_entry_predictions = 0
        positive_true_matches = 0
        negative_false_events = 0
        for (pos, neg), row in zip(pairs, logits, strict=True):
            events = _events_for_logits(
                pos, row, thresholds=control, peak_prominence=prominence,
            )
            _pairs, _matched_events, matched_truth = _match_events_to_truth(
                events, pos.truth_events,
                event_association_ms=DEFAULT_EVENT_ASSOCIATION_MS,
            )
            emitted += len(events)
            pair_entry_predictions += any(event.direction == "entry" for event in events)
            positive_true_matches += len(matched_truth)
            negative_false_events += len(events)
        model_replay = {
            "p065_sha256": checkpoint_sha,
            "identical_prediction_under_both_physical_truths": True,
            "worlds_per_arm": count,
            "positive_truths": count,
            "negative_truths": 0,
            "emitted_events_per_arm": emitted,
            "positive_true_matches": positive_true_matches,
            "negative_false_events": negative_false_events,
            "worlds_with_entry_prediction_per_arm": pair_entry_predictions,
            "note": "This is an adversarial 50/50 synthetic pair population, not real-school accuracy.",
        }

    return {
        "kind": "physically_valid_exactly_observation_equivalent_p034_counterfactuals",
        "synthetic_only": True,
        "seed": seed,
        "pairs": count,
        "positive_spec_sha256": sha256(POSITIVE.read_bytes()).hexdigest(),
        "negative_spec_sha256": sha256(NEGATIVE.read_bytes()).hexdigest(),
        "all_model_and_settlement_inputs_identical": True,
        "physically_different_truth": "one actual entry versus no crossing",
        "model_replay": model_replay,
        "rows": matches,
        "conclusion": (
            "These counterfactuals require an additional physical observation to be "
            "distinguished. No classifier on identical input tensors can both "
            "count the true entry and reject its no-crossing counterpart."
        ),
        "real_world_frequency": "unmeasured; no inference about school incidence",
        "production_action": "none_P065_retained",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026111285)
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--score-p065", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refuse to overwrite a completed observability audit")
    result = audit_pairs(seed=args.seed, count=args.pairs, checkpoint=args.score_p065)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "observability", "pairs": result["pairs"],
                      "identical": result["all_model_and_settlement_inputs_identical"],
                      "replay": result["model_replay"], "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
