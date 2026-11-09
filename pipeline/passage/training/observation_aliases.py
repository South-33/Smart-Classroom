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
from pipeline.passage.training.geometry import (
    camera_geometry_variant, project_visible_body, recording_constrained_cameras,
)
from pipeline.passage.training.motion import articulated_actor_frame, style_for_actor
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
PROJECTION_TIMES_MS = (900.0, 1500.0, 2700.0)
PROJECTION_VIEWS = (
    ("nominal", 0.0, None, None),
    ("both_yaw_plus_15", 15.0, None, None),
    ("both_yaw_minus_15", -15.0, None, None),
    ("narrower_horizontal_fov", 0.0, 80.0, 70.0),
    ("level_pitch", 0.0, None, None),
)
# Fixed, distinct physical path/height/speed probes. Unlike the ordinary P034
# camera-seed controls, these vary the actual crossing and retreat geometry.
# Each variation is applied equally to the positive actor and both negative
# prefix/suffix actors *before* observations are independently constructed.
PROJECTION_PHYSICAL_VARIANTS = (
    (2.42, 1.52, 0.85),
    (2.50, 1.80, 1.35),
    (2.58, 1.65, 1.05),
    (2.66, 1.88, 0.95),
    (2.76, 1.75, 1.25),
    (2.84, 1.55, 1.45),
    (2.94, 1.90, 1.15),
    (3.01, 1.70, 0.75),
)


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


def paired_worlds(*, seed: int, count: int):
    """Generate independently constructed true/no-crossing physical worlds."""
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
        yield left, right


def paired_examples(*, seed: int, count: int):
    """Same camera stochastic seed; opposite physical continuity, no image/ID shortcut."""
    for left, right in paired_worlds(seed=seed, count=count):
        pos, neg = _example_for_item(left), _example_for_item(right)
        if len(pos.truth_events) != 1 or pos.truth_events[0].direction != "entry":
            raise AssertionError("P034 positive camera world lost its entry truth")
        if neg.truth_events:
            raise AssertionError("P034 no-crossing world generated crossing truth")
        yield pos, neg


def varied_projection_worlds(*, seed: int, count: int):
    """Paired *different* physical paths; invalid aliases must fail the gate."""
    if not 1 <= count <= len(PROJECTION_PHYSICAL_VARIANTS):
        raise ValueError('projection physical variations require count within 1..8')
    positive, negative = load_family_specs((POSITIVE, NEGATIVE))
    negative = deepcopy(negative)
    negative['case_id'] = positive['case_id']
    for index, (x, height, speed) in enumerate(PROJECTION_PHYSICAL_VARIANTS[:count]):
        left_spec, right_spec = deepcopy(positive), deepcopy(negative)
        for spec, actor_indices in ((left_spec, (0,)), (right_spec, (0, 2))):
            actors = spec['synthetic_family']['generator']['actors']
            for actor_index in actor_indices:
                actors[actor_index].update(x=x, height_m=height, speed_m_s=speed)
        split = f'physical-projection-variation-{seed}-{index}'
        left = next(generate_family(left_spec, count=1, split=split, base_seed=seed))
        right = next(generate_family(right_spec, count=1, split=split, base_seed=seed))
        yield left, right


def _physical_visible_counts(world, cameras, timestamp_ms: float) -> dict[str, int]:
    """Ideal projected *anonymous* body count, without synthetic detector dropout.

    This is a visibility upper bound, not an actual pixel detector: the current
    projector does not resolve all inter-person occlusion or measured optics.
    Never pass actor identity, crossing truth, or these ideal counts to P065.
    """
    styles = {
        actor.actor_id: style_for_actor(world_seed=world.seed, actor_id=actor.actor_id)
        for actor in world.actors
    }
    counts: dict[str, int] = {}
    for role, camera in cameras.items():
        visible = 0
        for actor in world.actors:
            body = articulated_actor_frame(actor, timestamp_ms=timestamp_ms, style=styles[actor.actor_id])
            if body is not None and project_visible_body(camera, body.surface_points, world.scene) is not None:
                visible += 1
        counts[role] = visible
    return counts


def audit_projected_visibility(*, seed: int, count: int, varied_physical: bool = False) -> dict:
    """Test whether the *physical* image might break the current input alias.

    The three timestamp probes and five camera hypotheses are fixed before
    opening independent seeds. Their projected-body counts are not classifier
    features, production measurements, or a claim of real camera calibration.
    """
    details = []
    population = (varied_projection_worlds(seed=seed, count=count) if varied_physical
                  else paired_worlds(seed=seed, count=count))
    for index, (left, right) in enumerate(population):
        assert left.world.scene == right.world.scene
        pos, neg = _example_for_item(left), _example_for_item(right)
        if (len(pos.truth_events) != 1 or pos.truth_events[0].direction != 'entry'
                or len(neg.truth_events) != 0
                or sum(_crosses_partition(actor) for actor in left.world.actors) != 1
                or any(_crosses_partition(actor) for actor in right.world.actors)):
            raise AssertionError(f'P034 physical crossing/no-crossing contract failed on pair {index}')
        if observation_digest(pos) != observation_digest(neg):
            raise AssertionError(f"P034 model-visible alias failed on pair {index}")
        nominal = recording_constrained_cameras(scene=left.world.scene)
        variants = {}
        for name, yaw, inside_fov, outside_fov in PROJECTION_VIEWS:
            cameras = {
                role: camera_geometry_variant(
                    camera,
                    yaw_offset_deg=yaw,
                    hfov_deg=(inside_fov if role == "inside" else outside_fov),
                    pitch_deg=0.0 if name == "level_pitch" else None,
                )
                for role, camera in nominal.items()
            }
            samples = []
            for at_ms in PROJECTION_TIMES_MS:
                true_counts = _physical_visible_counts(left.world, cameras, at_ms)
                no_cross_counts = _physical_visible_counts(right.world, cameras, at_ms)
                samples.append({
                    "at_ms": at_ms,
                    "true_entry": true_counts,
                    "no_crossing": no_cross_counts,
                    "distinct": true_counts != no_cross_counts,
                })
            variants[name] = {
                "distinct_sampled_timestamps": sum(item["distinct"] for item in samples),
                "samples": samples,
            }
        details.append({
            "pair_index": index,
            "physical_path_x_height_speed": (PROJECTION_PHYSICAL_VARIANTS[index]
                                             if varied_physical else None),
            "camera_variants": variants,
        })
    return {
        "kind": "p034_ideal_projected_anonymous_body_count_visibility_probe",
        "synthetic_only": True,
        "seed": seed,
        "pairs": count,
        "varied_physical_paths": varied_physical,
        "physical_variants": PROJECTION_PHYSICAL_VARIANTS[:count] if varied_physical else None,
        "times_ms": PROJECTION_TIMES_MS,
        "camera_variants": [name for name, *_ in PROJECTION_VIEWS],
        "visible_count_discriminable_pairs_per_variant": {
            name: sum(row["camera_variants"][name]["distinct_sampled_timestamps"] > 0
                      for row in details)
            for name, *_ in PROJECTION_VIEWS
        },
        "still_exactly_identical_p065_inputs": True,
        "interpretation": (
            "The active synthetic geometry projects more physical bodies than the detector/tracker "
            "inputs reveal. This is only a permissive image-information upper bound: actor bodies "
            "may occlude one another, synthetic optics are not calibrated, and raw pixels plus a "
            "real image detector have NOT been tested or trained."
        ),
        "real_world_frequency": "unmeasured",
        "production_action": "none_P065_retained",
        "rows": details,
    }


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
    parser.add_argument("--projected-counts-only", action="store_true",
                        help="Synthetic ideal-body visibility under five optics hypotheses; no model scoring")
    parser.add_argument("--vary-physical", action="store_true",
                        help="Preselected matched true/false path, height and speed variants (projection only)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refuse to overwrite a completed observability audit")
    if args.projected_counts_only and args.score_p065:
        parser.error("projected counts do not include model scoring")
    if args.vary_physical and not args.projected_counts_only:
        parser.error("vary-physical requires projected-counts-only")
    result = (audit_projected_visibility(seed=args.seed, count=args.pairs,
                                         varied_physical=args.vary_physical)
              if args.projected_counts_only else
              audit_pairs(seed=args.seed, count=args.pairs, checkpoint=args.score_p065))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "ideal_projection" if args.projected_counts_only else "observability",
                      "pairs": result["pairs"],
                      "identical": result.get("still_exactly_identical_p065_inputs",
                                              result.get("all_model_and_settlement_inputs_identical")),
                      "visible_count_discriminable_pairs": result.get("visible_count_discriminable_pairs_per_variant"),
                      "replay": result.get("model_replay"), "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
