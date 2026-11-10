"""Independent unseen 15-transfer synthetic geometry gate for frozen edge head.

The evaluation source is bound to the six-family physical plan committed
before fitting. Score full positive/control clips with fixed 0.95 thresholds
and 400 ms refractory. Never tune on this source or deploy from this result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import (
    edge_camera_fit, fine_motion_head as fine, fine_settlement,
    geometry_adaptive_gate as prior_gate, motion_tape,
)
from pipeline.passage.training.actor_masks import validate_visible_actor_masks


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
MODELS = Path(__file__).resolve().parent


def _frozen_candidate(plan_path: Path, device: torch.device):
    meta_path = MODELS / "edge-camera-v1.json"
    meta = json.loads(meta_path.read_bytes())
    if (meta.get("kind") != "frozen_synthetic_camera_edge_flow_heads_v1"
        or meta.get("fit_code_sha256") != motion_tape.digest(Path(edge_camera_fit.__file__))
        or meta.get("future_plan_sha256") != motion_tape.digest(plan_path)
        or meta.get("source_plan_sha256") != motion_tape.digest(edge_camera_fit.TRAIN_PLAN)
        or meta.get("development_passed") is not True
        or meta.get("future_source_opened") is not False
        or meta.get("real_training_examples") != 0
        or meta.get("thresholds") != {"entry": .95, "exit": .95}
        or meta.get("refractory_ms") != 400.):
        raise ValueError("model was not frozen before independent physical source")
    models = {}
    for direction in ("entry", "exit"):
        path = MODELS / f"edge-camera-v1-{direction}.pt"
        if motion_tape.digest(path) != meta["new_weights_sha256s"][direction]:
            raise AssertionError(f"changed independent {direction} weights")
        net = fine.FineMotionNet().to(device)
        net.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        models[direction] = net.eval()
    return models, meta, motion_tape.digest(meta_path)


def score(plan_path: Path, source_path: Path, coarse_dir: Path,
          fine_dir: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError("independent synthetic physical gate is immutable")
    plan = json.loads(plan_path.read_bytes())
    source = json.loads(source_path.read_bytes())
    if (plan.get("kind") != "independent_geometry_occlusion_physical_plan_v1"
        or len(plan.get("cases", [])) != 6
        or plan.get("total_physical_crossings") != 15
        or plan.get("predeclared_gate") != {"min_tp": 14, "max_fp": 0}
        or plan.get("model_or_decoder_selection_allowed") is not False
        or plan.get("thresholds") != {"entry": .95, "exit": .95}
        or plan.get("refractory_ms") != 400.
        or plan.get("two_active_ticks") is not True
        or source.get("kind") != "synthetic_doorway_flow_source_freeze_v1"
        or source.get("source_render_plan_sha256") != motion_tape.digest(plan_path)):
        raise ValueError("independent source differs from precommitted physical plan")
    cases = {case["name"]: case for case in plan["cases"]}
    groups = {group["name"]: group for group in source["groups"]}
    if len(cases) != 6 or len(groups) != 6 or set(cases) != set(groups):
        raise ValueError("all six unseen source families required")
    expected = {(name, arm) for name in cases for arm in ("positive", "control")}
    visible = {}
    physical_count = 0
    for group in source["groups"]:
        if group["split"] != "holdout":
            raise ValueError("source was not reserved for independent scoring")
        for arm in ("positive", "control"):
            bound = group["arms"][arm]
            truth = bound["truth_events"]
            physical_count += len(truth)
            case = cases[group["name"]]
            required = case["positive_directions"] if arm == "positive" else case["control_directions"]
            if sorted(event["direction"] for event in truth) != sorted(required):
                raise ValueError("source physical truth differs from frozen plan")
            folder = motion_tape.RENDERS / bound["scene"]
            manifest_file = folder / "render-manifest.json"
            if motion_tape.digest(manifest_file) != bound["manifest_sha256"]:
                raise AssertionError("source render changed after freeze")
            manifest = json.loads(manifest_file.read_bytes())
            masks = validate_visible_actor_masks(folder, manifest)
            actors = {row["actor_id"]: i for i, row in enumerate(manifest["actors"])}
            observations = []
            for event in truth:
                index = actors[event["actor_id"]]
                frame = round(float(event["timestamp_ms"]) * float(bound["fps"]) / 1000.)
                seen = {role: sum(
                    box["role"] == role and box["actor_index"] == index
                    and abs(box["source_frame"] - frame) <= round(bound["fps"])
                    for box in masks["visible_boxes"])
                    for role in ("inside", "outside")}
                observations.append(dict(direction=event["direction"],
                                         physical_time_ms=event["timestamp_ms"],
                                         visible_frame_counts=seen))
            visible[f"{group['name']}/{arm}"] = observations
    if physical_count != 15:
        raise ValueError("all fifteen physical crossings required")
    coarse_meta = coarse_dir / "manifest.json"
    fine_meta = fine_dir / "manifest.json"
    c = json.loads(coarse_meta.read_bytes())
    f = json.loads(fine_meta.read_bytes())
    if (c.get("source_sha256") != motion_tape.digest(source_path)
        or f.get("source_sha256") != c["source_sha256"]
        or f.get("original_tape_manifest_sha256") != motion_tape.digest(coarse_meta)):
        raise ValueError("physical RGB and feature caches are not source bound")
    scenes = fine.read_fine_scenes(source_path, coarse_dir, fine_dir)
    if len(scenes) != 12 or {(scene.family, scene.arm) for scene in scenes} != expected:
        raise ValueError("incomplete paired physical event evidence")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    new, meta, metadata_sha256 = _frozen_candidate(plan_path, device)
    old, old_meta = prior_gate.load_new_models(
        RECEIPTS / "geometry-adaptive-successor-plan-20261110.json", device)
    if meta["previous_weights_sha256s"] != old_meta["candidate_model_sha256s"]:
        raise AssertionError("prior comparison weights not identical to fitting parent")
    rows = []
    for scene in scenes:
        outcomes = {}
        for label, models in (("edge", new), ("previous", old)):
            scores = {direction: fine.predict(model, scene, device)
                      for direction, model in models.items()}
            events = fine_settlement.settle_both(
                scene.times, scores["entry"], scores["exit"], scene.fps,
                entry_threshold=.95, exit_threshold=.95)
            outcomes[label] = dict(
                events=events, credit=credit_events(events, scene.truth),
                max_scores={d: round(float(a.max()), 6) for d, a in scores.items()})
        rows.append(dict(family=scene.family, arm=scene.arm,
                         physical_truth=scene.truth, **outcomes))
        print(f"{scene.family}/{scene.arm}: new="
              f"{outcomes['edge']['credit']['tp']}/"
              f"{outcomes['edge']['credit']['fp']}/"
              f"{outcomes['edge']['credit']['fn']} previous="
              f"{outcomes['previous']['credit']['tp']}/"
              f"{outcomes['previous']['credit']['fp']}/"
              f"{outcomes['previous']['credit']['fn']}", flush=True)
    totals = {label: {key: sum(row[label]["credit"][key] for row in rows)
                      for key in ("tp", "fp", "fn")}
              for label in ("edge", "previous")}
    threshold = plan["predeclared_gate"]
    result = dict(
        kind="independent_synthetic_camera_edge_physical_event_gate_v1",
        plan_sha256=motion_tape.digest(plan_path),
        source_sha256=motion_tape.digest(source_path),
        coarse_manifest_sha256=motion_tape.digest(coarse_meta),
        fine_manifest_sha256=motion_tape.digest(fine_meta),
        scorer_sha256=motion_tape.digest(Path(__file__)),
        candidate_metadata_sha256=metadata_sha256,
        candidate_weight_sha256s=meta["new_weights_sha256s"],
        previous_weight_sha256s=old_meta["candidate_model_sha256s"],
        confidence_thresholds={"entry": .95, "exit": .95},
        refractory_ms=400., physical_count=physical_count,
        scene_count=len(rows), visible_actor_windows=visible,
        predeclared_gate=threshold, totals=totals,
        gate_passed=(totals["edge"]["tp"] >= threshold["min_tp"]
                     and totals["edge"]["fp"] <= threshold["max_fp"]),
        source_consumed_after_scoring=True, real_precision_recall_claim_allowed=False,
        production_action="none_keep_P065", rows=rows,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n",
                      encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "source", "coarse-tape", "fine-tape", "result"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    report = score(args.plan, args.source, args.coarse_tape, args.fine_tape, args.result)
    print("independent camera-edge gate:", report["totals"],
          "passed:", report["gate_passed"])
