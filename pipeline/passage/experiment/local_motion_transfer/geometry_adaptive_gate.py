"""Unopened, physically verified camera-geometry gate for a frozen successor.

Compare the geometry-inclusive synthetic head to the original spatial head on
the exact same new paired RGB, preserving every no-crossing/control event.
The heldout physical source is prohibited from training and threshold choice.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.experiment.local_motion_transfer import (
    fine_motion_gate, fine_motion_head, fine_settlement,
    geometry_adaptive_fit, motion_tape,
)
from pipeline.passage.training.actor_masks import validate_visible_actor_masks


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
MODEL_DIR = Path(__file__).resolve().parent
PRIOR_PLAN = RECEIPTS / "spatial-resolution-independent-plan-20261110.json"


def load_new_models(future_plan: Path, device: torch.device):
    stem = MODEL_DIR / "geometry-adaptive-v1"
    meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    if (meta.get("kind") != "frozen_synthetic_geometry_adaptive_flow_heads_v1"
        or meta.get("fit_code_sha256") != motion_tape.digest(Path(geometry_adaptive_fit.__file__))
        or meta.get("future_plan_sha256") != motion_tape.digest(future_plan)
        or meta.get("development_passed") is not True
        or meta.get("future_source_opened") is not False
        or meta.get("selected_thresholds") != {"entry": .95, "exit": .95}
        or meta.get("refractory_ms") != 400.):
        raise ValueError("geometry candidate must be source-blind and frozen before independent gate")
    models = {}
    for direction in ("entry", "exit"):
        path = stem.with_name(f"{stem.name}-{direction}.pt")
        if motion_tape.digest(path) != meta["candidate_model_sha256s"][direction]:
            raise AssertionError(f"geometry model weights changed: {direction}")
        model = fine_motion_head.FineMotionNet().to(device)
        model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
        models[direction] = model.eval()
    return models, meta


def score(plan_path: Path, source_path: Path, coarse_dir: Path,
          fine_dir: Path, output: Path):
    if output.exists():
        raise FileExistsError("independent physical gate is immutable")
    plan = json.loads(plan_path.read_bytes())
    source = json.loads(source_path.read_bytes())
    if (plan.get("kind") != "independent_geometry_occlusion_physical_plan_v1"
        or plan.get("predeclared_gate") != {"min_tp": 8, "max_fp": 0}
        or plan.get("model_or_decoder_selection_allowed") is not False
        or plan.get("total_physical_crossings") != 10
        or plan.get("thresholds") != {"entry": .95, "exit": .95}
        or plan.get("refractory_ms") != 400.
        or len(plan.get("cases", [])) != 4
        or source.get("kind") != "synthetic_doorway_flow_source_freeze_v1"
        or source.get("source_render_plan_sha256") != motion_tape.digest(plan_path)):
        raise ValueError("source not bound to the original independently committed gate")
    groups = {g["name"]: g for g in source["groups"]}
    cases = {case["name"]: case for case in plan["cases"]}
    if len(groups) != 4 or set(groups) != set(cases):
        raise ValueError("all four unseen physical source groups required")
    expected = {(name, arm) for name in cases for arm in ("positive", "control")}
    if any(g["split"] != "holdout" for g in source["groups"]):
        raise ValueError("independent source may not be training input")
    mask_checks = {}
    truth_count = 0
    for group in source["groups"]:
        case = cases[group["name"]]
        for arm in ("positive", "control"):
            bound = group["arms"][arm]
            truth = bound["truth_events"]
            truth_count += len(truth)
            required = case["positive_directions"] if arm == "positive" else case["control_directions"]
            if sorted(row["direction"] for row in truth) != sorted(required):
                raise AssertionError("physical actor-time truth differs from frozen plan")
            folder = motion_tape.RENDERS / bound["scene"]
            manifest_path = folder / "render-manifest.json"
            if motion_tape.digest(manifest_path) != bound["manifest_sha256"]:
                raise AssertionError("source renderer manifest drift")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            mask_result = validate_visible_actor_masks(folder, manifest)
            actor_indices = {a["actor_id"]: i for i, a in enumerate(manifest["actors"])}
            visibility = []
            for row in truth:
                frame = round(float(row["timestamp_ms"]) * bound["fps"]/1000.)
                seen = {
                    role: sum(b["role"] == role
                              and b["actor_index"] == actor_indices[row["actor_id"]]
                              and abs(b["source_frame"]-frame) <= round(bound["fps"])
                              for b in mask_result["visible_boxes"])
                    for role in ("outside", "inside")
                }
                visibility.append(dict(direction=row["direction"],
                                       physical_ms=row["timestamp_ms"],
                                       per_camera_visible_frames=seen))
            mask_checks[f"{group['name']}/{arm}"] = dict(
                decoded_masks_sha256=mask_result["decoded_visible_mask_sha256"],
                event_visibility=visibility)
    if truth_count != 10:
        raise ValueError("all 10 physical actor-time crossings must be present")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    new, meta = load_new_models(plan_path, device)
    old_bound = fine_motion_gate._load_frozen(
        MODEL_DIR / "fine-spatial-v1", PRIOR_PLAN, device)
    old = {d: row["model"] for d, row in old_bound.items()}
    scenes = fine_motion_head.read_fine_scenes(source_path, coarse_dir, fine_dir)
    if len(scenes) != 8 or {(s.family, s.arm) for s in scenes} != expected:
        raise ValueError("incomplete hash-bound 12x16 model input")
    coarse_manifest = coarse_dir / "manifest.json"
    fine_manifest = fine_dir / "manifest.json"
    if (json.loads(coarse_manifest.read_text(encoding="utf-8")).get("source_sha256")
            != motion_tape.digest(source_path)
        or json.loads(fine_manifest.read_text(encoding="utf-8")).get(
            "original_tape_manifest_sha256") != motion_tape.digest(coarse_manifest)):
        raise ValueError("flow regrid is not bound to source and original features")
    rows = []
    for scene in scenes:
        outcomes = {}
        for name, models in (("adapted", new), ("prior", old)):
            scores = {d: fine_motion_head.predict(model, scene, device)
                      for d, model in models.items()}
            events = fine_settlement.settle_both(
                scene.times, scores["entry"], scores["exit"], scene.fps,
                entry_threshold=.95, exit_threshold=.95)
            outcomes[name] = dict(events=events,
                                  credit=credit_events(events, scene.truth),
                                  max_scores={d: round(float(v.max()), 6)
                                              for d, v in scores.items()})
        rows.append(dict(family=scene.family, arm=scene.arm,
                         physical_truth=scene.truth, **outcomes))
        print(f"{scene.family}/{scene.arm} adapted="
              f"{outcomes['adapted']['credit']['tp']}/"
              f"{outcomes['adapted']['credit']['fp']}/"
              f"{outcomes['adapted']['credit']['fn']} prior="
              f"{outcomes['prior']['credit']['tp']}/"
              f"{outcomes['prior']['credit']['fp']}/"
              f"{outcomes['prior']['credit']['fn']}", flush=True)
    totals = {name: {metric: sum(r[name]["credit"][metric] for r in rows)
                     for metric in ("tp", "fp", "fn")}
              for name in ("adapted", "prior")}
    result = dict(kind="geometry_adaptive_independent_physical_transfer_gate_v1",
                  plan_sha256=motion_tape.digest(plan_path),
                  source_sha256=motion_tape.digest(source_path),
                  coarse_manifest_sha256=motion_tape.digest(coarse_manifest),
                  fine_manifest_sha256=motion_tape.digest(fine_manifest),
                  scorer_sha256=motion_tape.digest(Path(__file__)),
                  adaptive_metadata_sha256=motion_tape.digest(
                      MODEL_DIR / "geometry-adaptive-v1.json"),
                  adaptive_weights_sha256s=meta["candidate_model_sha256s"],
                  prior_weights_sha256s={d: old_bound[d]["model_sha256"] for d in old},
                  thresholds={"entry": .95, "exit": .95}, refractory_ms=400.,
                  scene_count=len(rows), physical_crossings=truth_count,
                  mask_integrity=mask_checks, totals=totals,
                  predeclared_gate=plan["predeclared_gate"],
                  gate_passed=(totals["adapted"]["tp"] >= 8
                               and totals["adapted"]["fp"] == 0),
                  future_source_consumed=True,
                  real_school_accuracy_claim_allowed=False,
                  production_action="none_keep_P065", rows=rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n",
                      encoding="utf-8", newline="\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "source", "coarse-tape", "fine-tape", "result"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    report = score(args.plan, args.source, args.coarse_tape, args.fine_tape,
                   args.result)
    print("independent synthetic physical gate:", report["totals"],
          "passed:", report["gate_passed"])


if __name__ == "__main__":
    main()
