"""Score frozen spatial heads on precommitted shifted-camera physical RGB.

No fitting or post-hoc decoder selection. All positive/control arms must be
present, their pixel-feature provenance verified, and physical actor-time
credit recomputed before reporting the predeclared synthetic preservation gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pipeline.passage.benchmark.synthetic_actor_credit import credit_events
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.experiment.local_motion_transfer import (
    fine_motion_gate, fine_motion_head, fine_settlement, motion_tape,
    temporal_net, two_way_crowd_gate, two_way_gate,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
MODEL_DIR = Path(fine_motion_head.__file__).parent
MODEL_PLAN = RECEIPTS / "spatial-resolution-independent-plan-20261110.json"
BASELINE_PLAN = RECEIPTS / "local-motion-two-way-successor-plan-20261110.json"


def score(plan_path: Path, source_path: Path, coarse_dir: Path,
          fine_dir: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError("independent event result cannot be overwritten")
    raw_plan = plan_path.read_bytes()
    plan = json.loads(raw_plan)
    source = json.loads(source_path.read_bytes())
    if (plan.get("kind") != "independent_geometry_occlusion_physical_plan_v1"
        or len(plan.get("cases", [])) != 4
        or plan.get("total_physical_crossings") != 10
        or plan.get("predeclared_gate") != {"min_tp": 8, "max_fp": 0}
        or plan.get("thresholds") != {"entry": .95, "exit": .95}
        or plan.get("two_active_ticks") is not True
        or plan.get("refractory_ms") != 400
        or plan.get("model_or_decoder_selection_allowed") is not False
        or source.get("kind") != "synthetic_doorway_flow_source_freeze_v1"
        or source.get("source_render_plan_sha256") != motion_tape.digest(plan_path)):
        raise ValueError("uncommitted physical source or candidate policy")
    cases = {c["name"]: c for c in plan["cases"]}
    groups = {g["name"]: g for g in source["groups"]}
    if len(groups) != 4 or set(groups) != set(cases):
        raise ValueError("source must contain exactly the frozen four families")
    expected = {(name, arm) for name in cases for arm in ("positive", "control")}
    truths = {(g["name"], arm): g["arms"][arm]["truth_events"]
              for g in source["groups"] for arm in ("positive", "control")}
    if (set(truths) != expected
        or any(g["split"] != "holdout" for g in source["groups"])
        or any(sorted(t["direction"] for t in truths[name, arm]) !=
               sorted(cases[name]["positive_directions"] if arm == "positive"
                      else cases[name]["control_directions"])
               for name, arm in expected)
        or sum(len(rows) for rows in truths.values()) != 10):
        raise ValueError("complete physically verified positive and control truth required")
    coarse_manifest_path = coarse_dir / "manifest.json"
    fine_manifest_path = fine_dir / "manifest.json"
    coarse_meta = json.loads(coarse_manifest_path.read_text(encoding="utf-8"))
    fine_meta = json.loads(fine_manifest_path.read_text(encoding="utf-8"))
    if (coarse_meta.get("source_sha256") != motion_tape.digest(source_path)
        or fine_meta.get("source_sha256") != coarse_meta["source_sha256"]
        or fine_meta.get("original_tape_manifest_sha256") != motion_tape.digest(coarse_manifest_path)):
        raise AssertionError("flow input is not bound to sealed source RGB")
    records = {(r["family"], r["arm"]): r for r in coarse_meta["records"]}
    if len(records) != len(coarse_meta["records"]) or set(records) != expected:
        raise ValueError("incomplete baseline flow tape")
    fine_scenes = fine_motion_head.read_fine_scenes(source_path, coarse_dir, fine_dir)
    if len(fine_scenes) != len(expected):
        raise ValueError("missing fine spatial flow source")

    # Offline renderer-owned masks are only for source integrity and
    # explaining optical visibility. The model never receives these masks.
    visibility = {}
    for group in source["groups"]:
        for arm in ("positive", "control"):
            bound = group["arms"][arm]
            folder = motion_tape.RENDERS / bound["scene"]
            manifest_file = folder / "render-manifest.json"
            if motion_tape.digest(manifest_file) != bound["manifest_sha256"]:
                raise AssertionError(f"renderer manifest changed: {bound['scene']}")
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            masks = validate_visible_actor_masks(folder, manifest)
            actor_indices = {a["actor_id"]: i for i, a in enumerate(manifest["actors"])}
            observations = []
            for truth in bound["truth_events"]:
                actor = truth["actor_id"]
                if actor not in actor_indices:
                    raise ValueError("truth actor missing from renderer-owned visible masks")
                frame = round(float(truth["timestamp_ms"]) * float(bound["fps"]) / 1000.)
                observations.append(dict(
                    direction=truth["direction"], physical_event_ms=truth["timestamp_ms"],
                    visible_source_frames_within_1s={
                        role: sum(row["role"] == role
                                  and row["actor_index"] == actor_indices[actor]
                                  and abs(row["source_frame"] - frame) <= round(bound["fps"])
                                  for row in masks["visible_boxes"])
                        for role in ("outside", "inside")
                    },
                ))
            visibility[f"{group['name']}/{arm}"] = dict(
                validated_visible_actor_camera_frames=masks["visible_actor_camera_frames"],
                clipped_visible_instances=masks["edge_clipped_visible_instances"],
                event_visibility=observations)

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spatial = fine_motion_gate._load_frozen(MODEL_DIR / "fine-spatial-v1",
                                           MODEL_PLAN, device)
    baseline = two_way_crowd_gate._load_frozen_models(
        MODEL_DIR / "crowd-refit-v1", BASELINE_PLAN, device)
    if {d: m["threshold"] for d, m in spatial.items()} != plan["thresholds"]:
        raise ValueError("frozen spatial confidence gate differs from precommitment")
    rows = []
    for scene in fine_scenes:
        key = scene.family, scene.arm
        record = records[key]
        path = coarse_dir / record["file"]
        if motion_tape.digest(path) != record["sha256"]:
            raise AssertionError(f"baseline flow cache mutated: {key}")
        with np.load(path, allow_pickle=False) as archive:
            old_flow = archive["flow"]
        old_windows, old_times, _ = temporal_net.make_windows(
            old_flow, scene.fps, scene.truth)
        if not np.array_equal(scene.times, old_times):
            raise AssertionError("different frame clocks across spatial and baseline inputs")
        predictions = {}
        for kind, models, windows in (
            ("spatial", spatial, scene.window),
            ("baseline", baseline, old_windows),
        ):
            if kind == "spatial":
                scores = {d: fine_motion_head.predict(m["model"], scene, device)
                          for d, m in models.items()}
                events = fine_settlement.settle_both(
                    scene.times, scores["entry"], scores["exit"], scene.fps,
                    entry_threshold=.95, exit_threshold=.95)
            else:
                old_scene = fine_motion_head.FineScene(
                    scene.family, scene.arm, scene.source_sha256, scene.fps,
                    scene.truth, windows, old_times, scene.targets)
                scores = {d: fine_motion_head.predict(m["model"], old_scene, device)
                          for d, m in models.items()}
                events = two_way_gate.settled_two_way_events(
                    scene.times, scores["entry"], scores["exit"], scene.fps,
                    entry_threshold=models["entry"]["threshold"],
                    exit_threshold=models["exit"]["threshold"])
            predictions[kind] = dict(
                events=events,
                credit=credit_events(events, scene.truth),
                max_scores={d: round(float(s.max()), 6) for d, s in scores.items()})
        rows.append(dict(family=scene.family, arm=scene.arm,
                         physical_truth=scene.truth, **predictions))
        print(f"{scene.family}/{scene.arm}: "
              f"spatial {predictions['spatial']['credit']['tp']}/"
              f"{predictions['spatial']['credit']['fp']}/"
              f"{predictions['spatial']['credit']['fn']} baseline "
              f"{predictions['baseline']['credit']['tp']}/"
              f"{predictions['baseline']['credit']['fp']}/"
              f"{predictions['baseline']['credit']['fn']}", flush=True)
    totals = {
        kind: {metric: sum(row[kind]["credit"][metric] for row in rows)
               for metric in ("tp", "fp", "fn")}
        for kind in ("spatial", "baseline")
    }
    gate = plan["predeclared_gate"]
    result = dict(kind="independent_geometry_occlusion_spatial_physical_gate_v1",
                  physical_plan_sha256=motion_tape.digest(plan_path),
                  physical_source_sha256=motion_tape.digest(source_path),
                  old_flow_manifest_sha256=motion_tape.digest(coarse_manifest_path),
                  fine_flow_manifest_sha256=motion_tape.digest(fine_manifest_path),
                  scorer_code_sha256=motion_tape.digest(Path(__file__)),
                  spatial_models={d: m["model_sha256"] for d, m in spatial.items()},
                  baseline_models={d: m["model_sha256"] for d, m in baseline.items()},
                  spatial_thresholds=plan["thresholds"],
                  baseline_thresholds={d: m["threshold"] for d, m in baseline.items()},
                  spatial_refractory_ms=400.,
                  totals=totals, predeclared_gate=gate,
                  gate_passed=(totals["spatial"]["tp"] >= gate["min_tp"]
                               and totals["spatial"]["fp"] <= gate["max_fp"]),
                  physical_truth_count=10, scene_count=len(rows),
                  renderer_visible_mask_integrity=visibility,
                  training_or_selection_allowed=False,
                  real_school_accuracy_claim_allowed=False,
                  production_action="none_keep_P065", rows=rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n",
                      encoding="utf-8", newline="\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "source", "coarse-tape", "fine-tape", "result"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    args = parser.parse_args()
    result = score(args.plan, args.source, args.coarse_tape, args.fine_tape,
                   args.result)
    print(f"source-bound independent synthetic decision: {result['totals']}; "
          f"gate passed={result['gate_passed']}")


if __name__ == "__main__":
    main()
