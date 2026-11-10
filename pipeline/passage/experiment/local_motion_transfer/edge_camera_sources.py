"""Synthetic-only left-edge camera geometry training inputs.

The existing synthetic world owns crossing truth. This renderer changes only
camera pose/FOV and uses the same actor and source-only mask contracts as
other geometry research. These scenes are *training*, not a heldout gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.passage.experiment.doorway_flow.render_aliases import _manifest_crossings
from pipeline.passage.experiment.local_motion_transfer import (
    geometry_occlusion_sources as geometry, stress_sources,
)
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.rendered_observation import (
    _run_blender, build_owned_world_render_spec, discover_blender,
    rendered_frame_set_sha256, slice_owned_world_render_spec,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
RENDERS = geometry.RENDERS
CASES = (
    (2026119101, "entry", "entry", 620., "second_retreat", 2.72, 2.92,
     -38., -8., 130., 92.),
    (2026119103, "exit", "entry", -220., "both_retreat", 3.08, 2.61,
     -46., 6., 142., 94.),
    (2026119105, "entry", "exit", 730., "second_retreat", 2.57, 3.03,
     -32., -10., 118., 90.),
    (2026119107, "exit", "exit", 550., "both_retreat", 3.16, 2.78,
     -43., 8., 138., 100.),
)


def freeze(plan_path: Path) -> dict:
    if plan_path.exists():
        raise FileExistsError("source plan was already frozen")
    cases = []
    for seed, first, second, delta, control, x1, x2, yi, yo, fi, fo in CASES:
        case = dict(name=f"edge-camera-{seed}", seed=seed, split="train",
                    first_direction=first, second_direction=second,
                    delta_ms=delta, control=control, first_x=x1, second_x=x2,
                    inside_yaw_deg=yi, outside_yaw_deg=yo,
                    inside_hfov_deg=fi, outside_hfov_deg=fo,
                    start_world_ms=0., end_world_ms=8400.,
                    positive_directions=[first, second],
                    control_directions=[] if control == "both_retreat" else [first])
        for arm, actors in geometry.actors_for(case).items():
            physical = sorted(direction for direction, _ in stress_sources._crossings(actors))
            expected = sorted(case["positive_directions"] if arm == "positive"
                              else case["control_directions"])
            if physical != expected:
                raise AssertionError(f"bad source-only transfer count: {case['name']}/{arm}")
        cases.append(case)
    assert sum(2 + len(c["control_directions"]) for c in cases) == 10
    dependencies = {
        name: geometry.digest(ROOT / name) for name in (
            "pipeline/passage/experiment/local_motion_transfer/edge_camera_sources.py",
            "pipeline/passage/experiment/local_motion_transfer/geometry_occlusion_sources.py",
            "pipeline/passage/experiment/local_motion_transfer/quiet_burst_sources.py",
            "pipeline/passage/experiment/local_motion_transfer/stress_sources.py",
            "pipeline/passage/training/rendered_observation.py",
            "pipeline/passage/training/rendered_observation_blender.py",
        )
    }
    plan = dict(kind="synthetic_camera_edge_training_plan_v1",
                purpose="Synthetic-only camera pose and near-field movement variation; not independent model evidence",
                cases=cases, dependencies=dependencies,
                fps=15., resolution=[320, 240], expected_crossings=10,
                no_real_labels_in_training=True,
                production_action="none_keep_P065")
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, sort_keys=True, indent=2)+"\n",
                         encoding="utf-8", newline="\n")
    return plan


def render(plan_path: Path, source_path: Path) -> dict:
    if source_path.exists():
        raise FileExistsError("cannot overwrite sealed training source")
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    if (plan.get("kind") != "synthetic_camera_edge_training_plan_v1"
        or plan.get("expected_crossings") != 10
        or len(plan.get("cases", [])) != 4):
        raise ValueError("unexpected camera training plan")
    for file, expected in plan["dependencies"].items():
        if geometry.digest(ROOT / file) != expected:
            raise AssertionError(f"training source generator has changed: {file}")
    blender = discover_blender()
    groups = []
    for case in plan["cases"]:
        arms = {}
        for arm, actors in geometry.actors_for(case).items():
            folder = RENDERS / case["name"] / arm
            spec = build_owned_world_render_spec(
                output_dir=folder, actors=actors, fps=15.,
                width=320, height=240, clip="Walk_Loop",
                animation_phase_seed=case["seed"], post_world_tail_ms=2700.)
            spec = slice_owned_world_render_spec(
                spec, output_dir=folder,
                world_start_ms=case["start_world_ms"],
                world_end_ms=case["end_world_ms"])
            geometry.shifted_cameras(spec, case)
            spec["render_options"] = {**spec.get("render_options", {}),
                                       "actor_instance_masks": True}
            spec_text = json.dumps(spec, indent=2)+"\n"
            spec_path = folder / "render-spec.json"
            manifest_path = folder / "render-manifest.json"
            if folder.exists():
                if (not spec_path.is_file() or not manifest_path.is_file()
                    or spec_path.read_text(encoding="utf-8") != spec_text):
                    raise AssertionError(f"partial or changed training render: {folder}")
            else:
                folder.mkdir(parents=True)
                spec_path.write_text(spec_text, encoding="utf-8", newline="\n")
                _run_blender(blender, spec_path)
            manifest = json.loads(manifest_path.read_bytes())
            truths = sorted(_manifest_crossings(manifest),
                            key=lambda event: (event["timestamp_ms"], event["actor_id"]))
            expected = case["positive_directions"] if arm == "positive" else case["control_directions"]
            if sorted(e["direction"] for e in truths) != sorted(expected):
                raise ValueError("renderer crossed unexpected physical actor paths")
            # Verify actual render-owned masks; used only for source quality,
            # never as neural features or cross-camera identities.
            masks = validate_visible_actor_masks(folder, manifest)
            if masks["visible_actor_camera_frames"] == 0:
                raise ValueError("no visible synthetic people")
            indices = {actor["actor_id"]: i for i, actor in enumerate(manifest["actors"])}
            for event in truths:
                physical_frame = round(float(event["timestamp_ms"]) * 15. / 1000.)
                if any(not any(
                    box["role"] == role
                    and box["actor_index"] == indices[event["actor_id"]]
                    and abs(box["source_frame"] - physical_frame) <= 15
                    for box in masks["visible_boxes"]
                ) for role in ("inside", "outside")):
                    raise ValueError(f"physical crossing is not optically visible: "
                                     f"{case['name']}/{arm}/{event['actor_id']}")
            arms[arm] = dict(
                scene=f"{case['name']}/{arm}",
                manifest_sha256=geometry.digest(manifest_path),
                frames_sha256=rendered_frame_set_sha256(folder, manifest),
                source_frames=int(manifest["source_frames"]),
                fps=float(manifest["fps"]), truth_events=truths)
            print(f"rendered training {case['name']}/{arm}: "
                  f"{len(truths)} physical crossings", flush=True)
        groups.append(dict(name=case["name"], split="train",
                           direction="mixed", control_type=case["control"],
                           arms=arms))
    result = dict(kind="synthetic_doorway_flow_source_freeze_v1",
                  source_render_plan_sha256=geometry.digest(plan_path),
                  selection="Predeclared synthetic camera-left training poses; never independent validation",
                  groups=groups, production_action="none_keep_P065")
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(json.dumps(result, sort_keys=True, indent=2)+"\n",
                           encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    either = parser.add_mutually_exclusive_group(required=True)
    either.add_argument("--freeze", type=Path)
    either.add_argument("--render", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze:
        print(f"reserved {len(freeze(args.freeze)['cases'])} camera-edge training pairs")
    else:
        if not args.output:
            parser.error("--render requires --output")
        print(f"sealed {len(render(args.render, args.output)['groups'])} training pairs")
