"""Freeze and render unseen physical transfers under camera-geometry shift.

This is an out-of-domain gate, not a tuning set. Occluders move on one side
of the door only. The frozen positive/control actors and source RGB define
the complete event truth before a model may be loaded.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from pipeline.passage.experiment.doorway_flow.render_aliases import _manifest_crossings
from pipeline.passage.experiment.local_motion_transfer import (
    quiet_burst_sources as previous, stress_sources as stress,
)
from pipeline.passage.training.rendered_observation import (
    _run_blender, build_owned_world_render_spec, discover_blender,
    rendered_frame_set_sha256, slice_owned_world_render_spec,
)


ROOT = Path(__file__).resolve().parents[4]
RENDERS = ROOT / "pipeline/passage/training/output/rendered-observation"
WORLD_END_MS = 8400.
FPS = 15.
SIZE = (320, 240)

# Unseen physical paths, two-direction routes, and separately perturbed views.
# Frozen before rendering, model scoring, or any acceptance decision.
CASES = (
    (2026118101, "entry", "entry", 700., "second_retreat", 2.75, 3.05, 12., 8., 106., 96.),
    (2026118103, "exit", "entry", -300., "both_retreat", 3.02, 2.65, -15., -9., 132., 82.),
    (2026118105, "exit", "exit", 540., "second_retreat", 2.55, 3.20, 22., -15., 112., 104.),
    (2026118107, "entry", "exit", 380., "both_retreat", 3.05, 2.35, -10., 14., 125., 90.),
)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def actors_for(case: dict) -> dict[str, tuple]:
    """Build camera-near same-side controls with verified physical plane truth."""
    first = previous._person(
        "first", case["first_direction"], case["first_x"], 1.74,
        4400., retreat=False)
    second = previous._person(
        "second", case["second_direction"], case["second_x"], 1.81,
        4400. + case["delta_ms"], retreat=False)
    first_control = (
        previous._person("first", case["first_direction"], case["first_x"],
                         1.74, 4400., retreat=True)
        if case["control"] == "both_retreat" else first)
    second_control = previous._person(
        "second", case["second_direction"], case["second_x"], 1.81,
        4400. + case["delta_ms"], retreat=True)

    # Close to the actual camera mounts (~x=3.15), but never crossing y=0.
    outside = stress._actor(
        "outside-close", 1.90,
        ((0., 2.45, -.53), (.45, 3.20, -.53), (1., 3.92, -.53)),
        start=2950., end=4750.)
    inside = stress._actor(
        "inside-close", 1.84,
        ((0., 3.92, .56), (.40, 3.08, .56), (1., 2.26, .56)),
        start=3550., end=5500.)
    return {
        "positive": (first, second, outside, inside),
        "control": (first_control, second_control, outside, inside),
    }


def shifted_cameras(spec: dict, case: dict) -> None:
    """Change renderer pose without changing physical actor ownership."""
    for role in ("inside", "outside"):
        camera = spec["cameras"][role]
        x, y, z = (float(v) for v in camera["forward"])
        yaw = math.atan2(y, x) + math.radians(case[f"{role}_yaw_deg"])
        pitch = math.asin(z)
        camera["forward"] = [
            math.cos(yaw) * math.cos(pitch),
            math.sin(yaw) * math.cos(pitch),
            math.sin(pitch),
        ]
        camera["hfov_deg"] = case[f"{role}_hfov_deg"]
        camera["hfov_source"] += "; uncalibrated synthetic geometry stress"


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("physical holdout plan already frozen")
    rows = []
    for (seed, first, second, delta, control, x1, x2, yaw_in, yaw_out,
         fov_in, fov_out) in CASES:
        case = dict(seed=seed, name=f"geometry-occlusion-{seed}", split="holdout",
                    first_direction=first, second_direction=second,
                    delta_ms=delta, control=control,
                    first_x=x1, second_x=x2, inside_yaw_deg=yaw_in,
                    outside_yaw_deg=yaw_out, inside_hfov_deg=fov_in,
                    outside_hfov_deg=fov_out, start_world_ms=0.,
                    end_world_ms=WORLD_END_MS,
                    positive_directions=[first, second],
                    control_directions=[] if control == "both_retreat" else [first])
        for arm, actors in actors_for(case).items():
            observed = sorted(d for d, _ in stress._crossings(actors))
            expected = sorted(case["positive_directions"] if arm == "positive"
                              else case["control_directions"])
            if observed != expected:
                raise AssertionError(f"invalid physical {arm} arm: {case['name']}")
        rows.append(case)
    dependencies = {
        name: digest(ROOT / name) for name in (
            "pipeline/passage/experiment/local_motion_transfer/geometry_occlusion_sources.py",
            "pipeline/passage/experiment/local_motion_transfer/quiet_burst_sources.py",
            "pipeline/passage/experiment/local_motion_transfer/stress_sources.py",
            "pipeline/passage/training/worlds.py",
            "pipeline/passage/training/rendered_observation.py",
            "pipeline/passage/training/rendered_observation_blender.py",
        )
    }
    report = dict(kind="independent_geometry_occlusion_physical_plan_v1",
                  cases=rows, camera_fps=FPS, size=list(SIZE),
                  dependencies=dependencies,
                  total_physical_crossings=10,
                  predeclared_gate=dict(min_tp=8, max_fp=0),
                  model_or_decoder_selection_allowed=False,
                  two_active_ticks=True, refractory_ms=400.,
                  thresholds={"entry": .95, "exit": .95},
                  purpose="Held-out source-bound shift of cameras and close same-side foreground.",
                  production_action="none_keep_P065")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")
    return report


def render(plan_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise FileExistsError("immutable synthetic source already frozen")
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    if plan.get("kind") != "independent_geometry_occlusion_physical_plan_v1":
        raise ValueError("unexpected physical plan")
    for name, expected in plan["dependencies"].items():
        if digest(ROOT / name) != expected:
            raise AssertionError(f"physical source generator changed: {name}")
    blender = discover_blender()
    groups = []
    for case in plan["cases"]:
        arms = {}
        for arm, actors in actors_for(case).items():
            folder = RENDERS / case["name"] / arm
            spec = build_owned_world_render_spec(
                output_dir=folder, actors=actors, fps=FPS,
                width=SIZE[0], height=SIZE[1],
                clip="Walk_Loop", animation_phase_seed=case["seed"],
                post_world_tail_ms=2700.)
            spec = slice_owned_world_render_spec(
                spec, output_dir=folder,
                world_start_ms=case["start_world_ms"],
                world_end_ms=case["end_world_ms"])
            shifted_cameras(spec, case)
            spec["render_options"] = {**spec.get("render_options", {}),
                                       "actor_instance_masks": True}
            encoded = json.dumps(spec, indent=2) + "\n"
            spec_path = folder / "render-spec.json"
            manifest_path = folder / "render-manifest.json"
            if folder.exists():
                if (not spec_path.is_file() or not manifest_path.is_file()
                    or spec_path.read_text(encoding="utf-8") != encoded):
                    raise AssertionError(f"partial/changed RGB: {folder}")
            else:
                folder.mkdir(parents=True)
                spec_path.write_text(encoded, encoding="utf-8", newline="\n")
                _run_blender(blender, spec_path)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            truth = sorted(_manifest_crossings(manifest),
                           key=lambda r: (r["timestamp_ms"], r["actor_id"]))
            expected = case["positive_directions"] if arm == "positive" else case["control_directions"]
            if (sorted(t["direction"] for t in truth) != sorted(expected)
                or any(t["actor_id"] not in ("first", "second") for t in truth)):
                raise AssertionError(f"physical RGB truth drift: {folder}")
            arms[arm] = dict(
                scene=f"{case['name']}/{arm}",
                manifest_sha256=digest(manifest_path),
                frames_sha256=rendered_frame_set_sha256(folder, manifest),
                source_frames=int(manifest["source_frames"]),
                fps=float(manifest["fps"]), truth_events=truth)
            print(f"rendered {case['name']}/{arm}: {len(truth)} transfers",
                  flush=True)
        groups.append(dict(name=case["name"], split="holdout",
                           direction="mixed", control_type=case["control"],
                           arms=arms))
    result = dict(kind="synthetic_doorway_flow_source_freeze_v1",
                  source_render_plan_sha256=sha256(raw).hexdigest(),
                  selection="Precommitted shifted-camera near-foreground 4-family pairs",
                  groups=groups, production_action="none_keep_P065")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n",
                           encoding="utf-8", newline="\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", type=Path)
    mode.add_argument("--render", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze:
        print(f"froze {len(freeze(args.freeze)['cases'])} independent pairs")
    elif args.output is None:
        parser.error("--render requires --output")
    else:
        print(f"sealed {len(render(args.render, args.output)['groups'])} pairs")


if __name__ == "__main__":
    main()
