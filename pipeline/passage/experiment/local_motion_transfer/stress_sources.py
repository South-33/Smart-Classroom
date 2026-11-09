"""Freeze novel entry/retreat/exit controls before testing the RGB challenger.

Goal-walk trajectories differ from the training family's P034 reconstructions.
Every arm contains independent outside traffic and an inside-only pedestrian.
Controls include true physical exits to check false *entry* direction credit.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from pipeline.passage.experiment.doorway_flow.render_aliases import (
    _manifest_crossings, _world_crossings,
)
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.rendered_observation import (
    _run_blender, build_owned_world_render_spec, discover_blender,
    rendered_frame_set_sha256, slice_owned_world_render_spec,
)
from pipeline.passage.training.worlds import Actor


ROOT = Path(__file__).resolve().parents[4]
RENDERS = ROOT / "pipeline/passage/training/output/rendered-observation"
FPS = 15.0
SIZE = (320, 240)
START_MS, END_MS = 650.0, 6650.0
CROSS_FRACTION = .49

# Fixed before seeing a single new RGB frame or the model's outputs. Varied
# event location in the source clip challenges event-centered timing priors.
CASES = (
    (2026112701, 2.12, 1.57, 1550.0, "retreat"),
    (2026112703, 2.72, 1.88, 1900.0, "exit"),
    (2026112705, 2.58, 1.74, 2200.0, "retreat"),
    (2026112707, 2.30, 1.66, 1800.0, "exit"),
    (2026112709, 2.85, 1.92, 2050.0, "retreat"),
    (2026112711, 2.43, 1.81, 1650.0, "exit"),
)


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _actor(actor_id: str, height: float, points, *, start=START_MS, end=END_MS):
    return Actor(actor_id=actor_id, scenario="goal_walk", x=points[0][1],
                 height=height, start_ms=start, end_ms=end,
                 floor_trajectory=tuple(points))


def _arms(case: dict):
    x = float(case["x_m"])
    height = float(case["height_m"])
    prefix = ((0.0, x - .55, -1.85), (.18, x - .12, -.86),
              (.34, x, -.34))
    positive = _actor("target", height, (*prefix, (CROSS_FRACTION, x, 0.0),
                 (.66, x + .25, .85), (1.0, x + .40, 2.15)))
    if case["control"] == "retreat":
        control = _actor("target", height, (*prefix, (CROSS_FRACTION, x, -.12),
                         (.67, x - .28, -1.05), (1.0, x + .3, -1.95)))
    elif case["control"] == "exit":
        control = _actor("target", height, ((0.0, x + .5, 2.15),
                        (.18, x + .24, .92), (.34, x, .34),
                        (CROSS_FRACTION, x, 0.0), (.66, x - .25, -.88),
                        (1.0, x - .35, -1.95)))
    else:
        raise ValueError("unknown stress control")
    # Two independent anonymous people; neither crosses the physical plane.
    # Their phase is shared by the positive and control so it cannot encode
    # which arm contains the actual entry.
    variation = ((int(case["seed"]) // 2) % 2)
    inside = _actor("unrelated-inside", 1.68 + .12 * variation,
                    ((0.0, 1.20, 2.15), (.23, 1.63, .82),
                     (.51, 2.35, .26), (.70, 2.72, .86),
                     (1.0, 1.35, 2.20)),
                    start=700.0, end=6200.0)
    if variation:
        outside_points = ((0.0, 4.35, -1.05), (.76, .93, -1.05),
                          (1.0, .93, -1.05))
    else:
        outside_points = ((0.0, .84, -1.06), (.76, 4.28, -1.06),
                          (1.0, 4.28, -1.06))
    outside = _actor("unrelated-outside", 1.79, outside_points,
                     start=810.0, end=6150.0)
    background = (inside, outside)
    return {"positive": (positive, *background),
            "control": (control, *background)}


def _crossings(actors) -> list[tuple[str, float]]:
    return _world_crossings(SimpleNamespace(world=SimpleNamespace(actors=actors)))


def _case_rows():
    for seed, x, height, offset, control in CASES:
        yield dict(seed=seed, name=f"motion-stress-{seed}",
                   x_m=x, height_m=height, window_before_ms=offset,
                   control=control, split="holdout")


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("stress physical source plan already exists")
    cases = []
    for case in _case_rows():
        arms = _arms(case)
        positive = _crossings(arms["positive"])
        control = _crossings(arms["control"])
        if len(positive) != 1 or positive[0][0] != "entry":
            raise AssertionError("positive has no unique physical entry")
        expected = ["exit"] if case["control"] == "exit" else []
        if [direction for direction, _ in control] != expected or (
            control and abs(control[0][1] - positive[0][1]) > 1.0
        ):
            raise AssertionError("control physical direction invalid")
        start = positive[0][1] - case["window_before_ms"]
        end = positive[0][1] + 1900.0
        if start < 0 or end >= END_MS:
            raise AssertionError("stress source window exceeds world")
        cases.append({**case, "crossing_world_ms": round(positive[0][1], 6),
                      "start_world_ms": round(start, 6),
                      "end_world_ms": round(end, 6)})
    dependencies = {
        relative: _sha(ROOT / relative)
        for relative in (
            "pipeline/passage/experiment/local_motion_transfer/stress_sources.py",
            "pipeline/passage/training/worlds.py",
            "pipeline/passage/training/rendered_observation.py",
            "pipeline/passage/training/rendered_observation_blender.py",
        )
    }
    result = dict(kind="local_rgb_independent_route_stress_freeze_v1",
                  cases=cases, dependencies=dependencies,
                  camera_fps=FPS, size=list(SIZE),
                  selection="Six unseen positive entry/control pairs: three return controls, three true physical exits; all contain independent motion in both cameras and varied event position",
                  model_selection_allowed=False,
                  production_action="none_keep_P065")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def render(plan_path: Path, source_path: Path) -> dict:
    if source_path.exists():
        raise FileExistsError("immutable source freeze already exists")
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    if plan["kind"] != "local_rgb_independent_route_stress_freeze_v1":
        raise ValueError("invalid source plan")
    for path, expected in plan["dependencies"].items():
        if _sha(ROOT / path) != expected:
            raise AssertionError(f"predeclared generator changed: {path}")
    blender = discover_blender()
    groups = []
    for case in plan["cases"]:
        arms = {}
        for arm, actors in _arms(case).items():
            folder = RENDERS / case["name"] / arm
            spec = build_owned_world_render_spec(
                output_dir=folder, actors=actors, fps=FPS,
                width=SIZE[0], height=SIZE[1], clip="Walk_Loop",
                animation_phase_seed=case["seed"], post_world_tail_ms=0.0,
            )
            spec = slice_owned_world_render_spec(
                spec, output_dir=folder,
                world_start_ms=case["start_world_ms"],
                world_end_ms=case["end_world_ms"],
            )
            spec["render_options"] = {
                **spec.get("render_options", {}), "actor_instance_masks": True,
            }
            encoded = json.dumps(spec, indent=2) + "\n"
            spec_file, manifest_file = folder / "render-spec.json", folder / "render-manifest.json"
            if folder.exists():
                if (not manifest_file.exists() or
                    not spec_file.exists() or
                    spec_file.read_text(encoding="utf-8") != encoded):
                    raise AssertionError(f"partial/mismatched source: {folder}")
            else:
                folder.mkdir(parents=True)
                spec_file.write_text(encoded, encoding="utf-8")
                _run_blender(blender, spec_file)
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            physical_truth = _manifest_crossings(manifest)
            expected_directions = (["entry"] if arm == "positive" else
                                   ["exit"] if case["control"] == "exit" else [])
            if [event["direction"] for event in physical_truth] != expected_directions:
                raise AssertionError(f"rendered source physical truth changed: {folder}")
            if physical_truth and abs(physical_truth[0]["timestamp_ms"] +
                manifest["samples"][0]["world_source_frame"] * 1000 / FPS -
                case["crossing_world_ms"]) > 70:
                raise AssertionError("physical clock was not aligned to scene")
            masks = validate_visible_actor_masks(folder, manifest)
            arms[arm] = dict(scene=f"{case['name']}/{arm}",
                             manifest_sha256=_sha(manifest_file),
                             frames_sha256=rendered_frame_set_sha256(folder, manifest),
                             visible_mask_sha256=masks["decoded_visible_mask_sha256"],
                             source_frames=manifest["source_frames"],
                             fps=float(manifest["fps"]),
                             truth=physical_truth[0] if physical_truth else None)
            print(f"verified {case['name']}/{arm}", flush=True)
        groups.append(dict(name=case["name"], split="holdout", direction="mixed",
                           control_type=case["control"], arms=arms))
    frozen = dict(kind="synthetic_doorway_flow_source_freeze_v1",
                  source_render_plan_sha256=sha256(raw).hexdigest(),
                  selection="Six novel physical goal-walk routes predeclared before model scoring; three controls are real exits and three are no-crossing same-side retreats",
                  groups=groups, production_action="none_keep_P065")
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", type=Path)
    mode.add_argument("--render", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze:
        print(f"frozen {len(freeze(args.freeze)['cases'])} stress pairs")
    else:
        if args.output is None:
            parser.error("--render requires --output")
        print(f"verified {len(render(args.render, args.output)['groups'])} stress pairs")


if __name__ == "__main__":
    main()
