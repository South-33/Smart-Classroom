"""Freeze independent visible-motion crossing/control sources with outside decoys.

Pairs retain physically matched P034 entry/retreat actors but add independent
outside pass-bys in both arms, so globally signed flow cannot win by looking
for any one return. Rendering stays synthetic and off the live Jetson.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from pipeline.passage.experiment.doorway_flow.fresh_holdout import _physical_pair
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
WIDTH, HEIGHT = 320, 240

# Fixed before rendering any new RGB or viewing any model score. Diverse
# doorway x/height/speed and inside activity; return-like outsider motion is
# independently present in positive and control arms, not a truth cue.
CASES = (
    (2026112501, "inside_passby", 2.48, 1.58, 0.92, "outside_left", "train"),
    (2026112503, "inside_camera_sweep_retreat_left", 2.66, 1.80, 1.35, "none", "train"),
    (2026112505, "inside_passby", 2.94, 1.92, 1.08, "outside_two", "train"),
    (2026112507, "inside_camera_sweep_retreat_left", 2.76, 1.64, 0.88, "outside_right", "train"),
    (2026112509, "inside_passby", 2.55, 1.75, 1.48, "outside_left", "train"),
    (2026112511, "inside_camera_sweep_retreat_left", 2.96, 1.54, 1.15, "outside_two", "train"),
    (2026112513, "inside_camera_sweep_retreat_left", 2.43, 1.88, 1.06, "outside_left", "holdout"),
    (2026112515, "inside_passby", 2.87, 1.66, 1.52, "outside_two", "holdout"),
    (2026112517, "inside_passby", 3.00, 1.83, 0.83, "outside_right", "holdout"),
    (2026112519, "inside_camera_sweep_retreat_left", 2.71, 1.95, 1.23, "none", "holdout"),
)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _decoy(index: int, *, crossing_ms: float, direction: str) -> Actor:
    if direction == "left":
        start_x, end_x = 4.35, 1.15
    elif direction == "right":
        start_x, end_x = 1.10, 4.20
    else:
        raise ValueError("unsupported outside decoy")
    y = -0.95 - 0.22 * index
    return Actor(
        actor_id=f"independent-outside-{index}", scenario="goal_walk",
        x=start_x, height=1.63 + .14 * index,
        start_ms=crossing_ms - 1100.0 + 250.0 * index,
        end_ms=crossing_ms + 1250.0 + 250.0 * index,
        floor_trajectory=((0.0, start_x, y), (0.92, end_x, y),
                          (1.0, end_x, y)),
    )


def _worlds(case: dict):
    positive, control, crossing = _physical_pair(
        case["seed"], case["inside_scenario"], case["x_m"],
        case["height_m"], case["speed_m_s"],
    )
    interference = case["outside_interference"]
    if interference not in {"none", "outside_left", "outside_right", "outside_two"}:
        raise ValueError("unknown outside interference")
    movements = {"none": (), "outside_left": ("left",),
                 "outside_right": ("right",),
                 "outside_two": ("left", "right")}[interference]
    decoys = tuple(_decoy(i, crossing_ms=crossing, direction=move)
                   for i, move in enumerate(movements))
    def attach(item):
        if not decoys:
            return item
        return replace(item, world=replace(
            item.world, actors=(*item.world.actors, *decoys),
        ))
    positive, control = attach(positive), attach(control)
    if _world_crossings(positive) != [("entry", crossing)] and (
        len(_world_crossings(positive)) != 1 or
        abs(_world_crossings(positive)[0][1] - crossing) > .1
    ):
        raise AssertionError("positive source lost physical truth")
    if _world_crossings(control):
        raise AssertionError("independent outside decoy crossed doorway")
    return positive, control, crossing


def _cases():
    for seed, scenario, x, height, speed, interference, split in CASES:
        yield dict(seed=seed, name=f"local-motion-{seed}",
                   inside_scenario=scenario, x_m=x, height_m=height,
                   speed_m_s=speed, outside_interference=interference,
                   split=split)


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("never overwrite a physical-source selection")
    cases = []
    for case in _cases():
        p, c, crossing = _worlds(case)
        start = crossing - 1450.0
        end = crossing + 1750.0
        if start < 0 or end >= min(
            max(actor.end_ms for actor in item.world.actors)
            for item in (p, c)
        ):
            raise AssertionError(f"source clock exceeded physical window: {case['name']}")
        cases.append({**case, "crossing_world_ms": round(crossing, 6),
                      "start_world_ms": round(start, 6),
                      "end_world_ms": round(end, 6)})
    dependencies = {
        path: digest(ROOT / path)
        for path in (
            "pipeline/passage/training/worlds.py",
            "pipeline/passage/training/timing.py",
            "pipeline/passage/training/rendered_observation.py",
            "pipeline/passage/training/rendered_observation_blender.py",
            "pipeline/passage/experiment/doorway_flow/fresh_holdout.py",
            "pipeline/passage/experiment/local_motion_transfer/sources.py",
        )
    }
    plan = dict(kind="local_camera_motion_physical_source_plan_v1",
                camera_source_fps=FPS, size=[WIDTH, HEIGHT],
                selection="10 true entry/independent same-side retreat pairs; 6 development and 4 reserved before any RGB/model outcome",
                privacy="Only camera-local anonymous visible silhouettes/RGB for model inputs; no identity matching",
                cases=cases, dependencies=dependencies,
                production_action="none_keep_P065")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return plan


def render(plan_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise FileExistsError("source freeze exists")
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    if plan.get("kind") != "local_camera_motion_physical_source_plan_v1":
        raise ValueError("invalid physical plan")
    for path, expected in plan["dependencies"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"render source dependency changed after freeze: {path}")
    blender = discover_blender()
    groups = []
    for case in plan["cases"]:
        p, c, crossing = _worlds(case)
        if abs(crossing - case["crossing_world_ms"]) > .0001:
            raise ValueError("physical crossing time differs from frozen plan")
        arms = {}
        for arm, item in (("positive", p), ("control", c)):
            folder = RENDERS / case["name"] / arm
            spec = build_owned_world_render_spec(
                output_dir=folder, actors=item.world.actors,
                fps=FPS, width=WIDTH, height=HEIGHT,
                clip="Walk_Loop", animation_phase_seed=case["seed"],
                post_world_tail_ms=0.0,
            )
            spec = slice_owned_world_render_spec(
                spec, output_dir=folder,
                world_start_ms=case["start_world_ms"],
                world_end_ms=case["end_world_ms"],
            )
            spec["render_options"] = {
                **spec.get("render_options", {}), "actor_instance_masks": True,
            }
            spec_file = folder / "render-spec.json"
            manifest_file = folder / "render-manifest.json"
            encoded = json.dumps(spec, indent=2) + "\n"
            if folder.exists():
                if not manifest_file.exists() or spec_file.read_text(encoding="utf-8") != encoded:
                    raise ValueError(f"incomplete/replaced render: {folder}")
            else:
                folder.mkdir(parents=True)
                spec_file.write_text(encoded, encoding="utf-8")
                _run_blender(blender, spec_file)
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            truths = _manifest_crossings(manifest)
            if len(truths) != int(arm == "positive") or (
                truths and (truths[0]["direction"] != "entry" or
                abs(truths[0]["timestamp_ms"] +
                    manifest["samples"][0]["world_source_frame"] * 1000 / FPS
                    - crossing) > 70)
            ):
                raise AssertionError("render physical truth or timing mismatch")
            mask_validity = validate_visible_actor_masks(folder, manifest)
            arms[arm] = dict(scene=f"{case['name']}/{arm}",
                             manifest_sha256=digest(manifest_file),
                             frames_sha256=rendered_frame_set_sha256(folder, manifest),
                             visible_mask_sha256=mask_validity["decoded_visible_mask_sha256"],
                             source_frames=manifest["source_frames"],
                             fps=float(manifest["fps"]),
                             truth=truths[0] if truths else None)
            print(f"verified {case['name']}/{arm}", flush=True)
        groups.append(dict(name=case["name"], split=case["split"],
                           outside_interference=case["outside_interference"],
                           direction="entry", arms=arms))
    result = dict(kind="synthetic_doorway_flow_source_freeze_v1",
                  source_render_plan_sha256=sha256(raw).hexdigest(),
                  selection="New physical routes with independent outside pass-bys and inside same-side controls; all frozen before scoring",
                  groups=groups, production_action="none_keep_P065")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", type=Path)
    mode.add_argument("--render", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze:
        frozen = freeze(args.freeze)
        print(f"frozen {len(frozen['cases'])} physical pairs")
    else:
        if args.output is None:
            parser.error("--render requires --output")
        source = render(args.render, args.output)
        print(f"verified {len(source['groups'])} physical pairs")


if __name__ == "__main__":
    main()
