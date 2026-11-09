"""Source-freeze independent synthetic entry/retreat cases for the causal head.

Selects physical routes, same-side activity, render clocks and split before
opening new RGB or any new model outcomes. All generated data stay synthetic.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from pipeline.passage.experiment.doorway_flow import causal
from pipeline.passage.experiment.doorway_flow.render_aliases import (
    _manifest_crossings, _world_crossings,
)
from pipeline.passage.experiment.doorway_flow.run import (
    GRID, FLOW_SHAPE, RENDERS, WINDOW_EDGES_MS, _read_source,
)
from pipeline.passage.experiment.p034_rgb_motion.run import _render_arm
from pipeline.passage.training.failure_reconstruction import (
    generate_family, load_family_specs,
)
from pipeline.passage.training.observation_aliases import POSITIVE, NEGATIVE
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.scene_crossing import _example_for_item
from pipeline.passage.training.timing import apply_temporal_phase


# Predetermined physical parameters, not selected by looking at candidate scores.
# These paths span the fixed projection-variation set used in earlier geometry
# diagnostics, but use fresh world seeds and include new same-side background.
CASES = (
    (2026112101, "inside_passby", 2.42, 1.52, 0.85),
    (2026112117, "inside_camera_sweep_retreat_left", 2.58, 1.65, 1.05),
    (2026112129, "inside_passby", 2.94, 1.90, 1.15),
    (2026112141, "inside_camera_sweep_retreat_left", 3.01, 1.70, 0.75),
    (2026112153, "inside_camera_sweep_retreat_left", 2.84, 1.55, 1.45),
)

ROOT = Path(__file__).resolve().parents[4]
FPS = 15.0
WIDTH, HEIGHT = 640, 360


def _physical_pair(seed: int, scenario: str, x: float, height: float,
                   speed: float):
    p_spec, n_spec = load_family_specs((POSITIVE, NEGATIVE))
    n_spec = deepcopy(n_spec)
    n_spec["case_id"] = p_spec["case_id"]
    if scenario not in {"inside_passby", "inside_camera_sweep_retreat_left"}:
        raise ValueError("invalid same-side control")
    mover = {
        "scenario": scenario,
        "x": 2.20 if scenario == "inside_passby" else 2.83,
        "height_m": 1.72,
        "start_ms": 100.0,
        "speed_m_s": 1.20,
        "motion_style": "normal",
    }
    for spec, indices in ((p_spec, (0,)), (n_spec, (0, 2))):
        actors = spec["synthetic_family"]["generator"]["actors"]
        for index in indices:
            actors[index].update(x=x, height_m=height, speed_m_s=speed)
        actors.append(deepcopy(mover))
    split = f"doorway-flow-causal-v2-{seed}-{scenario}-{x:.2f}"
    positive = next(generate_family(p_spec, count=1, split=split, base_seed=seed))
    negative = next(generate_family(n_spec, count=1, split=split, base_seed=seed))
    pos_truth = _example_for_item(positive).truth_events
    neg_truth = _example_for_item(negative).truth_events
    if len(pos_truth) != 1 or pos_truth[0].direction != "entry" or neg_truth:
        raise AssertionError(f"physical truth invalid before rendering: {seed}")
    positive = apply_temporal_phase(positive)
    negative = apply_temporal_phase(negative)
    physical = _world_crossings(positive)
    if len(physical) != 1 or physical[0][0] != "entry" or abs(
        physical[0][1] - float(pos_truth[0].timestamp_ms)
    ) > 0.1 or _world_crossings(negative):
        raise AssertionError(f"phased physical crossing mismatch: {seed}")
    return positive, negative, float(pos_truth[0].timestamp_ms)


def freeze_plan(path: Path) -> dict:
    if path.exists():
        raise FileExistsError(path)
    groups = []
    for seed, scenario, x, height, speed in CASES:
        positive, control, crossing = _physical_pair(
            seed, scenario, x, height, speed,
        )
        window_start = crossing - 1400.0
        window_end = crossing + 1700.0
        max_duration = min(
            max(actor.end_ms for actor in item.world.actors)
            for item in (positive, control)
        )
        if window_start < 0.0 or window_end >= max_duration:
            raise ValueError(f"render clock out of bounds: {seed}")
        groups.append({
            "name": f"p034-new-{seed}",
            "seed": seed,
            "direction": "entry",
            "split": "untouched_synthetic_check",
            "same_side_scenario": scenario,
            "main_x_m": x,
            "main_height_m": height,
            "main_speed_m_s": speed,
            "physical_crossing_world_ms": round(crossing, 6),
            "world_start_ms": round(window_start, 6),
            "world_end_ms": round(window_end, 6),
        })
    dependencies = {
        str(path): sha256((ROOT / path).read_bytes()).hexdigest()
        for path in (
            "pipeline/passage/training/observation_aliases.py",
            "pipeline/passage/training/rendered_observation.py",
            "pipeline/passage/training/timing.py",
            "pipeline/passage/training/worlds.py",
            "pipeline/passage/experiment/doorway_flow/render_aliases.py",
        )
    }
    result = {
        "kind": "causal_doorway_flow_fresh_entry_render_plan_v1",
        "source": "fresh procedurally generated, physically varied P034 pairs",
        "selection": "Five seeds, routes and same-side controls frozen before rendering or scoring; all five unused in prior RGB trial",
        "fps": FPS, "width": WIDTH, "height": HEIGHT,
        "groups": groups,
        "dependencies": dependencies,
        "expected_model": {
            "runner_sha256": sha256(Path(causal.__file__).read_bytes()).hexdigest(),
            "score_threshold": causal.EMISSION_THRESHOLD,
            "event_window_ms": causal.MATCH_TOLERANCE_MS,
            "source_clock_delay_ms": WINDOW_EDGES_MS[-1],
            "feature_shape": FLOW_SHAPE, "grid": GRID,
        },
        "production_action": "none_P065_retained",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return result


def render(plan_path: Path, source_freeze: Path) -> dict:
    if source_freeze.exists():
        raise FileExistsError(source_freeze)
    data = plan_path.read_bytes()
    plan = json.loads(data)
    if plan.get("kind") != "causal_doorway_flow_fresh_entry_render_plan_v1":
        raise ValueError("unknown source plan")
    for path, expected in plan["dependencies"].items():
        if sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise AssertionError(f"frozen generator changed: {path}")
    if sha256(Path(causal.__file__).read_bytes()).hexdigest() != plan[
        "expected_model"
    ]["runner_sha256"]:
        raise AssertionError("candidate code changed after plan freeze")
    blender = discover_blender()
    groups = []
    for row in plan["groups"]:
        positive, control, truth_ms = _physical_pair(
            row["seed"], row["same_side_scenario"],
            row["main_x_m"], row["main_height_m"], row["main_speed_m_s"],
        )
        if abs(truth_ms - row["physical_crossing_world_ms"]) > 0.0001:
            raise AssertionError(f"source physical world changed: {row['name']}")
        folder = RENDERS / f"doorway-causal-fresh-{row['seed']}"
        if folder.exists():
            raise FileExistsError(folder)
        arms = {}
        for label, item in (("positive", positive), ("control", control)):
            _render_arm(
                arm=label, item=item, output_root=folder,
                fps=FPS, width=WIDTH, height=HEIGHT,
                start_ms=row["world_start_ms"],
                end_ms=row["world_end_ms"],
                blender=blender, animation_phase_seed=row["seed"],
            )
            scene = f"doorway-causal-fresh-{row['seed']}/{label}"
            manifest, mhash, phash = _read_source(scene)
            truth_events = _manifest_crossings(manifest)
            if label == "positive":
                if len(truth_events) != 1 or truth_events[0]["direction"] != "entry":
                    raise AssertionError(f"positive not physical transfer: {scene}")
                # Only the frame-clock offset can differ from the world clock.
                offset_ms = manifest["samples"][0]["world_source_frame"] * 1000 / FPS
                if abs(truth_events[0]["timestamp_ms"] + offset_ms - truth_ms) > 70:
                    raise AssertionError(f"positive render/physical clock mismatch: {scene}")
            elif truth_events:
                raise AssertionError(f"negative physically crossed: {scene}")
            arms[label] = {
                "scene": scene, "manifest_sha256": mhash,
                "frames_sha256": phash,
                "source_frames": manifest["source_frames"],
                "fps": manifest["fps"],
                "truth": truth_events[0] if label == "positive" else None,
            }
            print(f"rendered {scene}", flush=True)
        groups.append({
            "name": row["name"], "direction": "entry",
            "split": "untouched_synthetic_check", "arms": arms,
        })
    result = {
        "kind": "synthetic_doorway_flow_source_freeze_v1",
        "source_render_plan_sha256": sha256(data).hexdigest(),
        "selection": "Five new phase-aligned physically varied P034 entry / independent no-crossing RGB pairs, all held from training",
        "feature_policy": {
            "flow_shape": list(FLOW_SHAPE), "grid": list(GRID),
            "window_edges_ms": list(WINDOW_EDGES_MS),
            "ridge_alpha": causal.RIDGE_ALPHA, "std_floor": causal.STD_FLOOR,
        },
        "groups": groups,
        "production_action": "none_keep_P065",
    }
    source_freeze.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--render-plan", type=Path)
    parser.add_argument("--source-freeze", type=Path)
    args = parser.parse_args()
    if bool(args.plan) == bool(args.render_plan):
        parser.error("choose exactly --plan or --render-plan")
    if args.plan:
        result = freeze_plan(args.plan)
    else:
        if args.source_freeze is None:
            parser.error("--render-plan requires --source-freeze")
        result = render(args.render_plan, args.source_freeze)
    print(json.dumps({"groups": len(result["groups"])}), flush=True)


if __name__ == "__main__":
    main()
