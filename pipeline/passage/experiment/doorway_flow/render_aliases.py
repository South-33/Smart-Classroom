"""Freeze and render new P034 crossing/retreat aliases with same-side decoys.

Render on the laptop only, using the existing synthetic physical-world and
Blender owners. The separate plan freezes seeds, truth and clocks before RGB
generation or flow/model scoring. No school footage or production access.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from pipeline.passage.experiment.p034_rgb_motion.run import _confounded_worlds, _render_arm
from pipeline.passage.experiment.doorway_flow.run import (
    RENDERS, OUTPUT, FLOW_SHAPE, GRID, WINDOW_EDGES_MS,
    RIDGE_ALPHA, STD_FLOOR, _read_source,
)
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.scene_crossing import _example_for_item
from pipeline.passage.training.timing import apply_temporal_phase, DEFAULT_TEMPORAL_PHASE_PROFILE
from pipeline.passage.training.worlds import actor_state


SEEDS = ((2026111917, "development"), (2026111929, "development"),
         (2026111937, "untouched_synthetic_check"))
PATTERN = "inside_camera_sweep_retreat_left"
FPS = 15.0
SIZE = (640, 360)


def _physical_pair(seed: int):
    positive, control = _confounded_worlds(seed, inside_scenario=PATTERN)
    p, n = _example_for_item(positive), _example_for_item(control)
    if len(p.truth_events) != 1 or p.truth_events[0].direction != "entry":
        raise AssertionError(f"source seed {seed} lacks one true entry")
    if n.truth_events:
        raise AssertionError(f"source seed {seed} has a control crossing")
    # The training truth is temporally phased, so render the same phased world.
    # Rendering raw actors against phased truth would misalign RGB by >1 s.
    positive = apply_temporal_phase(positive)
    control = apply_temporal_phase(control)
    crossing_ms = float(p.truth_events[0].timestamp_ms)
    crossings = _world_crossings(positive)
    if len(crossings) != 1 or crossings[0][0] != "entry" or abs(
        crossings[0][1] - crossing_ms
    ) > 0.1:
        raise AssertionError(f"physical geometry and phased truth disagree: {seed}")
    if _world_crossings(control):
        raise AssertionError(f"phased control physically crosses: {seed}")
    return positive, control, crossing_ms


def _world_crossings(item) -> list[tuple[str, float]]:
    crossings = []
    for actor in item.world.actors:
        states = [
            (t, actor_state(actor, t)[0][1])
            for t in (actor.start_ms + (actor.end_ms - actor.start_ms) * index / 256
                      for index in range(257))
        ]
        for (t0, y0), (t1, y1) in zip(states, states[1:]):
            if y0 <= 0 < y1:
                crossings.append(("entry", t0 + (t1 - t0) * -y0 / (y1 - y0)))
            elif y1 <= 0 < y0:
                crossings.append(("exit", t0 + (t1 - t0) * -y0 / (y1 - y0)))
    return crossings


def _manifest_crossings(manifest: dict) -> list[dict]:
    """Physical geometry from all rendered actors, without model observations."""
    results = []
    for actor in manifest["actors"]:
        actor_id = actor["actor_id"]
        timeline = []
        for sample in manifest["samples"]:
            person = next(row for row in sample["actors"] if row["actor_id"] == actor_id)
            timeline.append((
                float(sample["timestamp_ms"]),
                float(person["root_m"][1]) if person["actor_present"] else None,
            ))
        for (t0, y0), (t1, y1) in zip(timeline, timeline[1:]):
            if y0 is None or y1 is None:
                continue
            if y0 <= 0 < y1:
                results.append({"actor_id": actor_id, "direction": "entry",
                                "timestamp_ms": round(t0 + (t1 - t0) * -y0 / (y1 - y0), 6)})
            elif y1 <= 0 < y0:
                results.append({"actor_id": actor_id, "direction": "exit",
                                "timestamp_ms": round(t0 + (t1 - t0) * -y0 / (y1 - y0), 6)})
    return results


def plan(path: Path) -> dict:
    if path.exists():
        raise FileExistsError(path)
    groups = []
    for seed, split in SEEDS:
        positive, control, crossing = _physical_pair(seed)
        # Predeclared t-1.4..t+1.7 seconds, containing all six flow windows.
        start = crossing - 1400.0
        end = crossing + 1700.0
        if start < 0 or end > min(
            max(actor.end_ms for actor in arm.world.actors)
            for arm in (positive, control)
        ):
            raise AssertionError("render window exceeds physical world")
        groups.append({
            "name": f"p034-sweep-{seed}", "seed": seed, "split": split,
            "direction": "entry", "pattern": PATTERN,
            "physical_crossing_world_ms": round(crossing, 6),
            "world_start_ms": round(start, 6),
            "world_end_ms": round(end, 6),
            "positive_actors": len(positive.world.actors),
            "control_actors": len(control.world.actors),
        })
    root = Path(__file__).resolve().parents[4]
    deps = {
        str(relative): sha256((root / relative).read_bytes()).hexdigest()
        for relative in (
            "pipeline/passage/experiment/p034_rgb_motion/run.py",
            "pipeline/passage/training/observation_aliases.py",
            "pipeline/passage/training/rendered_observation.py",
            "pipeline/passage/training/timing.py",
        )
    }
    result = {
        "kind": "doorway_flow_new_synthetic_alias_render_plan_v2",
        "seed_selection": "Three independent, unused seeds chosen before any rendered predictions; third reserved for independent synthetic check",
        "scope": "synthetic RGB only; no production intervention",
        "temporal_phase_profile": DEFAULT_TEMPORAL_PHASE_PROFILE,
        "fps": FPS, "width": SIZE[0], "height": SIZE[1],
        "render_dependencies": deps,
        "groups": groups,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def render(plan_path: Path, freeze_path: Path) -> dict:
    if freeze_path.exists():
        raise FileExistsError(freeze_path)
    source = plan_path.read_bytes()
    plan_data = json.loads(source)
    if plan_data.get("kind") != "doorway_flow_new_synthetic_alias_render_plan_v2":
        raise ValueError("invalid source plan")
    if plan_data.get("temporal_phase_profile") != DEFAULT_TEMPORAL_PHASE_PROFILE:
        raise AssertionError("synthetic timing policy changed")
    root_path = Path(__file__).resolve().parents[4]
    for relative, expected_hash in plan_data["render_dependencies"].items():
        if sha256((root_path / relative).read_bytes()).hexdigest() != expected_hash:
            raise AssertionError(f"frozen renderer or generator changed: {relative}")
    blender = discover_blender()
    groups = []
    for source_group in plan_data["groups"]:
        seed = int(source_group["seed"])
        positive, control, crossing = _physical_pair(seed)
        if abs(crossing - float(source_group["physical_crossing_world_ms"])) > 1e-5:
            raise AssertionError(f"physical truth changed: {seed}")
        root = RENDERS / f"doorway-flow-alias-v2-{seed}"
        if root.exists():
            raise FileExistsError(f"source already rendered: {root}")
        arms = {}
        for label, item in (("positive", positive), ("control", control)):
            _render_arm(
                arm=label, item=item, output_root=root, fps=FPS,
                width=SIZE[0], height=SIZE[1],
                start_ms=float(source_group["world_start_ms"]),
                end_ms=float(source_group["world_end_ms"]),
                blender=blender, animation_phase_seed=seed,
            )
            name = f"doorway-flow-alias-v2-{seed}/{label}"
            manifest, source_hash, frame_hash = _read_source(name)
            crossings = _manifest_crossings(manifest)
            expected = (len(crossings) == 1 and crossings[0]["direction"] == "entry")
            if (label == "positive" and not expected) or (label == "control" and crossings):
                raise AssertionError(f"render truth invalid: {name}")
            event = None if not crossings else crossings[0]
            if event is not None:
                first_world_ms = float(manifest["samples"][0]["world_source_frame"]) / FPS * 1000
                if abs(event["timestamp_ms"] + first_world_ms - crossing) > 70:
                    raise AssertionError(f"render event timestamp differs from frozen truth: {name}")
            arms[label] = {
                "scene": name, "manifest_sha256": source_hash,
                "frames_sha256": frame_hash,
                "source_frames": int(manifest["source_frames"]),
                "fps": float(manifest["fps"]), "truth": event,
            }
            print(f"rendered {name} frames={manifest['source_frames']}", flush=True)
        groups.append({
            "name": source_group["name"], "direction": "entry",
            "split": source_group["split"], "arms": arms,
        })

    result = {
        "kind": "synthetic_doorway_flow_source_freeze_v1",
        "source_render_plan_sha256": sha256(source).hexdigest(),
        "selection": "Three physically matched P034 entry/independent-no-crossing worlds with extra inside-edge sweep, selected before rendered predictions; unused seeds",
        "scope": "synthetic only, production P065 retained",
        "feature_policy": {
            "flow_shape": list(FLOW_SHAPE),
            "grid": list(GRID),
            "window_edges_ms": list(WINDOW_EDGES_MS),
            "ridge_alpha": RIDGE_ALPHA,
            "std_floor": STD_FLOOR,
        },
        "groups": groups,
    }
    freeze_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--render-plan", type=Path)
    parser.add_argument("--source-freeze", type=Path,
                        default=OUTPUT / "fresh-p034-rendered-sources-freeze.json")
    args = parser.parse_args()
    if bool(args.plan) == bool(args.render_plan):
        parser.error("exactly one of --plan or --render-plan is required")
    if args.plan:
        source = plan(args.plan)
        print(json.dumps({"plan": str(args.plan), "groups": len(source["groups"])}),
              flush=True)
    else:
        result = render(args.render_plan, args.source_freeze)
        print(json.dumps({"rendered_source_freeze": str(args.source_freeze),
                          "groups": len(result["groups"])}), flush=True)


if __name__ == "__main__":
    main()
