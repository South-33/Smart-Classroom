"""Freeze and render two-way doorway streams before scoring either motion head.

Every scene has two independently moving targets and unrelated same-side
traffic. Controls replace one or both transfers with a same-side retreat.
This deliberately tests multiplicity, not event-centered classification.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from pipeline.passage.experiment.doorway_flow.render_aliases import _manifest_crossings
from pipeline.passage.experiment.local_motion_transfer import stress_sources as stress
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.rendered_observation import (
    _run_blender, build_owned_world_render_spec, discover_blender,
    rendered_frame_set_sha256, slice_owned_world_render_spec,
)


ROOT = Path(__file__).resolve().parents[4]
RENDERS = ROOT / "pipeline/passage/training/output/rendered-observation"
FPS = stress.FPS
SIZE = stress.SIZE
DURATION_MS = 4600.0
ANCHOR_MS = 3400.0

# Frozen independently of both pre-trained heads. The two actors' delta is
# measured in physical source-clock milliseconds, not frame or track IDs.
CASES = (
    (2026114101, "entry", "exit", 150., "second_retreat"),
    (2026114103, "entry", "entry", 400., "second_retreat"),
    (2026114105, "exit", "exit", 400., "second_retreat"),
    (2026114107, "exit", "entry", 1050., "second_retreat"),
    (2026114109, "entry", "entry", 1700., "second_retreat"),
    (2026114111, "exit", "exit", 1700., "second_retreat"),
    (2026114113, "entry", "exit", -350., "both_retreat"),
    (2026114115, "exit", "entry", 250., "both_retreat"),
)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _target(name: str, direction: str, x: float, height: float,
            delta_ms: float, retreat: bool):
    if direction == "entry":
        points = ((0., x-.4, -2.15), (.25, x-.12, -.80),
                  (.40, x, -.28), (.49, x, -.10 if retreat else 0.),
                  (.65, x-.25, -1.10) if retreat else (.65, x+.20, .90),
                  (1., x-.45, -2.10) if retreat else (1., x+.35, 2.12))
    elif direction == "exit":
        points = ((0., x+.4, 2.15), (.25, x+.15, .85),
                  (.40, x, .28), (.49, x, .10 if retreat else 0.),
                  (.65, x+.24, 1.13) if retreat else (.65, x-.22, -.92),
                  (1., x+.40, 2.12) if retreat else (1., x-.38, -2.20))
    else:
        raise ValueError("invalid physical direction")
    crossing_ms = ANCHOR_MS + delta_ms
    start = crossing_ms - DURATION_MS * .49
    return stress._actor(name, height, points, start=start,
                         end=start + DURATION_MS)


def _arms(case: dict):
    seed = case["seed"]
    x1 = 2.05 + (seed % 3) * .10
    x2 = 2.78 - (seed % 4) * .08
    first = _target("first", case["first_direction"], x1, 1.62 + (seed % 4) * .08,
                    0., False)
    second = _target("second", case["second_direction"], x2,
                     1.73 + (seed % 3) * .07, case["delta_ms"], False)
    neg_first = (_target("first", case["first_direction"], x1,
                         first.height, 0., True)
                 if case["control"] == "both_retreat" else first)
    neg_second = _target("second", case["second_direction"], x2,
                         second.height, case["delta_ms"], True)
    # Keep the unrelated physical traffic identical in each paired arm.
    outside = stress._actor("outside-passby", 1.77,
                            ((0., .85, -1.1), (.50, 4.3, -1.1),
                             (1., 4.3, -1.1)), start=750., end=7600.)
    inside = stress._actor("inside-passby", 1.65,
                           ((0., 4.2, 1.6), (.50, 1.10, .45),
                            (1., 4.1, 1.8)), start=820., end=7600.)
    background = (outside, inside)
    return {"positive": (first, second, *background),
            "control": (neg_first, neg_second, *background)}


def _cases():
    for seed, first, second, delta, control in CASES:
        yield dict(seed=seed, name=f"two-way-{seed}",
                   first_direction=first, second_direction=second,
                   delta_ms=delta, control=control, split="holdout")


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("two-way source plan already exists")
    cases = []
    for case in _cases():
        actors = _arms(case)
        expected_positive = [case["first_direction"], case["second_direction"]]
        expected_control = ([] if case["control"] == "both_retreat"
                            else [case["first_direction"]])
        positive = sorted(stress._crossings(actors["positive"]))
        control = sorted(stress._crossings(actors["control"]))
        if sorted(direction for direction, _ in positive) != sorted(expected_positive):
            raise AssertionError("positive physical transfers do not match plan")
        if sorted(direction for direction, _ in control) != sorted(expected_control):
            raise AssertionError("control physical transfers do not match plan")
        for direction, t in positive:
            assert abs(t - ANCHOR_MS) < 75. or abs(t - ANCHOR_MS - case["delta_ms"]) < 75.
        start = min(t for _, t in positive) - 1900.
        end = max(t for _, t in positive) + 2200.
        if start < 0 or end > 7500.:
            raise AssertionError("two-way source bounds invalid")
        cases.append({**case, "start_world_ms": round(start, 6),
                      "end_world_ms": round(end, 6),
                      "positive_directions": expected_positive,
                      "control_directions": expected_control})
    dependencies = {
        name: digest(ROOT / name) for name in (
            "pipeline/passage/experiment/local_motion_transfer/two_way_sources.py",
            "pipeline/passage/experiment/local_motion_transfer/stress_sources.py",
            "pipeline/passage/training/worlds.py",
            "pipeline/passage/training/rendered_observation.py",
            "pipeline/passage/training/rendered_observation_blender.py",
        )
    }
    frozen = dict(kind="independent_two_way_physical_source_plan_v1",
                  cases=cases, dependencies=dependencies, camera_fps=FPS,
                  size=list(SIZE), training_or_threshold_selection_allowed=False,
                  evaluation="Full settled entry+exit actor-time event credit on untouched two-way streams",
                  production_action="none_keep_P065")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return frozen


def render(plan_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise FileExistsError("two-way source freeze already exists")
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    if plan.get("kind") != "independent_two_way_physical_source_plan_v1":
        raise ValueError("unknown physical source plan")
    for name, expected in plan["dependencies"].items():
        if digest(ROOT / name) != expected:
            raise AssertionError(f"frozen source generator changed: {name}")
    blender = discover_blender()
    groups = []
    for case in plan["cases"]:
        arms = {}
        for arm, actors in _arms(case).items():
            folder = RENDERS / case["name"] / arm
            spec = build_owned_world_render_spec(
                output_dir=folder, actors=actors, fps=FPS,
                width=SIZE[0], height=SIZE[1], clip="Walk_Loop",
                animation_phase_seed=case["seed"], post_world_tail_ms=0.)
            spec = slice_owned_world_render_spec(
                spec, output_dir=folder,
                world_start_ms=case["start_world_ms"],
                world_end_ms=case["end_world_ms"])
            spec["render_options"] = {**spec.get("render_options", {}),
                                      "actor_instance_masks": True}
            encoded = json.dumps(spec, indent=2) + "\n"
            spec_path = folder / "render-spec.json"
            manifest_path = folder / "render-manifest.json"
            if folder.exists():
                if not manifest_path.exists() or not spec_path.exists() or (
                    spec_path.read_text(encoding="utf-8") != encoded
                ):
                    raise AssertionError(f"partial or changed render: {folder}")
            else:
                folder.mkdir(parents=True)
                spec_path.write_text(encoded, encoding="utf-8")
                _run_blender(blender, spec_path)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            truth = sorted(_manifest_crossings(manifest),
                           key=lambda row: (row["timestamp_ms"], row["actor_id"]))
            if sorted(row["direction"] for row in truth) != sorted(
                case["positive_directions"] if arm == "positive"
                else case["control_directions"]
            ):
                raise AssertionError(f"rendered physical transfers differ: {folder}")
            if any(row["actor_id"] not in ("first", "second") for row in truth):
                raise AssertionError("independent background physically crossed")
            masks = validate_visible_actor_masks(folder, manifest)
            arms[arm] = dict(scene=f"{case['name']}/{arm}",
                             manifest_sha256=digest(manifest_path),
                             frames_sha256=rendered_frame_set_sha256(folder, manifest),
                             visible_mask_sha256=masks["decoded_visible_mask_sha256"],
                             source_frames=int(manifest["source_frames"]),
                             fps=float(manifest["fps"]), truth_events=truth)
            print(f"verified {case['name']}/{arm}: {len(truth)} physical crossings", flush=True)
        groups.append(dict(name=case["name"], split="holdout", direction="mixed",
                           control_type=case["control"], arms=arms))
    result = dict(kind="synthetic_doorway_flow_source_freeze_v1",
                  source_render_plan_sha256=sha256(raw).hexdigest(),
                  selection="Untouched full two-way streams with multiplicity, retreats and independent traffic",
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
        print(f"frozen {len(freeze(args.freeze)['cases'])} two-way pairs")
    else:
        if args.output is None:
            parser.error("render requires --output")
        print(f"verified {len(render(args.render, args.output)['groups'])} two-way pairs")


if __name__ == "__main__":
    main()
