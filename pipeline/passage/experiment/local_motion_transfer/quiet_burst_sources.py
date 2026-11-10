"""Freeze and render independent quiet/burst physical doorway streams.

Targets enter late after camera-quiet time. Short independent passers create
camera-local bursts, including near the physical crossing. No actor identity
or model prediction is used to choose the new source clock.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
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
WORLD_END_MS = 9900.0
# Fixed before model refitting, rendering or reading any challenger score.
CASES = (
    (2026116101, "entry", "exit", 450., "second_retreat", "early"),
    (2026116103, "exit", "entry", 750., "second_retreat", "overlap"),
    (2026116105, "entry", "entry", 610., "both_retreat", "early"),
    (2026116107, "exit", "exit", 1250., "second_retreat", "overlap"),
    (2026116109, "entry", "exit", -330., "both_retreat", "late"),
    (2026116111, "exit", "entry", 450., "second_retreat", "late"),
)


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _person(actor_id: str, direction: str, x: float, height: float,
            crossing_ms: float, *, retreat: bool):
    if direction == "entry":
        positions = ((0., x-.40, -2.15), (.25, x-.12, -.80),
                     (.40, x, -.28), (.49, x, -.10 if retreat else 0.),
                     (.65, x-.25, -1.10) if retreat else (.65, x+.20, .90),
                     (1., x-.45, -2.10) if retreat else (1., x+.35, 2.12))
    else:
        positions = ((0., x+.4, 2.15), (.25, x+.15, .85),
                     (.40, x, .28), (.49, x, .10 if retreat else 0.),
                     (.65, x+.24, 1.13) if retreat else (.65, x-.22, -.92),
                     (1., x+.4, 2.12) if retreat else (1., x-.38, -2.20))
    # Shift the physical crossing to 5.4-6.65 seconds after the quiet prefix.
    start = crossing_ms - 4600. * .49
    return stress._actor(actor_id, height, positions, start=start, end=start+4600.)


def _arms(case: dict):
    seed = case["seed"]
    x_first = 2.1+(seed%4)*.07
    x_second = 2.8-(seed%3)*.08
    first = _person("first", case["first_direction"], x_first,
                    1.66+(seed%3)*.08, 5600., retreat=False)
    second = _person("second", case["second_direction"], x_second,
                     1.72+(seed%4)*.06, 5600.+case["delta_ms"], retreat=False)
    no_first = (_person("first", case["first_direction"], x_first, first.height,
                        5600., retreat=True) if case["control"] == "both_retreat"
                else first)
    no_second = _person("second", case["second_direction"], x_second,
                        second.height, 5600.+case["delta_ms"], retreat=True)
    # The two short noncrossing passes create independent bursts, not a third
    # doorway transfer. Bursts may occur before or during the actual crossing.
    mode = case["burst"]
    times = {"early": (850., 2100.), "overlap": (4700., 5650.),
             "late": (6750., 8000.)}[mode]
    outside = stress._actor(
        "outside-burst", 1.84, ((0., .85, -1.13), (.48, 4.4, -1.13),
                                  (1., 4.45, -1.13)),
        start=times[0], end=times[0]+850.)
    inside = stress._actor(
        "inside-burst", 1.91, ((0., 4.28, .63), (.46, 1.13, .63),
                                (1., .87, .63)),
        start=times[1], end=times[1]+900.)
    return {"positive": (first, second, outside, inside),
            "control": (no_first, no_second, outside, inside)}


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("independent quiet/burst plan already exists")
    cases = []
    for seed, first, second, delta, control, burst in CASES:
        row = dict(seed=seed, name=f"quiet-burst-{seed}",
                   first_direction=first, second_direction=second,
                   delta_ms=delta, control=control, burst=burst, split="holdout")
        arms = _arms(row)
        positive = stress._crossings(arms["positive"])
        negative = stress._crossings(arms["control"])
        expected_neg = [] if control == "both_retreat" else [first]
        if sorted(d for d, _ in positive) != sorted([first, second]):
            raise AssertionError("positive physical truth invalid")
        if sorted(d for d, _ in negative) != sorted(expected_neg):
            raise AssertionError("control physical truth invalid")
        if any(not 4700. <= t <= 7500. for _, t in positive):
            raise AssertionError("physical crossing outside planned source window")
        cases.append({**row, "start_world_ms": 0.,
                      "end_world_ms": WORLD_END_MS,
                      "positive_directions": [first, second],
                      "control_directions": expected_neg})
    frozen = dict(kind="independent_quiet_burst_physical_source_plan_v1",
                  cases=cases, camera_fps=FPS, size=list(SIZE),
                  dependencies={name: digest(ROOT/name) for name in (
                      "pipeline/passage/experiment/local_motion_transfer/quiet_burst_sources.py",
                      "pipeline/passage/experiment/local_motion_transfer/stress_sources.py",
                      "pipeline/passage/training/worlds.py",
                      "pipeline/passage/training/rendered_observation.py",
                      "pipeline/passage/training/rendered_observation_blender.py",
                  )},
                  predeclared_gate=dict(min_tp=14, max_fp=0),
                  training_or_threshold_selection_allowed=False,
                  evaluation="Complete settled anonymous physical entries/exits, not model-window accuracy",
                  production_action="none_keep_P065")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(frozen, sort_keys=True, indent=2)+"\n", encoding="utf-8")
    return frozen


def render(plan_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise FileExistsError("immutable RGB source freeze already exists")
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    if plan.get("kind") != "independent_quiet_burst_physical_source_plan_v1":
        raise ValueError("unexpected source plan")
    for name, hash_value in plan["dependencies"].items():
        if digest(ROOT/name) != hash_value:
            raise AssertionError(f"frozen generator changed: {name}")
    blender = discover_blender()
    groups = []
    for case in plan["cases"]:
        arms = {}
        for arm, actors in _arms(case).items():
            folder = RENDERS/case["name"]/arm
            spec = build_owned_world_render_spec(
                output_dir=folder, actors=actors, fps=FPS,
                width=SIZE[0], height=SIZE[1], clip="Walk_Loop",
                animation_phase_seed=case["seed"], post_world_tail_ms=2700.)
            spec = slice_owned_world_render_spec(
                spec, output_dir=folder, world_start_ms=case["start_world_ms"],
                world_end_ms=case["end_world_ms"])
            spec["render_options"] = {**spec.get("render_options", {}),
                                      "actor_instance_masks": True}
            encoded = json.dumps(spec, indent=2)+"\n"
            spec_file = folder/"render-spec.json"
            manifest_file = folder/"render-manifest.json"
            if folder.exists():
                if (not spec_file.exists() or not manifest_file.exists() or
                    spec_file.read_text(encoding="utf-8") != encoded):
                    raise AssertionError(f"partial or changed source render: {folder}")
            else:
                folder.mkdir(parents=True)
                spec_file.write_text(encoded, encoding="utf-8")
                _run_blender(blender, spec_file)
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            truth = sorted(_manifest_crossings(manifest),
                           key=lambda row: (row["timestamp_ms"], row["actor_id"]))
            expected = case["positive_directions"] if arm == "positive" else case["control_directions"]
            if sorted(row["direction"] for row in truth) != sorted(expected):
                raise AssertionError("physical truth changed after RGB render")
            if any(row["actor_id"] not in ("first", "second") for row in truth):
                raise AssertionError("background burst crossed the physical door")
            masks = validate_visible_actor_masks(folder, manifest)
            arms[arm] = dict(scene=f"{case['name']}/{arm}",
                             manifest_sha256=digest(manifest_file),
                             frames_sha256=rendered_frame_set_sha256(folder, manifest),
                             visible_mask_sha256=masks["decoded_visible_mask_sha256"],
                             source_frames=int(manifest["source_frames"]),
                             fps=float(manifest["fps"]), truth_events=truth)
            print(f"verified {case['name']}/{arm}: {len(truth)} physical crossings", flush=True)
        groups.append(dict(name=case["name"], split="holdout", direction="mixed",
                           control_type=case["control"], arms=arms))
    report = dict(kind="synthetic_doorway_flow_source_freeze_v1",
                  source_render_plan_sha256=sha256(raw).hexdigest(),
                  selection="Six unseen long quiet/source bursts and close two-way crossing control pairs",
                  groups=groups, production_action="none_keep_P065")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n",encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", type=Path)
    mode.add_argument("--render", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze:
        print(f"frozen {len(freeze(args.freeze)['cases'])} quiet/burst pairs")
    else:
        if args.output is None:
            parser.error("render requires --output")
        print(f"verified {len(render(args.render, args.output)['groups'])} quiet/burst pairs")


if __name__ == "__main__":
    main()
