"""Freeze varied two-way physical synthetic sources before fitting new models.

Eight training and four complete development families. A family contains a
crossing arm and a physically matched retreat-control arm with identical
unrelated motion. All actor routes and camera poses are selected from fixed
seeds before rendering or opening predictions. This is training/development,
not an independent real-school qualification or production source.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

from pipeline.passage.experiment.doorway_flow.render_aliases import _manifest_crossings
from pipeline.passage.experiment.local_motion_transfer import (
    geometry_occlusion_sources as geometry,
    quiet_burst_sources as routes,
    stress_sources as stress,
)
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.rendered_observation import (
    _run_blender, build_owned_world_render_spec, discover_blender,
    rendered_frame_set_sha256, slice_owned_world_render_spec,
)


ROOT = Path(__file__).resolve().parents[4]
RECEIPTS = ROOT / "pipeline/passage/benchmark/receipts"
RENDERS = ROOT / "pipeline/passage/training/output/rendered-observation"
FPS = 15.
SIZE = (320, 240)
WORLD_END_MS = 8800.
SEEDS = tuple(2026125001 + 2*i for i in range(12))
PLAN = RECEIPTS / "viewpoint-diversity-source-plan-20261110.json"
SOURCE = RECEIPTS / "viewpoint-diversity-source-freeze-20261110.json"
DEPENDENCY_FILES = (
    "pipeline/passage/experiment/local_motion_transfer/viewpoint_diversity_sources.py",
    "pipeline/passage/experiment/local_motion_transfer/geometry_occlusion_sources.py",
    "pipeline/passage/experiment/local_motion_transfer/quiet_burst_sources.py",
    "pipeline/passage/experiment/local_motion_transfer/stress_sources.py",
    "pipeline/passage/training/rendered_observation.py",
    "pipeline/passage/training/rendered_observation_blender.py",
)


def sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def cases() -> list[dict]:
    result = []
    directions = (("entry", "exit"), ("exit", "entry"),
                  ("exit", "exit"), ("entry", "entry"))
    for index, seed in enumerate(SEEDS):
        randomizer = random.Random(seed)
        first, second = directions[index % len(directions)]
        result.append(dict(
            seed=seed, name=f"viewpoint-diversity-{seed}",
            split="train" if index < 8 else "development",
            first_direction=first, second_direction=second,
            control="both_retreat" if index % 2 else "second_retreat",
            first_x=round(randomizer.uniform(2.45, 3.13), 5),
            second_x=round(randomizer.uniform(2.45, 3.13), 5),
            first_height=round(randomizer.uniform(1.56, 1.93), 5),
            second_height=round(randomizer.uniform(1.55, 1.98), 5),
            first_cross_ms=round(randomizer.uniform(4000., 4850.), 4),
            delta_ms=round(randomizer.choice([-1., 1.])
                           * randomizer.uniform(465., 935.), 4),
            inside_yaw_deg=round(randomizer.uniform(-55., 24.), 4),
            outside_yaw_deg=round(randomizer.uniform(-19., 18.), 4),
            inside_hfov_deg=round(randomizer.uniform(105., 140.), 4),
            outside_hfov_deg=round(randomizer.uniform(84., 112.), 4),
            side_motion_start_ms=round(randomizer.uniform(2450., 4200.), 4),
            side_motion_x=round(randomizer.uniform(2.3, 3.55), 5),
            start_world_ms=0., end_world_ms=WORLD_END_MS,
            positive_directions=[first, second],
            control_directions=[] if index % 2 else [first],
        ))
    return result


def actors_for(case: dict) -> dict[str, tuple]:
    first = routes._person(
        "first", case["first_direction"], case["first_x"],
        case["first_height"], case["first_cross_ms"], retreat=False)
    second = routes._person(
        "second", case["second_direction"], case["second_x"],
        case["second_height"], case["first_cross_ms"] + case["delta_ms"],
        retreat=False)
    first_control = (
        routes._person("first", case["first_direction"], case["first_x"],
                       case["first_height"], case["first_cross_ms"],
                       retreat=True) if case["control"] == "both_retreat"
        else first)
    second_control = routes._person(
        "second", case["second_direction"], case["second_x"],
        case["second_height"], case["first_cross_ms"] + case["delta_ms"],
        retreat=True)
    x = case["side_motion_x"]
    start = case["side_motion_start_ms"]
    outside = stress._actor(
        "unrelated-outside", 1.76,
        ((0., x - .72, -.65), (.40, x + .24, -.65),
         (1., x + .8, -.65)), start=start, end=start + 2200.)
    inside = stress._actor(
        "unrelated-inside", 1.86,
        ((0., x + .67, .74), (.38, x - .15, .74),
         (1., x - .83, .74)), start=start + 520., end=start + 2520.)
    return dict(positive=(first, second, outside, inside),
                control=(first_control, second_control, outside, inside))


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("physical source plan already frozen")
    rows = cases()
    if (len(rows) != 12
        or [x["split"] for x in rows].count("train") != 8
        or [x["split"] for x in rows].count("development") != 4):
        raise AssertionError("train/development family split changed")
    for case in rows:
        for arm, actors in actors_for(case).items():
            truth = sorted(direction for direction, _ in stress._crossings(actors))
            expected = sorted(case["positive_directions"] if arm == "positive"
                              else case["control_directions"])
            if truth != expected:
                raise AssertionError(f"physical transfer plan invalid: {case['name']}/{arm}")
    result = dict(
        kind="physically_varied_training_and_development_plan_v1",
        date="2026-11-10", cases=rows,
        dependencies={name: sha(ROOT / name) for name in DEPENDENCY_FILES},
        camera_fps=FPS, resolution=list(SIZE),
        total_train_truths=sum(2+len(c["control_directions"])
                               for c in rows if c["split"] == "train"),
        total_development_truths=sum(2+len(c["control_directions"])
                                     for c in rows if c["split"] == "development"),
        required_development_gate={"min_tp": 8, "max_fp": 0},
        original_preservation_gate={"min_tp": 112, "max_fp": 1},
        model_thresholds={"entry": .95, "exit": .95},
        refractory_ms=400.,
        no_real_training_examples=True,
        reserve_whole_physical_development_families=True,
        independent_qualification_claim_allowed=False,
        production_action="none_keep_P065",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, sort_keys=True, indent=2)+"\n",
                    encoding="utf-8", newline="\n")
    return result


def render(plan_path: Path, source_path: Path) -> dict:
    if source_path.exists():
        raise FileExistsError("physical RGB source was already sealed")
    plan_data = plan_path.read_bytes()
    plan = json.loads(plan_data)
    if plan.get("kind") != "physically_varied_training_and_development_plan_v1":
        raise ValueError("unrecognized frozen source plan")
    if plan["cases"] != cases():
        raise AssertionError("source-world generator changed after selection")
    for name, value in plan["dependencies"].items():
        if sha(ROOT / name) != value:
            raise AssertionError(f"physical-source dependency drift: {name}")
    blender = discover_blender()
    groups = []
    for case in plan["cases"]:
        arms = {}
        for arm, actors in actors_for(case).items():
            folder = RENDERS / case["name"] / arm
            spec = build_owned_world_render_spec(
                output_dir=folder, actors=actors, fps=FPS,
                width=SIZE[0], height=SIZE[1], clip="Walk_Loop",
                animation_phase_seed=case["seed"],
                post_world_tail_ms=2700.)
            spec = slice_owned_world_render_spec(
                spec, output_dir=folder,
                world_start_ms=case["start_world_ms"],
                world_end_ms=case["end_world_ms"])
            geometry.shifted_cameras(spec, case)
            spec["render_options"] = {**spec.get("render_options", {}),
                                     "actor_instance_masks": True}
            encoded = json.dumps(spec, indent=2) + "\n"
            spec_path = folder / "render-spec.json"
            manifest_path = folder / "render-manifest.json"
            if folder.exists():
                if (not manifest_path.is_file() or not spec_path.is_file()
                    or spec_path.read_text(encoding="utf-8") != encoded):
                    raise AssertionError(f"partial/changed source render {folder}")
            else:
                folder.mkdir(parents=True)
                spec_path.write_text(encoded, encoding="utf-8", newline="\n")
                _run_blender(blender, spec_path)
            manifest = json.loads(manifest_path.read_bytes())
            actual = sorted(_manifest_crossings(manifest),
                            key=lambda e: (e["timestamp_ms"], e["actor_id"]))
            expected = case["positive_directions"] if arm == "positive" else case["control_directions"]
            if (sorted(t["direction"] for t in actual) != sorted(expected)
                or any(t["actor_id"] not in ("first", "second") for t in actual)):
                raise AssertionError(f"rendered physical actor truth drift: {folder}")
            masks = validate_visible_actor_masks(folder, manifest)
            # Visibility is source quality, not accuracy or an annotation of a
            # real person. An independently drawn synthetic physical crossing
            # should produce *some* camera pixels near the transfer instant.
            actor_indexes = {row["actor_id"]: i for i, row in enumerate(manifest["actors"])}
            for event in actual:
                crossing_frame = round(event["timestamp_ms"] * FPS / 1000.)
                for role in ("inside", "outside"):
                    if not any(b["role"] == role
                               and b["actor_index"] == actor_indexes[event["actor_id"]]
                               and abs(b["source_frame"] - crossing_frame) <= 15
                               for b in masks["visible_boxes"]):
                        raise ValueError(f"no visible physical transfer in {role}: {folder}")
            arms[arm] = dict(
                scene=f"{case['name']}/{arm}",
                manifest_sha256=sha(manifest_path),
                frames_sha256=rendered_frame_set_sha256(folder, manifest),
                source_frames=int(manifest["source_frames"]),
                fps=float(manifest["fps"]), truth_events=actual,
                masks_sha256=masks["decoded_visible_mask_sha256"],
            )
            print("source-bound", case["name"], arm,
                  "physical crossings", len(actual), flush=True)
        # The existing immutable flow extractors accept only train/holdout.
        # Preserve the authored 'development' split in the frozen physical
        # plan; encode that same reserved family set as 'holdout' on the
        # renderer-source wire without changing any physical trajectory.
        groups.append(dict(name=case["name"],
                           split=("train" if case["split"] == "train"
                                  else "holdout"),
                           direction="mixed", control_type=case["control"],
                           arms=arms))
    result = dict(
        kind="synthetic_doorway_flow_source_freeze_v1",
        source_render_plan_sha256=sha256(plan_data).hexdigest(),
        selection="Eight authored physical training and four reserved development families; varied viewpoint, timing, routes and same-side motion",
        groups=groups, production_action="none_keep_P065",
    )
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(json.dumps(result, sort_keys=True, indent=2)+"\n",
                           encoding="utf-8", newline="\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--render", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        print("froze", len(freeze(PLAN)["cases"]), "physical source families")
    else:
        print("sealed", len(render(PLAN, SOURCE)["groups"]), "physical source families")
