"""Preselect true exits, inside retreats and wrong-direction entries.

The entry-only RGB head has passed synthetic event gates, but a useful door
counter must also count physical exits. These sources are independently
preselected before training a new exit head. Actor IDs exist only for frozen
synthetic truth and rendered one-hot mask validation, not model inputs.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from pipeline.passage.experiment.local_motion_transfer import stress_sources as stress
from pipeline.passage.experiment.doorway_flow.render_aliases import _manifest_crossings
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.rendered_observation import (
    _run_blender, build_owned_world_render_spec, discover_blender,
    rendered_frame_set_sha256, slice_owned_world_render_spec,
)


ROOT = Path(__file__).resolve().parents[4]
RENDERS = ROOT / "pipeline/passage/training/output/rendered-observation"

# x, height, offset from crossing to start of clip, control, split. The
# offsets vary the physical crossing position within the model's source clock.
# Eight development pairs; four independently reserved event-level pairs.
CASES = (
    (2026113101, 2.06, 1.58, 1850., "inside_retreat", "train"),
    (2026113103, 2.79, 1.89, 2140., "entry", "train"),
    (2026113105, 2.43, 1.77, 1660., "inside_retreat", "train"),
    (2026113107, 2.67, 1.66, 2300., "entry", "train"),
    (2026113109, 2.22, 1.93, 1930., "inside_retreat", "train"),
    (2026113111, 2.95, 1.61, 1740., "entry", "train"),
    (2026113113, 2.53, 1.83, 2210., "inside_retreat", "train"),
    (2026113115, 2.38, 1.72, 2050., "entry", "train"),
    (2026113117, 2.89, 1.55, 1800., "inside_retreat", "holdout"),
    (2026113119, 2.16, 1.91, 2360., "entry", "holdout"),
    (2026113121, 2.73, 1.69, 1970., "inside_retreat", "holdout"),
    (2026113123, 2.51, 1.86, 1600., "entry", "holdout"),
)


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _cases():
    for seed, x, height, before, control, split in CASES:
        yield dict(seed=seed, name=f"physical-exit-{seed}", x_m=x,
                   height_m=height, window_before_ms=before,
                   control=control, split=split)


def _arms(case: dict):
    """Shared independent pedestrians plus one exit/negative target."""
    x = float(case["x_m"])
    height = float(case["height_m"])
    trajectory = ((0., x + .55, 2.15), (.18, x + .23, 1.00),
                  (.34, x, .35))
    exit_actor = stress._actor(
        "target", height, (*trajectory, (.49, x, 0.),
                           (.66, x - .23, -.88), (1., x - .45, -2.05)),
    )
    if case["control"] == "inside_retreat":
        control_actor = stress._actor(
            "target", height, (*trajectory, (.49, x, .14),
                               (.70, x + .29, 1.12), (1., x - .24, 2.08)),
        )
    elif case["control"] == "entry":
        control_actor = stress._actor(
            "target", height, ((0., x - .48, -2.10),
                               (.18, x - .20, -.95), (.34, x, -.36),
                               (.49, x, 0.), (.66, x + .24, .91),
                               (1., x + .43, 2.08)),
        )
    else:
        raise ValueError("unsupported physical exit control")
    # Reuse the already validated *same-side* independent goal walkers. They
    # are identical within each pair and do not themselves transfer sides.
    reference = stress._arms({**case, "control": "exit"})
    background = reference["positive"][1:]
    return {"positive": (exit_actor, *background),
            "control": (control_actor, *background)}


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError("physical exit source plan is immutable")
    cases = []
    for case in _cases():
        arms = _arms(case)
        positive = stress._crossings(arms["positive"])
        negative = stress._crossings(arms["control"])
        if len(positive) != 1 or positive[0][0] != "exit":
            raise AssertionError("the physical exit target is invalid")
        expected = ["entry"] if case["control"] == "entry" else []
        if [direction for direction, _ in negative] != expected or (
            negative and abs(negative[0][1] - positive[0][1]) > 1.
        ):
            raise AssertionError("physical control is not the declared direction")
        assert arms["positive"][1:] == arms["control"][1:]
        start = positive[0][1] - case["window_before_ms"]
        end = positive[0][1] + 1900.
        if start < 0 or end >= stress.END_MS:
            raise AssertionError("physical exit source exceeds declared clock")
        cases.append({**case, "crossing_world_ms": round(positive[0][1], 6),
                      "start_world_ms": round(start, 6),
                      "end_world_ms": round(end, 6)})
    deps = {
        relative: _digest(ROOT / relative)
        for relative in (
            "pipeline/passage/experiment/local_motion_transfer/exit_sources.py",
            "pipeline/passage/experiment/local_motion_transfer/stress_sources.py",
            "pipeline/passage/training/worlds.py",
            "pipeline/passage/training/rendered_observation.py",
            "pipeline/passage/training/rendered_observation_blender.py",
        )
    }
    plan = dict(kind="independent_exit_physical_source_plan_v1",
                camera_fps=stress.FPS, size=list(stress.SIZE),
                selection="Eight development and four untouched exit/control pairs; inside retreat and true-entry controls, independent motion on both camera sides; physical event credit only",
                cases=cases, dependencies=deps,
                no_cross_camera_identity=True,
                production_action="none_keep_P065")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return plan


def render(plan_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise FileExistsError("physical source freeze cannot be overwritten")
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    if plan.get("kind") != "independent_exit_physical_source_plan_v1":
        raise ValueError("unknown exit source plan")
    for path, digest in plan["dependencies"].items():
        if _digest(ROOT / path) != digest:
            raise AssertionError(f"source generator changed since freeze: {path}")
    blender = discover_blender()
    groups = []
    for case in plan["cases"]:
        arms = {}
        for arm, actors in _arms(case).items():
            folder = RENDERS / case["name"] / arm
            spec = build_owned_world_render_spec(
                output_dir=folder, actors=actors, fps=stress.FPS,
                width=stress.SIZE[0], height=stress.SIZE[1],
                clip="Walk_Loop", animation_phase_seed=case["seed"],
                post_world_tail_ms=0.,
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
                if (not spec_file.exists() or not manifest_file.exists() or
                    spec_file.read_text(encoding="utf-8") != encoded):
                    raise AssertionError(f"partial or changed source render: {folder}")
            else:
                folder.mkdir(parents=True)
                spec_file.write_text(encoded, encoding="utf-8")
                _run_blender(blender, spec_file)
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            truth = _manifest_crossings(manifest)
            expected = (["exit"] if arm == "positive" else
                        ["entry"] if case["control"] == "entry" else [])
            if [row["direction"] for row in truth] != expected:
                raise AssertionError("render physical crossing directions changed")
            if truth and abs(truth[0]["timestamp_ms"] +
                manifest["samples"][0]["world_source_frame"] * 1000 / stress.FPS -
                case["crossing_world_ms"]) > 70.:
                raise AssertionError("render physical clock misaligned")
            masks = validate_visible_actor_masks(folder, manifest)
            arms[arm] = dict(scene=f"{case['name']}/{arm}",
                             manifest_sha256=_digest(manifest_file),
                             frames_sha256=rendered_frame_set_sha256(folder, manifest),
                             visible_mask_sha256=masks["decoded_visible_mask_sha256"],
                             fps=float(manifest["fps"]),
                             source_frames=int(manifest["source_frames"]),
                             truth=truth[0] if truth else None)
            print(f"verified {case['name']}/{arm}", flush=True)
        groups.append(dict(name=case["name"], split=case["split"],
                           direction="exit", control_type=case["control"], arms=arms))
    data = dict(kind="synthetic_doorway_flow_source_freeze_v1",
                source_render_plan_sha256=sha256(raw).hexdigest(),
                selection="Frozen true exits versus inside retreats or genuine entries; background actors identical within pair",
                groups=groups, production_action="none_keep_P065")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    exclusive = parser.add_mutually_exclusive_group(required=True)
    exclusive.add_argument("--freeze", type=Path)
    exclusive.add_argument("--render", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.freeze:
        print(f"frozen {len(freeze(args.freeze)['cases'])} physical exit pairs")
    else:
        if not args.output:
            parser.error("render requires --output")
        print(f"verified {len(render(args.render, args.output)['groups'])} exit pairs")


if __name__ == "__main__":
    main()
