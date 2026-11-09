"""Synthetic upper bound: can anonymous visible foreground settle physical transfer?

Actor IDs are used only for rendering and validating source truth. Features
are formed from the pixelwise union of visible actor masks in each camera;
the model never observes actor IDs, tracks, or cross-camera associations.

Run `--freeze` first, commit the plan, then `--render`; scoring is separate.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from pipeline.passage.experiment.doorway_flow.fresh_holdout import _physical_pair
from pipeline.passage.experiment.doorway_flow.render_aliases import _manifest_crossings
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.rendered_observation import (
    _run_blender, build_owned_world_render_spec, discover_blender,
    rendered_frame_set_sha256, slice_owned_world_render_spec,
)


ROOT = Path(__file__).resolve().parents[4]
RENDERS = ROOT / "pipeline/passage/training/output/rendered-observation"
OUT = Path(__file__).with_name("output")
FPS = 15.0
WIDTH, HEIGHT = 320, 240

# Physically distinct train/holdout families, selected before reading masks or
# candidate events. Every family has its own true entry and no-crossing arm.
CASES = (
    (2026112301, "inside_passby", 2.42, 1.56, 0.85, "train"),
    (2026112303, "inside_camera_sweep_retreat_left", 2.52, 1.79, 1.30, "train"),
    (2026112305, "inside_passby", 2.68, 1.87, 0.95, "train"),
    (2026112307, "inside_camera_sweep_retreat_left", 2.80, 1.62, 1.40, "train"),
    (2026112309, "inside_passby", 2.98, 1.70, 1.10, "train"),
    (2026112311, "inside_camera_sweep_retreat_left", 2.63, 1.91, 0.78, "train"),
    (2026112313, "inside_camera_sweep_retreat_left", 2.46, 1.68, 1.50, "holdout"),
    (2026112315, "inside_passby", 2.88, 1.94, 0.90, "holdout"),
    (2026112317, "inside_passby", 3.02, 1.54, 1.35, "holdout"),
    (2026112319, "inside_camera_sweep_retreat_left", 2.73, 1.82, 1.05, "holdout"),
)


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _pair(case: dict):
    return _physical_pair(
        case["seed"], case["scenario"], case["x_m"],
        case["height_m"], case["speed_m_s"],
    )


def freeze(path: Path) -> dict:
    if path.exists():
        raise FileExistsError(path)
    cases = []
    for seed, scenario, x, height, speed, split in CASES:
        case = dict(seed=seed, scenario=scenario, x_m=x, height_m=height,
                    speed_m_s=speed, split=split, name=f"silhouette-{seed}")
        positive, negative, crossing_ms = _pair(case)
        start_ms = crossing_ms - 1450.0
        end_ms = crossing_ms + 1750.0
        if start_ms < 0 or any(
            end_ms >= max(actor.end_ms for actor in item.world.actors)
            for item in (positive, negative)
        ):
            raise AssertionError(f"invalid time window for {seed}")
        case.update(crossing_world_ms=round(crossing_ms, 6),
                    start_world_ms=round(start_ms, 6),
                    end_world_ms=round(end_ms, 6))
        cases.append(case)
    dependencies = {
        rel: _digest(ROOT / rel) for rel in (
            "pipeline/passage/training/observation_aliases.py",
            "pipeline/passage/training/worlds.py",
            "pipeline/passage/training/timing.py",
            "pipeline/passage/training/rendered_observation.py",
            "pipeline/passage/training/rendered_observation_blender.py",
            "pipeline/passage/experiment/doorway_flow/fresh_holdout.py",
        )
    }
    plan = {
        "kind": "anonymous_visible_silhouette_physical_pair_plan_v1",
        "scope": "Synthetic only, 6 train pairs and 4 unopened held-out pairs",
        "privacy": "Anonymous per-camera visible-actor union; actor IDs for source truth only",
        "camera_source_fps": FPS, "size": [WIDTH, HEIGHT],
        "cases": cases, "dependencies": dependencies,
        "production_action": "none_keep_P065",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return plan


def render(plan_path: Path, result_path: Path) -> dict:
    if result_path.exists():
        raise FileExistsError(result_path)
    frozen_bytes = plan_path.read_bytes()
    plan = json.loads(frozen_bytes)
    if plan["kind"] != "anonymous_visible_silhouette_physical_pair_plan_v1":
        raise ValueError("unsupported source plan")
    for path, expected in plan["dependencies"].items():
        if _digest(ROOT / path) != expected:
            raise AssertionError(f"source dependency changed after freeze: {path}")
    blender = discover_blender()
    groups = []
    for case in plan["cases"]:
        positive, control, crossing = _pair(case)
        if abs(crossing - case["crossing_world_ms"]) > 1e-4:
            raise AssertionError("physical world changed after freeze")
        arms = {}
        for name, item in (("positive", positive), ("control", control)):
            folder = RENDERS / case["name"] / name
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
                **spec.get("render_options", {}),
                "actor_instance_masks": True,
            }
            spec_file = folder / "render-spec.json"
            manifest_file = folder / "render-manifest.json"
            expected_spec = json.dumps(spec, indent=2) + "\n"
            if folder.exists():
                if (not spec_file.exists() or
                    spec_file.read_text(encoding="utf-8") != expected_spec or
                    not manifest_file.exists()):
                    raise AssertionError(f"partial/changed render (inspect manually): {folder}")
            else:
                folder.mkdir(parents=True)
                spec_file.write_text(expected_spec, encoding="utf-8")
                _run_blender(blender, spec_file)
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            crossings = _manifest_crossings(manifest)
            if len(crossings) != int(name == "positive"):
                raise AssertionError(f"bad physical source for {case['name']}/{name}")
            if crossings and (crossings[0]["direction"] != "entry" or
                              abs(crossings[0]["timestamp_ms"] +
                                  manifest["samples"][0]["world_source_frame"] * 1000 / FPS
                                  - crossing) > 70):
                raise AssertionError("rendered physical clock drifted")
            if len(manifest.get("actor_masks", [])) != (
                manifest["actor_count"] * manifest["source_frames"] * 2
            ):
                raise AssertionError("incomplete visible actor masks")
            mask_validity = validate_visible_actor_masks(folder, manifest)
            arms[name] = dict(
                scene=f"{case['name']}/{name}",
                manifest_sha256=_digest(manifest_file),
                frames_sha256=rendered_frame_set_sha256(folder, manifest),
                visible_mask_sha256=mask_validity["decoded_visible_mask_sha256"],
                source_frames=manifest["source_frames"], fps=manifest["fps"],
                truth=crossings[0] if crossings else None,
            )
            print(f"rendered {case['name']}/{name}", flush=True)
        groups.append(dict(name=case["name"], split=case["split"],
                           direction="entry", arms=arms))
    report = dict(
        kind="synthetic_doorway_flow_source_freeze_v1",
        source_render_plan_sha256=sha256(frozen_bytes).hexdigest(),
        selection="Frozen independent physical variants before mask-based candidate scoring",
        groups=groups, production_action="none_keep_P065",
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--freeze", type=Path)
    task.add_argument("--render", type=Path)
    parser.add_argument("--output", type=Path, default=OUT / "sources.json")
    args = parser.parse_args()
    if args.freeze:
        result = freeze(args.freeze)
        print(f"frozen {len(result['cases'])} source pairs")
    else:
        result = render(args.render, args.output)
        print(f"rendered {len(result['groups'])} source pairs")


if __name__ == "__main__":
    main()
