"""Map reviewed real failures to executable, independently seeded synthetic families."""

from __future__ import annotations

import argparse
import json
import hashlib
import math
import random
import re
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.worlds import Actor, CrowdedWorld, Scene, actor_state


FAILURE_TYPES = (
    "false_negative",
    "false_positive",
    "high_confidence_error",
    "low_confidence_correct",
    "duplicate_crossing",
    "late_crossing",
    "direction_error",
    "other",
)
TRUTH_VALUES = ("crossing", "no_crossing")
CAMERA_ROLES = ("both", "inside", "outside")
SCENARIOS = (
    "entry", "exit", "inside_edge_entry_left", "inside_edge_entry_right",
    "near_jamb_entry", "near_jamb_exit",
    "inside_edge_exit_left", "inside_edge_exit_right",
    "inside_camera_sweep_retreat_left", "inside_camera_approach_return_left",
    "inside_camera_approach_then_exit_left",
    "outside_wide_passby",
    "hall_passby", "hall_retreat",
    "inside_passby", "inside_retreat", "inside_edge_linger", "outside_edge_linger",
    "hidden_entry_prefix_retreat", "inside_entry_suffix",
    "hidden_exit_prefix_retreat", "outside_exit_suffix",
    "exit_return_entry",
    "goal_walk",
)


def build_failure_spec(
    *,
    case_id: str,
    source: str,
    failure_type: str,
    truth: str,
    camera_role: str,
    start_ms: float | None,
    end_ms: float | None,
    notes: str | None,
) -> dict[str, object]:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", case_id):
        raise ValueError("case_id must be a non-empty file-safe identifier")
    if not source.strip():
        raise ValueError("source must not be empty")
    if failure_type not in FAILURE_TYPES or truth not in TRUTH_VALUES or camera_role not in CAMERA_ROLES:
        raise ValueError("unknown failure_type, truth, or camera_role")
    for value in (start_ms, end_ms):
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError("interval times must be finite and non-negative")
    if start_ms is not None and end_ms is not None and end_ms < start_ms:
        raise ValueError("end_ms must be >= start_ms")

    return {
        "schema_version": 2,
        "mode": "passage-real-failure-reconstruction",
        "case_id": case_id,
        "real_evidence": {
            "source": source,
            "camera_role": camera_role,
            "interval_ms": {"start": start_ms, "end": end_ms},
            "truth": truth,
            "failure_type": failure_type,
            "notes": notes,
        },
        "observation_contract": {
            "inspect": [
                "person bbox/confidence",
                "pose keypoints/confidence/missingness",
                "local track lifecycle",
                "camera role/source timing",
                "model crossing probability",
            ],
            "runtime_inputs_must_not_include": [
                "real truth label",
                "synthetic actor id",
                "person identity",
                "hand-authored failure label",
            ],
        },
        "synthetic_family": {
            "status": "needs_reconstruction",
            "mechanism": None,
            "generator": {
                "actors": [{
                    "scenario": None,
                    "x": [2.0, 2.7],
                    "height_m": [1.45, 1.95],
                    "start_ms": [300.0, 700.0],
                    "speed_m_s": [0.7, 2.0],
                    "motion_style": ["normal", "wide_stride", "run"],
                }],
                "pose": {},
                "cadence": {},
                "camera": {},
                "visibility": {},
                "detector_artifacts": {},
                "detector": {},
                "fps": [10.0, 30.0],
            },
            "variation_axes": [
                "height_m",
                "speed_m_s",
                "motion_style/gait",
                "trajectory/doorway position",
                "actor timing and spacing",
                "occlusion/crowding",
                "camera source skew/cadence",
                "detector confidence/drop/duplicate/merge",
                "pose confidence/drop/corruption",
            ],
            "acceptance": [
                "at least one deterministic synthetic seed reproduces the real failure mechanism before retraining",
                "the family expands around the base case instead of encoding one exact recording",
                "retrained model fixes the real case",
                "independent synthetic and reviewed-real regressions do not worsen",
            ],
        },
        "next_steps": [
            "inspect the bounded real interval with dev.ps1 validate video inspect/zoom",
            "describe the mechanism from bbox+pose+timing evidence",
            "fill generator.actors scenario and ranges; add actors for crowding and supported perception profile overrides",
            "use curriculum/train --family-spec with independent split seeds; real evidence is provenance only",
            "prove the pre-training model fails on that synthetic family",
            "expand variation axes, retrain, and rerun real plus synthetic regressions",
        ],
    }


def _numeric(value: Any, rng: random.Random) -> float:
    if isinstance(value, list):
        if len(value) != 2:
            raise ValueError("numeric ranges must be [minimum, maximum]")
        low, high = float(value[0]), float(value[1])
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            raise ValueError("numeric ranges must be finite and ordered")
        return rng.uniform(low, high)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("synthetic parameters must be finite")
    return result


def _profile(values: Mapping[str, Any], rng: random.Random) -> dict[str, Any]:
    result = {}
    for key, value in values.items():
        if key == "forced_actor_blackout_progress":
            if not isinstance(value, list):
                raise ValueError("forced_actor_blackout_progress must be a list")
            rows = []
            for raw in value:
                if not isinstance(raw, list) or len(raw) != 4:
                    raise ValueError(
                        "forced actor blackout rows must be [role, actor_id, start_progress, end_progress]"
                    )
                role, actor_id, start, end = raw
                rows.append(
                    (
                        str(role),
                        str(actor_id),
                        _numeric(start, rng),
                        _numeric(end, rng),
                    )
                )
            result[key] = tuple(rows)
        elif key.endswith("_frames"):
            bounds = value if isinstance(value, list) else [value, value]
            if len(bounds) != 2 or any(not math.isfinite(float(v)) or float(v) != int(v) for v in bounds):
                raise ValueError(f"{key} requires integer frame counts")
            result[key] = rng.randint(int(bounds[0]), int(bounds[1]))
        else:
            result[key] = value if isinstance(value, str) else _numeric(value, rng)
    return result


def actor_at_speed(actor: Actor, speed_m_s: float) -> Actor:
    """Set mean path speed in m/s; preserve the scenario's acceleration/turns.

    Numeric path integration uses the same world trajectory that supplies truth.
    This is a procedural speed control, not a measured human gait model.
    """
    if not math.isfinite(speed_m_s) or speed_m_s <= 0:
        raise ValueError("speed_m_s must be finite and positive")
    points = [actor_state(actor, actor.start_ms + (actor.end_ms - actor.start_ms) * i / 256)[0]
              for i in range(257)]
    distance = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    if distance <= 0:
        raise ValueError("speed control requires a nonzero trajectory")
    duration = distance / speed_m_s * 1000.0
    if not 100.0 <= duration <= 60_000.0:
        raise ValueError("generated actor duration must stay within 0.1 to 60 seconds")
    return replace(actor, end_ms=actor.start_ms + duration)


def validate_family_specs(specs: Sequence[Mapping[str, Any]]) -> None:
    """Apply exclusions before generation or reuse of a previously built cache."""
    for spec in specs:
        if spec.get("schema_version") != 2 or spec.get("mode") != "passage-real-failure-reconstruction":
            raise ValueError("family spec must use reconstruction schema_version 2")
        if spec["synthetic_family"].get("status") == "rejected":
            raise ValueError(f"rejected reconstruction family cannot be used: {spec['case_id']}")


def load_family_specs(paths: Sequence[Path]) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    skipped: list[str] = []
    for path in paths:
        is_directory = path.is_dir()
        members = sorted(path.glob("*.json")) if is_directory else [path]
        if not members:
            raise ValueError(f"family directory contains no JSON specs: {path}")
        for member in members:
            spec = json.loads(member.read_text(encoding="utf-8-sig"))
            if is_directory and spec.get("synthetic_family", {}).get("status") == "rejected":
                skipped.append(str(member))
                continue
            validate_family_specs([spec])
            specs.append(spec)
    if skipped:
        warnings.warn("Skipped rejected reconstruction families: " + ", ".join(skipped), stacklevel=2)
    if paths and not specs:
        raise ValueError("no usable reconstruction families in the requested paths")
    ids = [spec["case_id"] for spec in specs]
    if len(set(ids)) != len(ids):
        raise ValueError("family case_ids must be unique")
    return specs


def generate_family(spec: Mapping[str, Any], *, count: int, split: str, base_seed: int):
    """Yield worlds + observation options. No real rows or real labels are consumed."""
    from pipeline.passage.training.curriculum import CurriculumWorld
    from pipeline.passage.training.motion import MOTION_STRESS_STYLES, NORMAL_MOTION_STYLES
    from pipeline.passage.training.synthetic import (
        SyntheticCadenceProfile,
        SyntheticDetectorArtifactProfile,
        SyntheticPoseProfile,
        SyntheticVisibilityProfile,
    )
    from pipeline.passage.training.worlds import synthetic_observation_stress
    from pipeline.passage.training.crowd_motion import GoalWalker, simulate_goal_walkers

    validate_family_specs([spec])
    case_id = str(spec["case_id"])
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", case_id) or not split.strip() or count < 1:
        raise ValueError("valid case_id, split and positive family count are required")
    generator = spec["synthetic_family"]["generator"]
    if set(generator) - {
        "actors", "pose", "cadence", "camera", "visibility",
        "detector_artifacts", "detector", "fps", "simulation_seconds",
    }:
        raise ValueError("unknown generator fields; use synthetic parameters, never recorded observations")
    actor_specs = generator["actors"]
    if not isinstance(actor_specs, list) or not 1 <= len(actor_specs) <= 30:
        raise ValueError("generator requires 1 to 30 actor specifications")
    styles = {style.name for style in (*MOTION_STRESS_STYLES, *NORMAL_MOTION_STYLES)}
    for index in range(count):
        seed = int.from_bytes(hashlib.sha256(f"{base_seed}:{split}:{case_id}:{index}".encode()).digest()[:8], "big")
        rng = random.Random(seed)
        actors, motion, walkers = [], {}, []
        scene = Scene()
        for actor_index, params in enumerate(actor_specs):
            if set(params) - {
                "scenario", "x", "height_m", "start_ms", "speed_m_s", "motion_style",
                "near_offset_x_m", "near_y_m", "sweep_width_m", "sweep_depth_m",
                "exit_crossing_offset_x_m", "retreat_x_m", "retreat_y_m",
                "entry_excursion_x_m", "entry_excursion_y_m",
                "entry_source_y_m",
                "start_y_m", "goal_x_m", "goal_y_m", "body_radius_m",
                "task", "seated_probability",
            }:
                raise ValueError("unknown actor fields; recorded boxes/poses are not synthetic parameters")
            scenario = params.get("scenario")
            if scenario not in SCENARIOS:
                raise ValueError(f"map the reviewed mechanism to a supported scenario: {SCENARIOS}")
            height = _numeric(params.get("height_m", 1.7), rng)
            start = _numeric(params.get("start_ms", 300.0), rng)
            if not 0.5 <= height <= 2.5 or not 0 <= start <= 30_000:
                raise ValueError("height_m must be 0.5..2.5 and start_ms 0..30000")
            actor = Actor(
                actor_id=f"actor-{actor_index}",
                scenario=scenario,
                x=_numeric(params.get("x", 2.35), rng),
                height=height,
                start_ms=start,
                end_ms=start + 4000.0,
                near_offset_x_m=_numeric(params.get("near_offset_x_m", 0.55), rng),
                near_y_m=_numeric(params.get("near_y_m", 0.36), rng),
                sweep_width_m=_numeric(params.get("sweep_width_m", 0.28), rng),
                sweep_depth_m=_numeric(params.get("sweep_depth_m", 0.06), rng),
                exit_crossing_offset_x_m=_numeric(
                    params.get("exit_crossing_offset_x_m", 0.0), rng
                ),
                retreat_x_m=_numeric(params.get("retreat_x_m", 1.65), rng),
                retreat_y_m=_numeric(params.get("retreat_y_m", 1.20), rng),
                entry_excursion_x_m=_numeric(params.get("entry_excursion_x_m", 0.0), rng),
                entry_excursion_y_m=_numeric(params.get("entry_excursion_y_m", 0.0), rng),
                entry_source_y_m=_numeric(params.get("entry_source_y_m", -1.45), rng),
            )
            if actor.sweep_width_m <= 0.0:
                raise ValueError("synthetic sweep_width_m must be positive")
            if actor.entry_excursion_x_m < 0.0 or actor.entry_excursion_y_m < 0.0:
                raise ValueError("synthetic entry excursion distances must be non-negative")
            if scenario in {"inside_edge_entry_left", "inside_edge_entry_right"} and not (
                -1.45 <= actor.entry_source_y_m < 0.0
            ):
                raise ValueError(
                    "synthetic edge-entry source depth must remain outside the partition "
                    "within -1.45 <= entry_source_y_m < 0"
                )
            if scenario in {
                "inside_edge_exit_left",
                "inside_edge_exit_right",
                "inside_camera_approach_then_exit_left",
            }:
                if scenario == "inside_camera_approach_then_exit_left":
                    crossing_x = actor.x - actor.exit_crossing_offset_x_m
                else:
                    side = 1.0 if scenario.endswith("_left") else -1.0
                    crossing_x = actor.x + side * actor.exit_crossing_offset_x_m
                scene = Scene()
                if not scene.doorway_min_x <= crossing_x <= scene.doorway_max_x:
                    raise ValueError(
                        "synthetic reconstructed exit crossing must remain inside the doorway"
                    )
            if scenario in {
                "inside_edge_exit_left",
                "inside_edge_exit_right",
                "inside_camera_sweep_retreat_left",
                "inside_camera_approach_return_left",
                "inside_camera_approach_then_exit_left",
            } and actor.near_y_m <= 0.0:
                raise ValueError("inside near-camera sweeps require positive near_y_m")
            if scenario == "outside_wide_passby" and actor.near_y_m >= 0.0:
                raise ValueError("outside_wide_passby requires negative near_y_m")
            speed = _numeric(params.get("speed_m_s", 1.2), rng)
            if scenario == "goal_walk":
                task = params.get("task", "move")
                if task not in ("move", "stay"):
                    raise ValueError("goal_walk task must be move or stay")
                required = {"start_y_m"} if task == "stay" else {"start_y_m", "goal_x_m", "goal_y_m"}
                if not required <= params.keys():
                    raise ValueError("goal_walk requires start_y_m, goal_x_m and goal_y_m")
                position = (actor.x, _numeric(params["start_y_m"], rng))
                seated_probability = _numeric(params.get("seated_probability", 0), rng)
                if not 0 <= seated_probability <= 1 or (seated_probability and task != "stay"):
                    raise ValueError("seated_probability requires a stay task and probability 0..1")
                actor = replace(actor, seated=rng.random() < seated_probability)
                walkers.append(GoalWalker(actor=actor, start=position,
                    destination=position if task == "stay" else (_numeric(params["goal_x_m"], rng), _numeric(params["goal_y_m"], rng)),
                    speed_m_s=speed, radius_m=_numeric(params.get("body_radius_m", 0.24), rng)))
                actors.append(actor)
            else:
                if {"start_y_m", "goal_x_m", "goal_y_m", "body_radius_m", "task", "seated_probability"} & params.keys():
                    raise ValueError("floor start/goal fields require goal_walk")
                actors.append(actor_at_speed(actor, speed))
            style = params.get("motion_style", "normal")
            style = rng.choice(style) if isinstance(style, list) and style else style
            if not isinstance(style, str) or style not in styles:
                raise ValueError(f"unknown motion style: {style!r}")
            motion[actor.actor_id] = style
        if walkers:
            if len(walkers) != len(actors):
                raise ValueError("all actors in a dynamic family must use goal_walk so interaction is simulated jointly")
            from pipeline.passage.training.crowd_motion import scene_for_walkers
            scene = scene_for_walkers(walkers, seed=seed)
            actors = list(simulate_goal_walkers(walkers, seed=seed,
                          seconds=_numeric(generator.get("simulation_seconds", 12.0), rng), scene=scene))
            motion = {actor.actor_id: motion[actor.actor_id] for actor in actors}
        elif "simulation_seconds" in generator:
            raise ValueError("simulation_seconds requires goal_walk actors")
        options = {
            name: _profile(generator.get(name, {}), rng)
            for name in (
                "pose", "cadence", "camera", "visibility",
                "detector_artifacts", "detector",
            )
        }
        # Construct profiles now so typos/invalid values fail before expensive generation.
        for name, cls in (("pose", SyntheticPoseProfile), ("cadence", SyntheticCadenceProfile),
                          ("visibility", SyntheticVisibilityProfile),
                          ("detector_artifacts", SyntheticDetectorArtifactProfile)):
            cls(**options[name])
        replace(synthetic_observation_stress(seed), **options["detector"])
        for key, value in options["detector"].items():
            if isinstance(value, (float, int)) and (value < 0 or ("probability" in key and value > 1)):
                raise ValueError(f"invalid detector stress parameter: {key}")
        camera_keys = {
            "inside_yaw_offset_deg", "inside_pitch_deg", "inside_hfov_deg",
            "outside_yaw_offset_deg", "outside_pitch_deg", "outside_hfov_deg",
        }
        unknown_camera = set(options["camera"]) - camera_keys
        if unknown_camera:
            raise ValueError(f"unknown camera-domain fields: {sorted(unknown_camera)!r}")
        options["motion_styles"] = motion
        options["fps"] = _numeric(generator.get("fps", 30.0), rng)
        if not 1.0 <= options["fps"] <= 60.0:
            raise ValueError("fps must be within 1..60; use cadence gaps for bursty timing")
        world = CrowdedWorld(world_id=f"{split}:{case_id}:{index}:{seed}", split=split, seed=seed,
                             pattern="reconstruction", actors=tuple(actors), scene=scene)
        yield CurriculumWorld(family=f"reconstruction:{case_id}", world=world, observation_options=options)


def spec_from_review(review_path: Path, finding_id: str) -> dict[str, Any]:
    review = json.loads(review_path.read_text(encoding="utf-8"))
    matches = [item for item in review.get("findings", []) if item.get("case_id") == finding_id]
    if len(matches) != 1:
        raise ValueError("finding must identify exactly one reviewed finding")
    finding = matches[0]
    if finding.get("status") != "reviewed":
        raise ValueError("finding status must be reviewed; an unreviewed proposal is not truth")
    spec = build_failure_spec(case_id=finding_id, source=str(review["session"]),
                              failure_type=finding["failure_type"], truth=finding["truth"],
                              camera_role=finding.get("camera_role", "both"),
                              start_ms=float(finding["start_seconds"]) * 1000,
                              end_ms=float(finding["end_seconds"]) * 1000,
                              notes=finding.get("notes"))
    spec["real_evidence"]["review"] = str(review_path.resolve())
    spec["real_evidence"]["review_sha256"] = hashlib.sha256(review_path.read_bytes()).hexdigest()
    spec["real_evidence"]["source_fingerprints"] = review.get("source_fingerprints", [])
    return spec


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, help="video inspect review.json with a reviewed finding")
    parser.add_argument("--finding", help="case_id in --review")
    parser.add_argument("--case-id")
    parser.add_argument("--source", help="recording/session/evaluation-row reference")
    parser.add_argument("--failure-type", choices=FAILURE_TYPES)
    parser.add_argument("--truth", choices=TRUTH_VALUES)
    parser.add_argument("--scenario", choices=SCENARIOS, help="explicit synthetic mechanism; never inferred from the real label")
    parser.add_argument("--camera-role", choices=CAMERA_ROLES, default="both")
    parser.add_argument("--start-ms", type=float)
    parser.add_argument("--end-ms", type=float)
    parser.add_argument("--notes")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    if args.review:
        if not args.finding or any((args.case_id, args.source, args.failure_type, args.truth)):
            parser.error("use --review with --finding, or supply the explicit case fields")
    elif not all((args.case_id, args.source, args.failure_type, args.truth)):
        parser.error("provide --review/--finding or --case-id/--source/--failure-type/--truth")

    try:
        spec = spec_from_review(args.review, args.finding) if args.review else build_failure_spec(
            case_id=args.case_id,
            source=args.source,
            failure_type=args.failure_type,
            truth=args.truth,
            camera_role=args.camera_role,
            start_ms=args.start_ms,
            end_ms=args.end_ms,
            notes=args.notes,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.scenario:
        spec["synthetic_family"]["generator"]["actors"][0]["scenario"] = args.scenario

    rendered = json.dumps(spec, indent=2, sort_keys=False) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
