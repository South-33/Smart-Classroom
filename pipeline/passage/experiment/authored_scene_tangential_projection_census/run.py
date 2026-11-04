"""Compare tangential source projection in legacy and authored scene frames.

This is a synthetic-only information gate.  It does not run detector, tracker,
Passage, or reviewed-real data.  The same generator seed is evaluated twice:
once with the historical implicit partition/camera centering and once with the
checked-in classroom solids plus authored lens-front coordinates.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.training.classroom_scene import CLASSROOM_REFERENCE, reference_classroom
from pipeline.passage.training.crowd_motion import _wall_clear
from pipeline.passage.training.geometry import project_visible_body, recording_constrained_cameras
from pipeline.passage.training.physical_worlds import Scene, articulated_body_points
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.worlds import (
    Actor,
    CrowdedWorld,
    _TANGENTIAL_BODY_CLEARANCE_M,
    actor_state,
    generate_tangential_edge_transfer_worlds,
    truth_for_crowded_world,
)


ROOT = Path(__file__).resolve().parents[4]
FREEZE = ROOT / "pipeline/passage/benchmark/receipts/authored-scene-tangential-projection-census-v1-freeze-20261104.json"
RESULT = ROOT / "pipeline/passage/benchmark/receipts/authored-scene-tangential-projection-census-v1-20261104.json"

SCIENTIFIC_SEED = 2026119401
PAIR_COUNT = 12
SPLIT = "authored-scene-tangential-projection-v1"
FPS = 15.0
TARGET_CROSSING_MS = 3000.0
BASELINE_BEFORE_MS = 1500.0
MID_BEFORE_MS = 500.0
PROFILE_TOLERANCE_MS = 150.0
AUTHORED_PASS_MIN = 8
AUTHORED_GAIN_OVER_LEGACY_MIN = 3

GATE = {
    "pair_count": PAIR_COUNT,
    "authored_mechanism_pairs_min": AUTHORED_PASS_MIN,
    "authored_gain_over_legacy_min": AUTHORED_GAIN_OVER_LEGACY_MIN,
    "all_authored_physical_required": True,
    "all_authored_baseline_controls_exact_required": True,
}


def _route_points(actor: Actor) -> tuple[tuple[float, float], ...]:
    return tuple((float(row[1]), float(row[2])) for row in actor.floor_trajectory)


def _extend_actor(actor: Actor, *, lead_ms: float) -> Actor:
    duration_ms = float(actor.end_ms) - float(actor.start_ms)
    rows = tuple(actor.floor_trajectory)
    if duration_ms <= 0.0 or len(rows) < 2 or actor.floor_headings:
        raise RuntimeError("tangential actor cannot be extended causally")
    first = (float(rows[0][1]), float(rows[0][2]))
    second = (float(rows[1][1]), float(rows[1][2]))
    segment_m = math.dist(first, second)
    segment_ms = (float(rows[1][0]) - float(rows[0][0])) * duration_ms
    if segment_m <= 1e-9 or segment_ms <= 1e-9:
        raise RuntimeError("tangential actor has degenerate initial movement")
    speed_m_s = segment_m / (segment_ms / 1000.0)
    lead_distance_m = speed_m_s * float(lead_ms) / 1000.0
    start = (
        first[0] + (first[0] - second[0]) / segment_m * lead_distance_m,
        first[1] + (first[1] - second[1]) / segment_m * lead_distance_m,
    )
    new_duration_ms = duration_ms + float(lead_ms)
    trajectory = [(0.0, *start)]
    trajectory.extend(
        (
            (float(lead_ms) + float(row[0]) * duration_ms) / new_duration_ms,
            float(row[1]),
            float(row[2]),
        )
        for row in rows
    )
    return replace(
        actor,
        x=float(start[0]),
        start_ms=0.0,
        end_ms=new_duration_ms,
        floor_trajectory=tuple(trajectory),
    )


def _extended_pair(
    positive_world: CrowdedWorld,
    control_world: CrowdedWorld,
) -> tuple[Actor, Actor, float, float]:
    raw_truth = tuple(truth_for_crowded_world(positive_world))
    if len(raw_truth) != 1 or raw_truth[0].direction != "exit":
        raise RuntimeError("positive tangential world lost single exit truth")
    positive_raw = positive_world.actors[0]
    control_raw = control_world.actors[0]
    original_crossing_ms = float(raw_truth[0].timestamp_ms) - float(positive_raw.start_ms)
    lead_ms = TARGET_CROSSING_MS - original_crossing_ms
    if lead_ms <= 0.0:
        raise RuntimeError("tangential crossing already exceeds target clock")
    positive = _extend_actor(positive_raw, lead_ms=lead_ms)
    control = _extend_actor(control_raw, lead_ms=lead_ms)
    pos_rows = tuple(positive.floor_trajectory)
    ctl_rows = tuple(control.floor_trajectory)
    shared = 0
    for left, right in zip(pos_rows, ctl_rows):
        if any(abs(float(a) - float(b)) > 1e-9 for a, b in zip(left, right)):
            break
        shared += 1
    if shared < 4 or shared >= min(len(pos_rows), len(ctl_rows)):
        raise RuntimeError("extended pair lost matched source prefix")
    branch_ms = float(pos_rows[shared - 1][0]) * float(positive.end_ms)
    positive_truth = tuple(
        truth_for_crowded_world(
            CrowdedWorld("projection-positive", SPLIT, positive_world.seed, "exit", (positive,), positive_world.scene)
        )
    )
    control_truth = tuple(
        truth_for_crowded_world(
            CrowdedWorld("projection-control", SPLIT, control_world.seed, "turnback", (control,), control_world.scene)
        )
    )
    if (
        len(positive_truth) != 1
        or abs(float(positive_truth[0].timestamp_ms) - TARGET_CROSSING_MS) > 1e-6
        or control_truth
    ):
        raise RuntimeError("extended pair truth changed")
    return positive, control, branch_ms, float(positive_truth[0].timestamp_ms)


def _path_clear(actor: Actor, scene: Scene) -> bool:
    points = _route_points(actor)
    return all(
        _wall_clear(left, right, _TANGENTIAL_BODY_CLEARANCE_M, scene)
        for left, right in zip(points, points[1:])
    )


def _projection_rows(actor: Actor, scene: Scene, crossing_ms: float) -> list[dict[str, float]]:
    camera = recording_constrained_cameras(scene=scene)["inside"]
    rows: list[dict[str, float]] = []
    last_frame = int(math.floor(crossing_ms * FPS / 1000.0 + 1e-9))
    for frame_index in range(last_frame + 1):
        timestamp_ms = frame_index / FPS * 1000.0
        state = actor_state(actor, timestamp_ms)
        if state is None:
            continue
        position, heading = state
        body = articulated_body_points(
            position,
            height=float(actor.height),
            heading=heading,
            gait_phase=0.0,
        )
        projected = project_visible_body(camera, body, scene)
        if projected is None:
            continue
        rows.append(
            {
                "frame_index": float(frame_index),
                "timestamp_ms": timestamp_ms,
                "width_fraction": max(0.0, float(projected.bbox[2]) - float(projected.bbox[0])) / float(camera.width),
                "height_fraction": max(0.0, float(projected.bbox[3]) - float(projected.bbox[1])) / float(camera.height),
            }
        )
    return rows


def _nearest(rows: Sequence[Mapping[str, float]], target_ms: float) -> Mapping[str, float] | None:
    if not rows:
        return None
    row = min(rows, key=lambda item: abs(float(item["timestamp_ms"]) - target_ms))
    return row if abs(float(row["timestamp_ms"]) - target_ms) <= PROFILE_TOLERANCE_MS else None


def _profile(actor: Actor, scene: Scene, crossing_ms: float) -> dict[str, Any]:
    rows = _projection_rows(actor, scene, crossing_ms)
    baseline = _nearest(rows, crossing_ms - BASELINE_BEFORE_MS)
    mid = _nearest(rows, crossing_ms - MID_BEFORE_MS)
    final = max(
        (row for row in rows if float(row["timestamp_ms"]) <= crossing_ms + 1e-9),
        key=lambda row: float(row["timestamp_ms"]),
        default=None,
    )
    return {
        "rows": len(rows),
        "baseline": baseline,
        "minus500": mid,
        "final": final,
        "narrow_by_minus500": (
            baseline is not None
            and mid is not None
            and float(mid["width_fraction"]) < float(baseline["width_fraction"])
        ),
        "narrow_further_by_final": (
            mid is not None
            and final is not None
            and float(final["width_fraction"]) < float(mid["width_fraction"])
        ),
    }


def _condition_pairs(*, scene: Scene, seed: int) -> list[dict[str, Any]]:
    worlds = generate_tangential_edge_transfer_worlds(
        PAIR_COUNT * 2,
        split=SPLIT,
        base_seed=seed,
        scene=scene,
    )
    output: list[dict[str, Any]] = []
    for pair_index, (positive_world, control_world) in enumerate(
        zip(worlds[::2], worlds[1::2], strict=True)
    ):
        positive, control, branch_ms, crossing_ms = _extended_pair(positive_world, control_world)
        positive_profile = _profile(positive, scene, crossing_ms)
        control_profile = _profile(control, scene, crossing_ms)
        baseline_exact = (
            positive_profile["baseline"] is not None
            and control_profile["baseline"] is not None
            and abs(
                float(positive_profile["baseline"]["width_fraction"])
                - float(control_profile["baseline"]["width_fraction"])
            )
            <= 1e-12
        )
        physical = _path_clear(positive, scene) and _path_clear(control, scene)
        mechanism_pass = bool(
            physical
            and branch_ms >= crossing_ms - BASELINE_BEFORE_MS - 1e-9
            and baseline_exact
            and positive_profile["narrow_by_minus500"]
            and positive_profile["narrow_further_by_final"]
        )
        output.append(
            {
                "pair_index": pair_index,
                "branch_ms": branch_ms,
                "crossing_ms": crossing_ms,
                "physical": physical,
                "baseline_control_exact": baseline_exact,
                "positive": positive_profile,
                "control": control_profile,
                "mechanism_pass": mechanism_pass,
            }
        )
    return output


def _bindings() -> dict[str, str]:
    return {
        "helper_sha256": sha256_file(Path(__file__)),
        "worlds_sha256": sha256_file(ROOT / "pipeline/passage/training/worlds.py"),
        "geometry_sha256": sha256_file(ROOT / "pipeline/passage/training/geometry.py"),
        "physical_worlds_sha256": sha256_file(ROOT / "pipeline/passage/training/physical_worlds.py"),
        "classroom_scene_sha256": sha256_file(ROOT / "pipeline/passage/training/classroom_scene.py"),
        "classroom_reference_sha256": sha256_file(CLASSROOM_REFERENCE),
    }


def _freeze_payload() -> dict[str, Any]:
    authored_scene, authored_cameras = reference_classroom()
    legacy_cameras = recording_constrained_cameras(scene=Scene())
    return {
        "schema_version": 1,
        "kind": "passage_authored_scene_tangential_projection_census_freeze",
        "date": "2026-11-04",
        "status": "frozen_before_projection_census",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "question": "Does constructing and projecting fresh tangential pairs in the authored classroom lens/solid frame restore robust early source narrowing that the legacy centered-partition frame lacks?",
        "protocol": {
            "scientific_seed": SCIENTIFIC_SEED,
            "pair_count": PAIR_COUNT,
            "split": SPLIT,
            "fps": FPS,
            "target_crossing_ms": TARGET_CROSSING_MS,
            "baseline_before_ms": BASELINE_BEFORE_MS,
            "mid_before_ms": MID_BEFORE_MS,
            "gait_phase": 0.0,
            "profile_tolerance_ms": PROFILE_TOLERANCE_MS,
            "legacy_inside_origin": list(legacy_cameras["inside"].origin),
            "authored_inside_origin": list(authored_cameras["inside"].origin),
            "authored_obstacle_count": len(authored_scene.obstacles),
            "route_owner": "generate_tangential_edge_transfer_worlds with identical seed/split and scene-specific camera frame",
        },
        "gate": GATE,
        "bindings": _bindings(),
        "if_passes": "Authorize one separately frozen full-resolution RGB matched-pair census using authored-scene-generated routes. Do not change Passage, detector or TrackTrack yet.",
        "if_fails": "Close camera-origin/explicit-solid alignment as the missing narrowing mechanism. Do not tune route seeds, camera values or projection thresholds on the consumed census.",
    }


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(RESULT)
    if not FREEZE.is_file():
        raise FileNotFoundError(FREEZE)
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    expected = _freeze_payload()
    for key in ("protocol", "gate", "bindings"):
        if freeze.get(key) != expected.get(key):
            raise RuntimeError(f"projection census freeze mismatch: {key}")

    legacy_scene = Scene()
    authored_scene, _ = reference_classroom()
    legacy = _condition_pairs(scene=legacy_scene, seed=SCIENTIFIC_SEED)
    authored = _condition_pairs(scene=authored_scene, seed=SCIENTIFIC_SEED)
    legacy_passes = sum(bool(row["mechanism_pass"]) for row in legacy)
    authored_passes = sum(bool(row["mechanism_pass"]) for row in authored)
    authored_physical = all(bool(row["physical"]) for row in authored)
    authored_controls = all(bool(row["baseline_control_exact"]) for row in authored)
    gate = {
        "pass": bool(
            len(authored) == PAIR_COUNT
            and authored_passes >= AUTHORED_PASS_MIN
            and authored_passes - legacy_passes >= AUTHORED_GAIN_OVER_LEGACY_MIN
            and authored_physical
            and authored_controls
        ),
        "pair_count": len(authored),
        "legacy_mechanism_pairs": legacy_passes,
        "authored_mechanism_pairs": authored_passes,
        "authored_gain_over_legacy": authored_passes - legacy_passes,
        "all_authored_physical": authored_physical,
        "all_authored_baseline_controls_exact": authored_controls,
    }
    result = {
        "schema_version": 1,
        "kind": "passage_authored_scene_tangential_projection_census",
        "date": "2026-11-04",
        "decision": "authored_scene_projection_pass" if gate["pass"] else "authored_scene_projection_fail",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "scientific_seed": SCIENTIFIC_SEED,
        "seed_disposition": "consumed_projection_diagnostic_do_not_reuse",
        "legacy": legacy,
        "authored": authored,
        "gate": gate,
        "bindings": _bindings(),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-payload", action="store_true")
    args = parser.parse_args(argv)
    if args.freeze_payload:
        print(json.dumps(_freeze_payload(), indent=2, sort_keys=True))
        return
    result = _run()
    print(json.dumps({"decision": result["decision"], "gate": result["gate"], "result": str(RESULT)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
