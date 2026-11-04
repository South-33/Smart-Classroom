"""Synthetic-only search for a body-clear tangential source route.

The search is intentionally sparse and upstream of Passage. A fixed camera-
relative grid is filtered by physical body clearance. Each surviving route has
a fixed source pre-roll, follows a constant-range tangential arc, and crosses
straight through the doorway from the final arc point. Procedural RuntimeTape
observations then measure whether the source box narrows before crossing.

No Passage logits, thresholds, reviewed-real values, or model parameters are
used to rank or select candidates.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.experiment.observation_sequence_fidelity.run import (
    _actor_track_ids,
    _normalized_source_width,
    _subject_profile,
)
from pipeline.passage.training.crowd_motion import _wall_clear
from pipeline.passage.training.curriculum import CurriculumWorld
from pipeline.passage.training.geometry import recording_constrained_cameras
from pipeline.passage.training.resource_policy import (
    exclusive_heavy_job,
    lower_current_process_priority,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.train import _truth_events, samples_for_world
from pipeline.passage.training.worlds import (
    Actor,
    CrowdedWorld,
    Scene,
    _TANGENTIAL_BODY_CLEARANCE_M,
    _tangential_edge_point,
)


ROOT = Path(__file__).resolve().parents[4]
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "tangential-body-clear-route-search-phase-aligned-20261104.json"
)

SEARCH_SEED = 2026114890
RADII_M = (1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35)
END_BEARINGS_DEG = (-35.0, -40.0, -45.0, -50.0)
ARC_SPAN_DEG = 20.0
ARC_STEPS = 6
SPEED_M_S = 1.0
HEIGHT_M = 1.72
ACTOR_START_MS = 300.0
SOURCE_PRE_ROLL_MS = 2200.0
TAIL_WAIT_MS = 700.0
OUTSIDE_DEPTH_M = -1.20
OUTSIDE_X_OFFSET_M = 0.35
OBSERVATION_START_SECONDS = 1.0
MIN_ELIGIBLE_CANDIDATES = 2


def _seed(*parts: object) -> int:
    digest = hashlib.sha256(":".join(str(part) for part in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _camera_geometry() -> tuple[tuple[float, float], tuple[float, float]]:
    inside = recording_constrained_cameras()["inside"]
    fx, fy = float(inside.forward[0]), float(inside.forward[1])
    norm = math.hypot(fx, fy)
    if norm <= 1e-12:
        raise RuntimeError("inside camera horizontal direction is degenerate")
    return (
        (float(inside.origin[0]), float(inside.origin[1])),
        (fx / norm, fy / norm),
    )


def _route_points(radius_m: float, end_bearing_deg: float) -> tuple[tuple[float, float], ...]:
    camera_xy, forward_xy = _camera_geometry()
    start_bearing = float(end_bearing_deg) + ARC_SPAN_DEG
    prefix = tuple(
        _tangential_edge_point(
            camera_xy=camera_xy,
            forward_xy=forward_xy,
            radius_m=float(radius_m),
            bearing_deg=start_bearing
            + (float(end_bearing_deg) - start_bearing) * step / (ARC_STEPS - 1),
        )
        for step in range(ARC_STEPS)
    )
    last = prefix[-1]
    crossing = (float(last[0]), 0.0)
    outside = (float(last[0]) + OUTSIDE_X_OFFSET_M, OUTSIDE_DEPTH_M)
    return (*prefix, crossing, outside)


def _physical_gate(points: Sequence[tuple[float, float]]) -> dict[str, Any]:
    scene = Scene()
    last_source = points[-3]
    doorway_low = scene.doorway_min_x + _TANGENTIAL_BODY_CLEARANCE_M
    doorway_high = scene.doorway_max_x - _TANGENTIAL_BODY_CLEARANCE_M
    checks = {
        "source_stays_inside": all(
            y >= _TANGENTIAL_BODY_CLEARANCE_M - 1e-9 for _x, y in points[:-2]
        ),
        "final_source_inside_body_clear_doorway": (
            doorway_low <= last_source[0] <= doorway_high
            and last_source[1] >= _TANGENTIAL_BODY_CLEARANCE_M - 1e-9
        ),
        "all_segments_body_clear": all(
            _wall_clear(left, right, _TANGENTIAL_BODY_CLEARANCE_M, scene)
            for left, right in zip(points, points[1:], strict=False)
        ),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "final_source_point": [float(last_source[0]), float(last_source[1])],
    }


def _timed_route(points: Sequence[tuple[float, float]]) -> tuple[tuple[float, float, float], ...]:
    travel_ms = sum(
        math.dist(left, right) / SPEED_M_S * 1000.0
        for left, right in zip(points, points[1:], strict=False)
    )
    duration_ms = SOURCE_PRE_ROLL_MS + travel_ms + TAIL_WAIT_MS
    rows: list[tuple[float, float, float]] = [(0.0, *points[0])]
    rows.append((SOURCE_PRE_ROLL_MS / duration_ms, *points[0]))
    elapsed_ms = SOURCE_PRE_ROLL_MS
    for left, right in zip(points, points[1:], strict=False):
        elapsed_ms += math.dist(left, right) / SPEED_M_S * 1000.0
        rows.append((elapsed_ms / duration_ms, *right))
    rows.append((1.0, *points[-1]))
    return tuple(rows)


def _candidate_world(radius_m: float, end_bearing_deg: float) -> CrowdedWorld:
    points = _route_points(radius_m, end_bearing_deg)
    physical = _physical_gate(points)
    if not physical["pass"]:
        raise ValueError("candidate is not body-clear")
    route = _timed_route(points)
    duration_ms = SOURCE_PRE_ROLL_MS + sum(
        math.dist(left, right) / SPEED_M_S * 1000.0
        for left, right in zip(points, points[1:], strict=False)
    ) + TAIL_WAIT_MS
    actor = Actor(
        actor_id=(
            f"body-clear-r{int(round(radius_m * 100)):03d}-"
            f"b{int(abs(end_bearing_deg)):02d}"
        ),
        scenario="goal_walk",
        x=float(points[0][0]),
        height=HEIGHT_M,
        start_ms=ACTOR_START_MS,
        end_ms=ACTOR_START_MS + duration_ms,
        floor_trajectory=route,
    )
    return CrowdedWorld(
        world_id=(
            f"tangential-body-clear-r{int(round(radius_m * 100)):03d}-"
            f"b{int(abs(end_bearing_deg)):02d}"
        ),
        split="tangential-body-clear-route-search",
        seed=_seed(SEARCH_SEED, radius_m, end_bearing_deg),
        pattern="tangential_edge_exit",
        actors=(actor,),
        scene=Scene(),
    )


def _profile(world: CrowdedWorld) -> dict[str, Any]:
    item = CurriculumWorld(
        family="tangential_edge_transfer",
        world=world,
        observation_options=None,
    )
    truth = _truth_events(item)
    if len(truth) != 1 or truth[0].direction != "exit":
        raise RuntimeError(f"candidate truth contract failed: {truth}")
    build = samples_for_world(item, start_observe_seconds=OBSERVATION_START_SECONDS)
    if build.tape is None:
        raise RuntimeError("route-search world did not retain RuntimeTape")
    actor_id = world.actors[0].actor_id
    track_ids = _actor_track_ids(build, actor_id)
    profile = _subject_profile(
        observations=build.tape.observations,
        center_ms=float(truth[0].timestamp_ms),
        direction="exit",
        track_ids=track_ids,
    )
    widths = _normalized_source_width(profile)
    return {
        "truth_timestamp_ms": float(truth[0].timestamp_ms),
        "source_track_count": int(profile["source_track_count"]),
        "destination_track_count": int(profile["destination_track_count"]),
        "normalized_source_width": {
            str(int(offset)): value for offset, value in widths.items()
        },
        "source_last_relative_ms": profile["source_last_relative_ms"],
        "destination_first_relative_ms": profile["destination_first_relative_ms"],
    }


def _eligible(profile: Mapping[str, Any]) -> tuple[bool, dict[str, bool]]:
    widths = profile["normalized_source_width"]
    baseline = widths.get("-1500")
    before = widths.get("-500")
    center = widths.get("0")
    checks = {
        "single_source_track": int(profile["source_track_count"]) == 1,
        "destination_supported": int(profile["destination_track_count"]) >= 1,
        "baseline_supported": baseline is not None,
        "minus500_supported": before is not None,
        "center_supported": center is not None,
        "narrow_by_minus500": before is not None and float(before) < 1.0,
        "narrows_further_by_center": (
            center is not None and before is not None and float(center) < float(before)
        ),
    }
    return all(checks.values()), checks


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    rows = []
    with exclusive_heavy_job(ROOT, action="tangential-body-clear-route-search"):
        for radius_m in RADII_M:
            for end_bearing_deg in END_BEARINGS_DEG:
                points = _route_points(radius_m, end_bearing_deg)
                physical = _physical_gate(points)
                row: dict[str, Any] = {
                    "radius_m": radius_m,
                    "end_bearing_deg": end_bearing_deg,
                    "physical": physical,
                }
                if physical["pass"]:
                    profile = _profile(_candidate_world(radius_m, end_bearing_deg))
                    eligible, checks = _eligible(profile)
                    row["profile"] = profile
                    row["observation_checks"] = checks
                    row["eligible"] = eligible
                else:
                    row["eligible"] = False
                rows.append(row)

    physical_rows = [row for row in rows if row["physical"]["pass"]]
    eligible_rows = [row for row in rows if row.get("eligible")]
    selected = None
    if eligible_rows:
        selected_row = min(
            eligible_rows,
            key=lambda row: (
                float(row["profile"]["normalized_source_width"]["0"]),
                float(row["radius_m"]),
                float(row["end_bearing_deg"]),
            ),
        )
        selected = {
            "radius_m": selected_row["radius_m"],
            "end_bearing_deg": selected_row["end_bearing_deg"],
            "profile": selected_row["profile"],
        }
    result = {
        "schema_version": 1,
        "kind": "passage_tangential_body_clear_route_search_phase_aligned",
        "date": "2026-11-04",
        "decision": (
            "eligible_for_fresh_matched_control_design"
            if len(eligible_rows) >= MIN_ELIGIBLE_CANDIDATES
            else "reject_route_grid_before_control_design"
        ),
        "synthetic_only": True,
        "reviewed_real_used": False,
        "search_seed": SEARCH_SEED,
        "grid": {
            "radii_m": RADII_M,
            "end_bearings_deg": END_BEARINGS_DEG,
            "arc_span_deg": ARC_SPAN_DEG,
            "arc_steps": ARC_STEPS,
            "candidates": len(rows),
            "physical_candidates": len(physical_rows),
            "eligible_candidates": len(eligible_rows),
            "minimum_eligible_candidates": MIN_ELIGIBLE_CANDIDATES,
        },
        "selection": (
            "Among candidates passing fixed physical and observation checks, select "
            "minimum synthetic center width ratio; no Passage score or reviewed-real value."
        ),
        "selected": selected,
        "rows": rows,
        "policy": (
            "Development-only synthetic geometry/observation search. Fixed grid and "
            "eligibility checks are frozen before RuntimeTape generation. No Passage "
            "logits, thresholds, decoder values, or reviewed-real values are read."
        ),
        "bindings": {
            "helper_sha256": sha256_file(Path(__file__)),
            "owner_sources": {
                path: sha256_file(ROOT / path)
                for path in (
                    "pipeline/passage/experiment/observation_sequence_fidelity/run.py",
                    "pipeline/passage/training/crowd_motion.py",
                    "pipeline/passage/training/geometry.py",
                    "pipeline/passage/training/physical_worlds.py",
                    "pipeline/passage/training/synthetic.py",
                    "pipeline/passage/training/train.py",
                    "pipeline/passage/training/worlds.py",
                )
            },
        },
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    lower_current_process_priority()
    result = _run()
    print(
        json.dumps(
            {
                "result": str(RESULT),
                "decision": result["decision"],
                "grid": result["grid"],
                "selected": result["selected"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
