"""Synthetic-only ideal-projection search for range-growing tangential routes.

This probe changes the route family rather than widening the rejected constant-
range grid. The source moves farther from the nominal inside camera while its
bearing moves toward the image edge, then crosses through the body-clear
doorway. Candidates must first pass physical clearance and deterministic ideal
raw-box narrowing. Passage, TrackTrack, detector stress, and reviewed-real data
are not read.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from pipeline.passage.experiment.tangential_body_clear_route_search_phase_aligned.run import (
    ACTOR_START_MS,
    HEIGHT_M,
    SOURCE_PRE_ROLL_MS,
    SPEED_M_S,
    TAIL_WAIT_MS,
    _camera_geometry,
)
from pipeline.passage.training.crowd_motion import _wall_clear
from pipeline.passage.training.geometry import recording_constrained_cameras
from pipeline.passage.training.resource_policy import exclusive_heavy_job, lower_current_process_priority
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.synthetic import SyntheticVisibilityProfile, generate_passage_detection_stream, passage_detection_frame_count
from pipeline.passage.training.timing import DEFAULT_CAMERA_TIMING_PROFILE, camera_pair_source_skew_ms
from pipeline.passage.training.worlds import (
    Actor,
    CrowdedWorld,
    Scene,
    _TANGENTIAL_BODY_CLEARANCE_M,
    _tangential_edge_point,
    truth_for_crowded_world,
)

ROOT = Path(__file__).resolve().parents[4]
RESULT = ROOT / "pipeline/passage/benchmark/receipts/tangential-range-growth-projection-search-20261104.json"
SEARCH_SEED = 2026115390
START_RADII_M = (0.90, 1.05, 1.20, 1.35)
RANGE_GROWTH_M = (0.40, 0.70, 1.00)
END_BEARINGS_DEG = (-40.0, -45.0, -50.0, -55.0)
ARC_SPAN_DEG = 20.0
ARC_STEPS = 6
FPS = 30.0
OFFSETS_MS = (-1500.0, -1000.0, -500.0, 0.0)
NEAREST_TOLERANCE_MS = 300.0
MIN_ELIGIBLE = 3
SHORTLIST_SIZE = 3
OUTSIDE_X_OFFSET_M = 0.35
OUTSIDE_DEPTH_M = -1.20


def _seed(*parts: object) -> int:
    digest = hashlib.sha256(":".join(str(part) for part in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _points(start_radius: float, growth: float, end_bearing: float) -> tuple[tuple[float, float], ...]:
    camera_xy, forward_xy = _camera_geometry()
    start_bearing = float(end_bearing) + ARC_SPAN_DEG
    prefix = []
    for step in range(ARC_STEPS):
        fraction = step / (ARC_STEPS - 1)
        radius = float(start_radius) + float(growth) * fraction
        bearing = start_bearing + (float(end_bearing) - start_bearing) * fraction
        prefix.append(
            _tangential_edge_point(
                camera_xy=camera_xy,
                forward_xy=forward_xy,
                radius_m=radius,
                bearing_deg=bearing,
            )
        )
    last = prefix[-1]
    crossing = (float(last[0]), 0.0)
    outside = (float(last[0]) + OUTSIDE_X_OFFSET_M, OUTSIDE_DEPTH_M)
    return (*prefix, crossing, outside)


def _physical(points: Sequence[tuple[float, float]]) -> dict[str, Any]:
    scene = Scene()
    last_source = points[-3]
    doorway_low = scene.doorway_min_x + _TANGENTIAL_BODY_CLEARANCE_M
    doorway_high = scene.doorway_max_x - _TANGENTIAL_BODY_CLEARANCE_M
    checks = {
        "source_stays_inside": all(y >= _TANGENTIAL_BODY_CLEARANCE_M - 1e-9 for _x, y in points[:-2]),
        "final_source_inside_body_clear_doorway": doorway_low <= last_source[0] <= doorway_high and last_source[1] >= _TANGENTIAL_BODY_CLEARANCE_M - 1e-9,
        "all_segments_body_clear": all(_wall_clear(a, b, _TANGENTIAL_BODY_CLEARANCE_M, scene) for a, b in zip(points, points[1:])),
    }
    return {"pass": all(checks.values()), "checks": checks, "final_source_point": [float(last_source[0]), float(last_source[1])]}


def _timed_route(points: Sequence[tuple[float, float]]) -> tuple[tuple[float, float, float], ...]:
    travel_ms = sum(math.dist(a, b) / SPEED_M_S * 1000.0 for a, b in zip(points, points[1:]))
    duration_ms = SOURCE_PRE_ROLL_MS + travel_ms + TAIL_WAIT_MS
    rows: list[tuple[float, float, float]] = [(0.0, *points[0]), (SOURCE_PRE_ROLL_MS / duration_ms, *points[0])]
    elapsed_ms = SOURCE_PRE_ROLL_MS
    for left, right in zip(points, points[1:]):
        elapsed_ms += math.dist(left, right) / SPEED_M_S * 1000.0
        rows.append((elapsed_ms / duration_ms, *right))
    rows.append((1.0, *points[-1]))
    return tuple(rows)


def _world(start_radius: float, growth: float, end_bearing: float) -> CrowdedWorld:
    points = _points(start_radius, growth, end_bearing)
    route = _timed_route(points)
    duration_ms = SOURCE_PRE_ROLL_MS + sum(math.dist(a, b) / SPEED_M_S * 1000.0 for a, b in zip(points, points[1:])) + TAIL_WAIT_MS
    actor = Actor(
        actor_id="range-growth-subject",
        scenario="goal_walk",
        x=float(points[0][0]),
        height=HEIGHT_M,
        start_ms=ACTOR_START_MS,
        end_ms=ACTOR_START_MS + duration_ms,
        floor_trajectory=route,
    )
    return CrowdedWorld(
        world_id=f"range-growth-r{int(round(start_radius*100)):03d}-g{int(round(growth*100)):03d}-b{int(abs(end_bearing)):02d}",
        split="tangential-range-growth-projection-search",
        seed=SEARCH_SEED,
        pattern="tangential_edge_exit",
        actors=(actor,),
        scene=Scene(),
    )


def _nearest_width(rows: Sequence[tuple[float, float]], target_ms: float) -> float | None:
    if not rows:
        return None
    timestamp, width = min(rows, key=lambda row: abs(row[0] - target_ms))
    return None if abs(timestamp - target_ms) > NEAREST_TOLERANCE_MS else float(width)


def _ideal_profile(world: CrowdedWorld) -> dict[str, Any]:
    truth = truth_for_crowded_world(world)
    if len(truth) != 1 or truth[0].direction != "exit":
        raise RuntimeError("range-growth candidate lost exact exit truth")
    cameras = recording_constrained_cameras(scene=world.scene)
    frame_count = passage_detection_frame_count(world, fps=FPS)
    pair_skew = camera_pair_source_skew_ms(
        world_seed=world.seed,
        frame_count=frame_count,
        fps=FPS,
        profile_name=DEFAULT_CAMERA_TIMING_PROFILE,
    )
    stream = generate_passage_detection_stream(
        world,
        cameras=cameras,
        scene=world.scene,
        fps=FPS,
        stress_profile=None,
        pair_source_skew_ms=pair_skew,
        visibility_profile=SyntheticVisibilityProfile(),
    )
    rows = []
    width_px = float(cameras["inside"].width)
    for frame in stream["frames"]:
        payload = frame["inside"]
        for index, actor_id in enumerate(payload["actors"]):
            if str(actor_id) != "range-growth-subject":
                continue
            box = payload["rows"][index]
            rows.append((float(payload["source_timestamp_ms"]), max(0.0, float(box[2]) - float(box[0])) / width_px))
    truth_ms = float(truth[0].timestamp_ms)
    widths = {str(int(offset)): _nearest_width(rows, truth_ms + offset) for offset in OFFSETS_MS}
    baseline = widths["-1500"]
    normalized = {key: (None if value is None or baseline is None or baseline <= 1e-12 else float(value) / float(baseline)) for key, value in widths.items()}
    before = normalized["-500"]
    center = normalized["0"]
    checks = {
        "baseline_supported": baseline is not None,
        "minus500_supported": before is not None,
        "center_supported": center is not None,
        "narrow_by_minus500": before is not None and float(before) < 1.0,
        "narrows_further_by_center": center is not None and before is not None and float(center) < float(before),
    }
    return {"truth_timestamp_ms": truth_ms, "widths": widths, "normalized": normalized, "checks": checks, "pass": all(checks.values())}


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    rows = []
    with exclusive_heavy_job(ROOT, action="tangential-range-growth-projection-search"):
        for start_radius in START_RADII_M:
            for growth in RANGE_GROWTH_M:
                for end_bearing in END_BEARINGS_DEG:
                    points = _points(start_radius, growth, end_bearing)
                    physical = _physical(points)
                    row: dict[str, Any] = {
                        "start_radius_m": start_radius,
                        "range_growth_m": growth,
                        "end_bearing_deg": end_bearing,
                        "physical": physical,
                    }
                    if physical["pass"]:
                        profile = _ideal_profile(_world(start_radius, growth, end_bearing))
                        row["ideal_profile"] = profile
                        row["eligible"] = bool(profile["pass"])
                    else:
                        row["eligible"] = False
                    rows.append(row)
    physical_rows = [row for row in rows if row["physical"]["pass"]]
    eligible = [row for row in rows if row["eligible"]]
    ranked = sorted(
        eligible,
        key=lambda row: (
            float(row["ideal_profile"]["normalized"]["0"]),
            float(row["ideal_profile"]["normalized"]["-500"]),
            float(row["start_radius_m"]),
            float(row["range_growth_m"]),
            float(row["end_bearing_deg"]),
        ),
    )
    shortlist = [
        {
            "start_radius_m": row["start_radius_m"],
            "range_growth_m": row["range_growth_m"],
            "end_bearing_deg": row["end_bearing_deg"],
            "normalized": row["ideal_profile"]["normalized"],
        }
        for row in ranked[:SHORTLIST_SIZE]
    ]
    result = {
        "schema_version": 1,
        "kind": "passage_tangential_range_growth_projection_search",
        "date": "2026-11-04",
        "decision": "eligible_for_fresh_runtime_gate" if len(eligible) >= MIN_ELIGIBLE else "reject_route_family_before_runtime",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "search_seed": SEARCH_SEED,
        "grid": {
            "start_radii_m": START_RADII_M,
            "range_growth_m": RANGE_GROWTH_M,
            "end_bearings_deg": END_BEARINGS_DEG,
            "candidates": len(rows),
            "physical_candidates": len(physical_rows),
            "eligible_candidates": len(eligible),
            "minimum_eligible": MIN_ELIGIBLE,
            "fps": FPS,
        },
        "shortlist": shortlist,
        "rows": rows,
        "bindings": {"helper_sha256": sha256_file(Path(__file__))},
        "policy": "Development-only physical plus ideal-projection search. No detector stress, tracking, Passage, thresholds, or reviewed-real values are read. Shortlisted routes require a fresh RuntimeTape gate before integration.",
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    lower_current_process_priority()
    result = _run()
    print(json.dumps({"result": str(RESULT), "decision": result["decision"], "grid": result["grid"], "shortlist": result["shortlist"]}, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
