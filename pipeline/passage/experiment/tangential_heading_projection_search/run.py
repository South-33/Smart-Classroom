"""Deterministic body-facing search on fixed body-clear tangential routes.

The failed tangential searches moved only the pedestrian center path. This
probe keeps the same doorway-anchored body-clear path grid and varies one new
physical degree of freedom: pedestrian facing. Heading offset ramps from zero
at the start of the source arc to a bounded final yaw relative to travel.

Candidates must narrow before the final source point while almost the entire
articulated body remains inside the source image. Articulated surface points
must also clear the partition/doorway. No RuntimeTape, detector stress,
tracking, Passage output, threshold, decoder value, or reviewed-real data is
read.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from pipeline.passage.training.crowd_motion import _wall_clear
from pipeline.passage.training.geometry import (
    project_visible_body,
    recording_constrained_cameras,
)
from pipeline.passage.training.physical_worlds import (
    Scene,
    articulated_body_points,
    ideal_detection,
)
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.worlds import (
    _TANGENTIAL_BODY_CLEARANCE_M,
    _tangential_edge_point,
)


ROOT = Path(__file__).resolve().parents[4]
RESULT = ROOT / (
    "pipeline/passage/benchmark/receipts/"
    "tangential-heading-projection-search-20261104.json"
)

ANCHOR_FRACTIONS = (0.0, 0.20, 0.40)
START_RADIUS_RATIOS = (0.45, 0.60, 0.75)
FINAL_YAW_OFFSETS_DEG = (-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0)
ARC_SPAN_DEG = 20.0
ARC_STEPS = 6
BODY_HEIGHTS_M = (1.55, 1.72, 1.90)
GAIT_PHASES = (0.0, 0.25, 0.50, 0.75)
MIN_SOURCE_VISIBLE_FRACTION = 0.90
MIN_SOURCE_CLIPPED_HEIGHT_FRACTION = 0.90
MIN_DESTINATION_VISIBLE_FRACTION = 0.50
MIN_ELIGIBLE_CENTER_PATHS = 2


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


def _polar_from_camera(point: tuple[float, float]) -> tuple[float, float]:
    camera_xy, forward_xy = _camera_geometry()
    fx, fy = forward_xy
    right_xy = (fy, -fx)
    dx = float(point[0]) - float(camera_xy[0])
    dy = float(point[1]) - float(camera_xy[1])
    depth = dx * fx + dy * fy
    lateral = dx * right_xy[0] + dy * right_xy[1]
    return math.hypot(depth, lateral), math.degrees(math.atan2(lateral, depth))


def _anchor(fraction: float) -> tuple[float, float]:
    scene = Scene()
    low = float(scene.doorway_min_x) + _TANGENTIAL_BODY_CLEARANCE_M
    high = float(scene.doorway_max_x) - _TANGENTIAL_BODY_CLEARANCE_M
    x = low + (high - low) * float(fraction)
    return (x, _TANGENTIAL_BODY_CLEARANCE_M)


def _route_points(
    anchor_fraction: float,
    start_radius_ratio: float,
) -> tuple[tuple[float, float], ...]:
    anchor = _anchor(anchor_fraction)
    end_radius, end_bearing = _polar_from_camera(anchor)
    start_radius = end_radius * float(start_radius_ratio)
    start_bearing = end_bearing + ARC_SPAN_DEG
    camera_xy, forward_xy = _camera_geometry()
    prefix: list[tuple[float, float]] = []
    for step in range(ARC_STEPS):
        fraction = step / (ARC_STEPS - 1)
        radius = start_radius + (end_radius - start_radius) * fraction
        bearing = start_bearing + (end_bearing - start_bearing) * fraction
        point = _tangential_edge_point(
            camera_xy=camera_xy,
            forward_xy=forward_xy,
            radius_m=radius,
            bearing_deg=bearing,
        )
        prefix.append((float(point[0]), float(point[1])))
    prefix[-1] = anchor
    crossing = (float(anchor[0]), 0.0)
    outside = (float(anchor[0]) + 0.35, -1.20)
    return (*prefix, crossing, outside)


def _center_path_gate(points: Sequence[tuple[float, float]]) -> dict[str, Any]:
    scene = Scene()
    prefix = points[:-2]
    checks = {
        "source_stays_inside": all(
            y >= _TANGENTIAL_BODY_CLEARANCE_M - 1e-9 for _x, y in prefix
        ),
        "anchor_body_clear_in_doorway": (
            scene.doorway_min_x + _TANGENTIAL_BODY_CLEARANCE_M
            <= prefix[-1][0]
            <= scene.doorway_max_x - _TANGENTIAL_BODY_CLEARANCE_M
        ),
        "all_segments_body_clear": all(
            _wall_clear(a, b, _TANGENTIAL_BODY_CLEARANCE_M, scene)
            for a, b in zip(points, points[1:])
        ),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _travel_heading(
    points: Sequence[tuple[float, float]],
    index: int,
) -> tuple[float, float]:
    previous = points[max(0, index - 1)]
    following = points[min(len(points) - 1, index + 1)]
    dx = float(following[0]) - float(previous[0])
    dy = float(following[1]) - float(previous[1])
    norm = math.hypot(dx, dy)
    if norm <= 1e-12:
        raise RuntimeError("tangential heading path produced zero travel direction")
    return (dx / norm, dy / norm)


def _rotate(vector: tuple[float, float], angle_deg: float) -> tuple[float, float]:
    angle = math.radians(float(angle_deg))
    c, s = math.cos(angle), math.sin(angle)
    return (
        vector[0] * c - vector[1] * s,
        vector[0] * s + vector[1] * c,
    )


def _source_heading(
    prefix: Sequence[tuple[float, float]],
    index: int,
    final_yaw_offset_deg: float,
) -> tuple[float, float]:
    ramp = index / max(1, len(prefix) - 1)
    return _rotate(
        _travel_heading(prefix, index),
        float(final_yaw_offset_deg) * ramp,
    )


def _surface_partition_clear(
    center: tuple[float, float],
    body: Iterable[Sequence[float]],
    scene: Scene,
) -> bool:
    cx, cy = float(center[0]), float(center[1])
    for point in body:
        px, py, pz = (float(point[0]), float(point[1]), float(point[2]))
        if (cy - scene.partition_y) * (py - scene.partition_y) >= 0.0:
            continue
        denominator = py - cy
        if abs(denominator) <= 1e-12:
            continue
        fraction = (scene.partition_y - cy) / denominator
        if not 0.0 <= fraction <= 1.0:
            continue
        wall_x = cx + fraction * (px - cx)
        wall_z = fraction * pz
        if not (
            scene.doorway_min_x <= wall_x <= scene.doorway_max_x
            and 0.0 <= wall_z <= scene.doorway_height
        ):
            return False
    return True


def _crossing_surface_fits(
    body: Iterable[Sequence[float]],
    scene: Scene,
) -> bool:
    for point in body:
        x, _y, z = (float(point[0]), float(point[1]), float(point[2]))
        if z > scene.doorway_height:
            return False
        if not scene.doorway_min_x <= x <= scene.doorway_max_x:
            return False
    return True


def _projected_source(
    *,
    point: tuple[float, float],
    heading: tuple[float, float],
    height_m: float,
    gait_phase: float,
) -> dict[str, float] | None:
    scene = Scene()
    camera = recording_constrained_cameras(scene=scene)["inside"]
    body = articulated_body_points(
        (float(point[0]), float(point[1]), 0.0),
        height=float(height_m),
        heading=heading,
        gait_phase=float(gait_phase),
    )
    projected = project_visible_body(camera, body, scene)
    detection = ideal_detection(projected, camera)
    if projected is None or not len(detection):
        return None
    return {
        "width": max(0.0, float(detection[0, 2]) - float(detection[0, 0]))
        / float(camera.width),
        "visible_fraction": float(projected.visible_fraction),
        "clipped_height_fraction": float(projected.clipped_height_fraction),
    }


def _destination_visible(
    points: Sequence[tuple[float, float]],
    *,
    height_m: float,
    gait_phase: float,
) -> bool:
    scene = Scene()
    camera = recording_constrained_cameras(scene=scene)["outside"]
    heading = _travel_heading(points, len(points) - 1)
    body = articulated_body_points(
        (float(points[-1][0]), float(points[-1][1]), 0.0),
        height=float(height_m),
        heading=heading,
        gait_phase=float(gait_phase),
    )
    projected = project_visible_body(camera, body, scene)
    detection = ideal_detection(projected, camera)
    return bool(
        projected is not None
        and len(detection)
        and float(projected.visible_fraction) >= MIN_DESTINATION_VISIBLE_FRACTION
    )


def _candidate_gate(
    points: Sequence[tuple[float, float]],
    final_yaw_offset_deg: float,
) -> dict[str, Any]:
    prefix = tuple(points[:-2])
    scene = Scene()
    rows = []
    all_surface_clear = True
    all_source_visible = True
    all_penultimate_narrow = True
    all_final_narrow = True
    all_destination_visible = True

    for height_m in BODY_HEIGHTS_M:
        for gait_phase in GAIT_PHASES:
            projections = []
            source_bodies = []
            indices = (0, len(prefix) - 2, len(prefix) - 1)
            for index in indices:
                heading = _source_heading(prefix, index, final_yaw_offset_deg)
                body = articulated_body_points(
                    (float(prefix[index][0]), float(prefix[index][1]), 0.0),
                    height=float(height_m),
                    heading=heading,
                    gait_phase=float(gait_phase),
                )
                source_bodies.append((index, body, heading))
                projections.append(
                    _projected_source(
                        point=prefix[index],
                        heading=heading,
                        height_m=height_m,
                        gait_phase=gait_phase,
                    )
                )

            first, penultimate, final = projections
            visible = bool(
                all(value is not None for value in projections)
                and all(
                    float(value["visible_fraction"]) >= MIN_SOURCE_VISIBLE_FRACTION
                    and float(value["clipped_height_fraction"])
                    >= MIN_SOURCE_CLIPPED_HEIGHT_FRACTION
                    for value in projections
                    if value is not None
                )
            )
            penultimate_narrow = bool(
                visible
                and float(penultimate["width"]) < float(first["width"])
            )
            final_narrow = bool(
                visible
                and float(final["width"]) < float(penultimate["width"])
            )

            surface_clear = all(
                _surface_partition_clear(prefix[index], body, scene)
                for index, body, _heading in source_bodies
            )
            final_heading = _source_heading(
                prefix,
                len(prefix) - 1,
                final_yaw_offset_deg,
            )
            crossing_body = articulated_body_points(
                (float(points[-2][0]), float(points[-2][1]), 0.0),
                height=float(height_m),
                heading=final_heading,
                gait_phase=float(gait_phase),
            )
            surface_clear &= _crossing_surface_fits(crossing_body, scene)
            destination_visible = _destination_visible(
                points,
                height_m=height_m,
                gait_phase=gait_phase,
            )

            all_surface_clear &= surface_clear
            all_source_visible &= visible
            all_penultimate_narrow &= penultimate_narrow
            all_final_narrow &= final_narrow
            all_destination_visible &= destination_visible
            rows.append(
                {
                    "height_m": height_m,
                    "gait_phase": gait_phase,
                    "surface_clear": surface_clear,
                    "destination_visible": destination_visible,
                    "first": first,
                    "penultimate": penultimate,
                    "final": final,
                    "penultimate_ratio": (
                        None
                        if not visible
                        else float(penultimate["width"]) / float(first["width"])
                    ),
                    "final_ratio": (
                        None
                        if not visible
                        else float(final["width"]) / float(first["width"])
                    ),
                }
            )

    ratios_before = [
        float(row["penultimate_ratio"])
        for row in rows
        if row["penultimate_ratio"] is not None
    ]
    ratios_final = [
        float(row["final_ratio"])
        for row in rows
        if row["final_ratio"] is not None
    ]
    checks = {
        "articulated_surface_clear": all_surface_clear,
        "source_mostly_in_frame": all_source_visible,
        "penultimate_width_below_start": all_penultimate_narrow,
        "final_width_below_penultimate": all_final_narrow,
        "destination_visible": all_destination_visible,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "worst_penultimate_ratio": max(ratios_before) if ratios_before else None,
        "worst_final_ratio": max(ratios_final) if ratios_final else None,
        "rows": rows,
    }


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    rows = []
    for anchor_fraction in ANCHOR_FRACTIONS:
        for start_radius_ratio in START_RADIUS_RATIOS:
            points = _route_points(anchor_fraction, start_radius_ratio)
            center_path = _center_path_gate(points)
            for final_yaw_offset_deg in FINAL_YAW_OFFSETS_DEG:
                gate = (
                    _candidate_gate(points, final_yaw_offset_deg)
                    if center_path["pass"]
                    else None
                )
                rows.append(
                    {
                        "anchor_fraction": anchor_fraction,
                        "start_radius_ratio": start_radius_ratio,
                        "final_yaw_offset_deg": final_yaw_offset_deg,
                        "center_path": center_path,
                        "projection": gate,
                        "eligible": bool(
                            center_path["pass"]
                            and gate is not None
                            and gate["pass"]
                        ),
                    }
                )

    eligible = [row for row in rows if row["eligible"]]
    distinct_paths = sorted(
        {
            (float(row["anchor_fraction"]), float(row["start_radius_ratio"]))
            for row in eligible
        }
    )
    selected = None
    if eligible:
        best = min(
            eligible,
            key=lambda row: (
                float(row["projection"]["worst_penultimate_ratio"]),
                float(row["projection"]["worst_final_ratio"]),
                abs(float(row["final_yaw_offset_deg"])),
                float(row["anchor_fraction"]),
                float(row["start_radius_ratio"]),
                float(row["final_yaw_offset_deg"]),
            ),
        )
        selected = {
            "anchor_fraction": best["anchor_fraction"],
            "start_radius_ratio": best["start_radius_ratio"],
            "final_yaw_offset_deg": best["final_yaw_offset_deg"],
            "worst_penultimate_ratio": best["projection"]["worst_penultimate_ratio"],
            "worst_final_ratio": best["projection"]["worst_final_ratio"],
        }

    decision = (
        "eligible_for_fresh_runtime_tape_heading_gate"
        if len(distinct_paths) >= MIN_ELIGIBLE_CENTER_PATHS
        else "reject_heading_mechanism_before_runtime_tape"
    )
    result = {
        "schema_version": 1,
        "kind": "passage_tangential_heading_projection_search",
        "date": "2026-11-04",
        "decision": decision,
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "grid": {
            "anchor_fractions": ANCHOR_FRACTIONS,
            "start_radius_ratios": START_RADIUS_RATIOS,
            "final_yaw_offsets_deg": FINAL_YAW_OFFSETS_DEG,
            "arc_span_deg": ARC_SPAN_DEG,
            "arc_steps": ARC_STEPS,
            "body_heights_m": BODY_HEIGHTS_M,
            "gait_phases": GAIT_PHASES,
            "min_source_visible_fraction": MIN_SOURCE_VISIBLE_FRACTION,
            "min_source_clipped_height_fraction": MIN_SOURCE_CLIPPED_HEIGHT_FRACTION,
            "min_destination_visible_fraction": MIN_DESTINATION_VISIBLE_FRACTION,
            "candidates": len(rows),
            "eligible_candidates": len(eligible),
            "eligible_center_paths": len(distinct_paths),
            "minimum_eligible_center_paths": MIN_ELIGIBLE_CENTER_PATHS,
        },
        "selection": (
            "Among eligible candidates, minimize worst penultimate/start source width "
            "ratio, then worst final/start ratio, absolute final yaw, route terms, "
            "and signed yaw. Eligibility requires articulated wall/door clearance, "
            "at least 90% source-body in-frame visibility with low vertical clipping, "
            "monotone ideal narrowing, and destination visibility for every fixed "
            "height/gait case."
        ),
        "selected": selected,
        "eligible_center_paths": [
            {"anchor_fraction": item[0], "start_radius_ratio": item[1]}
            for item in distinct_paths
        ],
        "rows": rows,
        "bindings": {"helper_sha256": sha256_file(Path(__file__))},
        "policy": (
            "Deterministic physical/projection search only. Center paths use the prior "
            "fixed body-clear doorway grid; only bounded body-facing ramps are new. "
            "No stochastic observation seed, RuntimeTape, detector stress, tracking, "
            "Passage output, threshold, decoder value, or reviewed-real value is read."
        ),
    }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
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
