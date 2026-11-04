"""Deterministic clipping diagnostic for tangential body-facing geometry.

The previous facing gate required nearly the whole body to remain in-frame,
which is incompatible with the edge-transfer regime it was intended to test.
This diagnostic keeps the same nine doorway-anchored center paths and seven
bounded yaw ramps, but removes visibility thresholds. For each fixed body
height/gait case it compares raw image-plane body width before image clipping
with the clipped width returned by the ideal detector.

No RuntimeTape, detector stress, tracking, Passage output, threshold, decoder
value, stochastic seed, or reviewed-real value is read.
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
    _blocked_by_partition,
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
    "tangential-heading-clipping-diagnostic-20261104.json"
)

ANCHOR_FRACTIONS = (0.0, 0.20, 0.40)
START_RADIUS_RATIOS = (0.45, 0.60, 0.75)
FINAL_YAW_OFFSETS_DEG = (-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0)
ARC_SPAN_DEG = 20.0
ARC_STEPS = 6
BODY_HEIGHTS_M = (1.55, 1.72, 1.90)
GAIT_PHASES = (0.0, 0.25, 0.50, 0.75)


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
    return (
        low + (high - low) * float(fraction),
        _TANGENTIAL_BODY_CLEARANCE_M,
    )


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


def _center_path_clear(points: Sequence[tuple[float, float]]) -> bool:
    scene = Scene()
    prefix = points[:-2]
    return bool(
        all(
            y >= _TANGENTIAL_BODY_CLEARANCE_M - 1e-9
            for _x, y in prefix
        )
        and scene.doorway_min_x + _TANGENTIAL_BODY_CLEARANCE_M
        <= prefix[-1][0]
        <= scene.doorway_max_x - _TANGENTIAL_BODY_CLEARANCE_M
        and all(
            _wall_clear(a, b, _TANGENTIAL_BODY_CLEARANCE_M, scene)
            for a, b in zip(points, points[1:])
        )
    )


def _segment_heading(
    points: Sequence[tuple[float, float]],
    segment_index: int,
) -> tuple[float, float]:
    if not 0 <= segment_index < len(points) - 1:
        raise IndexError("segment index is outside route")
    left = points[segment_index]
    right = points[segment_index + 1]
    dx = float(right[0]) - float(left[0])
    dy = float(right[1]) - float(left[1])
    norm = math.hypot(dx, dy)
    if norm <= 1e-12:
        raise RuntimeError("route segment has zero heading")
    return (dx / norm, dy / norm)


def _rotate(vector: tuple[float, float], angle_deg: float) -> tuple[float, float]:
    angle = math.radians(float(angle_deg))
    c, s = math.cos(angle), math.sin(angle)
    return (
        vector[0] * c - vector[1] * s,
        vector[0] * s + vector[1] * c,
    )


def _source_heading(
    points: Sequence[tuple[float, float]],
    segment_index: int,
    final_yaw_offset_deg: float,
) -> tuple[float, float]:
    final_source_segment = len(points) - 3
    if not 0 <= segment_index <= final_source_segment:
        raise IndexError("source segment is outside route")
    ramp = segment_index / max(1, final_source_segment)
    return _rotate(
        _segment_heading(points, segment_index),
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


def _articulated_source_clear(
    points: Sequence[tuple[float, float]],
    final_yaw_offset_deg: float,
    *,
    height_m: float,
    gait_phase: float,
) -> bool:
    scene = Scene()
    final_source_segment = len(points) - 3
    for segment_index in range(final_source_segment + 1):
        left = points[segment_index]
        right = points[segment_index + 1]
        heading = _source_heading(points, segment_index, final_yaw_offset_deg)
        for fraction in (0.0, 0.5, 1.0):
            center = (
                float(left[0]) + fraction * (float(right[0]) - float(left[0])),
                float(left[1]) + fraction * (float(right[1]) - float(left[1])),
            )
            body = articulated_body_points(
                (center[0], center[1], 0.0),
                height=float(height_m),
                heading=heading,
                gait_phase=float(gait_phase),
            )
            if not _surface_partition_clear(center, body, scene):
                return False
    return True


def _raw_and_clipped_width(
    *,
    point: tuple[float, float],
    heading: tuple[float, float],
    height_m: float,
    gait_phase: float,
) -> dict[str, float | None]:
    scene = Scene()
    camera = recording_constrained_cameras(scene=scene)["inside"]
    body = articulated_body_points(
        (float(point[0]), float(point[1]), 0.0),
        height=float(height_m),
        heading=heading,
        gait_phase=float(gait_phase),
    )
    raw_u = []
    for body_point in body:
        if _blocked_by_partition(camera, body_point, scene):
            continue
        image = camera.project(body_point)
        if image is not None:
            raw_u.append(float(image[0]))
    raw_width = (
        None
        if not raw_u
        else (max(raw_u) - min(raw_u)) / float(camera.width)
    )
    projected = project_visible_body(camera, body, scene)
    detection = ideal_detection(projected, camera)
    clipped_width = (
        None
        if not len(detection)
        else max(0.0, float(detection[0, 2]) - float(detection[0, 0]))
        / float(camera.width)
    )
    return {
        "raw_width": raw_width,
        "clipped_width": clipped_width,
        "visible_fraction": (
            None if projected is None else float(projected.visible_fraction)
        ),
        "clipped_height_fraction": (
            None if projected is None else float(projected.clipped_height_fraction)
        ),
    }


def _candidate(
    points: Sequence[tuple[float, float]],
    final_yaw_offset_deg: float,
) -> dict[str, Any]:
    prefix = tuple(points[:-2])
    indices = (0, len(prefix) - 2, len(prefix) - 1)
    rows = []
    all_surface_clear = True
    raw_monotone_all = True
    clipped_monotone_all = True
    raw_supported_all = True
    clipped_supported_all = True
    for height_m in BODY_HEIGHTS_M:
        for gait_phase in GAIT_PHASES:
            widths = []
            for index in indices:
                widths.append(
                    _raw_and_clipped_width(
                        point=prefix[index],
                        heading=_source_heading(
                            points,
                            index,
                            final_yaw_offset_deg,
                        ),
                        height_m=height_m,
                        gait_phase=gait_phase,
                    )
                )
            raw = [item["raw_width"] for item in widths]
            clipped = [item["clipped_width"] for item in widths]
            raw_supported = all(value is not None and value > 1e-12 for value in raw)
            clipped_supported = all(
                value is not None and value > 1e-12 for value in clipped
            )
            raw_monotone = bool(
                raw_supported
                and float(raw[1]) < float(raw[0])
                and float(raw[2]) < float(raw[1])
            )
            clipped_monotone = bool(
                clipped_supported
                and float(clipped[1]) < float(clipped[0])
                and float(clipped[2]) < float(clipped[1])
            )
            surface_clear = _articulated_source_clear(
                points,
                final_yaw_offset_deg,
                height_m=height_m,
                gait_phase=gait_phase,
            )
            all_surface_clear &= surface_clear
            raw_supported_all &= raw_supported
            clipped_supported_all &= clipped_supported
            raw_monotone_all &= raw_monotone
            clipped_monotone_all &= clipped_monotone
            rows.append(
                {
                    "height_m": height_m,
                    "gait_phase": gait_phase,
                    "surface_clear": surface_clear,
                    "samples": widths,
                    "raw_monotone": raw_monotone,
                    "clipped_monotone": clipped_monotone,
                    "raw_final_ratio": (
                        None
                        if not raw_supported
                        else float(raw[2]) / float(raw[0])
                    ),
                    "clipped_final_ratio": (
                        None
                        if not clipped_supported
                        else float(clipped[2]) / float(clipped[0])
                    ),
                }
            )
    return {
        "articulated_surface_clear": all_surface_clear,
        "raw_supported_all": raw_supported_all,
        "clipped_supported_all": clipped_supported_all,
        "raw_monotone_all": raw_monotone_all,
        "clipped_monotone_all": clipped_monotone_all,
        "rows": rows,
    }


def _run() -> dict[str, Any]:
    if RESULT.exists():
        raise FileExistsError(f"refusing to overwrite {RESULT}")
    rows = []
    for anchor_fraction in ANCHOR_FRACTIONS:
        for start_radius_ratio in START_RADIUS_RATIOS:
            points = _route_points(anchor_fraction, start_radius_ratio)
            if not _center_path_clear(points):
                raise RuntimeError("frozen doorway center path lost physical validity")
            for final_yaw_offset_deg in FINAL_YAW_OFFSETS_DEG:
                value = _candidate(points, final_yaw_offset_deg)
                rows.append(
                    {
                        "anchor_fraction": anchor_fraction,
                        "start_radius_ratio": start_radius_ratio,
                        "final_yaw_offset_deg": final_yaw_offset_deg,
                        **value,
                    }
                )

    raw_paths = sorted(
        {
            (float(row["anchor_fraction"]), float(row["start_radius_ratio"]))
            for row in rows
            if row["articulated_surface_clear"] and row["raw_monotone_all"]
        }
    )
    clipped_paths = sorted(
        {
            (float(row["anchor_fraction"]), float(row["start_radius_ratio"]))
            for row in rows
            if row["articulated_surface_clear"] and row["clipped_monotone_all"]
        }
    )
    result = {
        "schema_version": 1,
        "kind": "passage_tangential_heading_clipping_diagnostic",
        "date": "2026-11-04",
        "decision": "diagnosis_only_no_runtime_selection",
        "synthetic_only": True,
        "reviewed_real_used": False,
        "production_action": "none_P065_retained",
        "grid": {
            "anchor_fractions": ANCHOR_FRACTIONS,
            "start_radius_ratios": START_RADIUS_RATIOS,
            "final_yaw_offsets_deg": FINAL_YAW_OFFSETS_DEG,
            "body_heights_m": BODY_HEIGHTS_M,
            "gait_phases": GAIT_PHASES,
            "candidates": len(rows),
        },
        "summary": {
            "surface_clear_candidates": sum(
                int(row["articulated_surface_clear"]) for row in rows
            ),
            "raw_monotone_candidates": sum(
                int(row["articulated_surface_clear"] and row["raw_monotone_all"])
                for row in rows
            ),
            "clipped_monotone_candidates": sum(
                int(
                    row["articulated_surface_clear"]
                    and row["clipped_monotone_all"]
                )
                for row in rows
            ),
            "raw_monotone_center_paths": [
                {"anchor_fraction": item[0], "start_radius_ratio": item[1]}
                for item in raw_paths
            ],
            "clipped_monotone_center_paths": [
                {"anchor_fraction": item[0], "start_radius_ratio": item[1]}
                for item in clipped_paths
            ],
        },
        "rows": rows,
        "bindings": {"helper_sha256": sha256_file(Path(__file__))},
        "policy": (
            "Clipping-independent deterministic diagnosis only. The fixed center-path/yaw/body "
            "grid is unchanged from the rejected heading gate, but visibility thresholds are not "
            "used. Raw unbounded image-plane width and clipped ideal-detection width are reported "
            "separately with corrected per-segment heading and articulated partition clearance."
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
                "summary": result["summary"],
            },
            indent=2,
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
