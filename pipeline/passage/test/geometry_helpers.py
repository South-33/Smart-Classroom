from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path

from pipeline.passage.training.geometry import (
    SURFACE_INTERIOR_SUBDIVISIONS,
    recording_constrained_cameras,
)
from pipeline.passage.training.physical_worlds import StaticObstacle
from pipeline.passage.training.worlds import Camera, Scene


CLASSROOM_REFERENCE = (
    Path(__file__).resolve().parents[3]
    / "pipeline/passage/training/scenes/classroom/scene.json"
)


def reference_classroom(
    *,
    hallway_extent_x_m: tuple[float, float] | None = None,
    hallway_depth_m: float | None = None,
    door_opening_m: float | None = None,
) -> tuple[Scene, dict[str, Camera]]:
    """Load the retained classroom fixture in the shared physical frame."""

    data = json.loads(CLASSROOM_REFERENCE.read_text(encoding="utf-8"))
    objects = data["objects"]
    room_floor = next(row["bounds_m"] for row in objects if row["name"] == "classroom_floor")
    hall_floor = next(row["bounds_m"] for row in objects if row["name"] == "hallway_floor")
    hall_x = hallway_extent_x_m or (hall_floor[0][0], hall_floor[1][0])
    hall_depth = -hall_floor[0][1] if hallway_depth_m is None else float(hallway_depth_m)
    wall_thickness = data["source_manifest"]["dimensions"]["wall_thickness"]
    if (
        not all(math.isfinite(v) for v in (*hall_x, hall_depth))
        or hall_x[0] > hall_floor[0][0]
        or hall_x[1] < hall_floor[1][0]
        or hall_depth <= wall_thickness
    ):
        raise ValueError(
            "hallway extent must include the supplied segment and depth must exceed wall thickness"
        )

    objects = [dict(row, bounds_m=[list(p) for p in row["bounds_m"]]) for row in objects]
    for row in objects:
        lo, hi = row["bounds_m"]
        if row["name"] == "hallway_floor":
            lo[0], hi[0], lo[1] = hall_x[0], hall_x[1], -hall_depth
        elif row["name"] == "hallway_opposite_wall":
            lo[0], hi[0], lo[1], hi[1] = (
                hall_x[0],
                hall_x[1],
                -hall_depth,
                -hall_depth + wall_thickness,
            )
    floor = [row["bounds_m"] for row in objects if row["walkable"]]
    solids = []
    for row in objects:
        if not row["collision"]:
            continue
        lo, hi = row["bounds_m"]
        solids.append(
            StaticObstacle(
                row["name"],
                lo[0],
                hi[0],
                lo[1],
                hi[1],
                lo[2],
                hi[2],
                opaque=row["opaque"],
            )
        )
    doorway_left, doorway_right = data["source_manifest"]["doorway_bounds_world_x"]
    if door_opening_m is not None:
        opening = float(door_opening_m)
        if not math.isfinite(opening) or not 0 < opening <= doorway_right - doorway_left:
            raise ValueError(
                "door opening must be positive and no wider than the supplied doorway"
            )
        glass = next(s for s in solids if s.name == "fixed_glass")
        solids.append(
            StaticObstacle(
                "sliding_glass",
                doorway_left - opening,
                doorway_right - opening,
                glass.min_y,
                glass.max_y,
                glass.min_z,
                glass.max_z,
                opaque=False,
            )
        )
        doorway_left = doorway_right - opening
    scene = Scene(
        doorway_min_x=doorway_left,
        doorway_max_x=doorway_right,
        doorway_height=data["source_manifest"]["dimensions"]["doorway_height"],
        floor_min_x=min(bounds[0][0] for bounds in floor),
        floor_max_x=max(bounds[1][0] for bounds in floor),
        floor_min_y=min(bounds[0][1] for bounds in floor),
        floor_max_y=max(bounds[1][1] for bounds in floor),
        obstacles=tuple(solids),
        camera_origins=tuple(
            (role, tuple(data["cameras"][role]["origin_m"]))
            for role in ("inside", "outside")
        ),
        floor_outline=tuple(
            dict.fromkeys(
                (
                    (hall_x[0], -hall_depth),
                    (hall_x[1], -hall_depth),
                    (hall_x[1], 0.0),
                    (room_floor[1][0], 0.0),
                    (room_floor[1][0], room_floor[1][1]),
                    (room_floor[0][0], room_floor[1][1]),
                    (room_floor[0][0], 0.0),
                    (hall_x[0], 0.0),
                )
            )
        ),
    )
    return scene, recording_constrained_cameras(scene=scene)


def dense_detector_surface(
    points: Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float], ...]:
    """Scalar reference for the active vectorized detector-surface densification."""

    source = tuple(tuple(float(value) for value in point[:3]) for point in points)
    if not source:
        return ()
    centroid = tuple(
        sum(point[axis] for point in source) / len(source)
        for axis in range(3)
    )
    dense = list(source)
    for point in source:
        for subdivision in range(1, SURFACE_INTERIOR_SUBDIVISIONS + 1):
            fraction = subdivision / (SURFACE_INTERIOR_SUBDIVISIONS + 1)
            dense.append(
                tuple(
                    point[axis] + (centroid[axis] - point[axis]) * fraction
                    for axis in range(3)
                )
            )
    return tuple(dense)
