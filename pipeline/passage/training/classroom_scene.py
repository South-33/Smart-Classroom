"""Load the retained authored classroom into the shared Passage scene model."""

from __future__ import annotations

import json
import math
from pathlib import Path

from pipeline.passage.training.geometry import recording_constrained_cameras
from pipeline.passage.training.physical_worlds import Camera, Scene, StaticObstacle


CLASSROOM_REFERENCE = Path(__file__).resolve().parent / "scenes/classroom/scene.json"


def reference_classroom(
    *,
    hallway_extent_x_m: tuple[float, float] | None = None,
    hallway_depth_m: float | None = None,
    door_opening_m: float | None = None,
) -> tuple[Scene, dict[str, Camera]]:
    """Load the retained classroom fixture in its authored physical frame.

    This is reference geometry, not optical calibration.  Opaque solids block
    sight, transparent glass blocks pedestrians but passes sight, and the
    checked-in lens-front coordinates stay on the room side of the glass.
    """

    data = json.loads(CLASSROOM_REFERENCE.read_text(encoding="utf-8"))
    objects = data["objects"]
    room_floor = next(row["bounds_m"] for row in objects if row["name"] == "classroom_floor")
    hall_floor = next(row["bounds_m"] for row in objects if row["name"] == "hallway_floor")
    hall_x = hallway_extent_x_m or (hall_floor[0][0], hall_floor[1][0])
    hall_depth = -hall_floor[0][1] if hallway_depth_m is None else float(hallway_depth_m)
    wall_thickness = float(data["source_manifest"]["dimensions"]["wall_thickness"])
    if (
        not all(math.isfinite(value) for value in (*hall_x, hall_depth))
        or hall_x[0] > hall_floor[0][0]
        or hall_x[1] < hall_floor[1][0]
        or hall_depth <= wall_thickness
    ):
        raise ValueError(
            "hallway extent must include the supplied segment and depth must exceed wall thickness"
        )

    rows = [dict(row, bounds_m=[list(point) for point in row["bounds_m"]]) for row in objects]
    for row in rows:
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

    floor_bounds = [row["bounds_m"] for row in rows if row["walkable"]]
    solids: list[StaticObstacle] = []
    for row in rows:
        if not row["collision"]:
            continue
        lo, hi = row["bounds_m"]
        solids.append(
            StaticObstacle(
                str(row["name"]),
                float(lo[0]),
                float(hi[0]),
                float(lo[1]),
                float(hi[1]),
                float(lo[2]),
                float(hi[2]),
                opaque=bool(row["opaque"]),
            )
        )

    doorway_left, doorway_right = (
        float(value) for value in data["source_manifest"]["doorway_bounds_world_x"]
    )
    if door_opening_m is not None:
        opening = float(door_opening_m)
        if not math.isfinite(opening) or not 0 < opening <= doorway_right - doorway_left:
            raise ValueError("door opening must be positive and no wider than the supplied doorway")
        glass = next(solid for solid in solids if solid.name == "fixed_glass")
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
        doorway_height=float(data["source_manifest"]["dimensions"]["doorway_height"]),
        floor_min_x=min(float(bounds[0][0]) for bounds in floor_bounds),
        floor_max_x=max(float(bounds[1][0]) for bounds in floor_bounds),
        floor_min_y=min(float(bounds[0][1]) for bounds in floor_bounds),
        floor_max_y=max(float(bounds[1][1]) for bounds in floor_bounds),
        obstacles=tuple(solids),
        camera_origins=tuple(
            (role, tuple(float(value) for value in data["cameras"][role]["origin_m"]))
            for role in ("inside", "outside")
        ),
        floor_outline=tuple(
            dict.fromkeys(
                (
                    (float(hall_x[0]), -hall_depth),
                    (float(hall_x[1]), -hall_depth),
                    (float(hall_x[1]), 0.0),
                    (float(room_floor[1][0]), 0.0),
                    (float(room_floor[1][0]), float(room_floor[1][1])),
                    (float(room_floor[0][0]), float(room_floor[1][1])),
                    (float(room_floor[0][0]), 0.0),
                    (float(hall_x[0]), 0.0),
                )
            )
        ),
    )
    return scene, recording_constrained_cameras(scene=scene)


__all__ = ["CLASSROOM_REFERENCE", "reference_classroom"]
