"""Active Passage camera geometry and visible-body projection.

The historical research camera model is intentionally left unchanged.  This
module owns the active model's small recording-constrained corrections so training
cannot silently turn uncertain optics into claimed calibration.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from pipeline.passage.training.worlds import (
    Camera,
    ProjectedBody,
    Scene,
    installed_research_cameras,
)
from pipeline.passage.training.physical_worlds import StaticObstacle


CAMERA_GEOMETRY_PROFILE = "installed_orientation_v3"
DETECTOR_BOX_PROJECTION_PROFILE = "dense_visible_surface_v2"
SURFACE_INTERIOR_SUBDIVISIONS = 2
OUTSIDE_EFFECTIVE_YAW_DEG = -5.0
OUTSIDE_EFFECTIVE_PITCH_DEG = 5.0
INSIDE_EFFECTIVE_YAW_DEG = 30.0
INSIDE_EFFECTIVE_PITCH_DEG = 10.0
INSIDE_EFFECTIVE_HFOV_DEG = 120.0
NOMINAL_MOUNT_HEIGHT_M = 1.60
CLASSROOM_REFERENCE = Path(__file__).resolve().parents[3] / "pipeline/passage/training/scenes/classroom/scene.json"


def reference_classroom(
    *, hallway_extent_x_m: tuple[float, float] | None = None,
    hallway_depth_m: float | None = None,
    door_opening_m: float | None = None,
) -> tuple[Scene, dict[str, Camera]]:
    """Load the owner's rough room and mount in their shared physical frame.

    Source geometry is data, not a second simulator. Navigation uses its solid
    footprints; projection uses only opaque volumes. Optics retain the existing
    uncertainty assumptions and current reported directions, not the mesh's old
    20-degree name or a fabricated default glTF viewer camera.
    """
    data = json.loads(CLASSROOM_REFERENCE.read_text(encoding="utf-8"))
    objects = data["objects"]
    room_floor = next(row["bounds_m"] for row in objects if row["name"] == "classroom_floor")
    hall_floor = next(row["bounds_m"] for row in objects if row["name"] == "hallway_floor")
    hall_x = hallway_extent_x_m or (hall_floor[0][0], hall_floor[1][0])
    hall_depth = -hall_floor[0][1] if hallway_depth_m is None else float(hallway_depth_m)
    wall_thickness = data["source_manifest"]["dimensions"]["wall_thickness"]
    if (not all(math.isfinite(v) for v in (*hall_x, hall_depth))
            or hall_x[0] > hall_floor[0][0] or hall_x[1] < hall_floor[1][0]
            or hall_depth <= wall_thickness):
        raise ValueError("hallway extent must include the supplied segment and depth must exceed wall thickness")
    # Extend one physical corridor, not the classroom or its camera/door frame.
    # Its floor and opposite wall move together; reference bytes stay unchanged.
    objects = [dict(row, bounds_m=[list(p) for p in row["bounds_m"]]) for row in objects]
    for row in objects:
        lo, hi = row["bounds_m"]
        if row["name"] == "hallway_floor":
            lo[0], hi[0], lo[1] = hall_x[0], hall_x[1], -hall_depth
        elif row["name"] == "hallway_opposite_wall":
            lo[0], hi[0], lo[1], hi[1] = hall_x[0], hall_x[1], -hall_depth, -hall_depth + wall_thickness
    floor = [row["bounds_m"] for row in objects if row["walkable"]]
    solids = []
    for row in objects:
        if not row["collision"]:
            continue
        lo, hi = row["bounds_m"]
        solids.append(StaticObstacle(row["name"], lo[0], hi[0], lo[1], hi[1],
                                     lo[2], hi[2], opaque=row["opaque"]))
    doorway_left, doorway_right = data["source_manifest"]["doorway_bounds_world_x"]
    if door_opening_m is not None:
        opening = float(door_opening_m)
        if not math.isfinite(opening) or not 0 < opening <= doorway_right - doorway_left:
            raise ValueError("door opening must be positive and no wider than the supplied doorway")
        # The owner reports opening from the handle beside the camera, sliding
        # the panel away from that jamb. The resulting gap stays near the mount.
        # Use the fixed glass's plane/thickness as an explicit rough assumption.
        glass = next(s for s in solids if s.name == "fixed_glass")
        solids.append(StaticObstacle("sliding_glass", doorway_left - opening, doorway_right - opening,
                                     glass.min_y, glass.max_y, glass.min_z, glass.max_z, opaque=False))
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
        camera_origins=tuple((role, tuple(data["cameras"][role]["origin_m"])) for role in ("inside", "outside")),
        floor_outline=tuple(dict.fromkeys((
            (hall_x[0], -hall_depth), (hall_x[1], -hall_depth),
            (hall_x[1], 0.0), (room_floor[1][0], 0.0),
            (room_floor[1][0], room_floor[1][1]), (room_floor[0][0], room_floor[1][1]),
            (room_floor[0][0], 0.0), (hall_x[0], 0.0),
        ))),
    )
    return scene, recording_constrained_cameras(scene=scene)


def _rotate_horizontal(
    vector: Sequence[float], yaw_deg: float, pitch_deg: float
) -> tuple[float, float, float]:
    """Rotate one forward vector without changing image roll."""

    x, y = float(vector[0]), float(vector[1])
    norm = math.hypot(x, y)
    if norm <= 1e-12:
        raise ValueError("camera forward vector has no horizontal component")
    x /= norm
    y /= norm
    yaw = math.radians(float(yaw_deg))
    rotated_x = x * math.cos(yaw) - y * math.sin(yaw)
    rotated_y = x * math.sin(yaw) + y * math.cos(yaw)
    pitch = math.radians(float(pitch_deg))
    horizontal_scale = math.cos(pitch)
    return (
        rotated_x * horizontal_scale,
        rotated_y * horizontal_scale,
        math.sin(pitch),
    )


def recording_constrained_cameras(*, scene: Scene | None = None) -> dict[str, Camera]:
    """Use reported horizontal directions in a consistent partition frame.

    The owner reports a nearly back-to-back mount at about 1.60 m, A about
    30 degrees left into the room and B about 5 degrees right looking outward
    (lens POV). Yaw here is measured from
    the respective room/hall normal, not added to the archived mount yaw.

    Archived lens positions use a mount frame where both y values are positive.
    The active scene instead puts the partition at y=0. Center that plane
    between the opposing lenses, preserving their separation and x values.
    This is an explicit synthetic placement assumption, not measured wall
    thickness or optical calibration. A supplied scene's lens origins replace
    that historical assumption. Pitch and inside FOV remain uncertain.
    """

    cameras = installed_research_cameras()
    origins = dict(scene.camera_origins) if scene is not None else {}
    if origins and set(origins) != set(cameras):
        raise ValueError("scene camera origins require both inside and outside")
    partition_y = (cameras["inside"].origin[1] + cameras["outside"].origin[1]) * 0.5
    cameras = {
        role: dataclasses.replace(
            camera,
            origin=origins.get(role, (camera.origin[0], camera.origin[1] - partition_y, NOMINAL_MOUNT_HEIGHT_M)),
        )
        for role, camera in cameras.items()
    }
    inside = cameras["inside"]
    cameras["inside"] = dataclasses.replace(
        inside,
        forward=_rotate_horizontal(
            (0.0, 1.0, 0.0),
            INSIDE_EFFECTIVE_YAW_DEG,
            INSIDE_EFFECTIVE_PITCH_DEG,
        ),
        hfov_deg=INSIDE_EFFECTIVE_HFOV_DEG,
        hfov_source=(
            f"{inside.hfov_source}; {CAMERA_GEOMETRY_PROFILE}: owner-reported yaw; "
            "centered partition, pitch and inside FOV are synthetic assumptions, not optical calibration"
        ),
    )
    outside = cameras["outside"]
    cameras["outside"] = dataclasses.replace(
        outside,
        forward=_rotate_horizontal(
            (0.0, -1.0, 0.0),
            OUTSIDE_EFFECTIVE_YAW_DEG,
            OUTSIDE_EFFECTIVE_PITCH_DEG,
        ),
        hfov_source=(
            f"{outside.hfov_source}; {CAMERA_GEOMETRY_PROFILE}: owner-reported yaw; "
            "centered partition and pitch are synthetic assumptions, not optical calibration"
        ),
    )
    if origins:
        cameras = {role: dataclasses.replace(camera, hfov_source=(
            "shared physical scene lens-frame reference; current owner-reported yaw; "
            "FOV, tilt and approximate lens origins are not optical calibration"))
            for role, camera in cameras.items()}
    return cameras


def camera_geometry_variant(
    camera: Camera,
    *,
    yaw_offset_deg: float = 0.0,
    pitch_deg: float | None = None,
    hfov_deg: float | None = None,
) -> Camera:
    """Apply bounded synthetic camera-domain uncertainty to one effective view.

    Yaw is an offset from the current effective axis. Pitch and HFOV are
    absolute values when supplied. This is a synthetic-domain transform, not a
    claim that the installed camera has been physically calibrated.
    """

    current_pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(camera.forward[2])))))
    target_pitch = current_pitch if pitch_deg is None else float(pitch_deg)
    target_hfov = float(camera.hfov_deg) if hfov_deg is None else float(hfov_deg)
    if not 40.0 <= target_hfov <= 170.0:
        raise ValueError("synthetic camera HFOV must stay within 40..170 degrees")
    if not -60.0 <= target_pitch <= 60.0:
        raise ValueError("synthetic camera pitch must stay within -60..60 degrees")
    if not -45.0 <= float(yaw_offset_deg) <= 45.0:
        raise ValueError("synthetic camera yaw offset must stay within -45..45 degrees")
    return dataclasses.replace(
        camera,
        forward=_rotate_horizontal(camera.forward, float(yaw_offset_deg), target_pitch),
        hfov_deg=target_hfov,
        hfov_source=(
            f"{camera.hfov_source}; synthetic domain variant yaw {float(yaw_offset_deg):+.2f} deg, "
            f"pitch {target_pitch:+.2f} deg, HFOV {target_hfov:.2f} deg"
        ),
    )


def point_visible_to_camera(camera: Camera, point: Sequence[float], scene: Scene) -> bool:
    """Trace the same partition and furniture used by floor navigation."""

    for min_x, max_x, min_y, max_y, min_z, max_z in _opaque_bounds(scene):
        if min(camera.origin[2], float(point[2])) > max_z:
            continue
        enter, leave = 0.0, 1.0
        for axis, low, high in ((0, min_x, max_x), (1, min_y, max_y), (2, min_z, max_z)):
            origin = camera.origin[axis]
            delta = float(point[axis]) - origin
            if abs(delta) <= 1e-12:
                if origin < low or origin > high:
                    enter, leave = 1.0, 0.0
                    break
            else:
                a, b = (low - origin) / delta, (high - origin) / delta
                enter, leave = max(enter, min(a, b)), min(leave, max(a, b))
                if enter >= leave:
                    break
        if enter < leave and leave > 1e-6 and enter < 1.0 - 1e-6:
            return False

    if scene.obstacles:
        return True

    camera_y = float(camera.origin[1])
    point_y = float(point[1])
    if (camera_y - scene.partition_y) * (point_y - scene.partition_y) >= 0.0:
        return True
    denominator = point_y - camera_y
    if abs(denominator) <= 1e-12:
        return True
    fraction = (scene.partition_y - camera_y) / denominator
    if not 0.0 < fraction < 1.0:
        return True
    x = camera.origin[0] + (float(point[0]) - camera.origin[0]) * fraction
    z = camera.origin[2] + (float(point[2]) - camera.origin[2]) * fraction
    return (
        scene.doorway_min_x <= x <= scene.doorway_max_x
        and 0.0 <= z <= scene.doorway_height
    )


def _opaque_bounds(scene: Scene):
    for desk in scene.furniture:
        yield (desk.min_x, desk.max_x, desk.min_y, desk.max_y, 0.0, desk.height)
    for solid in scene.obstacles:
        if solid.opaque:
            yield (solid.min_x, solid.max_x, solid.min_y, solid.max_y, solid.min_z, solid.max_z)


def _dense_detector_surface(
    points: Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float], ...]:
    """Fill sparse body-surface rays without changing the outer body model.

    The articulated body has only a few dozen surface samples. Near an image
    boundary, one sample entering/leaving the frame can otherwise collapse the
    detector box in a single frame. Two deterministic interior samples per
    surface-to-centroid ray are the smallest bounded-development repair that
    brought synthetic one-frame box changes into the installed-camera envelope
    without hard-clamping boxes to image edges.
    """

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


def project_visible_body(
    camera: Camera,
    points: Iterable[Sequence[float]],
    scene: Scene,
) -> ProjectedBody | None:
    """Project a dense physically visible surface into the active detector box.

    The archived research helper hard-clamps a full-body rectangle to the image,
    while the first active helper used only sparse in-frame surface samples. The
    former over-clipped and the latter produced quantized box collapses. This
    version densifies the same articulated body interior, applies the same
    doorway/image visibility test to every sample, and still derives the box
    only from samples actually visible in-frame.
    """

    raw = tuple(tuple(float(value) for value in point[:3]) for point in points)
    if not raw:
        return None
    source = np.asarray(raw, dtype=np.float64)
    # Preserve the scalar centroid and multiply/add order so generation caches
    # keep exactly the same boxes, tracking, features and physical supervision.
    centroid = np.asarray([sum(p[axis] for p in raw) / len(raw) for axis in range(3)])
    fractions = np.arange(1, SURFACE_INTERIOR_SUBDIVISIONS + 1, dtype=np.float64)
    fractions /= SURFACE_INTERIOR_SUBDIVISIONS + 1
    interior = source[:, None, :] + (centroid - source)[:, None, :] * fractions[None, :, None]
    dense = np.concatenate((source, interior.reshape(-1, 3)), axis=0)

    visible = np.ones(len(dense), dtype=bool)
    for min_x, max_x, min_y, max_y, min_z, max_z in _opaque_bounds(scene):
        possible = np.minimum(camera.origin[2], dense[:, 2]) <= max_z
        if not possible.any():
            continue
        enter, leave = np.zeros(len(dense)), np.ones(len(dense))
        for axis, low, high in (
            (0, min_x, max_x), (1, min_y, max_y), (2, min_z, max_z)
        ):
            origin = camera.origin[axis]
            delta = dense[:, axis] - origin
            parallel = np.abs(delta) <= 1e-12
            denominator = np.where(parallel, 1.0, delta)
            a, b = (low - origin) / denominator, (high - origin) / denominator
            enter = np.maximum(enter, np.where(parallel, 0.0, np.minimum(a, b)))
            leave = np.minimum(leave, np.where(parallel, 1.0, np.maximum(a, b)))
            if origin < low or origin > high:
                enter[parallel], leave[parallel] = 1.0, 0.0
        visible &= ~(possible & (enter < leave) & (leave > 1e-6) & (enter < 1.0 - 1e-6))

    if not scene.obstacles:
        camera_y = float(camera.origin[1])
        denominator = dense[:, 1] - camera_y
        across = (camera_y - scene.partition_y) * (dense[:, 1] - scene.partition_y) < 0.0
        fraction = (scene.partition_y - camera_y) / np.where(np.abs(denominator) <= 1e-12, 1.0, denominator)
        across &= (np.abs(denominator) > 1e-12) & (fraction > 0.0) & (fraction < 1.0)
        wall_x = camera.origin[0] + (dense[:, 0] - camera.origin[0]) * fraction
        wall_z = camera.origin[2] + (dense[:, 2] - camera.origin[2]) * fraction
        visible &= ~across | (
            (wall_x >= scene.doorway_min_x) & (wall_x <= scene.doorway_max_x)
            & (wall_z >= 0.0) & (wall_z <= scene.doorway_height)
        )

    dx, dy, dz = (dense[:, axis] - camera.origin[axis] for axis in range(3))
    forward, right, up = camera.forward, camera.right, camera.up
    depth = dx * forward[0] + dy * forward[1] + dz * forward[2]
    valid = visible & (depth > 1e-5)
    if not valid.any():
        return None
    horizontal = dx * right[0] + dy * right[1] + dz * right[2]
    vertical = dx * up[0] + dy * up[1] + dz * up[2]
    u = camera.width * 0.5 + camera.focal_x * horizontal[valid] / depth[valid]
    v = camera.height * 0.5 - camera.focal_y * vertical[valid] / depth[valid]
    inside = (u >= 0.0) & (u < camera.width) & (v >= 0.0) & (v < camera.height)
    count = int(inside.sum())
    if count < 2:
        return None
    x1, y1, x2, y2 = float(u[inside].min()), float(v[inside].min()), float(u[inside].max()), float(v[inside].max())
    width, height = x2 - x1, y2 - y1
    if width < 8.0 or height < 12.0:
        return None
    return ProjectedBody(
        bbox=(x1, y1, x2, y2),
        visible_fraction=count / len(dense),
        image_occupancy_fraction=(width * height) / (camera.width * camera.height),
        clipped_height_fraction=height / max(1.0, float(v.max() - v.min())),
        in_frame_points=count,
    )

