"""Active Passage camera geometry and visible-body projection.

The historical research camera model is intentionally left unchanged.  This
module owns the active model's small recording-constrained corrections so training
cannot silently turn uncertain optics into claimed calibration.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Iterable, Sequence

import numpy as np

from pipeline.passage.training.worlds import (
    Camera,
    ProjectedBody,
    Scene,
    installed_research_cameras,
)


CAMERA_GEOMETRY_PROFILE = "installed_orientation_v3"
SURFACE_INTERIOR_SUBDIVISIONS = 2
_INTERIOR_FRACTIONS = (
    np.arange(1, SURFACE_INTERIOR_SUBDIVISIONS + 1, dtype=np.float64)
    / (SURFACE_INTERIOR_SUBDIVISIONS + 1)
)[None, :, None]
OUTSIDE_EFFECTIVE_YAW_DEG = -5.0
OUTSIDE_EFFECTIVE_PITCH_DEG = 5.0
INSIDE_EFFECTIVE_YAW_DEG = 30.0
INSIDE_EFFECTIVE_PITCH_DEG = 10.0
INSIDE_EFFECTIVE_HFOV_DEG = 120.0
NOMINAL_MOUNT_HEIGHT_M = 1.60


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


def _ray_obstacles(camera: Camera, points: np.ndarray, scene: Scene):
    """Skip only solids outside the box containing every camera-to-body ray."""
    if not scene.furniture and not scene.obstacles:
        return
    x0, y0, z0 = np.minimum(camera.origin, points.min(axis=0))
    x1, y1, z1 = np.maximum(camera.origin, points.max(axis=0))
    for bounds in _opaque_bounds(scene):
        left, right, front, back, bottom, top = bounds
        if left <= x1 and right >= x0 and front <= y1 and back >= y0 and bottom <= z1 and top >= z0:
            yield bounds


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

    if isinstance(points, np.ndarray):
        if points.size == 0:
            return None
        source = np.asarray(points[:, :3], dtype=np.float64)
    elif isinstance(points, (list, tuple)):
        if not points:
            return None
        source = np.asarray(points, dtype=np.float64)[:, :3]
    else:
        raw = tuple(tuple(float(value) for value in point[:3]) for point in points)
        if not raw:
            return None
        source = np.asarray(raw, dtype=np.float64)
    # Preserve the scalar centroid and multiply/add order so generation caches
    # keep exactly the same boxes, tracking, features and physical supervision.
    n_points = len(source)
    cols = source.T.tolist()
    centroid = np.asarray(
        (sum(cols[0]) / n_points, sum(cols[1]) / n_points, sum(cols[2]) / n_points),
        dtype=np.float64,
    )
    interior = source[:, None, :] + (centroid - source)[:, None, :] * _INTERIOR_FRACTIONS
    dense = np.concatenate((source, interior.reshape(-1, 3)), axis=0)

    visible = np.ones(len(dense), dtype=bool)
    for min_x, max_x, min_y, max_y, min_z, max_z in _ray_obstacles(camera, dense, scene):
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

