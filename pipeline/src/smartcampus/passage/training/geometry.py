"""Active Passage camera geometry and visible-body projection.

The historical research camera model is intentionally left unchanged.  This
module owns the active model's small recording-constrained corrections so training
cannot silently turn uncertain optics into claimed calibration.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Iterable, Sequence

from .worlds import (
    Camera,
    ProjectedBody,
    Scene,
    installed_research_cameras,
)


CAMERA_GEOMETRY_PROFILE = "installed_orientation_v3"
DETECTOR_BOX_PROJECTION_PROFILE = "dense_visible_surface_v2"
SURFACE_INTERIOR_SUBDIVISIONS = 2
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


def recording_constrained_cameras() -> dict[str, Camera]:
    """Use reported horizontal directions in a consistent partition frame.

    The owner reports a nearly back-to-back mount at about 1.60 m, A about
    30 degrees left into the room and B about 5 degrees right looking outward
    (lens POV). Yaw here is measured from
    the respective room/hall normal, not added to the archived mount yaw.

    Archived lens positions use a mount frame where both y values are positive.
    The active scene instead puts the partition at y=0. Center that plane
    between the opposing lenses, preserving their separation and x values.
    This is an explicit synthetic placement assumption, not measured wall
    thickness or optical calibration. Pitch and inside FOV remain uncertain.
    """

    cameras = installed_research_cameras()
    partition_y = (cameras["inside"].origin[1] + cameras["outside"].origin[1]) * 0.5
    cameras = {
        role: dataclasses.replace(
            camera,
            origin=(camera.origin[0], camera.origin[1] - partition_y, NOMINAL_MOUNT_HEIGHT_M),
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

    for desk in scene.furniture:
        if min(camera.origin[2], float(point[2])) > desk.height:
            continue
        enter, leave = 0.0, 1.0
        for axis, low, high in ((0, desk.min_x, desk.max_x),
                                (1, desk.min_y, desk.max_y), (2, 0.0, desk.height)):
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

    source_points = _dense_detector_surface(list(points))
    # Camera.project recomputes these immutable axes for every point. Resolve
    # them once per body, preserving its scalar arithmetic and image bounds.
    origin, forward, right, up = camera.origin, camera.forward, camera.right, camera.up
    focal_x, focal_y = camera.focal_x, camera.focal_y
    center_x, center_y = camera.width * 0.5, camera.height * 0.5
    projected: list[tuple[float, float]] = []
    in_frame: list[tuple[float, float]] = []
    for point in source_points:
        if not point_visible_to_camera(camera, point, scene):
            continue
        dx, dy, dz = (float(point[index]) - origin[index] for index in range(3))
        depth = dx * forward[0] + dy * forward[1] + dz * forward[2]
        if depth <= 1e-5:
            continue
        horizontal = dx * right[0] + dy * right[1] + dz * right[2]
        vertical = dx * up[0] + dy * up[1] + dz * up[2]
        u = center_x + focal_x * horizontal / depth
        v = center_y - focal_y * vertical / depth
        projected.append((u, v))
        if 0.0 <= u < camera.width and 0.0 <= v < camera.height:
            in_frame.append((u, v))

    if len(in_frame) < 2 or not projected:
        return None

    x1 = min(item[0] for item in in_frame)
    y1 = min(item[1] for item in in_frame)
    x2 = max(item[0] for item in in_frame)
    y2 = max(item[1] for item in in_frame)
    width = x2 - x1
    height = y2 - y1
    if width < 8.0 or height < 12.0:
        return None

    raw_y1 = min(item[1] for item in projected)
    raw_y2 = max(item[1] for item in projected)
    raw_height = max(1.0, raw_y2 - raw_y1)
    return ProjectedBody(
        bbox=(x1, y1, x2, y2),
        visible_fraction=len(in_frame) / max(1, len(source_points)),
        image_occupancy_fraction=(width * height) / (camera.width * camera.height),
        clipped_height_fraction=height / raw_height,
        in_frame_points=len(in_frame),
    )

