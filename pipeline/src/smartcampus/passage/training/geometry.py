"""Active Stage-A camera geometry and visible-body projection.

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


CAMERA_GEOMETRY_PROFILE = "recording_constrained_v2"
DETECTOR_BOX_PROJECTION_PROFILE = "dense_visible_surface_v2"
SURFACE_INTERIOR_SUBDIVISIONS = 2
OUTSIDE_EFFECTIVE_YAW_DEG = -90.0
OUTSIDE_EFFECTIVE_PITCH_DEG = 5.0
INSIDE_EFFECTIVE_YAW_DEG = 0.0
INSIDE_EFFECTIVE_PITCH_DEG = 10.0
INSIDE_EFFECTIVE_HFOV_DEG = 120.0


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
    """Return the fixed Stage-A effective camera projection.

    Camera B keeps the documented ~88 degree horizontal FOV and checked-in
    lens origin, but its effective optical axis is corridor-facing. That axis
    was constrained from bounded Sep-17 development recordings.

    Camera A now uses a wider, lower effective view. Current-production
    Session 4 replay disproved the old assumption that the research pose
    covered installed A births: positive inside starts include strongly clipped
    edge arrivals and smaller/lower boxes than V1 could produce. The V2 values
    only make the synthetic image-space envelope cover that observed regime.
    They are not a physical lens or mount calibration.
    """

    cameras = installed_research_cameras()
    inside = cameras["inside"]
    cameras["inside"] = dataclasses.replace(
        inside,
        forward=_rotate_horizontal(
            inside.forward,
            INSIDE_EFFECTIVE_YAW_DEG,
            INSIDE_EFFECTIVE_PITCH_DEG,
        ),
        hfov_deg=INSIDE_EFFECTIVE_HFOV_DEG,
        hfov_source=(
            f"{inside.hfov_source}; Stage-A {CAMERA_GEOMETRY_PROFILE} effective "
            "image-space envelope constrained by installed lifecycle geometry, not optical calibration"
        ),
    )
    outside = cameras["outside"]
    cameras["outside"] = dataclasses.replace(
        outside,
        forward=_rotate_horizontal(
            outside.forward,
            OUTSIDE_EFFECTIVE_YAW_DEG,
            OUTSIDE_EFFECTIVE_PITCH_DEG,
        ),
        hfov_source=(
            f"{outside.hfov_source}; Stage-A {CAMERA_GEOMETRY_PROFILE} effective "
            "axis constrained by bounded installed-camera track geometry, not optical calibration"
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
    """Return whether the partition/doorway leaves one 3D point visible."""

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
    projected: list[tuple[float, float]] = []
    in_frame: list[tuple[float, float]] = []
    for point in source_points:
        if not point_visible_to_camera(camera, point, scene):
            continue
        image = camera.project(point)
        if image is None:
            continue
        u, v, _depth = image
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

