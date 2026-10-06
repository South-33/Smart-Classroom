"""Deterministic articulated motion used by the active Passage harness.

The historical synthetic worlds still define where a person travels. This
module owns body/head orientation and articulation for active Passage so
detector boxes and pose keypoints are derived from the same 3D body state.
Extreme styles are explicit stress cases, not claims about their prevalence in
the installed classroom.
"""

from __future__ import annotations

from dataclasses import dataclass
from bisect import bisect_right
import hashlib
import math
import random
from typing import Literal, Sequence

from pipeline.passage.training.worlds import Actor, actor_state


COCO_KEYPOINT_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

FacingMode = Literal["travel", "side_left", "side_right", "backward", "turn"]
ArmMode = Literal["swing", "wave", "t_pose"]
VerticalMode = Literal["normal", "crouch", "jump", "skip", "run", "lean"]


@dataclass(frozen=True, slots=True)
class MotionStyle:
    name: str
    facing: FacingMode = "travel"
    arms: ArmMode = "swing"
    vertical: VerticalMode = "normal"
    stride_scale: float = 1.0
    shoulder_scale: float = 1.0
    hip_scale: float = 1.0
    path_curve_m: float = 0.0
    pause_non_crossing: bool = False


@dataclass(frozen=True, slots=True)
class ArticulatedActorFrame:
    center: tuple[float, float, float]
    travel_heading: tuple[float, float]
    body_heading: tuple[float, float]
    keypoints: tuple[tuple[float, float, float], ...]
    surface_points: tuple[tuple[float, float, float], ...]


MOTION_STRESS_STYLES = (
    MotionStyle("normal"),
    MotionStyle("wide_stride", stride_scale=1.35, shoulder_scale=1.08),
    MotionStyle("short_stride", stride_scale=0.65, hip_scale=1.08),
    MotionStyle("sideways_left", facing="side_left"),
    MotionStyle("sideways_right", facing="side_right"),
    MotionStyle("backward", facing="backward"),
    MotionStyle("turning_curve", facing="turn", path_curve_m=0.28),
    MotionStyle("wave", arms="wave"),
    MotionStyle("t_pose", arms="t_pose"),
    MotionStyle("crouch", vertical="crouch"),
    MotionStyle("jump", vertical="jump"),
    MotionStyle("skip", vertical="skip", stride_scale=1.15),
    MotionStyle("run", vertical="run", stride_scale=1.55),
    MotionStyle("lean", vertical="lean"),
    MotionStyle("pause", pause_non_crossing=True),
)

NORMAL_MOTION_STYLES = (
    MotionStyle("normal"),
    MotionStyle("wide_stride_mild", stride_scale=1.12, shoulder_scale=1.04),
    MotionStyle("short_stride_mild", stride_scale=0.88, hip_scale=1.04),
    MotionStyle("turning_curve_mild", facing="turn", path_curve_m=0.10),
    MotionStyle("wave_mild", arms="wave"),
)


def _seed(world_seed: int, actor_id: str) -> int:
    digest = hashlib.sha256(
        f"{int(world_seed)}:passage-motion:{actor_id}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def style_for_actor(*, world_seed: int, actor_id: str) -> MotionStyle:
    """Choose one reproducible mild style for the ordinary synthetic stream.

    The installed recordings do not justify assigning population probabilities
    to T-poses, jumps, crouches, backward walking, or the other adversarial
    cases. Those remain explicit stress styles rather than being mixed into the
    default training distribution by accident.
    """

    rng = random.Random(_seed(world_seed, actor_id))
    base = NORMAL_MOTION_STYLES[rng.randrange(len(NORMAL_MOTION_STYLES))]
    # Small proportion changes make repeated actors less mannequin-like without
    # pretending they are a fitted anthropometric distribution.
    return MotionStyle(
        name=base.name,
        facing=base.facing,
        arms=base.arms,
        vertical=base.vertical,
        stride_scale=base.stride_scale * rng.uniform(0.92, 1.08),
        shoulder_scale=base.shoulder_scale * rng.uniform(0.90, 1.10),
        hip_scale=base.hip_scale * rng.uniform(0.92, 1.08),
        path_curve_m=base.path_curve_m * rng.uniform(0.85, 1.15),
        pause_non_crossing=base.pause_non_crossing,
    )


def _normalize(vector: Sequence[float]) -> tuple[float, float]:
    x, y = float(vector[0]), float(vector[1])
    norm = math.hypot(x, y)
    if norm <= 1e-9:
        return (0.0, 1.0)
    return (x / norm, y / norm)


def _rotate(vector: Sequence[float], degrees: float) -> tuple[float, float]:
    x, y = _normalize(vector)
    angle = math.radians(float(degrees))
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return (x * cosine - y * sine, x * sine + y * cosine)


def _smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


def _effective_timestamp(actor: Actor, timestamp_ms: float, style: MotionStyle) -> float:
    """Pause only non-crossing paths so synthetic crossing truth stays exact."""

    if not style.pause_non_crossing or actor.scenario not in {
        "hall_passby",
        "inside_passby",
        "inside_retreat",
        "inside_edge_linger",
        "inside_edge_wander",
        "outside_edge_linger",
    }:
        return float(timestamp_ms)
    duration = max(1.0, float(actor.end_ms - actor.start_ms))
    progress = (float(timestamp_ms) - actor.start_ms) / duration
    if progress <= 0.38:
        warped = progress
    elif progress <= 0.58:
        warped = 0.38
    else:
        warped = 0.38 + (progress - 0.58) / 0.42 * 0.62
    warped = min(1.0, max(0.0, warped))
    return float(actor.start_ms) + warped * duration


def articulated_actor_frame(
    actor: Actor,
    *,
    timestamp_ms: float,
    style: MotionStyle,
) -> ArticulatedActorFrame | None:
    """Return one coherent 3D body for detector geometry and COCO pose."""

    effective_ms = _effective_timestamp(actor, timestamp_ms, style)
    state = actor_state(actor, effective_ms)
    if state is None:
        return None
    center_raw, travel_heading_raw = state
    duration = max(1.0, float(actor.end_ms - actor.start_ms))
    progress = min(1.0, max(0.0, (effective_ms - actor.start_ms) / duration))
    travel_heading = _normalize(travel_heading_raw)

    # Curved lateral motion leaves the y crossing reference untouched. It can
    # therefore stress aisle/doorway turns without silently moving truth time.
    lateral_travel = (-travel_heading[1], travel_heading[0])
    curve = 0.0 if actor.scenario == "goal_walk" else style.path_curve_m * math.sin(math.pi * progress)
    center = (
        float(center_raw[0]) + lateral_travel[0] * curve,
        float(center_raw[1]) + lateral_travel[1] * curve,
        float(center_raw[2]),
    )

    if style.facing == "side_left":
        body_heading = _rotate(travel_heading, 90.0)
    elif style.facing == "side_right":
        body_heading = _rotate(travel_heading, -90.0)
    elif style.facing == "backward":
        body_heading = _rotate(travel_heading, 180.0)
    elif style.facing == "turn":
        body_heading = _rotate(travel_heading, -75.0 + 150.0 * _smoothstep(progress))
    else:
        body_heading = travel_heading
    forward = body_heading
    lateral = (-forward[1], forward[0])

    height = float(actor.height)
    gait_frequency = (330.0 if style.vertical == "run" else 430.0) / max(0.35, style.stride_scale)
    gait = math.sin(float(timestamp_ms) / gait_frequency * math.tau) * 0.16 * style.stride_scale
    if actor.scenario == "goal_walk":
        path = actor.floor_trajectory
        index = min(len(path) - 2, max(0, bisect_right(path, (progress, math.inf, math.inf)) - 1))
        a, b = path[index], path[index + 1]
        step_distance = math.dist(a[1:], b[1:])
        step_seconds = (b[0] - a[0]) * duration / 1000.0
        speed = step_distance / max(1e-9, step_seconds)
        distance = actor.floor_distance_m[index] if actor.floor_distance_m else 0.0
        distance += step_distance * (progress - a[0]) / max(1e-9, b[0] - a[0])
        gait = math.sin(distance / max(.3, .8 * style.stride_scale) * math.tau) * .16 * style.stride_scale * min(1.0, speed / .8)
    vertical_offset = 0.0
    height_scale = 1.0
    if style.vertical == "crouch":
        crouch = math.sin(math.pi * progress) ** 2
        height_scale = 1.0 - 0.28 * crouch
    elif style.vertical == "jump":
        vertical_offset = 0.24 * math.sin(math.pi * progress) ** 2
    elif style.vertical == "skip":
        vertical_offset = 0.12 * abs(math.sin(progress * math.tau * 2.0))
    elif style.vertical == "run":
        # Procedural flight/bob with a wider, faster stride. This is a stress
        # gait, not motion-capture fidelity or a claim about natural incidence.
        vertical_offset = 0.09 * abs(math.sin(float(timestamp_ms) / gait_frequency * math.tau))

    cx, cy = center[0], center[1]

    def point(
        *,
        lateral_m: float = 0.0,
        forward_m: float = 0.0,
        z_fraction: float,
    ) -> tuple[float, float, float]:
        return (
            cx + lateral[0] * lateral_m + forward[0] * forward_m,
            cy + lateral[1] * lateral_m + forward[1] * forward_m,
            vertical_offset + height * z_fraction * height_scale,
        )

    head_heading = _rotate(body_heading, 18.0 * math.sin(progress * math.tau))
    nose = (
        cx + head_heading[0] * 0.075,
        cy + head_heading[1] * 0.075,
        vertical_offset + height * 0.935 * height_scale,
    )
    left_eye = point(lateral_m=0.034, forward_m=0.045, z_fraction=0.955)
    right_eye = point(lateral_m=-0.034, forward_m=0.045, z_fraction=0.955)
    left_ear = point(lateral_m=0.078, z_fraction=0.935)
    right_ear = point(lateral_m=-0.078, z_fraction=0.935)

    shoulder_half = 0.205 * style.shoulder_scale
    hip_half = 0.105 * style.hip_scale
    left_shoulder = point(lateral_m=shoulder_half, z_fraction=0.80)
    right_shoulder = point(lateral_m=-shoulder_half, z_fraction=0.80)
    left_hip = point(lateral_m=hip_half, z_fraction=0.51)
    right_hip = point(lateral_m=-hip_half, z_fraction=0.51)

    def normal_arm(
        shoulder: tuple[float, float, float], side: float
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        elbow = (
            shoulder[0] - forward[0] * gait * 0.75 * side,
            shoulder[1] - forward[1] * gait * 0.75 * side,
            vertical_offset + height * 0.63 * height_scale,
        )
        wrist = (
            shoulder[0] - forward[0] * gait * 1.10 * side,
            shoulder[1] - forward[1] * gait * 1.10 * side,
            vertical_offset + height * 0.49 * height_scale,
        )
        return elbow, wrist

    if style.arms == "t_pose":
        left_elbow = point(lateral_m=0.40 * style.shoulder_scale, z_fraction=0.79)
        right_elbow = point(lateral_m=-0.40 * style.shoulder_scale, z_fraction=0.79)
        left_wrist = point(lateral_m=0.66 * style.shoulder_scale, z_fraction=0.78)
        right_wrist = point(lateral_m=-0.66 * style.shoulder_scale, z_fraction=0.78)
    else:
        left_elbow, left_wrist = normal_arm(left_shoulder, 1.0)
        right_elbow, right_wrist = normal_arm(right_shoulder, -1.0)
        if style.arms == "wave":
            wave = 0.5 + 0.5 * math.sin(progress * math.tau * 3.0)
            left_elbow = point(
                lateral_m=0.30 * style.shoulder_scale,
                forward_m=0.02,
                z_fraction=0.83 + 0.04 * wave,
            )
            left_wrist = point(
                lateral_m=0.22 * style.shoulder_scale,
                forward_m=0.04,
                z_fraction=0.98 - 0.05 * wave,
            )

    def leg(
        hip: tuple[float, float, float], side: float
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        knee = (
            hip[0] + forward[0] * gait * side,
            hip[1] + forward[1] * gait * side,
            vertical_offset + height * 0.285 * height_scale,
        )
        ankle = (
            hip[0] + forward[0] * gait * 1.35 * side,
            hip[1] + forward[1] * gait * 1.35 * side,
            vertical_offset + height * 0.045 * height_scale,
        )
        return knee, ankle

    left_knee, left_ankle = leg(left_hip, 1.0)
    right_knee, right_ankle = leg(right_hip, -1.0)


    keypoints = (
        nose,
        left_eye,
        right_eye,
        left_ear,
        right_ear,
        left_shoulder,
        right_shoulder,
        left_elbow,
        right_elbow,
        left_wrist,
        right_wrist,
        left_hip,
        right_hip,
        left_knee,
        right_knee,
        left_ankle,
        right_ankle,
    )

    # Stable surface sample count keeps detector visibility comparable across
    # styles while making arm-only expansion visible to the detector box.
    surface: list[tuple[float, float, float]] = list(keypoints)
    torso_center_z = vertical_offset + height * 0.66 * height_scale
    for z_fraction, half_width, half_depth in (
        (0.52, 0.14 * style.hip_scale, 0.11),
        (0.64, 0.17, 0.12),
        (0.76, 0.20 * style.shoulder_scale, 0.11),
        (0.83, 0.19 * style.shoulder_scale, 0.10),
    ):
        z = vertical_offset + height * z_fraction * height_scale
        for side in (-1.0, 1.0):
            for depth in (-1.0, 1.0):
                surface.append(
                    (
                        cx + lateral[0] * half_width * side + forward[0] * half_depth * depth,
                        cy + lateral[1] * half_width * side + forward[1] * half_depth * depth,
                        z,
                    )
                )
    head_radius = min(0.115, height * 0.067)
    head_center = (cx, cy, vertical_offset + height * 0.92 * height_scale)
    surface.extend(
        (
            (head_center[0], head_center[1], head_center[2] + head_radius),
            (head_center[0], head_center[1], head_center[2] - head_radius),
            (head_center[0] + lateral[0] * head_radius, head_center[1] + lateral[1] * head_radius, head_center[2]),
            (head_center[0] - lateral[0] * head_radius, head_center[1] - lateral[1] * head_radius, head_center[2]),
        )
    )
    # Segment midpoints make partial clipping less dependent on joint endpoints.
    for first, second in (
        (left_shoulder, left_elbow),
        (left_elbow, left_wrist),
        (right_shoulder, right_elbow),
        (right_elbow, right_wrist),
        (left_hip, left_knee),
        (left_knee, left_ankle),
        (right_hip, right_knee),
        (right_knee, right_ankle),
    ):
        surface.append(tuple((a + b) * 0.5 for a, b in zip(first, second)))
    surface.append((cx, cy, torso_center_z))

    if getattr(actor, "seated", False):
        # Lower the torso and bend the thighs. Apply this to both landmarks
        # and the surface that makes the detector box.
        def seated_point(p):
            if p[2] >= height * .4:
                return (p[0], p[1], p[2] - height * .22)
            return (p[0] + forward[0] * .28, p[1] + forward[1] * .28, p[2])

        keypoints = tuple(seated_point(p) for p in keypoints)
        surface = [seated_point(p) for p in surface]

    if style.vertical == "lean":
        # A posture stress changes the projected body without moving its floor
        # trajectory or feet. Rotate the upper body around the hips instead of
        # translating the entire actor across the crossing plane. Both boxes
        # and optional keypoints use this same body; this is not a new label.
        angle = .32 * math.sin((effective_ms - actor.start_ms) / 700.0 * math.tau)
        cosine, sine = math.cos(angle), math.sin(angle)
        pivot_z = height * (.51 - (.22 if getattr(actor, "seated", False) else 0))

        def leaning_point(p):
            if p[2] <= pivot_z:
                return p
            dx, dy, dz = p[0] - cx, p[1] - cy, p[2] - pivot_z
            depth = dx * forward[0] + dy * forward[1]
            shifted_depth = depth * cosine + dz * sine
            delta = shifted_depth - depth
            return (p[0] + forward[0] * delta, p[1] + forward[1] * delta,
                    pivot_z + dz * cosine - depth * sine)

        keypoints = tuple(leaning_point(p) for p in keypoints)
        surface = [leaning_point(p) for p in surface]

    return ArticulatedActorFrame(
        center=center,
        travel_heading=travel_heading,
        body_heading=body_heading,
        keypoints=keypoints,
        surface_points=tuple(surface),
    )
