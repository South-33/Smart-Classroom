"""General-purpose seeded 3D crowd & doorway simulator for Tracking and Passage.

Every actor has an independent seed, a continuous Markov behavior state machine
(walk, run, jump, spin, backward, sidestep, pause/hesitate, crouch/lean, wave),
and social-force doorway physics supporting 1..24 simultaneous people.

Camera projection and YOLO detector emulation are strictly causal from 3D
geometry: depth-sorted point occlusion produces both amodal and visible boxes,
occlusion-driven confidence decay, temporally correlated AR(1) corner jitter,
and high-IoU neighbor suppression. Outputs exact ground-truth single-camera
tracks (for tracker training & benchmarking) and doorway crossings (for Passage).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np

from pipeline.passage.training.geometry import recording_constrained_cameras
from pipeline.passage.training.physical_worlds import (
    Camera,
    Scene,
    TruthEvent,
)


BEHAVIOR_STATES = (
    "walk_forward",
    "run",
    "jump",
    "spin",
    "walk_backward",
    "sidestep_left",
    "sidestep_right",
    "pause_hesitate",
    "crouch_lean",
    "wave_gesture",
)

_BEHAVIOR_TRANSITIONS: dict[str, tuple[tuple[str, float], ...]] = {
    "walk_forward": (
        ("walk_forward", 0.34),
        ("run", 0.13),
        ("pause_hesitate", 0.13),
        ("sidestep_left", 0.08),
        ("sidestep_right", 0.08),
        ("walk_backward", 0.06),
        ("jump", 0.05),
        ("spin", 0.05),
        ("crouch_lean", 0.04),
        ("wave_gesture", 0.04),
    ),
    "run": (
        ("walk_forward", 0.42),
        ("run", 0.24),
        ("jump", 0.14),
        ("spin", 0.08),
        ("pause_hesitate", 0.06),
        ("sidestep_left", 0.03),
        ("sidestep_right", 0.03),
    ),
    "jump": (
        ("walk_forward", 0.45),
        ("run", 0.30),
        ("spin", 0.10),
        ("pause_hesitate", 0.10),
        ("wave_gesture", 0.05),
    ),
    "spin": (
        ("walk_forward", 0.42),
        ("walk_backward", 0.16),
        ("pause_hesitate", 0.14),
        ("run", 0.12),
        ("sidestep_left", 0.08),
        ("sidestep_right", 0.08),
    ),
    "walk_backward": (
        ("walk_forward", 0.45),
        ("spin", 0.18),
        ("pause_hesitate", 0.15),
        ("walk_backward", 0.12),
        ("sidestep_left", 0.05),
        ("sidestep_right", 0.05),
    ),
    "sidestep_left": (
        ("walk_forward", 0.48),
        ("sidestep_right", 0.16),
        ("pause_hesitate", 0.14),
        ("run", 0.10),
        ("spin", 0.06),
        ("walk_backward", 0.06),
    ),
    "sidestep_right": (
        ("walk_forward", 0.48),
        ("sidestep_left", 0.16),
        ("pause_hesitate", 0.14),
        ("run", 0.10),
        ("spin", 0.06),
        ("walk_backward", 0.06),
    ),
    "pause_hesitate": (
        ("walk_forward", 0.42),
        ("run", 0.14),
        ("crouch_lean", 0.10),
        ("wave_gesture", 0.10),
        ("spin", 0.08),
        ("walk_backward", 0.08),
        ("jump", 0.04),
        ("sidestep_left", 0.04),
    ),
    "crouch_lean": (
        ("walk_forward", 0.50),
        ("pause_hesitate", 0.20),
        ("jump", 0.10),
        ("run", 0.10),
        ("spin", 0.10),
    ),
    "wave_gesture": (
        ("walk_forward", 0.48),
        ("pause_hesitate", 0.18),
        ("run", 0.12),
        ("spin", 0.10),
        ("walk_backward", 0.06),
        ("jump", 0.06),
    ),
}

_STATE_DURATION_S: dict[str, tuple[float, float]] = {
    "walk_forward": (1.2, 3.6),
    "run": (0.8, 2.2),
    "jump": (0.55, 1.05),
    "spin": (0.7, 1.6),
    "walk_backward": (0.8, 2.0),
    "sidestep_left": (0.7, 1.8),
    "sidestep_right": (0.7, 1.8),
    "pause_hesitate": (0.45, 2.2),
    "crouch_lean": (0.7, 2.0),
    "wave_gesture": (0.8, 2.2),
}


@dataclass(frozen=True, slots=True)
class GeneralWorldConfig:
    seed: int = 0
    num_actors: int | None = None
    duration_ms: float = 12000.0
    fps: float = 24.0
    sim_dt_s: float = 0.05
    randomize_cameras: bool = True
    enable_dynamic_behaviors: bool = True
    crowd_density: str = "mixed"  # "light", "medium", "dense", "mixed"


@dataclass(slots=True)
class _SimActor:
    actor_id: str
    int_id: int
    rng: random.Random
    intent: str
    height: float
    shoulder_half_w: float
    radius_m: float
    base_speed_mps: float
    start_s: float
    waypoints: list[tuple[float, float]]
    wp_idx: int = 0
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    heading: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0], dtype=np.float64))
    state: str = "walk_forward"
    state_start_s: float = 0.0
    state_end_s: float = 2.0
    spin_dir: float = 1.0
    spin_turns: float = 1.0
    distance_m: float = 0.0
    active: bool = False
    finished: bool = False
    last_committed_side: int = 0


def _derive_seed(base_seed: int, tag: str) -> int:
    digest = hashlib.sha256(f"{int(base_seed)}:general_world:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _sample_weighted(rng: random.Random, items: Sequence[tuple[str, float]]) -> str:
    r = rng.random()
    acc = 0.0
    for name, w in items:
        acc += w
        if r <= acc:
            return name
    return items[-1][0]


def _jitter_camera(camera: Camera, rng: random.Random) -> Camera:
    ox, oy, oz = camera.origin
    fx, fy, fz = camera.forward
    yaw = math.radians(rng.uniform(-4.0, 4.0))
    pitch = math.radians(rng.uniform(-3.5, 3.5))
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = fx * cy - fy * sy
    ry = fx * sy + fy * cy
    rz = fz + math.sin(pitch)
    norm = math.sqrt(rx * rx + ry * ry + rz * rz) + 1e-9
    return Camera(
        slot_id=camera.slot_id,
        role=camera.role,
        origin=(
            ox + rng.uniform(-0.05, 0.05),
            oy + rng.uniform(-0.05, 0.05),
            oz + rng.uniform(-0.04, 0.04),
        ),
        forward=(rx / norm, ry / norm, rz / norm),
        hfov_deg=float(camera.hfov_deg + rng.uniform(-3.0, 3.0)),
        hfov_source=camera.hfov_source,
        width=camera.width,
        height=camera.height,
    )


def _camera_basis(camera: Camera) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    origin = np.asarray(camera.origin, dtype=np.float64)
    fwd = np.asarray(camera.forward, dtype=np.float64)
    fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    r_norm = np.linalg.norm(right)
    if r_norm < 1e-9:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / r_norm
    up = np.cross(right, fwd)
    focal_px = (0.5 * float(camera.width)) / math.tan(math.radians(0.5 * float(camera.hfov_deg)))
    return origin, right, up, fwd, focal_px


def _project_points_batch(
    pts_3d: np.ndarray,
    origin: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    focal_px: float,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rel = pts_3d - origin[None, :]
    z = rel @ fwd
    valid = z >= 0.18
    safe_z = np.where(valid, z, 1.0)
    x_cam = rel @ right
    y_cam = rel @ up
    u = 0.5 * float(width) + focal_px * (x_cam / safe_z)
    v = 0.5 * float(height) - focal_px * (y_cam / safe_z)
    return u, v, np.where(valid, z, -1.0)


def _unblocked_by_partition_batch(
    pts_3d: np.ndarray,
    origin: np.ndarray,
    scene: Scene,
) -> np.ndarray:
    """Vectorized ray-vs-partition test: True if ray from camera to point is not blocked by wall."""
    cy = float(origin[1])
    py = pts_3d[:, 1]
    denom = py - cy
    safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    frac = (float(scene.partition_y) - cy) / safe_denom
    crosses_plane = (np.abs(denom) > 1e-12) & (frac > 0.0) & (frac < 1.0)
    hit_x = float(origin[0]) + (pts_3d[:, 0] - float(origin[0])) * frac
    hit_z = float(origin[2]) + (pts_3d[:, 2] - float(origin[2])) * frac
    in_doorway = (
        (hit_x >= float(scene.doorway_min_x))
        & (hit_x <= float(scene.doorway_max_x))
        & (hit_z >= 0.0)
        & (hit_z <= float(scene.doorway_height))
    )
    blocked = crosses_plane & (~in_doorway)
    return ~blocked


def _doorway_x(scene: Scene, rng: random.Random, margin: float = 0.24) -> float:
    lo = scene.doorway_min_x + margin
    hi = scene.doorway_max_x - margin
    if hi <= lo:
        return 0.5 * (scene.doorway_min_x + scene.doorway_max_x)
    return rng.uniform(lo, hi)


def _build_actor(
    *,
    world_seed: int,
    actor_idx: int,
    scene: Scene,
    duration_s: float,
    intent: str,
    forced_start_s: float | None = None,
    enable_dynamic_behaviors: bool = True,
) -> _SimActor:
    rng = random.Random(_derive_seed(world_seed, f"actor:{actor_idx}"))
    door_cx = 0.5 * (scene.doorway_min_x + scene.doorway_max_x)
    dx = _doorway_x(scene, rng)
    height = rng.uniform(1.48, 1.94)
    shoulder_half_w = height * rng.uniform(0.115, 0.145)
    radius_m = rng.uniform(0.26, 0.34)
    base_speed = rng.uniform(0.95, 1.65)
    start_s = (
        forced_start_s
        if forced_start_s is not None
        else rng.uniform(0.0, max(0.2, duration_s * 0.55))
    )

    waypoints: list[tuple[float, float]] = []
    if intent == "cross_entry":
        ox = rng.uniform(scene.floor_min_x + 0.5, scene.floor_max_x - 0.5)
        oy = rng.uniform(-3.4, -1.3)
        ix = rng.uniform(scene.floor_min_x + 0.6, scene.floor_max_x - 0.6)
        iy = rng.uniform(1.6, 5.4)
        waypoints = [(ox, oy), (dx, -0.55), (dx, 0.65), (ix, iy)]
        if rng.random() < 0.45:
            waypoints.append((rng.uniform(scene.floor_min_x + 0.6, scene.floor_max_x - 0.6), rng.uniform(1.2, 5.8)))
    elif intent == "cross_exit":
        ix = rng.uniform(scene.floor_min_x + 0.6, scene.floor_max_x - 0.6)
        iy = rng.uniform(1.5, 5.4)
        ox = rng.uniform(scene.floor_min_x + 0.5, scene.floor_max_x - 0.5)
        oy = rng.uniform(-3.4, -1.5)
        waypoints = [(ix, iy), (dx, 0.65), (dx, -0.55), (ox, oy)]
    elif intent == "double_cross":
        if rng.random() < 0.5:
            ox1 = rng.uniform(door_cx - 1.6, door_cx + 1.4)
            ix = rng.uniform(door_cx - 1.5, door_cx + 1.2)
            ox2 = rng.uniform(door_cx - 1.8, door_cx + 1.4)
            waypoints = [(ox1, -2.2), (dx, -0.5), (dx, 0.7), (ix, 1.8), (dx, 0.6), (dx, -0.6), (ox2, -2.6)]
        else:
            ix1 = rng.uniform(door_cx - 1.5, door_cx + 1.2)
            ox = rng.uniform(door_cx - 1.6, door_cx + 1.4)
            ix2 = rng.uniform(door_cx - 1.5, door_cx + 1.2)
            waypoints = [(ix1, 2.2), (dx, 0.6), (dx, -0.6), (ox, -1.8), (dx, -0.5), (dx, 0.7), (ix2, 2.6)]
    elif intent == "doorway_hesitate_retreat":
        if rng.random() < 0.5:
            ix1 = rng.uniform(scene.floor_min_x + 0.8, scene.floor_max_x - 0.6)
            iy1 = rng.uniform(1.4, 3.6)
            ix2 = rng.uniform(scene.floor_min_x + 0.8, scene.floor_max_x - 0.6)
            iy2 = rng.uniform(1.6, 4.4)
            waypoints = [(ix1, iy1), (dx, rng.uniform(0.22, 0.55)), (ix2, iy2)]
        else:
            ox1 = rng.uniform(scene.floor_min_x + 0.8, scene.floor_max_x - 0.6)
            oy1 = rng.uniform(-3.0, -1.3)
            ox2 = rng.uniform(scene.floor_min_x + 0.8, scene.floor_max_x - 0.6)
            oy2 = rng.uniform(-3.2, -1.4)
            waypoints = [(ox1, oy1), (dx, rng.uniform(-0.55, -0.22)), (ox2, oy2)]
    elif intent == "inside_loiter_roam":
        start_s = 0.0 if forced_start_s is None else forced_start_s
        n_pts = rng.randint(3, 6)
        waypoints = [
            (
                rng.uniform(scene.floor_min_x + 0.6, scene.floor_max_x - 0.5),
                rng.uniform(0.55, 5.8),
            )
            for _ in range(n_pts)
        ]
    else:
        y_hall = rng.uniform(-2.6, -0.65)
        if rng.random() < 0.5:
            waypoints = [(scene.floor_min_x + 0.4, y_hall), (scene.floor_max_x - 0.4, y_hall + rng.uniform(-0.5, 0.5))]
        else:
            waypoints = [(scene.floor_max_x - 0.4, y_hall), (scene.floor_min_x + 0.4, y_hall + rng.uniform(-0.5, 0.5))]

    p0 = np.array(waypoints[0], dtype=np.float64)
    p1 = np.array(waypoints[1], dtype=np.float64)
    d = p1 - p0
    dn = float(np.linalg.norm(d))
    heading = d / dn if dn > 1e-6 else np.array([0.0, 1.0], dtype=np.float64)

    init_state = "walk_forward"
    if enable_dynamic_behaviors and rng.random() < 0.35:
        init_state = _sample_weighted(rng, _BEHAVIOR_TRANSITIONS["walk_forward"])
    lo_d, hi_d = _STATE_DURATION_S[init_state]

    side = -1 if p0[1] < -0.18 else (1 if p0[1] > 0.18 else 0)
    return _SimActor(
        actor_id=f"gen_{actor_idx:02d}",
        int_id=actor_idx + 1,
        rng=rng,
        intent=intent,
        height=height,
        shoulder_half_w=shoulder_half_w,
        radius_m=radius_m,
        base_speed_mps=base_speed,
        start_s=start_s,
        waypoints=waypoints,
        wp_idx=1,
        pos=p0,
        vel=np.zeros(2, dtype=np.float64),
        heading=heading,
        state=init_state,
        state_start_s=start_s,
        state_end_s=start_s + rng.uniform(lo_d, hi_d),
        spin_dir=1.0 if rng.random() < 0.5 else -1.0,
        spin_turns=rng.uniform(0.65, 1.5),
        last_committed_side=side,
    )


def _body_surface_points(
    *,
    pos_xy: np.ndarray,
    travel_heading: np.ndarray,
    height: float,
    shoulder_half_w: float,
    distance_m: float,
    speed_mps: float,
    state: str,
    state_progress: float,
    t_s: float,
    spin_dir: float,
    spin_turns: float,
) -> np.ndarray:
    hx, hy = float(travel_heading[0]), float(travel_heading[1])
    h_norm = math.hypot(hx, hy)
    if h_norm < 1e-6:
        hx, hy = 0.0, 1.0
    else:
        hx, hy = hx / h_norm, hy / h_norm

    yaw_deg = 0.0
    if state == "walk_backward":
        yaw_deg = 180.0
    elif state == "sidestep_left":
        yaw_deg = 90.0
    elif state == "sidestep_right":
        yaw_deg = -90.0
    elif state == "spin":
        yaw_deg = spin_dir * 360.0 * spin_turns * state_progress

    if yaw_deg != 0.0:
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        fx, fy = hx * c - hy * s, hx * s + hy * c
    else:
        fx, fy = hx, hy
    lx, ly = -fy, fx

    z_off = 0.0
    h_scale = 1.0
    lean_fwd = 0.0
    arm_spread = 1.0
    arm_raise = 0.0

    stride_amp = 0.16 * min(1.3, max(0.0, speed_mps / 1.1))
    gait_phase = (distance_m / 0.78) * math.tau
    if state == "run":
        stride_amp = 0.28
        gait_phase = t_s * 3.1 * math.tau
        z_off = 0.09 * abs(math.sin(gait_phase))
        lean_fwd = 0.09
    elif state == "jump":
        arc = math.sin(math.pi * min(1.0, max(0.0, state_progress)))
        z_off = 0.30 * (arc * arc)
        arm_raise = 0.22 * arc
        arm_spread = 1.25
    elif state == "crouch_lean":
        bell = math.sin(math.pi * min(1.0, max(0.0, state_progress))) ** 2
        h_scale = 1.0 - 0.30 * bell
        lean_fwd = 0.14 * bell
    elif state == "wave_gesture":
        arm_raise = 0.26 * (0.5 + 0.5 * math.sin(t_s * 6.5))
        arm_spread = 1.38

    swing = math.sin(gait_phase) * stride_amp
    sw = shoulder_half_w
    hw = sw * 0.72
    cx, cy = float(pos_xy[0]), float(pos_xy[1])

    def p(lat: float, fwd: float, zf: float) -> tuple[float, float, float]:
        return (
            cx + lx * lat + fx * (fwd + lean_fwd * zf),
            cy + ly * lat + fy * (fwd + lean_fwd * zf),
            z_off + height * zf * h_scale,
        )

    pts = (
        p(0.0, 0.05, 0.99),
        p(0.0, 0.08, 0.92),
        p(sw, 0.0, 0.82),
        p(-sw, 0.0, 0.82),
        p(sw * (1.22 * arm_spread), -swing * 0.5, 0.65 + arm_raise * 0.5),
        p(-sw * (1.22 * arm_spread), swing * 0.5, 0.65 + arm_raise * 0.3),
        p(sw * (1.35 * arm_spread), -swing * 0.9, 0.48 + arm_raise),
        p(-sw * (1.35 * arm_spread), swing * 0.9, 0.48 + arm_raise * 0.4),
        p(0.0, 0.06, 0.68),
        p(0.0, -0.06, 0.68),
        p(hw, 0.0, 0.52),
        p(-hw, 0.0, 0.52),
        p(hw * 0.9, swing * 0.75, 0.28),
        p(-hw * 0.9, -swing * 0.75, 0.28),
        p(hw * 0.85, swing * 1.15, 0.03),
        p(-hw * 0.85, -swing * 1.15, 0.03),
    )
    return np.asarray(pts, dtype=np.float64)


def _box_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    ab = max(0.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1e-6, aa + ab - inter)


def generate_general_world(
    config: GeneralWorldConfig | None = None,
    *,
    cameras: Mapping[str, Camera] | None = None,
    scene: Scene | None = None,
) -> dict[str, Any]:
    """Simulate a general-purpose 3D doorway & crowd world with causal detections."""
    cfg = GeneralWorldConfig() if config is None else config
    world_rng = random.Random(_derive_seed(cfg.seed, "world"))
    sc = Scene() if scene is None else scene

    base_cams = recording_constrained_cameras(scene=sc) if cameras is None else dict(cameras)
    if cfg.randomize_cameras:
        sim_cams = {
            role: _jitter_camera(cam, random.Random(_derive_seed(cfg.seed, f"cam:{role}")))
            for role, cam in base_cams.items()
        }
    else:
        sim_cams = dict(base_cams)

    if cfg.num_actors is not None:
        num_actors = max(1, int(cfg.num_actors))
    elif cfg.crowd_density == "light":
        num_actors = world_rng.randint(2, 5)
    elif cfg.crowd_density == "medium":
        num_actors = world_rng.randint(6, 12)
    elif cfg.crowd_density == "dense":
        num_actors = world_rng.randint(13, 22)
    else:
        num_actors = world_rng.choices(
            [world_rng.randint(2, 5), world_rng.randint(6, 12), world_rng.randint(13, 22)],
            weights=[0.25, 0.45, 0.30],
            k=1,
        )[0]

    duration_s = float(cfg.duration_ms) / 1000.0
    intent_pool = (
        ("cross_entry", 0.24),
        ("cross_exit", 0.24),
        ("inside_loiter_roam", 0.22),
        ("doorway_hesitate_retreat", 0.12),
        ("hall_passby", 0.10),
        ("double_cross", 0.08),
    )

    actors: list[_SimActor] = []
    burst_count = 0
    if num_actors >= 4 and world_rng.random() < 0.45:
        burst_count = min(num_actors, world_rng.randint(2, 4))
        burst_intent = "cross_entry" if world_rng.random() < 0.5 else "cross_exit"
        burst_t0 = world_rng.uniform(0.5, max(0.8, duration_s * 0.45))
        for i in range(burst_count):
            actors.append(
                _build_actor(
                    world_seed=cfg.seed,
                    actor_idx=i,
                    scene=sc,
                    duration_s=duration_s,
                    intent=burst_intent,
                    forced_start_s=burst_t0 + i * world_rng.uniform(0.15, 0.55),
                    enable_dynamic_behaviors=cfg.enable_dynamic_behaviors,
                )
            )
    for i in range(burst_count, num_actors):
        intent = _sample_weighted(world_rng, intent_pool)
        actors.append(
            _build_actor(
                world_seed=cfg.seed,
                actor_idx=i,
                scene=sc,
                duration_s=duration_s,
                intent=intent,
                enable_dynamic_behaviors=cfg.enable_dynamic_behaviors,
            )
        )

    dt = float(cfg.sim_dt_s)
    n_steps = int(math.ceil(duration_s / dt)) + 2
    traj_pos = np.full((n_steps, num_actors, 2), np.nan, dtype=np.float64)
    traj_hdg = np.zeros((n_steps, num_actors, 2), dtype=np.float64)
    traj_spd = np.zeros((n_steps, num_actors), dtype=np.float64)
    traj_dist = np.zeros((n_steps, num_actors), dtype=np.float64)
    traj_state: list[list[str]] = [[""] * num_actors for _ in range(n_steps)]
    traj_sprog = np.zeros((n_steps, num_actors), dtype=np.float64)

    truth_events: list[TruthEvent] = []
    world_id = f"general_{int(cfg.seed)}"
    actor_cross_counts: dict[str, int] = {}
    door_lo = sc.doorway_min_x - 0.12
    door_hi = sc.doorway_max_x + 0.12

    for step in range(n_steps):
        t_s = step * dt
        active_indices: list[int] = []
        for idx, act in enumerate(actors):
            if act.finished:
                continue
            if not act.active and t_s >= act.start_s:
                act.active = True
            if act.active:
                active_indices.append(idx)

        desired_vels = np.zeros((num_actors, 2), dtype=np.float64)
        for idx in active_indices:
            act = actors[idx]
            if cfg.enable_dynamic_behaviors and t_s >= act.state_end_s:
                next_state = _sample_weighted(act.rng, _BEHAVIOR_TRANSITIONS[act.state])
                lo_d, hi_d = _STATE_DURATION_S[next_state]
                act.state = next_state
                act.state_start_s = t_s
                act.state_end_s = t_s + act.rng.uniform(lo_d, hi_d)
                if next_state == "spin":
                    act.spin_dir = 1.0 if act.rng.random() < 0.5 else -1.0
                    act.spin_turns = act.rng.uniform(0.65, 1.5)

            while act.wp_idx < len(act.waypoints):
                target = np.asarray(act.waypoints[act.wp_idx], dtype=np.float64)
                if float(np.linalg.norm(target - act.pos)) < 0.28:
                    act.wp_idx += 1
                else:
                    break
            if act.wp_idx >= len(act.waypoints):
                if act.intent == "inside_loiter_roam":
                    act.waypoints.append(
                        (
                            act.rng.uniform(sc.floor_min_x + 0.6, sc.floor_max_x - 0.5),
                            act.rng.uniform(0.55, 5.8),
                        )
                    )
                else:
                    act.finished = True
                    act.active = False
                    continue

            target = np.asarray(act.waypoints[act.wp_idx], dtype=np.float64)
            to_t = target - act.pos
            dist = float(np.linalg.norm(to_t)) + 1e-9
            dir_v = to_t / dist

            speed_mult = 1.0
            if act.state == "run":
                speed_mult = 2.05
            elif act.state == "pause_hesitate":
                speed_mult = 0.06
            elif act.state == "crouch_lean":
                speed_mult = 0.12
            elif act.state in ("walk_backward", "sidestep_left", "sidestep_right"):
                speed_mult = 0.72
            elif act.state == "spin":
                speed_mult = 0.45
            elif act.state == "jump":
                speed_mult = 1.15
            desired_vels[idx] = dir_v * (act.base_speed_mps * speed_mult)

        for i_pos, idx in enumerate(active_indices):
            act = actors[idx]
            if not act.active:
                continue
            force = (desired_vels[idx] - act.vel) / 0.28
            for j_pos in range(len(active_indices)):
                if i_pos == j_pos:
                    continue
                other = actors[active_indices[j_pos]]
                if not other.active:
                    continue
                diff = act.pos - other.pos
                d = float(np.linalg.norm(diff))
                min_d = act.radius_m + other.radius_m
                if 1e-5 < d < min_d + 0.65:
                    overlap = max(0.0, min_d + 0.35 - d)
                    force += (diff / d) * (3.2 * overlap + 1.8 * math.exp((min_d - d) / 0.22))

            x_cur, y_cur = float(act.pos[0]), float(act.pos[1])
            if x_cur < sc.doorway_min_x + 0.14 or x_cur > sc.doorway_max_x - 0.14:
                if abs(y_cur - sc.partition_y) < 0.35:
                    sign_y = 1.0 if y_cur >= sc.partition_y else -1.0
                    force[1] += sign_y * 8.0 * (0.35 - abs(y_cur - sc.partition_y))

            act.vel = act.vel + force * dt
            max_spd = 3.8 if act.state == "run" else 2.2
            spd = float(np.linalg.norm(act.vel))
            if spd > max_spd:
                act.vel *= max_spd / spd
                spd = max_spd

            prev_y = float(act.pos[1])
            new_pos = act.pos + act.vel * dt
            if (prev_y - sc.partition_y) * (float(new_pos[1]) - sc.partition_y) < 0.0:
                if not (door_lo <= float(new_pos[0]) <= door_hi):
                    new_pos[1] = sc.partition_y + (0.12 if prev_y >= sc.partition_y else -0.12)
                    act.vel[1] *= -0.2

            act.pos = new_pos
            act.distance_m += spd * dt
            if spd > 0.12:
                act.heading = act.vel / spd

            y_now = float(act.pos[1])
            if door_lo <= float(act.pos[0]) <= door_hi:
                if act.last_committed_side == -1 and y_now > 0.18:
                    act.last_committed_side = 1
                    occ = actor_cross_counts.get(act.actor_id, 0) + 1
                    actor_cross_counts[act.actor_id] = occ
                    truth_events.append(
                        TruthEvent(
                            world_id=world_id,
                            actor_id=act.actor_id,
                            direction="entry",
                            timestamp_ms=t_s * 1000.0,
                            occurrence=occ,
                        )
                    )
                elif act.last_committed_side == 1 and y_now < -0.18:
                    act.last_committed_side = -1
                    occ = actor_cross_counts.get(act.actor_id, 0) + 1
                    actor_cross_counts[act.actor_id] = occ
                    truth_events.append(
                        TruthEvent(
                            world_id=world_id,
                            actor_id=act.actor_id,
                            direction="exit",
                            timestamp_ms=t_s * 1000.0,
                            occurrence=occ,
                        )
                    )
            if act.last_committed_side == 0:
                if y_now < -0.18:
                    act.last_committed_side = -1
                elif y_now > 0.18:
                    act.last_committed_side = 1

            traj_pos[step, idx] = act.pos
            traj_hdg[step, idx] = act.heading
            traj_spd[step, idx] = spd
            traj_dist[step, idx] = act.distance_m
            traj_state[step][idx] = act.state
            s_dur = max(0.05, act.state_end_s - act.state_start_s)
            traj_sprog[step, idx] = min(1.0, max(0.0, (t_s - act.state_start_s) / s_dur))

    cam_bases = {role: _camera_basis(cam) for role, cam in sim_cams.items()}
    frame_period_ms = 1000.0 / float(cfg.fps)
    n_frames = int(math.floor(cfg.duration_ms / frame_period_ms))

    ar_box: dict[tuple[str, int], np.ndarray] = {}
    ar_conf: dict[tuple[str, int], float] = {}
    det_rngs: dict[tuple[str, int], random.Random] = {}
    for role in sim_cams:
        for idx in range(num_actors):
            ar_box[(role, idx)] = np.zeros(4, dtype=np.float64)
            ar_conf[(role, idx)] = 0.0
            det_rngs[(role, idx)] = random.Random(_derive_seed(cfg.seed, f"det:{role}:{idx}"))

    frames: list[dict[str, dict[str, Any]]] = []
    for f_idx in range(n_frames):
        t_ms = f_idx * frame_period_ms
        t_s = t_ms / 1000.0
        s_float = t_s / dt
        s0 = min(n_steps - 2, max(0, int(math.floor(s_float))))
        alpha = min(1.0, max(0.0, s_float - s0))

        frame_out: dict[str, dict[str, Any]] = {}
        for role, cam in sim_cams.items():
            origin, right, up, fwd, focal_px = cam_bases[role]
            w_px, h_px = int(cam.width), int(cam.height)
            candidates: list[dict[str, Any]] = []

            for idx, act in enumerate(actors):
                p0 = traj_pos[s0, idx]
                p1 = traj_pos[s0 + 1, idx]
                if np.isnan(p0[0]) or np.isnan(p1[0]):
                    continue
                pos = (1.0 - alpha) * p0 + alpha * p1
                if role == "inside" and pos[1] < -0.35:
                    if not (sc.doorway_min_x <= pos[0] <= sc.doorway_max_x and pos[1] > -1.35):
                        continue
                if role == "outside" and pos[1] > 0.35:
                    if not (sc.doorway_min_x <= pos[0] <= sc.doorway_max_x and pos[1] < 1.35):
                        continue

                hdg = (1.0 - alpha) * traj_hdg[s0, idx] + alpha * traj_hdg[s0 + 1, idx]
                spd = float((1.0 - alpha) * traj_spd[s0, idx] + alpha * traj_spd[s0 + 1, idx])
                dist_m = float((1.0 - alpha) * traj_dist[s0, idx] + alpha * traj_dist[s0 + 1, idx])
                state_name = traj_state[s0][idx] or "walk_forward"
                sprog = float(traj_sprog[s0, idx])

                pts3d = _body_surface_points(
                    pos_xy=pos,
                    travel_heading=hdg,
                    height=act.height,
                    shoulder_half_w=act.shoulder_half_w,
                    distance_m=dist_m,
                    speed_mps=spd,
                    state=state_name,
                    state_progress=sprog,
                    t_s=t_s,
                    spin_dir=act.spin_dir,
                    spin_turns=act.spin_turns,
                )
                u, v, z = _project_points_batch(pts3d, origin, right, up, fwd, focal_px, w_px, h_px)
                unblocked = _unblocked_by_partition_batch(pts3d, origin, sc)
                valid_mask = (z > 0.25) & unblocked
                if int(np.sum(valid_mask)) < 2:
                    continue
                uv_valid = np.stack([u[valid_mask], v[valid_mask]], axis=1)
                x1_raw = float(np.min(uv_valid[:, 0]))
                y1_raw = float(np.min(uv_valid[:, 1]))
                x2_raw = float(np.max(uv_valid[:, 0]))
                y2_raw = float(np.max(uv_valid[:, 1]))
                bw = max(4.0, x2_raw - x1_raw)
                bh = max(8.0, y2_raw - y1_raw)
                x1 = min(float(w_px), max(0.0, x1_raw - 0.06 * bw))
                y1 = min(float(h_px), max(0.0, y1_raw - 0.03 * bh))
                x2 = min(float(w_px), max(0.0, x2_raw + 0.06 * bw))
                y2 = min(float(h_px), max(0.0, y2_raw + 0.03 * bh))
                if (x2 - x1) < 8.0 or (y2 - y1) < 12.0:
                    continue
                in_frame_pts = (
                    (uv_valid[:, 0] >= 0.0)
                    & (uv_valid[:, 0] <= float(w_px))
                    & (uv_valid[:, 1] >= 0.0)
                    & (uv_valid[:, 1] <= float(h_px))
                )
                in_frame_frac = float(np.sum(in_frame_pts)) / float(len(pts3d))
                occ_area_frac = ((x2 - x1) * (y2 - y1)) / float(w_px * h_px)
                edge_vis = max(in_frame_frac, occ_area_frac)
                if edge_vis < 0.035:
                    continue
                depth = float(np.median(z[valid_mask]))
                candidates.append(
                    {
                        "idx": idx,
                        "actor_id": act.actor_id,
                        "int_id": act.int_id,
                        "bbox_amodal": (x1, y1, x2, y2),
                        "pts_uv": uv_valid[in_frame_pts],
                        "depth": depth,
                        "speed": spd,
                        "state": state_name,
                        "in_frame_frac": in_frame_frac,
                        "edge_vis": edge_vis,
                    }
                )

            candidates.sort(key=lambda item: float(item["depth"]))
            nearer_boxes: list[tuple[float, float, float, float]] = []
            gt_tracks: list[dict[str, Any]] = []
            det_rows_list: list[tuple[float, float, float, float, float, float]] = []
            det_actor_ids: list[int] = []

            for cand in candidates:
                pts_uv = cand["pts_uv"]
                ax1, ay1, ax2, ay2 = cand["bbox_amodal"]
                if len(pts_uv) > 0:
                    unoccluded = np.ones(len(pts_uv), dtype=bool)
                    for nb in nearer_boxes:
                        inside_nb = (
                            (pts_uv[:, 0] >= nb[0])
                            & (pts_uv[:, 0] <= nb[2])
                            & (pts_uv[:, 1] >= nb[1])
                            & (pts_uv[:, 1] <= nb[3])
                        )
                        unoccluded &= ~inside_nb
                    person_unocc = float(np.mean(unoccluded))
                else:
                    unoccluded = np.zeros(0, dtype=bool)
                    person_unocc = 1.0
                vis_frac = person_unocc * float(cand["edge_vis"])
                if int(np.sum(unoccluded)) >= 2:
                    vis_pts = pts_uv[unoccluded]
                    vx1 = max(ax1, float(np.min(vis_pts[:, 0])) - 0.08 * (ax2 - ax1))
                    vy1 = max(ay1, float(np.min(vis_pts[:, 1])) - 0.04 * (ay2 - ay1))
                    vx2 = min(ax2, float(np.max(vis_pts[:, 0])) + 0.08 * (ax2 - ax1))
                    vy2 = min(ay2, float(np.max(vis_pts[:, 1])) + 0.04 * (ay2 - ay1))
                    occ_strength = min(1.0, max(0.0, 1.0 - float(np.mean(unoccluded))))
                    bx1 = ax1 + occ_strength * (vx1 - ax1)
                    by1 = ay1 + occ_strength * (vy1 - ay1)
                    bx2 = ax2 + occ_strength * (vx2 - ax2)
                    by2 = ay2 + occ_strength * (vy2 - ay2)
                else:
                    bx1, by1, bx2, by2 = ax1, ay1, ax2, ay2

                if vis_frac >= 0.035:
                    gt_tracks.append(
                        {
                            "actor_id": cand["actor_id"],
                            "int_id": cand["int_id"],
                            "bbox_amodal": (ax1, ay1, ax2, ay2),
                            "bbox_visible": (bx1, by1, bx2, by2),
                            "visible_frac": vis_frac,
                            "depth": cand["depth"],
                            "state": cand["state"],
                        }
                    )

                key = (role, int(cand["idx"]))
                drng = det_rngs[key]
                max_iou_nearer = max(
                    (_box_iou_xyxy((bx1, by1, bx2, by2), nb) for nb in nearer_boxes),
                    default=0.0,
                )
                nearer_boxes.append((ax1, ay1, ax2, ay2))

                # Causal YOLO occlusion dropout: severe occlusion or strong NMS overlap
                if person_unocc < 0.24 or vis_frac < 0.04:
                    continue
                if person_unocc < 0.55 and drng.random() < (0.55 - person_unocc) * 1.25:
                    continue
                if vis_frac < 0.18 and drng.random() < (0.18 - vis_frac) * 2.0:
                    continue
                if max_iou_nearer > 0.48 and drng.random() < (max_iou_nearer - 0.42) * 1.65:
                    continue

                bh = max(1.0, by2 - by1)
                bw = max(1.0, bx2 - bx1)
                size_factor = min(1.0, bh / 85.0)
                vis_factor = min(1.0, max(0.0, (min(person_unocc, max(vis_frac, 0.35)) - 0.15) / 0.70))
                base_conf = 0.90 * (0.18 + 0.82 * vis_factor) * (0.45 + 0.55 * size_factor)
                base_conf -= 0.48 * max(0.0, max_iou_nearer - 0.22)
                ar_conf[key] = 0.74 * ar_conf[key] + drng.gauss(0.0, 0.055)
                conf = min(0.96, max(0.02, base_conf + ar_conf[key]))
                if conf < 0.055:
                    continue

                jitter_scale = 0.014 + 0.025 * max(0.0, 1.0 - vis_frac) + 0.008 * min(3.0, float(cand["speed"]))
                noise = np.array(
                    [
                        drng.gauss(0.0, bw * jitter_scale),
                        drng.gauss(0.0, bh * jitter_scale),
                        drng.gauss(0.0, bw * jitter_scale),
                        drng.gauss(0.0, bh * jitter_scale),
                    ],
                    dtype=np.float64,
                )
                ar_box[key] = 0.68 * ar_box[key] + 0.32 * noise
                dx1 = max(0.0, min(float(w_px - 2), bx1 + ar_box[key][0]))
                dy1 = max(0.0, min(float(h_px - 2), by1 + ar_box[key][1]))
                dx2 = max(dx1 + 4.0, min(float(w_px), bx2 + ar_box[key][2]))
                dy2 = max(dy1 + 8.0, min(float(h_px), by2 + ar_box[key][3]))

                det_rows_list.append((dx1, dy1, dx2, dy2, conf, 0.0))
                det_actor_ids.append(int(cand["int_id"]))

            det_rows = (
                np.asarray(det_rows_list, dtype=np.float32)
                if det_rows_list
                else np.empty((0, 6), dtype=np.float32)
            )
            frame_out[role] = {
                "timestamp_ms": float(t_ms),
                "gt_tracks": gt_tracks,
                "det_rows": det_rows,
                "det_actor_ids": det_actor_ids,
            }
        frames.append(frame_out)

    return {
        "seed": int(cfg.seed),
        "fps": float(cfg.fps),
        "duration_ms": float(cfg.duration_ms),
        "num_actors": num_actors,
        "cameras": sim_cams,
        "scene": sc,
        "truth_events": truth_events,
        "frames": frames,
    }


def general_world_to_tape(
    world: Mapping[str, Any],
    *,
    tracker_yaml: str | Path = Path("pipeline/tracking/tracktrack.yaml"),
) -> Any:
    """Track a general_world dict and return a Passage-compatible (tape, scorer_labels, truths) bundle."""
    from types import SimpleNamespace
    import yaml

    from pipeline.passage.training.runtime_tape import CameraSample, RuntimeTape
    from pipeline.tracking.native_tracktrack import NativeTrackTrack

    cfg_path = Path(tracker_yaml)
    if not cfg_path.is_absolute() and not cfg_path.is_file():
        cfg_path = Path(__file__).resolve().parents[3] / cfg_path
    with cfg_path.open("r", encoding="utf-8") as fh:
        trk_cfg = yaml.safe_load(fh)

    fps_int = max(1, int(round(float(world["fps"]))))
    cams = world["cameras"]
    trackers = {
        "outside": NativeTrackTrack(SimpleNamespace(**trk_cfg), frame_rate=fps_int),
        "inside": NativeTrackTrack(SimpleNamespace(**trk_cfg), frame_rate=fps_int),
    }
    observations: list[dict[str, Any]] = []
    camera_samples: list[CameraSample] = []
    scorer_labels: list[dict[str, Any]] = []
    try:
        for fi, fr in enumerate(world["frames"]):
            for slot_id, role in (("B", "outside"), ("A", "inside")):
                cam = cams[role]
                frame_size = (int(cam.width), int(cam.height))
                cam_f = fr[role]
                ts_ms = float(cam_f["timestamp_ms"])
                camera_samples.append(
                    CameraSample(
                        slot_id=slot_id,
                        camera_role=role,
                        timestamp_ms=ts_ms,
                        frame_index=fi,
                        batch_index=fi,
                    )
                )
                det_rows = cam_f["det_rows"]
                det_actor_ids = cam_f["det_actor_ids"]
                out = trackers[role].update(det_rows, None)
                for row in out:
                    bbox = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
                    tid = int(row[4])
                    conf = float(row[5])
                    observations.append(
                        {
                            "slot_id": slot_id,
                            "camera_role": role,
                            "local_track_id": tid,
                            "timestamp_ms": ts_ms,
                            "frame_index": fi,
                            "bbox": bbox,
                            "frame_size": frame_size,
                            "detection_confidence": conf,
                            "association": None,
                            "pose_keypoints": None,
                        }
                    )
                    best_iou = 0.0
                    best_aid: str | None = None
                    for di in range(len(det_actor_ids)):
                        ov = _box_iou_xyxy(bbox, det_rows[di])
                        if ov > best_iou:
                            best_iou = ov
                            best_aid = f"gen_{int(det_actor_ids[di]) - 1:02d}"
                    if best_aid is not None and best_iou >= 0.40:
                        scorer_labels.append(
                            {
                                "camera_role": role,
                                "local_track_id": tid,
                                "timestamp_ms": ts_ms,
                                "actor_id": best_aid,
                            }
                        )
    finally:
        for trk in trackers.values():
            trk.close()

    return SimpleNamespace(
        tape=RuntimeTape(
            observations=tuple(observations),
            camera_samples=tuple(camera_samples),
        ),
        scorer_labels=tuple(scorer_labels),
        truths=list(world["truth_events"]),
        world_id=f"gw_{int(world['seed'])}",
    )
