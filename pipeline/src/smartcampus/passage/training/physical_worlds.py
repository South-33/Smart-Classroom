"""Synthetic physical world primitives used by active Passage training.

Only geometry, camera, actor, stress, and detection primitives reachable from
active training live here. Historical benchmark/reconciliation code stays in Git
history rather than the production checkout.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import random
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Literal, Sequence

import numpy as np


Scenario = Literal[
    "entry",
    "exit",
    "inside_edge_entry_left",
    "inside_edge_entry_right",
    "near_jamb_entry",
    "near_jamb_exit",
    "hall_passby",
    "hall_retreat",
    "inside_passby",
    "inside_retreat",
    "inside_edge_linger",
    "inside_edge_wander",
    "inside_extreme_edge_wander",
    "outside_edge_linger",
    "exit_return_entry",
]


Role = Literal["inside", "outside"]


@dataclass(frozen=True, slots=True)
class Furniture:
    """Coarse opaque desk prism; the footprint also blocks pedestrian motion."""

    min_x: float
    max_x: float
    min_y: float
    max_y: float
    height: float

    def __post_init__(self) -> None:
        if (not all(math.isfinite(v) for v in (self.min_x, self.max_x, self.min_y, self.max_y, self.height))
                or self.min_x >= self.max_x or self.min_y >= self.max_y or self.height <= 0):
            raise ValueError("furniture requires finite nonempty footprint and positive height")

    @property
    def footprint(self) -> tuple[tuple[float, float], ...]:
        return ((self.min_x, self.min_y), (self.max_x, self.min_y),
                (self.max_x, self.max_y), (self.min_x, self.max_y))


@dataclass(frozen=True, slots=True)
class StaticObstacle:
    """Collidable scene volume; transparent glass is excluded from sight rays."""

    name: str
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_z: float
    max_z: float
    opaque: bool = True

    def __post_init__(self) -> None:
        if (not self.name or not all(math.isfinite(v) for v in
                (self.min_x, self.max_x, self.min_y, self.max_y, self.min_z, self.max_z))
                or self.min_x >= self.max_x or self.min_y >= self.max_y or self.min_z >= self.max_z):
            raise ValueError("static obstacles require a name and finite nonempty bounds")

    @property
    def footprint(self) -> tuple[tuple[float, float], ...]:
        return ((self.min_x, self.min_y), (self.max_x, self.min_y),
                (self.max_x, self.max_y), (self.min_x, self.max_y))


@dataclass(frozen=True, slots=True)
class Scene:
    doorway_min_x: float = 1.63
    doorway_max_x: float = 3.07
    doorway_height: float = 2.35
    partition_y: float = 0.0
    floor_min_x: float = -3.0
    floor_max_x: float = 5.0
    floor_min_y: float = -4.0
    floor_max_y: float = 7.0
    furniture: tuple[Furniture, ...] = ()
    # Explicit solids replace the historical implicit partition when supplied.
    # Headers above people affect sight, but do not block the floor underneath.
    obstacles: tuple[StaticObstacle, ...] = ()
    camera_origins: tuple[tuple[Role, tuple[float, float, float]], ...] = ()
    floor_outline: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class Camera:
    slot_id: str
    role: Role
    origin: tuple[float, float, float]
    forward: tuple[float, float, float]
    hfov_deg: float
    hfov_source: str
    width: int = 1920
    height: int = 1080

    @cached_property
    def right(self) -> tuple[float, float, float]:
        forward = _normalize(self.forward)
        right = _cross(forward, (0.0, 0.0, 1.0))
        if _dot(right, right) <= 1e-12:
            # A straight-down research view has no natural image roll. Choose
            # a stable horizontal reference so the projection stays defined.
            right = _cross(forward, (0.0, 1.0, 0.0))
        return _normalize(right)

    @cached_property
    def up(self) -> tuple[float, float, float]:
        return _normalize(_cross(self.right, _normalize(self.forward)))

    @cached_property
    def focal_x(self) -> float:
        return self.width / (2.0 * math.tan(math.radians(self.hfov_deg) * 0.5))

    @property
    def focal_y(self) -> float:
        return self.focal_x

    def project(self, point: Sequence[float]) -> tuple[float, float, float] | None:
        relative = tuple(float(point[index]) - self.origin[index] for index in range(3))
        depth = _dot(relative, self.forward)
        if depth <= 1e-5:
            return None
        horizontal = _dot(relative, self.right)
        vertical = _dot(relative, self.up)
        u = self.width * 0.5 + self.focal_x * horizontal / depth
        v = self.height * 0.5 - self.focal_y * vertical / depth
        return (u, v, depth)


@dataclass(frozen=True, slots=True)
class Actor:
    actor_id: str
    scenario: Scenario
    x: float
    height: float
    start_ms: float = 300.0
    end_ms: float = 4200.0
    # Reconstruction trajectory controls are shared with the active worlds
    # layer so crowded generators do not silently lose geometry when they use
    # the historical Actor type. Historical scenarios ignore these defaults.
    near_offset_x_m: float = 0.55
    near_y_m: float = 0.36
    sweep_width_m: float = 0.28
    sweep_depth_m: float = 0.06
    exit_crossing_offset_x_m: float = 0.0
    retreat_x_m: float = 1.65
    retreat_y_m: float = 1.20
    entry_excursion_x_m: float = 0.0
    entry_excursion_y_m: float = 0.0
    floor_trajectory: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True, slots=True)
class World:
    world_id: str
    split: str
    seed: int
    actor: Actor


@dataclass(frozen=True, slots=True)
class TruthEvent:
    world_id: str
    actor_id: str
    occurrence: int
    direction: Literal["entry", "exit"]
    timestamp_ms: float

    @property
    def key(self) -> tuple[str, str, int, str]:
        return (self.world_id, self.actor_id, self.occurrence, self.direction)


@dataclass(frozen=True, slots=True)
class ProjectedBody:
    bbox: tuple[float, float, float, float]
    visible_fraction: float
    image_occupancy_fraction: float
    clipped_height_fraction: float
    in_frame_points: int


@dataclass(frozen=True, slots=True)
class ObservationStressProfile:
    """Bounded synthetic detector perturbation for robustness probes only.

    Profiles may be fixed stress envelopes or fitted to limited saved traces.
    Even a fitted profile is development evidence, not detector-equivalent
    certification of the installed cameras.
    """

    name: str
    base_dropout_probability: float
    visibility_dropout_weight: float
    scale_dropout_weight: float
    clipping_dropout_weight: float
    max_burst_frames: int
    center_jitter_fraction: float
    size_jitter_fraction: float
    maximum_confidence_penalty: float
    low_confidence_probability: float = 0.0
    low_confidence_risk_weight: float = 0.0
    low_confidence_minimum: float = 0.05
    low_confidence_maximum: float = 0.30
    difficult_confidence_regime_probability: float = 0.0
    difficult_confidence_probability_boost: float = 0.0
    difficult_confidence_scale: float = 1.0
    low_confidence_max_burst_frames: int = 1
    low_confidence_continue_probability: float = 0.0
    low_confidence_recovery_frames: int = 0
    confidence_scale: float = 1.0


@dataclass(slots=True)
class _StressState:
    rng: random.Random
    burst_remaining: int = 0
    low_confidence_burst_remaining: int = 0
    low_confidence_recovery_remaining: int = 0
    difficult_confidence_regime: bool | None = None
    dx_fraction: float = 0.0
    dy_fraction: float = 0.0
    size_fraction: float = 0.0


def modest_observation_stress() -> ObservationStressProfile:
    """Return the first fixed robustness envelope for the physical harness."""

    return ObservationStressProfile(
        name="modest_visibility_scale_burst_v1",
        base_dropout_probability=0.005,
        visibility_dropout_weight=0.035,
        scale_dropout_weight=0.035,
        clipping_dropout_weight=0.025,
        max_burst_frames=2,
        center_jitter_fraction=0.0025,
        size_jitter_fraction=0.012,
        maximum_confidence_penalty=0.12,
    )


SYNTHETIC_OBSERVATION_STRESS_PROFILE = "synthetic_seed_varied_detector_stress_v1"


def synthetic_observation_stress(world_seed: int) -> ObservationStressProfile:
    """Return a seed-varied detector stress envelope with synthetic provenance.

    The ranges are deliberately broad and are not fitted to any installed
    recording.  Every world receives an independent deterministic draw so the
    learned model cannot rely on one fixed dropout, confidence, or jitter law.
    """

    digest = hashlib.sha256(
        f"{int(world_seed)}:{SYNTHETIC_OBSERVATION_STRESS_PROFILE}".encode("utf-8")
    ).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big", signed=False))
    severity = rng.random()
    return ObservationStressProfile(
        name=SYNTHETIC_OBSERVATION_STRESS_PROFILE,
        base_dropout_probability=rng.uniform(0.0, 0.012 + 0.018 * severity),
        visibility_dropout_weight=rng.uniform(0.0, 0.035 + 0.055 * severity),
        scale_dropout_weight=rng.uniform(0.0, 0.035 + 0.055 * severity),
        clipping_dropout_weight=rng.uniform(0.0, 0.025 + 0.045 * severity),
        max_burst_frames=rng.randint(1, 2 + int(round(5.0 * severity))),
        center_jitter_fraction=rng.uniform(0.0005, 0.004 + 0.008 * severity),
        size_jitter_fraction=rng.uniform(0.003, 0.018 + 0.045 * severity),
        maximum_confidence_penalty=rng.uniform(0.0, 0.10 + 0.30 * severity),
        low_confidence_probability=rng.uniform(0.0, 0.04 + 0.12 * severity),
        low_confidence_risk_weight=rng.uniform(0.0, 0.025 + 0.075 * severity),
        low_confidence_minimum=rng.uniform(0.03, 0.12),
        low_confidence_maximum=rng.uniform(0.22, 0.45),
        difficult_confidence_regime_probability=rng.uniform(0.0, 0.85),
        difficult_confidence_probability_boost=rng.uniform(0.0, 0.08 + 0.24 * severity),
        difficult_confidence_scale=rng.uniform(0.35, 0.90),
        low_confidence_max_burst_frames=rng.randint(1, 3 + int(round(9.0 * severity))),
        low_confidence_continue_probability=rng.uniform(0.10, 0.80),
        low_confidence_recovery_frames=rng.randint(0, 2),
        confidence_scale=rng.uniform(0.55, 1.05),
    )


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(float(a) * float(b) for a, b in zip(left, right))


def _cross(
    left: Sequence[float],
    right: Sequence[float],
) -> tuple[float, float, float]:
    ax, ay, az = (float(value) for value in left)
    bx, by, bz = (float(value) for value in right)
    return (
        ay * bz - az * by,
        az * bx - ax * bz,
        ax * by - ay * bx,
    )


def _normalize(vector: Sequence[float]) -> tuple[float, float, float]:
    norm = math.sqrt(_dot(vector, vector))
    if norm <= 1e-12:
        raise ValueError("cannot normalize a zero vector")
    return tuple(float(value) / norm for value in vector)  # type: ignore[return-value]


def installed_research_cameras() -> dict[Role, Camera]:
    """Camera model derived from checked-in mount geometry.

    The optical axes and approximate lens-front origins come from the current
    STEP-derived scene mesh. The outside B0497 horizontal FOV is documented at
    roughly 88 degrees. The inside ELP has no current checked-in FOV calibration;
    88 degrees is retained from the archived doorway model strictly for this
    infrastructure smoke test, and is surfaced as a fidelity limitation.
    """

    inside_forward = _normalize((-math.sin(math.radians(20.0)), math.cos(math.radians(20.0)), 0.0))
    return {
        "outside": Camera(
            slot_id="B",
            role="outside",
            origin=(3.15988824, 0.13800000, 1.68100000),
            forward=(0.0, -1.0, 0.0),
            hfov_deg=88.0,
            hfov_source="pipeline/src/smartcampus/cameras/cameras.md B0497 measured/estimated installed FOV",
        ),
        "inside": Camera(
            slot_id="A",
            role="inside",
            # Approximate front of the angled lower lens barrel. The optical
            # axis itself is directly recoverable from three collinear ring
            # components in the checked-in STEP mesh.
            origin=(3.1537, 0.2211, 1.6160),
            forward=inside_forward,
            hfov_deg=88.0,
            hfov_source="archive doorway model only; current installed ELP FOV is unverified",
        ),
    }


def sensitivity_research_cameras(seed: int) -> dict[Role, Camera]:
    """Draw one broad, reproducible installed-camera sensitivity variant.

    These ranges are deliberately an uncertainty envelope, not a probability
    model or a claim about the installed optics.  Camera B stays close to the
    documented roughly-88-degree view.  Camera A varies much more because its
    current horizontal FOV is not verified.  Small mount/yaw perturbations are
    included so experiments do not accidentally depend on one exact STEP pose.
    """

    rng = random.Random(int(seed))
    cameras = installed_research_cameras()

    def rotate_xy(vector: tuple[float, float, float], degrees: float) -> tuple[float, float, float]:
        radians = math.radians(degrees)
        x, y, z = vector
        return _normalize(
            (
                x * math.cos(radians) - y * math.sin(radians),
                x * math.sin(radians) + y * math.cos(radians),
                z,
            )
        )

    outside = cameras["outside"]
    inside = cameras["inside"]
    return {
        "outside": dataclasses.replace(
            outside,
            origin=(
                outside.origin[0] + rng.uniform(-0.03, 0.03),
                outside.origin[1] + rng.uniform(-0.03, 0.03),
                outside.origin[2] + rng.uniform(-0.03, 0.03),
            ),
            forward=rotate_xy(outside.forward, rng.uniform(-2.0, 2.0)),
            hfov_deg=rng.uniform(84.0, 92.0),
            hfov_source="research sensitivity envelope around documented B0497 view",
        ),
        "inside": dataclasses.replace(
            inside,
            origin=(
                inside.origin[0] + rng.uniform(-0.06, 0.06),
                inside.origin[1] + rng.uniform(-0.06, 0.06),
                inside.origin[2] + rng.uniform(-0.04, 0.04),
            ),
            forward=rotate_xy(inside.forward, rng.uniform(-8.0, 8.0)),
            hfov_deg=rng.uniform(72.0, 104.0),
            hfov_source="research sensitivity envelope; installed ELP horizontal FOV unverified",
        ),
    }


def _tracker_args(path: Path) -> SimpleNamespace:
    values: dict[str, object] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, raw_value = (part.strip() for part in line.split(":", 1))
        lowered = raw_value.casefold()
        if lowered == "null":
            value: object = None
        elif lowered in {"true", "false"}:
            value = lowered == "true"
        else:
            try:
                value = int(raw_value)
            except ValueError:
                try:
                    value = float(raw_value)
                except ValueError:
                    value = raw_value
        values[key] = value
    return SimpleNamespace(**values)


def _world_seed(base_seed: int, split: str, index: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{split}:{index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def generate_worlds(count: int, *, split: str, base_seed: int = 20260906) -> list[World]:
    scenarios: tuple[Scenario, ...] = (
        "entry",
        "exit",
        "hall_passby",
        "hall_retreat",
        "inside_passby",
    )
    worlds: list[World] = []
    for index in range(count):
        seed = _world_seed(base_seed, split, index)
        rng = random.Random(seed)
        scenario = scenarios[index % len(scenarios)]
        x = rng.uniform(1.82, 2.88)
        height = rng.uniform(1.55, 1.94)
        actor_id = f"actor-{index:04d}"
        worlds.append(
            World(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                actor=Actor(actor_id=actor_id, scenario=scenario, x=x, height=height),
            )
        )
    return worlds


def generate_near_jamb_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260918,
) -> list[World]:
    """Generate balanced crossings through the installed camera-side jamb.

    Fresh tracker-domain audits show that real crossings spend substantial
    time in camera B's near field. The ordinary synthetic path samples the
    full doorway and is fastest at the partition, so that regime is almost
    absent there. This family changes only physical path geometry: it keeps
    the same body model, cameras, detector stress, and production tracker.

    The lateral range deliberately stops before the projection singularity
    next to camera B. It was selected from the installed geometry so close
    crossings can occupy roughly one third to one half of the image without
    creating synthetic full-frame boxes.
    """

    if count < 0:
        raise ValueError("count must be non-negative")
    worlds: list[World] = []
    for index in range(count):
        seed = _world_seed(base_seed, split, index)
        rng = random.Random(seed)
        scenario: Scenario = "near_jamb_entry" if index % 2 == 0 else "near_jamb_exit"
        x = rng.uniform(2.80, 2.86)
        height = rng.uniform(1.55, 1.94)
        worlds.append(
            World(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                actor=Actor(
                    actor_id=f"actor-{index:04d}",
                    scenario=scenario,
                    x=x,
                    height=height,
                ),
            )
        )
    return worlds


def generate_inside_edge_entry_worlds(
    count: int,
    *,
    split: str,
    base_seed: int = 20260918,
) -> list[World]:
    """Generate entries that fan out laterally after crossing into Camera A.

    Installed Camera A lifecycle replay shows valid entries that arrive very
    close to the camera, then move strongly across the image while changing
    scale during the one-second start horizon. Ordinary synthetic entries keep
    world-x nearly fixed, so they cannot produce that broad image-space family.

    These worlds vary a physical post-crossing path only. They do not alter
    detector/tracker behavior, repair fragments, or use actor truth at runtime.
    The ranges deliberately cover broad left/right room motion rather than
    reproducing exact Session 4 coordinates.
    """

    if count < 0:
        raise ValueError("count must be non-negative")
    worlds: list[World] = []
    for index in range(count):
        seed = _world_seed(base_seed, split, index)
        rng = random.Random(seed)
        if index % 2 == 0:
            scenario: Scenario = "inside_edge_entry_left"
            doorway_x = rng.uniform(2.45, 2.98)
        else:
            scenario = "inside_edge_entry_right"
            doorway_x = rng.uniform(1.70, 2.25)
        worlds.append(
            World(
                world_id=f"{split}-{index:04d}",
                split=split,
                seed=seed,
                actor=Actor(
                    actor_id=f"actor-{index:04d}",
                    scenario=scenario,
                    x=doorway_x,
                    height=rng.uniform(1.55, 1.94),
                ),
            )
        )
    return worlds


def _smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return value * value * (3.0 - 2.0 * value)


def actor_state(actor: Actor, timestamp_ms: float) -> tuple[tuple[float, float, float], tuple[float, float]] | None:
    if timestamp_ms < actor.start_ms or timestamp_ms > actor.end_ms:
        return None
    progress = (timestamp_ms - actor.start_ms) / max(1.0, actor.end_ms - actor.start_ms)
    s = _smoothstep(progress)
    scenario = actor.scenario
    if scenario == "entry":
        y = -1.45 + 3.05 * s
        x = actor.x + 0.05 * math.sin(progress * math.pi)
        heading = (0.0, 1.0)
    elif scenario in {"inside_edge_entry_left", "inside_edge_entry_right"}:
        y = -1.45 + 3.05 * s
        # Keep the doorway crossing near actor.x, then fan out quickly inside.
        # The turn starts just before the partition so Camera A can observe a
        # near-field body that moves laterally and changes scale during its
        # bounded start window, as installed replay demonstrates can happen.
        turn = _smoothstep((progress - 0.40) / 0.50)
        target_x = -2.30 if scenario == "inside_edge_entry_left" else 3.20
        x = actor.x + (target_x - actor.x) * turn
        heading = (target_x - actor.x, 1.35)
    elif scenario == "exit":
        y = 1.60 - 3.05 * s
        x = actor.x - 0.05 * math.sin(progress * math.pi)
        heading = (0.0, -1.0)
    elif scenario in {"near_jamb_entry", "near_jamb_exit"}:
        # Ordinary smoothstep motion is fastest at the partition. Installed
        # camera-B traces show the opposite practical observation regime: a
        # crossing person remains close to the camera/doorway for a meaningful
        # part of the transfer. A quadratic half-trajectory preserves a single
        # monotonic crossing while slowing only the near-partition segment.
        if progress <= 0.5:
            normalized = 1.0 - 2.0 * progress
            entry_y = -1.45 * normalized * normalized
        else:
            normalized = 2.0 * progress - 1.0
            entry_y = 1.60 * normalized * normalized
        if scenario == "near_jamb_entry":
            y = entry_y
            heading = (0.0, 1.0)
            x = actor.x + 0.012 * math.sin(progress * math.pi)
        else:
            y = -entry_y
            heading = (0.0, -1.0)
            x = actor.x - 0.012 * math.sin(progress * math.pi)
    elif scenario == "hall_passby":
        x = 1.05 + 2.85 * s
        y = -0.78
        heading = (1.0, 0.0)
    elif scenario == "inside_passby":
        x = 1.10 + 2.75 * s
        y = 0.90
        heading = (1.0, 0.0)
    elif scenario == "inside_retreat":
        # Mirror of hall_retreat: approach the doorway from inside, then turn
        # back into the room without crossing. This is a hard false-exit negative.
        triangle = 1.0 - abs(2.0 * progress - 1.0)
        y = 1.40 - 1.15 * _smoothstep(triangle)
        x = actor.x
        heading = (0.0, -1.0 if progress < 0.5 else 1.0)
    elif scenario == "inside_edge_linger":
        # Real-archive-inspired negative. A person can remain partially clipped
        # near the inside camera edge and later disappear without crossing.
        # Small motion prevents this from degenerating into a static-box test.
        x = actor.x + 0.035 * math.sin(progress * math.tau)
        y = 0.90 + 0.035 * math.sin(progress * math.tau * 1.7)
        heading = (1.0, 0.0)
    elif scenario == "inside_edge_wander":
        # Same-side hard negative with the geometry that makes real tracker
        # fragmentation dangerous: broad lateral sweeps, large scale changes,
        # and repeated visits near the doorway/camera without crossing y=0.
        # Two cycles give forced detector blackouts multiple distinct motion
        # contexts instead of teaching a single stationary disappearance cue.
        phase = progress * math.tau * 2.0
        x = actor.x + 1.28 * math.sin(phase)
        y = 0.20 + 1.15 * (0.5 + 0.5 * math.cos(phase + 0.55))
        dx = 1.28 * math.cos(phase)
        dy = -0.575 * math.sin(phase + 0.55)
        heading = (dx, dy)
    elif scenario == "inside_extreme_edge_wander":
        # Same-side perspective stress. The normal wanderer stays near the
        # doorway center and therefore under-covers the extreme clipped boxes
        # seen when a person moves close to the inside camera and far across
        # its lateral field. Traverse a wide, strictly-inside loop that visits
        # both near-partition image edges and a deeper-room point without ever
        # crossing y=0. ``actor.x`` is a small per-world lateral offset.
        waypoints = (
            (-2.75 + actor.x, 0.12),
            (2.95 + actor.x, 0.12),
            (0.35 + actor.x, 3.45),
            (-2.65 + actor.x, 0.14),
            (2.85 + actor.x, 0.10),
        )
        segment_count = len(waypoints) - 1
        scaled = min(float(segment_count) - 1e-9, progress * segment_count)
        segment = min(segment_count - 1, int(scaled))
        local = scaled - segment
        eased = _smoothstep(local)
        start_x, start_y = waypoints[segment]
        end_x, end_y = waypoints[segment + 1]
        x = start_x + (end_x - start_x) * eased
        y = start_y + (end_y - start_y) * eased
        heading = (end_x - start_x, end_y - start_y)
    elif scenario == "outside_edge_linger":
        # Independent outside-side person. Used with inside_edge_linger to
        # exercise invented cross-camera handoffs when both sides contain people.
        x = actor.x + 0.045 * math.sin(progress * math.tau * 1.3)
        y = -0.90 + 0.045 * math.sin(progress * math.tau * 0.9)
        heading = (1.0, 0.0)
    elif scenario == "exit_return_entry":
        # Same physical actor exits, spends time outside, then re-enters. This
        # reconstructs the archive out-and-back failure class while allowing
        # duration/position variation in the caller.
        if progress <= 0.42:
            leg = progress / 0.42
            y = 1.60 - 3.05 * _smoothstep(leg)
            heading = (0.0, -1.0)
        elif progress < 0.58:
            y = -1.45
            heading = (0.0, 1.0 if progress >= 0.50 else -1.0)
        else:
            leg = (progress - 0.58) / 0.42
            y = -1.45 + 3.05 * _smoothstep(leg)
            heading = (0.0, 1.0)
        x = actor.x + 0.05 * math.sin(progress * math.tau)
    else:
        # Approach the doorway from the hall and retreat without crossing.
        triangle = 1.0 - abs(2.0 * progress - 1.0)
        y = -1.40 + 1.15 * _smoothstep(triangle)
        x = actor.x
        heading = (0.0, 1.0 if progress < 0.5 else -1.0)
    return ((x, y, 0.0), heading)


def _basis_from_heading(heading: Sequence[float]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    forward = _normalize((heading[0], heading[1], 0.0))
    lateral = (-forward[1], forward[0], 0.0)
    return forward, lateral


def _add_segment_surface(
    points: list[tuple[float, float, float]],
    start: Sequence[float],
    end: Sequence[float],
    lateral: Sequence[float],
    radius: float,
) -> None:
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        center = tuple(start[i] + (end[i] - start[i]) * fraction for i in range(3))
        for side in (-1.0, 1.0):
            points.append(
                (
                    center[0] + lateral[0] * radius * side,
                    center[1] + lateral[1] * radius * side,
                    center[2],
                )
            )
        points.append((center[0], center[1], center[2] + radius))
        points.append((center[0], center[1], max(0.0, center[2] - radius)))


def articulated_body_points(
    center: Sequence[float],
    *,
    height: float,
    heading: Sequence[float],
    gait_phase: float,
) -> list[tuple[float, float, float]]:
    """Return a compact articulated surface cloud, not a point-mass proxy."""

    forward, lateral = _basis_from_heading(heading)
    cx, cy, _ = (float(value) for value in center)
    points: list[tuple[float, float, float]] = []

    # Torso volume. Four horizontal rings preserve body extent under clipping.
    for z_fraction, half_width, half_depth in (
        (0.52, 0.15, 0.11),
        (0.64, 0.17, 0.12),
        (0.76, 0.20, 0.11),
        (0.83, 0.19, 0.10),
    ):
        z = height * z_fraction
        for side in (-1.0, 1.0):
            for depth in (-1.0, 1.0):
                points.append(
                    (
                        cx + lateral[0] * half_width * side + forward[0] * half_depth * depth,
                        cy + lateral[1] * half_width * side + forward[1] * half_depth * depth,
                        z,
                    )
                )

    # Head surface.
    head_center = (cx, cy, height * 0.92)
    head_radius = min(0.115, height * 0.067)
    points.extend(
        [
            (cx, cy, height),
            (cx, cy, head_center[2] - head_radius),
            (cx + lateral[0] * head_radius, cy + lateral[1] * head_radius, head_center[2]),
            (cx - lateral[0] * head_radius, cy - lateral[1] * head_radius, head_center[2]),
            (cx + forward[0] * head_radius, cy + forward[1] * head_radius, head_center[2]),
            (cx - forward[0] * head_radius, cy - forward[1] * head_radius, head_center[2]),
        ]
    )

    swing = math.sin(gait_phase) * 0.16
    hip_z = height * 0.51
    knee_z = height * 0.285
    ankle_z = height * 0.045
    shoulder_z = height * 0.80
    elbow_z = height * 0.63
    wrist_z = height * 0.49
    for side in (-1.0, 1.0):
        hip = (cx + lateral[0] * 0.105 * side, cy + lateral[1] * 0.105 * side, hip_z)
        knee = (
            hip[0] + forward[0] * swing * side,
            hip[1] + forward[1] * swing * side,
            knee_z,
        )
        ankle = (
            hip[0] + forward[0] * swing * 1.35 * side,
            hip[1] + forward[1] * swing * 1.35 * side,
            ankle_z,
        )
        _add_segment_surface(points, hip, knee, lateral, 0.055)
        _add_segment_surface(points, knee, ankle, lateral, 0.045)
        points.append((ankle[0] + forward[0] * 0.10, ankle[1] + forward[1] * 0.10, 0.015))

        shoulder = (
            cx + lateral[0] * 0.205 * side,
            cy + lateral[1] * 0.205 * side,
            shoulder_z,
        )
        elbow = (
            shoulder[0] - forward[0] * swing * 0.75 * side,
            shoulder[1] - forward[1] * swing * 0.75 * side,
            elbow_z,
        )
        wrist = (
            shoulder[0] - forward[0] * swing * 1.10 * side,
            shoulder[1] - forward[1] * swing * 1.10 * side,
            wrist_z,
        )
        _add_segment_surface(points, shoulder, elbow, lateral, 0.045)
        _add_segment_surface(points, elbow, wrist, lateral, 0.035)

    return points


def _blocked_by_partition(camera: Camera, point: Sequence[float], scene: Scene) -> bool:
    cy = camera.origin[1]
    py = float(point[1])
    if (cy - scene.partition_y) * (py - scene.partition_y) >= 0.0:
        return False
    denominator = py - cy
    if abs(denominator) <= 1e-12:
        return False
    fraction = (scene.partition_y - cy) / denominator
    if not (0.0 < fraction < 1.0):
        return False
    x = camera.origin[0] + (float(point[0]) - camera.origin[0]) * fraction
    z = camera.origin[2] + (float(point[2]) - camera.origin[2]) * fraction
    return not (
        scene.doorway_min_x <= x <= scene.doorway_max_x
        and 0.0 <= z <= scene.doorway_height
    )


def project_body(camera: Camera, points: Iterable[Sequence[float]], scene: Scene) -> ProjectedBody | None:
    points = list(points)
    projected: list[tuple[float, float]] = []
    in_frame = 0
    for point in points:
        if _blocked_by_partition(camera, point, scene):
            continue
        image = camera.project(point)
        if image is None:
            continue
        u, v, _depth = image
        projected.append((u, v))
        if 0.0 <= u < camera.width and 0.0 <= v < camera.height:
            in_frame += 1
    if not projected:
        return None

    raw_x1 = min(item[0] for item in projected)
    raw_y1 = min(item[1] for item in projected)
    raw_x2 = max(item[0] for item in projected)
    raw_y2 = max(item[1] for item in projected)
    x1 = min(float(camera.width), max(0.0, raw_x1))
    y1 = min(float(camera.height), max(0.0, raw_y1))
    x2 = min(float(camera.width), max(0.0, raw_x2))
    y2 = min(float(camera.height), max(0.0, raw_y2))
    clipped_width = x2 - x1
    clipped_height = y2 - y1
    if clipped_width < 8.0 or clipped_height < 12.0:
        return None
    raw_height = max(1.0, raw_y2 - raw_y1)
    image_occupancy_fraction = (clipped_width * clipped_height) / (
        float(camera.width) * float(camera.height)
    )
    return ProjectedBody(
        bbox=(x1, y1, x2, y2),
        visible_fraction=in_frame / max(1, len(points)),
        image_occupancy_fraction=image_occupancy_fraction,
        clipped_height_fraction=(y2 - y1) / raw_height,
        in_frame_points=in_frame,
    )


def ideal_detection(projected: ProjectedBody | None, camera: Camera) -> np.ndarray:
    if projected is None:
        return np.empty((0, 6), dtype=np.float32)
    effective_visibility = max(
        projected.visible_fraction,
        projected.image_occupancy_fraction,
    )
    if effective_visibility < 0.035:
        return np.empty((0, 6), dtype=np.float32)
    x1, y1, x2, y2 = projected.bbox
    height_fraction = (y2 - y1) / camera.height
    confidence = min(
        0.98,
        0.58
        + 0.34 * min(1.0, effective_visibility / 0.45)
        + 0.12 * min(1.0, height_fraction / 0.35),
    )
    return np.asarray([[x1, y1, x2, y2, confidence, 0.0]], dtype=np.float32)


def _risk_below(value: float, *, worst: float, good: float) -> float:
    if value <= worst:
        return 1.0
    if value >= good:
        return 0.0
    return (good - value) / (good - worst)


def stressed_detection(
    projected: ProjectedBody | None,
    camera: Camera,
    *,
    profile: ObservationStressProfile,
    state: _StressState,
) -> tuple[np.ndarray, bool]:
    """Perturb one ideal observation and return (rows, stress_dropped)."""

    detection = ideal_detection(projected, camera)
    if projected is None or not len(detection):
        state.burst_remaining = 0
        return detection, False

    row = detection[0].copy()
    x1, y1, x2, y2 = (float(value) for value in row[:4])
    height_fraction = (y2 - y1) / camera.height
    effective_visibility = max(
        projected.visible_fraction,
        projected.image_occupancy_fraction,
    )
    visibility_risk = _risk_below(effective_visibility, worst=0.035, good=0.22)
    scale_risk = _risk_below(height_fraction, worst=0.06, good=0.28)
    clipping_risk = _risk_below(projected.clipped_height_fraction, worst=0.45, good=0.95)

    if state.burst_remaining > 0:
        state.burst_remaining -= 1
        return np.empty((0, 6), dtype=np.float32), True

    dropout_probability = min(
        0.20,
        profile.base_dropout_probability
        + profile.visibility_dropout_weight * visibility_risk
        + profile.scale_dropout_weight * scale_risk
        + profile.clipping_dropout_weight * clipping_risk,
    )
    if state.rng.random() < dropout_probability:
        if profile.max_burst_frames > 1:
            # Poorer observations are more likely to turn one miss into a
            # two-frame hole. The cap stays explicit and small.
            burst_risk = max(visibility_risk, scale_risk, clipping_risk)
            if state.rng.random() < 0.20 + 0.55 * burst_risk:
                state.burst_remaining = profile.max_burst_frames - 1
        return np.empty((0, 6), dtype=np.float32), True

    # AR(1)-style image perturbation makes neighboring frames similar instead
    # of adding independent frame noise. Fractions are relative to the frame.
    smoothing = 0.82
    state.dx_fraction = smoothing * state.dx_fraction + (1.0 - smoothing) * state.rng.gauss(
        0.0, profile.center_jitter_fraction
    )
    state.dy_fraction = smoothing * state.dy_fraction + (1.0 - smoothing) * state.rng.gauss(
        0.0, profile.center_jitter_fraction
    )
    state.size_fraction = smoothing * state.size_fraction + (1.0 - smoothing) * state.rng.gauss(
        0.0, profile.size_jitter_fraction
    )

    cx = (x1 + x2) * 0.5 + state.dx_fraction * camera.width
    cy = (y1 + y2) * 0.5 + state.dy_fraction * camera.height
    scale = max(0.90, min(1.10, 1.0 + state.size_fraction))
    half_width = max(4.0, (x2 - x1) * 0.5 * scale)
    half_height = max(6.0, (y2 - y1) * 0.5 * scale)
    row[0] = max(0.0, cx - half_width)
    row[1] = max(0.0, cy - half_height)
    row[2] = min(float(camera.width), cx + half_width)
    row[3] = min(float(camera.height), cy + half_height)
    confidence_risk = max(visibility_risk, scale_risk, clipping_risk)
    row[4] = max(0.05, float(row[4]) - profile.maximum_confidence_penalty * confidence_risk)
    if state.difficult_confidence_regime is None:
        if profile.difficult_confidence_regime_probability > 0.0:
            state.difficult_confidence_regime = (
                state.rng.random() < profile.difficult_confidence_regime_probability
            )
        else:
            state.difficult_confidence_regime = False
    if state.difficult_confidence_regime:
        row[4] = max(0.05, float(row[4]) * profile.difficult_confidence_scale)

    low_confidence_probability = (
        profile.low_confidence_probability
        + profile.low_confidence_risk_weight * confidence_risk
        + (
            profile.difficult_confidence_probability_boost
            if state.difficult_confidence_regime
            else 0.0
        )
    )
    low_confidence_probability = min(1.0, low_confidence_probability)
    force_low_confidence = state.low_confidence_burst_remaining > 0
    if force_low_confidence:
        state.low_confidence_burst_remaining -= 1
        if state.low_confidence_burst_remaining == 0:
            state.low_confidence_recovery_remaining = profile.low_confidence_recovery_frames
    elif state.low_confidence_recovery_remaining > 0:
        state.low_confidence_recovery_remaining -= 1
    elif low_confidence_probability > 0.0 and state.rng.random() < low_confidence_probability:
        force_low_confidence = True
        remaining = 0
        while (
            remaining < max(0, profile.low_confidence_max_burst_frames - 1)
            and state.rng.random() < profile.low_confidence_continue_probability
        ):
            remaining += 1
        state.low_confidence_burst_remaining = remaining
        if remaining == 0:
            state.low_confidence_recovery_remaining = profile.low_confidence_recovery_frames

    if force_low_confidence:
        low = max(0.05, profile.low_confidence_minimum)
        high = max(low, min(profile.low_confidence_maximum, float(row[4])))
        row[4] = state.rng.uniform(low, high) if high > low else low
    row[4] = max(0.05, min(0.99, float(row[4]) * profile.confidence_scale))
    return row.reshape(1, 6).astype(np.float32), False
