from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Iterable, Literal, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PIPELINE_SRC = _REPO_ROOT / "pipeline" / "src"
for _import_root in (_REPO_ROOT, _PIPELINE_SRC):
    if str(_import_root) not in sys.path:
        sys.path.insert(0, str(_import_root))

from smartcampus.passage.logic import (
    HandoffTransitionDetector,
    HandoffZone,
    MotionEvidence,
    PassagePolicy,
    PassageReconciler,
    TrackObservation,
    doorway_position_from_image,
)
from smartcampus.person.sfsort_adapter import SFSORTTracker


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
    "outside_edge_linger",
    "exit_return_entry",
]
Role = Literal["inside", "outside"]


@dataclass(frozen=True, slots=True)
class Scene:
    doorway_min_x: float = 1.63
    doorway_max_x: float = 3.07
    doorway_height: float = 2.35
    partition_y: float = 0.0


@dataclass(frozen=True, slots=True)
class Camera:
    slot_id: str
    role: Role
    origin: tuple[float, float, float]
    forward: tuple[float, float, float]
    hfov_deg: float
    hfov_source: str
    width: int = 1920
    height: int = 1080

    @property
    def right(self) -> tuple[float, float, float]:
        forward = _normalize(self.forward)
        right = _cross(forward, (0.0, 0.0, 1.0))
        if _dot(right, right) <= 1e-12:
            # A straight-down research view has no natural image roll. Choose
            # a stable horizontal reference so the projection stays defined.
            right = _cross(forward, (0.0, 1.0, 0.0))
        return _normalize(right)

    @property
    def up(self) -> tuple[float, float, float]:
        return _normalize(_cross(self.right, _normalize(self.forward)))

    @property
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


@dataclass(frozen=True, slots=True)
class GeometryCalibration:
    zones: dict[Role, HandoffZone]
    doorway_lines: dict[Role, tuple[float, float, float, float]]
    doorway_line_fit_rmse: dict[Role, float]
    sample_count: dict[Role, int]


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


def calibrated_observation_stress_v1() -> ObservationStressProfile:
    """Return the detector-observation profile fitted to saved real traces.

    Calibration uses session4 plus the archived Aug-29 detector/tracker
    captures. It intentionally changes only the research observation model;
    candidate passage parameters and production tracking stay frozen.
    """

    # Dropout probabilities are the legacy modest profile scaled by 0.30.
    # On the 24-world calibration probe that produced 99.0% inside and 98.8%
    # outside support, close to session4's 99.2% and 98.8% support.
    #
    # Confidence is a mixture rather than a box-height threshold.  Across the
    # five saved camera/capture conditions with usable tracker support,
    # 2/5 showed a difficult confidence regime (~24% low-tier rows) while the
    # other 3/5 were ~3-6%.  Low-confidence runs had 1-2 frame medians and an
    # observed maximum of 7 frames.  This mixture deliberately preserves the
    # session4 counterexample where small boxes can still be high-confidence.
    return ObservationStressProfile(
        name="real_detector_trace_calibrated_v1",
        base_dropout_probability=0.0015,
        visibility_dropout_weight=0.0105,
        scale_dropout_weight=0.0105,
        clipping_dropout_weight=0.0075,
        max_burst_frames=1,
        center_jitter_fraction=0.0025,
        size_jitter_fraction=0.012,
        maximum_confidence_penalty=0.0,
        low_confidence_probability=0.02,
        low_confidence_risk_weight=0.01,
        low_confidence_minimum=0.06,
        low_confidence_maximum=0.28,
        difficult_confidence_regime_probability=0.40,
        difficult_confidence_probability_boost=0.13,
        difficult_confidence_scale=0.65,
        low_confidence_max_burst_frames=7,
        low_confidence_continue_probability=0.50,
    )


def calibrated_observation_stress_v2() -> ObservationStressProfile:
    """Separate observable low-confidence episodes with one recovery frame.

    The first frozen transfer of V1 exposed a 12-frame observable episode even
    though each latent burst was capped at seven. Two independently sampled
    bursts had landed back-to-back. The saved real traces had no episode longer
    than seven frames, so V2 keeps every fitted probability unchanged and adds
    one recovered-confidence frame before another episode may start.
    """

    return dataclasses.replace(
        calibrated_observation_stress_v1(),
        name="real_detector_trace_calibrated_v2",
        low_confidence_recovery_frames=1,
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
            hfov_source="docs/cameras.md B0497 measured/estimated installed FOV",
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


def truth_for_world(world: World) -> list[TruthEvent]:
    direction_by_scenario: dict[Scenario, Literal["entry", "exit"]] = {
        "entry": "entry",
        "exit": "exit",
        "inside_edge_entry_left": "entry",
        "inside_edge_entry_right": "entry",
        "near_jamb_entry": "entry",
        "near_jamb_exit": "exit",
    }
    if world.actor.scenario not in direction_by_scenario:
        return []
    direction = direction_by_scenario[world.actor.scenario]
    # Solve the deterministic trajectory crossing numerically at camera cadence
    # resolution. Truth is derived from world motion only, never from images.
    previous: tuple[float, float] | None = None
    for timestamp_ms in np.linspace(world.actor.start_ms, world.actor.end_ms, 2001):
        state = actor_state(world.actor, float(timestamp_ms))
        assert state is not None
        y = state[0][1]
        if previous is not None and ((previous[1] <= 0.0 < y) or (previous[1] >= 0.0 > y)):
            t0, y0 = previous
            delta_y = y - y0
            if abs(delta_y) <= 1e-12:
                continue
            fraction = (0.0 - y0) / delta_y
            crossing_ms = t0 + (float(timestamp_ms) - t0) * fraction
            return [
                TruthEvent(
                    world_id=world.world_id,
                    actor_id=world.actor.actor_id,
                    occurrence=0,
                    direction=direction,
                    timestamp_ms=crossing_ms,
                )
            ]
        previous = (float(timestamp_ms), y)
    raise RuntimeError(f"crossing world {world.world_id} did not cross the partition")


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


def _stress_seed(world: World, role: Role) -> int:
    digest = hashlib.sha256(f"{world.seed}:observation-stress:{role}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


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
    return row.reshape(1, 6).astype(np.float32), False


def generate_detection_stream(
    world: World,
    *,
    cameras: dict[Role, Camera],
    scene: Scene,
    fps: float = 30.0,
    stress_profile: ObservationStressProfile | None = None,
) -> dict[str, Any]:
    """Generate one deterministic detector-row stream shared by all variants."""

    states = {
        role: _StressState(random.Random(_stress_seed(world, role)))
        for role in cameras
    }
    visibility: dict[str, list[float]] = defaultdict(list)
    eligible_frames: Counter[str] = Counter()
    dropped_frames: Counter[str] = Counter()
    frames: list[dict[Role, np.ndarray]] = []
    digest = hashlib.sha256()

    frame_period_ms = 1000.0 / fps
    frame_count = int(math.ceil(4600.0 / frame_period_ms)) + 1
    for frame_index in range(frame_count):
        timestamp_ms = frame_index * frame_period_ms
        actor = actor_state(world.actor, timestamp_ms)
        frame_rows: dict[Role, np.ndarray] = {}
        for role, camera in cameras.items():
            projected: ProjectedBody | None = None
            if actor is not None:
                center, heading = actor
                body = articulated_body_points(
                    center,
                    height=world.actor.height,
                    heading=heading,
                    gait_phase=timestamp_ms / 430.0 * math.tau,
                )
                projected = project_body(camera, body, scene)
            if projected is not None:
                visibility[role].append(projected.visible_fraction)

            ideal = ideal_detection(projected, camera)
            if len(ideal):
                eligible_frames[role] += 1
            if stress_profile is None:
                rows = ideal
            else:
                rows, stress_dropped = stressed_detection(
                    projected,
                    camera,
                    profile=stress_profile,
                    state=states[role],
                )
                if stress_dropped:
                    dropped_frames[role] += 1
            rows = np.asarray(rows, dtype=np.float32)
            frame_rows[role] = rows
            digest.update(role.encode("ascii"))
            digest.update(frame_index.to_bytes(4, "little", signed=False))
            digest.update(rows.tobytes())
        frames.append(frame_rows)

    return {
        "frames": frames,
        "fps": fps,
        "digest_sha256": digest.hexdigest(),
        "visibility": {
            role: {
                "mean_visible_fraction": (
                    None if not visibility[role] else sum(visibility[role]) / len(visibility[role])
                ),
                "visible_frames": len(visibility[role]),
                "eligible_detection_frames": int(eligible_frames[role]),
                "stress_dropped_frames": int(dropped_frames[role]),
            }
            for role in cameras
        },
        "stress_profile": None if stress_profile is None else dataclasses.asdict(stress_profile),
    }


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("cannot calculate quantile of empty values")
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def geometry_calibration(cameras: dict[Role, Camera], scene: Scene) -> GeometryCalibration:
    """Calibrate image gates only from the physical handoff volume.

    No passage labels or model outputs are consumed here. The calibration grid
    samples plausible adult bodies near each side of the physical doorway and
    projects them through the installed research camera model.
    """

    zones: dict[Role, HandoffZone] = {}
    lines: dict[Role, tuple[float, float, float, float]] = {}
    line_fit_rmse: dict[Role, float] = {}
    sample_count: dict[Role, int] = {}
    for role, camera in cameras.items():
        centers_x: list[float] = []
        foot_y: list[float] = []
        heights: list[float] = []
        lateral_t: list[float] = []
        side_y = (0.10, 0.25, 0.45, 0.65) if role == "inside" else (-0.10, -0.25, -0.45, -0.65)
        for x in np.linspace(scene.doorway_min_x + 0.10, scene.doorway_max_x - 0.10, 13):
            for y in side_y:
                for height in (1.55, 1.68, 1.82, 1.95):
                    for phase in (0.0, math.pi * 0.5):
                        heading = (0.0, 1.0 if role == "inside" else -1.0)
                        body = articulated_body_points(
                            (float(x), y, 0.0),
                            height=height,
                            heading=heading,
                            gait_phase=phase,
                        )
                        projected = project_body(camera, body, scene)
                        if projected is None:
                            continue
                        x1, y1, x2, y2 = projected.bbox
                        centers_x.append(((x1 + x2) * 0.5) / camera.width)
                        foot_y.append(y2 / camera.height)
                        heights.append((y2 - y1) / camera.height)
                        lateral_t.append(
                            (float(x) - scene.doorway_min_x)
                            / (scene.doorway_max_x - scene.doorway_min_x)
                        )
        if len(centers_x) < 20:
            raise RuntimeError(f"insufficient visible calibration samples for {role}: {len(centers_x)}")
        zones[role] = HandoffZone(
            minimum_x=max(0.0, _quantile(centers_x, 0.01) - 0.025),
            maximum_x=min(1.0, _quantile(centers_x, 0.99) + 0.025),
            minimum_foot_y=max(0.0, _quantile(foot_y, 0.01) - 0.025),
            maximum_foot_y=min(1.05, _quantile(foot_y, 0.99) + 0.025),
            minimum_box_height=max(0.04, _quantile(heights, 0.05) * 0.88),
        )
        sample_count[role] = len(centers_x)

        # ``doorway_position_from_image`` consumes the observed bbox foot, not
        # an invisible geometric floor point. Near this low, horizontal mount,
        # true floor endpoints project several frame heights below the image.
        # Fit the 2-D image locus of the physically projected bbox feet against
        # the known doorway x coordinate instead. This remains label-free and
        # preserves a common 0..1 physical lateral coordinate across cameras.
        t_values = np.asarray(lateral_t, dtype=np.float64)
        x_values = np.asarray(centers_x, dtype=np.float64)
        y_values = np.asarray(foot_y, dtype=np.float64)
        x_slope, x_intercept = np.polyfit(t_values, x_values, 1)
        y_slope, y_intercept = np.polyfit(t_values, y_values, 1)
        predicted_x = x_intercept + x_slope * t_values
        predicted_y = y_intercept + y_slope * t_values
        residual_sq = (predicted_x - x_values) ** 2 + (predicted_y - y_values) ** 2
        line_fit_rmse[role] = float(np.sqrt(np.mean(residual_sq)))
        lines[role] = (
            float(x_intercept),
            float(y_intercept),
            float(x_intercept + x_slope),
            float(y_intercept + y_slope),
        )
    return GeometryCalibration(
        zones=zones,
        doorway_lines=lines,
        doorway_line_fit_rmse=line_fit_rmse,
        sample_count=sample_count,
    )


def production_zones(config: dict[str, Any]) -> dict[Role, HandoffZone]:
    result: dict[Role, HandoffZone] = {}
    for role in ("inside", "outside"):
        values = config["passage"]["handoff_zones"][role]
        result[role] = HandoffZone(
            float(values[0]),
            float(values[1]),
            minimum_foot_y=float(values[2]),
            maximum_foot_y=float(values[3]),
            minimum_box_height=float(values[4]),
        )
    return result


def passage_policy(config: dict[str, Any]) -> PassagePolicy:
    values = config["passage"]
    return PassagePolicy(
        enabled=True,
        shadow_only=True,
        minimum_transition_ms=float(values["minimum_transition_ms"]),
        maximum_transition_ms=float(values["maximum_transition_ms"]),
        maximum_lateral_delta=float(values["maximum_lateral_delta"]),
        minimum_confidence=float(values["minimum_confidence"]),
        pending_ttl_ms=float(values["pending_ttl_ms"]),
    )


def _event_payload(event: Any) -> dict[str, Any]:
    return dataclasses.asdict(event)


def _observation_metrics(observation: TrackObservation) -> dict[str, float]:
    width, height = observation.frame_size
    x1, y1, x2, y2 = observation.bbox
    return {
        "center_x": (x1 + x2) * 0.5 / width,
        "foot_y": y2 / height,
        "box_height": max(0, y2 - y1) / height,
    }


def _track_stage_summaries(
    observations: Sequence[TrackObservation],
    *,
    role: Role,
    zone: HandoffZone,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[TrackObservation]] = defaultdict(list)
    for observation in observations:
        if observation.camera_role == role:
            grouped[(observation.slot_id, observation.track_id)].append(observation)
    summaries: list[dict[str, Any]] = []
    for (slot_id, track_id), items in grouped.items():
        items.sort(key=lambda item: item.timestamp_ms)
        first_ms = items[0].timestamp_ms
        grace = [item for item in items if item.timestamp_ms - first_ms <= 220.0]
        metrics = [_observation_metrics(item) for item in items]
        summaries.append(
            {
                "slot_id": slot_id,
                "track_id": track_id,
                "first_ms": round(first_ms, 3),
                "last_ms": round(items[-1].timestamp_ms, 3),
                "observations": len(items),
                "zone_hits_first_220ms": sum(zone.contains(item) for item in grace),
                "last_in_zone": zone.contains(items[-1]),
                "center_x_range": [
                    min(item["center_x"] for item in metrics),
                    max(item["center_x"] for item in metrics),
                ],
                "foot_y_range": [
                    min(item["foot_y"] for item in metrics),
                    max(item["foot_y"] for item in metrics),
                ],
                "box_height_range": [
                    min(item["box_height"] for item in metrics),
                    max(item["box_height"] for item in metrics),
                ],
            }
        )
    return sorted(summaries, key=lambda item: (item["first_ms"], item["track_id"]))


def _endpoint_stage(
    evidence: Sequence[MotionEvidence],
    tracks: Sequence[dict[str, Any]],
    *,
    role: Role,
    state: str,
) -> str:
    if any(item.camera_role == role and item.state == state for item in evidence):
        return "emitted"
    if not tracks:
        return "no_track_observation"
    if state == "emerge_handoff":
        if not any(item["zone_hits_first_220ms"] > 0 for item in tracks):
            return "emergence_grace_outside_zone"
        if not any(item["observations"] >= 3 for item in tracks):
            return "insufficient_track_observations"
    if state == "approach_handoff" and not any(item["last_in_zone"] for item in tracks):
        return "approach_final_outside_zone"
    return "not_emitted_after_track_gate"


def _truth_stage_diagnostics(
    truths: Sequence[TruthEvent],
    observations: Sequence[TrackObservation],
    evidence: Sequence[MotionEvidence],
    zones: dict[Role, HandoffZone],
) -> list[dict[str, Any]]:
    specs = {
        "entry": (("outside", "approach_handoff"), ("inside", "emerge_handoff")),
        "exit": (("inside", "approach_handoff"), ("outside", "emerge_handoff")),
    }
    diagnostics: list[dict[str, Any]] = []
    for truth in truths:
        source_spec, arrival_spec = specs[truth.direction]
        source_role, source_state = source_spec
        arrival_role, arrival_state = arrival_spec
        relevant_observations = [
            item
            for item in observations
            if abs(item.timestamp_ms - truth.timestamp_ms) <= 2500.0
        ]
        relevant_evidence = [
            item
            for item in evidence
            if abs(item.timestamp_ms - truth.timestamp_ms) <= 2500.0
        ]
        source_tracks = _track_stage_summaries(
            relevant_observations,
            role=source_role,  # type: ignore[arg-type]
            zone=zones[source_role],  # type: ignore[index]
        )
        arrival_tracks = _track_stage_summaries(
            relevant_observations,
            role=arrival_role,  # type: ignore[arg-type]
            zone=zones[arrival_role],  # type: ignore[index]
        )
        diagnostics.append(
            {
                "truth_key": truth.key,
                "truth_timestamp_ms": truth.timestamp_ms,
                "source": {
                    "role": source_role,
                    "state": source_state,
                    "stage": _endpoint_stage(
                        relevant_evidence,
                        source_tracks,
                        role=source_role,  # type: ignore[arg-type]
                        state=source_state,
                    ),
                    "tracks": source_tracks,
                },
                "arrival": {
                    "role": arrival_role,
                    "state": arrival_state,
                    "stage": _endpoint_stage(
                        relevant_evidence,
                        arrival_tracks,
                        role=arrival_role,  # type: ignore[arg-type]
                        state=arrival_state,
                    ),
                    "tracks": arrival_tracks,
                },
                "evidence": [
                    {
                        "camera_role": item.camera_role,
                        "track_id": item.track_id,
                        "timestamp_ms": item.timestamp_ms,
                        "state": item.state,
                        "confidence": item.confidence,
                    }
                    for item in relevant_evidence
                ],
            }
        )
    return diagnostics


def run_world(
    world: World,
    *,
    cameras: dict[Role, Camera],
    scene: Scene,
    zones: dict[Role, HandoffZone],
    doorway_lines: dict[Role, tuple[float, float, float, float]] | None,
    policy: PassagePolicy,
    tracker_args: SimpleNamespace,
    fps: float = 30.0,
    detection_stream: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if detection_stream is None:
        detection_stream = generate_detection_stream(
            world,
            cameras=cameras,
            scene=scene,
            fps=fps,
        )
    if abs(float(detection_stream["fps"]) - fps) > 1e-9:
        raise ValueError("detection stream FPS does not match passage replay FPS")

    trackers = {role: SFSORTTracker(args=tracker_args, frame_rate=round(fps)) for role in cameras}
    transition = HandoffTransitionDetector(zones)
    reconciler = PassageReconciler(policy)
    track_actor: dict[tuple[str, int], str] = {}
    detection_frames: Counter[str] = Counter()
    observation_frames: Counter[str] = Counter()
    all_observations: list[TrackObservation] = []
    all_evidence: list[MotionEvidence] = []

    frame_period_ms = 1000.0 / fps
    last_timestamp = 0.0
    stream_frames = detection_stream["frames"]
    for frame_index, frame_rows in enumerate(stream_frames):
        timestamp_ms = frame_index * frame_period_ms
        last_timestamp = timestamp_ms
        observations: list[TrackObservation] = []
        for role, camera in cameras.items():
            detections = np.asarray(frame_rows[role], dtype=np.float32)
            if len(detections):
                detection_frames[role] += 1
            tracked = trackers[role].update(detections)
            for row in tracked:
                track_id = int(row[4])
                if len(detections):
                    track_actor[(camera.slot_id, track_id)] = world.actor.actor_id
                bbox = tuple(int(round(float(value))) for value in row[:4])
                line = None if doorway_lines is None else doorway_lines[role]
                observations.append(
                    TrackObservation(
                        slot_id=camera.slot_id,
                        camera_role=role,
                        track_id=track_id,
                        timestamp_ms=timestamp_ms,
                        frame_index=frame_index,
                        bbox=bbox,
                        frame_size=(camera.width, camera.height),
                        doorway_position=doorway_position_from_image(
                            bbox,
                            (camera.width, camera.height),
                            line,
                        ),
                    )
                )
                observation_frames[role] += 1
        all_observations.extend(observations)
        evidences = transition.observe(
            observations,
            timestamp_ms=timestamp_ms,
            observed_slots=(camera.slot_id for camera in cameras.values()),
        )
        all_evidence.extend(evidences)
        reconciler.advance(timestamp_ms)
        reconciler.observe_many(evidences)

    flushed = transition.flush(last_timestamp + transition.missing_after_ms)
    all_evidence.extend(flushed)
    reconciler.observe_many(flushed)
    reconciler.advance(last_timestamp + policy.pending_ttl_ms + transition.missing_after_ms + 1.0)

    events: list[dict[str, Any]] = []
    for event in reconciler.events:
        if event.status != "confirmed":
            continue
        payload = _event_payload(event)
        actor_candidates: list[str] = []
        for endpoint in (event.source, event.arrival):
            if endpoint is None:
                continue
            actor_id = track_actor.get((endpoint.slot_id, endpoint.track_id))
            if actor_id is not None:
                actor_candidates.append(actor_id)
        payload["scorer_actor_id"] = (
            actor_candidates[0]
            if actor_candidates and all(item == actor_candidates[0] for item in actor_candidates)
            else None
        )
        events.append(payload)

    truth = truth_for_world(world)
    return {
        "world": dataclasses.asdict(world),
        "truth": [dataclasses.asdict(item) for item in truth],
        "events": events,
        "truth_stage_diagnostics": _truth_stage_diagnostics(
            truth,
            all_observations,
            all_evidence,
            zones,
        ),
        "observation_stream_digest": detection_stream["digest_sha256"],
        "observability": {
            role: {
                "mean_visible_fraction": detection_stream["visibility"][role]["mean_visible_fraction"],
                "visible_frames": detection_stream["visibility"][role]["visible_frames"],
                "eligible_detection_frames": detection_stream["visibility"][role][
                    "eligible_detection_frames"
                ],
                "stress_dropped_frames": detection_stream["visibility"][role]["stress_dropped_frames"],
                "detection_frames": detection_frames[role],
                "tracked_observation_frames": observation_frames[role],
            }
            for role in cameras
        },
    }


def _match_world(result: dict[str, Any], tolerance_ms: float = 1500.0) -> dict[str, Any]:
    truths = result["truth"]
    events = result["events"]
    matched_event_indices: set[int] = set()
    matches: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    for truth in truths:
        candidates = [
            (index, event)
            for index, event in enumerate(events)
            if index not in matched_event_indices
            and event["direction"] == truth["direction"]
            and event.get("scorer_actor_id") == truth["actor_id"]
            and abs(float(event["timestamp_ms"]) - float(truth["timestamp_ms"])) <= tolerance_ms
        ]
        if not candidates:
            misses.append(truth)
            continue
        index, event = min(
            candidates,
            key=lambda item: abs(float(item[1]["timestamp_ms"]) - float(truth["timestamp_ms"])),
        )
        matched_event_indices.add(index)
        matches.append({"truth": truth, "event": event})
    false_events = [event for index, event in enumerate(events) if index not in matched_event_indices]
    return {"matches": matches, "misses": misses, "false_events": false_events}


def _wilson_upper(successes: int, trials: int, z: float = 1.959963984540054) -> float | None:
    if trials <= 0:
        return None
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = p + z * z / (2.0 * trials)
    spread = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * trials)) / trials)
    return (center + spread) / denominator


def score_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    scored = []
    matched = 0
    expected = 0
    false_events = 0
    negative_worlds = 0
    false_negative_worlds = 0
    by_scenario: dict[str, Counter[str]] = defaultdict(Counter)
    by_direction: dict[str, Counter[str]] = defaultdict(Counter)
    for result in results:
        score = _match_world(result)
        scored.append({"world_id": result["world"]["world_id"], **score})
        scenario = result["world"]["actor"]["scenario"]
        truth_count = len(result["truth"])
        match_count = len(score["matches"])
        false_count = len(score["false_events"])
        expected += truth_count
        matched += match_count
        false_events += false_count
        by_scenario[scenario]["truth"] += truth_count
        by_scenario[scenario]["matched"] += match_count
        by_scenario[scenario]["false_events"] += false_count
        for truth in result["truth"]:
            by_direction[truth["direction"]]["truth"] += 1
        for match in score["matches"]:
            by_direction[match["truth"]["direction"]]["matched"] += 1
        for event in score["false_events"]:
            by_direction[event["direction"]]["false_events"] += 1
        if truth_count == 0:
            negative_worlds += 1
            if false_count:
                false_negative_worlds += 1

    precision = matched / max(1, matched + false_events)
    recall = matched / max(1, expected)
    return {
        "worlds": len(results),
        "expected_events": expected,
        "matched_events": matched,
        "false_events": false_events,
        "precision": precision,
        "recall": recall,
        "f1": (0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)),
        "negative_worlds": negative_worlds,
        "negative_worlds_with_false_event": false_negative_worlds,
        "negative_world_false_rate": (
            None if negative_worlds == 0 else false_negative_worlds / negative_worlds
        ),
        "negative_world_false_rate_wilson_upper95": _wilson_upper(
            false_negative_worlds, negative_worlds
        ),
        "by_scenario": {key: dict(value) for key, value in sorted(by_scenario.items())},
        "by_direction": {key: dict(value) for key, value in sorted(by_direction.items())},
        "world_scores": scored,
    }


def _zone_payload(zone: HandoffZone) -> dict[str, float]:
    return dataclasses.asdict(zone)


def run_benchmark(
    *,
    count: int,
    split: str,
    config_path: Path,
    tracker_path: Path,
    stress_profile: ObservationStressProfile | None = None,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    scene = Scene()
    cameras = installed_research_cameras()
    calibration = geometry_calibration(cameras, scene)
    worlds = generate_worlds(count, split=split)
    policy = passage_policy(config)
    tracker_args = _tracker_args(tracker_path)
    detection_streams = {
        world.world_id: generate_detection_stream(
            world,
            cameras=cameras,
            scene=scene,
            stress_profile=stress_profile,
        )
        for world in worlds
    }

    variants = {
        "production_image_zones": (production_zones(config), None),
        "geometry_zones": (calibration.zones, None),
        "geometry_zones_plus_line": (calibration.zones, calibration.doorway_lines),
    }
    variant_reports: dict[str, Any] = {}
    for name, (zones, lines) in variants.items():
        results = [
            run_world(
                world,
                cameras=cameras,
                scene=scene,
                zones=zones,
                doorway_lines=lines,
                policy=policy,
                tracker_args=tracker_args,
                detection_stream=detection_streams[world.world_id],
            )
            for world in worlds
        ]
        variant_reports[name] = {
            "score": score_results(results),
            "world_results": results,
        }

    return {
        "schema_version": 2,
        "purpose": "first physical solo passage harness reconstruction",
        "split": split,
        "world_count": count,
        "world_generation": {
            "base_seed": 20260906,
            "scenario_cycle": ["entry", "exit", "hall_passby", "hall_retreat", "inside_passby"],
            "fps": 30.0,
            "truth_key": ["world_id", "actor_id", "occurrence", "direction"],
        },
        "scene": dataclasses.asdict(scene),
        "cameras": {role: dataclasses.asdict(camera) for role, camera in cameras.items()},
        "geometry_calibration": {
            "zones": {role: _zone_payload(zone) for role, zone in calibration.zones.items()},
            "doorway_lines": calibration.doorway_lines,
            "doorway_line_fit_rmse": calibration.doorway_line_fit_rmse,
            "visible_samples": calibration.sample_count,
            "method": "physical doorway-side adult grid projected through mount-derived pinhole cameras; image line least-squares fit from projected bbox feet to physical doorway x; no passage labels",
        },
        "production_snapshot": {
            "zones": {role: _zone_payload(zone) for role, zone in production_zones(config).items()},
            "passage_policy": dataclasses.asdict(policy),
            "tracker": str(tracker_path),
        },
        "observation_stress": None if stress_profile is None else dataclasses.asdict(stress_profile),
        "observation_streams": {
            world_id: {
                "digest_sha256": stream["digest_sha256"],
                "visibility": stream["visibility"],
            }
            for world_id, stream in detection_streams.items()
        },
        "variants": variant_reports,
        "fidelity_limits": [
            (
                "Detector observations are ideal visible-body boxes, not YOLO outputs; this slice is not detector-equivalent certification."
                if stress_profile is None
                else "Detector rows are ideal visible-body boxes plus a fixed synthetic stress envelope, not a YOLO-calibrated sensor model; stress results are robustness evidence only."
            ),
            "Production SFSORT is used after the synthetic observation layer.",
            "Partition/doorway occlusion and camera clipping are modeled; inter-person occlusion is not present in solo worlds.",
            "Inside ELP horizontal FOV is unverified in current installed calibration; 88 degrees comes from the archived doorway model.",
            "Camera optical axes come from the checked-in current STEP-derived mount mesh; inside pinhole origin is an approximate lens-front center.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--split", default="smoke")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--tracker",
        type=Path,
        default=Path("pipeline/src/smartcampus/person/sfsort.yaml"),
    )
    parser.add_argument(
        "--observation-stress",
        choices=("ideal", "modest"),
        default="ideal",
        help="fixed robustness envelope; 'modest' is stress-only, not YOLO calibration",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stress_profile = None if args.observation_stress == "ideal" else modest_observation_stress()
    report = run_benchmark(
        count=args.count,
        split=args.split,
        config_path=args.config,
        tracker_path=args.tracker,
        stress_profile=stress_profile,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {
        name: payload["score"]
        for name, payload in report["variants"].items()
    }
    # Keep console output compact. Full actor-aware evidence remains in report.
    for payload in summary.values():
        payload.pop("world_scores", None)
    print(json.dumps({"calibration": report["geometry_calibration"], "scores": summary}, indent=2))


if __name__ == "__main__":
    main()

