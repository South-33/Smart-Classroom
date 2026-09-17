"""Synthetic bbox+pose observations for Passage training.

This module is intentionally separate from the frozen schema-3 training cache.
Historical passage receipts bind those files by hash. Training reuses the
same deterministic world physics and production SFSORT adapter, but adds the
pose evidence that the real runtime already produces.

Synthetic actor IDs are used only inside generation and in the returned label
rows. They are never copied into runtime observations.
"""

from __future__ import annotations

from dataclasses import dataclass
import dataclasses
import hashlib
import math
import random
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from smartcampus.person.sfsort_adapter import SFSORTTracker

from pipeline.validation.experiments.passage_research.crowded_harness import CrowdedWorld
from pipeline.validation.experiments.passage_research.physical_harness import (
    Actor,
    Camera,
    Scene,
    actor_state,
)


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

RUNTIME_OBSERVATION_KEYS = frozenset(
    {
        "slot_id",
        "camera_role",
        "local_track_id",
        "timestamp_ms",
        "frame_index",
        "bbox",
        "frame_size",
        "detection_confidence",
        "association",
        "pose_keypoints",
    }
)

# The installed cameras do not have a checked-in optical-axis pitch
# calibration. Do not silently train Passage on the old level-camera
# assumption. These are broad sensitivity envelopes, not fitted distributions.
CAMERA_PITCH_ENVELOPE_DEG = {
    "inside": (-20.0, 20.0),
    "outside": (-15.0, 15.0),
}


@dataclass(frozen=True, slots=True)
class SyntheticPoseProfile:
    """Small explicit pose-noise envelope for Passage development.

    These defaults are deliberately conservative and are not claimed to be a
    fitted distribution of the installed cameras. Real recordings should
    replace these values once enough pose telemetry is available.
    """

    name: str = "articulated_coco_pose_v1"
    full_dropout_probability: float = 0.012
    full_dropout_burst_min_frames: int = 1
    full_dropout_burst_max_frames: int = 3
    base_joint_dropout_probability: float = 0.025
    small_person_dropout_weight: float = 0.12
    overlap_dropout_weight: float = 0.35
    face_dropout_multiplier: float = 1.35
    coordinate_jitter_bbox_fraction: float = 0.007
    confidence_jitter: float = 0.08
    overlap_confidence_penalty: float = 0.45

    def __post_init__(self) -> None:
        probabilities = (
            self.full_dropout_probability,
            self.base_joint_dropout_probability,
            self.small_person_dropout_weight,
            self.overlap_dropout_weight,
        )
        if any(not 0.0 <= value <= 1.0 for value in probabilities):
            raise ValueError("synthetic pose probabilities must be within [0, 1]")
        if self.full_dropout_burst_min_frames < 1:
            raise ValueError("full pose dropout burst minimum must be positive")
        if self.full_dropout_burst_max_frames < self.full_dropout_burst_min_frames:
            raise ValueError("full pose dropout burst maximum must be >= minimum")
        if self.coordinate_jitter_bbox_fraction < 0.0:
            raise ValueError("pose coordinate jitter must be non-negative")


@dataclass(frozen=True, slots=True)
class SyntheticCadenceProfile:
    """Bounded gaps in camera updates processed by the normal stack.

    Frames are skipped before pose and SFSORT so one stressor exercises tracker
    continuity and PassageNet timing together. The next processed observation
    keeps its real source timestamp; no fake frame, box, or identity is added.
    The envelope is a robustness stress, not a fitted camera law.
    """

    name: str = "irregular_inference_cadence_v1"
    gap_start_probability: float = 0.025
    gap_min_ms: float = 120.0
    gap_max_ms: float = 700.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.gap_start_probability <= 1.0:
            raise ValueError("cadence gap probability must be within [0, 1]")
        if self.gap_min_ms < 0.0:
            raise ValueError("cadence gap minimum must be non-negative")
        if self.gap_max_ms < self.gap_min_ms:
            raise ValueError("cadence gap maximum must be >= minimum")


@dataclass(slots=True)
class _PoseState:
    rng: random.Random
    full_dropout_remaining: int = 0


def _derived_seed(base_seed: int, salt: str) -> int:
    digest = hashlib.sha256(f"{int(base_seed)}:{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _normalize_xy(vector: Sequence[float]) -> tuple[float, float]:
    x, y = float(vector[0]), float(vector[1])
    norm = math.hypot(x, y)
    if norm <= 1e-9:
        return (0.0, 1.0)
    return (x / norm, y / norm)


def _with_pitch(camera: Camera, pitch_deg: float) -> Camera:
    """Return one camera with the same yaw but an explicit optical-axis pitch."""

    x, y, _z = camera.forward
    horizontal_x, horizontal_y = _normalize_xy((x, y))
    radians = math.radians(float(pitch_deg))
    horizontal_scale = math.cos(radians)
    return dataclasses.replace(
        camera,
        forward=(
            horizontal_x * horizontal_scale,
            horizontal_y * horizontal_scale,
            math.sin(radians),
        ),
        hfov_source=(
            f"{camera.hfov_source}; Passage pitch sensitivity {pitch_deg:+.2f} deg "
            "because installed optical-axis pitch is uncalibrated"
        ),
    )


def camera_pitch_variants(
    cameras: Mapping[str, Camera],
    *,
    world_seed: int,
) -> dict[str, Camera]:
    """Add deterministic pitch uncertainty without changing frozen camera helpers."""

    output: dict[str, Camera] = {}
    for role, camera in cameras.items():
        low, high = CAMERA_PITCH_ENVELOPE_DEG[str(role)]
        # Preserve the seed namespace so reorganizing code cannot change worlds.
        rng = random.Random(_derived_seed(world_seed, f"successor-camera-pitch:{role}"))
        output[str(role)] = _with_pitch(camera, rng.uniform(low, high))
    return output


def _actor_keypoints_world(
    actor: Actor,
    *,
    timestamp_ms: float,
) -> tuple[tuple[float, float, float], ...] | None:
    state = actor_state(actor, timestamp_ms)
    if state is None:
        return None
    center, heading = state
    forward = _normalize_xy(heading)
    lateral = (-forward[1], forward[0])
    cx, cy = float(center[0]), float(center[1])
    height = float(actor.height)
    gait = math.sin(timestamp_ms / 430.0 * math.tau) * 0.16

    def offset(
        *,
        lateral_m: float = 0.0,
        forward_m: float = 0.0,
        z_fraction: float,
    ) -> tuple[float, float, float]:
        return (
            cx + lateral[0] * lateral_m + forward[0] * forward_m,
            cy + lateral[1] * lateral_m + forward[1] * forward_m,
            height * z_fraction,
        )

    # COCO ordering. Left/right are actor-relative, not image-relative.
    nose = offset(forward_m=0.075, z_fraction=0.935)
    left_eye = offset(lateral_m=0.034, forward_m=0.045, z_fraction=0.955)
    right_eye = offset(lateral_m=-0.034, forward_m=0.045, z_fraction=0.955)
    left_ear = offset(lateral_m=0.078, z_fraction=0.935)
    right_ear = offset(lateral_m=-0.078, z_fraction=0.935)

    joints: list[tuple[float, float, float]] = [
        nose,
        left_eye,
        right_eye,
        left_ear,
        right_ear,
    ]
    for side in (1.0, -1.0):
        shoulder = offset(lateral_m=0.205 * side, z_fraction=0.80)
        elbow = (
            shoulder[0] - forward[0] * gait * 0.75 * side,
            shoulder[1] - forward[1] * gait * 0.75 * side,
            height * 0.63,
        )
        wrist = (
            shoulder[0] - forward[0] * gait * 1.10 * side,
            shoulder[1] - forward[1] * gait * 1.10 * side,
            height * 0.49,
        )
        hip = offset(lateral_m=0.105 * side, z_fraction=0.51)
        knee = (
            hip[0] + forward[0] * gait * side,
            hip[1] + forward[1] * gait * side,
            height * 0.285,
        )
        ankle = (
            hip[0] + forward[0] * gait * 1.35 * side,
            hip[1] + forward[1] * gait * 1.35 * side,
            height * 0.045,
        )
        joints.extend((shoulder, elbow, wrist, hip, knee, ankle))

    # The loop creates left shoulder/elbow/wrist/hip/knee/ankle followed by the
    # right side. Reorder to standard COCO interleaving.
    left = joints[5:11]
    right = joints[11:17]
    return tuple(
        joints[:5]
        + [
            left[0],
            right[0],
            left[1],
            right[1],
            left[2],
            right[2],
            left[3],
            right[3],
            left[4],
            right[4],
            left[5],
            right[5],
        ]
    )


def _blocked_by_partition(camera: Camera, point: Sequence[float], scene: Scene) -> bool:
    camera_y = float(camera.origin[1])
    point_y = float(point[1])
    if (camera_y - scene.partition_y) * (point_y - scene.partition_y) >= 0.0:
        return False
    denominator = point_y - camera_y
    if abs(denominator) <= 1e-12:
        return False
    fraction = (scene.partition_y - camera_y) / denominator
    if not 0.0 < fraction < 1.0:
        return False
    x = camera.origin[0] + (float(point[0]) - camera.origin[0]) * fraction
    z = camera.origin[2] + (float(point[2]) - camera.origin[2]) * fraction
    return not (
        scene.doorway_min_x <= x <= scene.doorway_max_x
        and 0.0 <= z <= scene.doorway_height
    )


class SyntheticPoseObserver:
    """Project articulated actors into noisy production-shaped COCO keypoints."""

    def __init__(
        self,
        world: CrowdedWorld,
        *,
        cameras: Mapping[str, Camera],
        scene: Scene | None = None,
        profile: SyntheticPoseProfile | None = None,
    ) -> None:
        self.world = world
        self.cameras = cameras
        self.scene = Scene() if scene is None else scene
        self.profile = SyntheticPoseProfile() if profile is None else profile
        self.actors = {actor.actor_id: actor for actor in world.actors}
        self._states: dict[tuple[str, str], _PoseState] = {}

    def _state(self, role: str, actor_id: str) -> _PoseState:
        key = (str(role), str(actor_id))
        state = self._states.get(key)
        if state is None:
            state = _PoseState(
                rng=random.Random(
                    _derived_seed(self.world.seed, f"pose:{role}:{actor_id}")
                )
            )
            self._states[key] = state
        return state

    def observe(
        self,
        *,
        role: str,
        actor_id: str,
        timestamp_ms: float,
        bbox: Sequence[float],
        overlap_fraction: float = 0.0,
    ) -> list[list[float]]:
        camera = self.cameras[str(role)]
        actor = self.actors.get(str(actor_id))
        if actor is None:
            raise KeyError(f"unknown synthetic actor: {actor_id}")
        world_points = _actor_keypoints_world(actor, timestamp_ms=float(timestamp_ms))
        if world_points is None:
            return [[0.0, 0.0, 0.0] for _ in COCO_KEYPOINT_NAMES]

        state = self._state(str(role), str(actor_id))
        if state.full_dropout_remaining > 0:
            state.full_dropout_remaining -= 1
            return [[0.0, 0.0, 0.0] for _ in COCO_KEYPOINT_NAMES]
        if state.rng.random() < self.profile.full_dropout_probability:
            burst = state.rng.randint(
                self.profile.full_dropout_burst_min_frames,
                self.profile.full_dropout_burst_max_frames,
            )
            state.full_dropout_remaining = max(0, burst - 1)
            return [[0.0, 0.0, 0.0] for _ in COCO_KEYPOINT_NAMES]

        x1, y1, x2, y2 = (float(value) for value in bbox[:4])
        bbox_width = max(1.0, x2 - x1)
        bbox_height = max(1.0, y2 - y1)
        size_score = max(0.0, min(1.0, bbox_height / (camera.height * 0.40)))
        overlap = max(0.0, min(1.0, float(overlap_fraction)))
        base_confidence = 0.46 + 0.50 * math.sqrt(size_score)
        base_confidence -= overlap * self.profile.overlap_confidence_penalty
        base_dropout = (
            self.profile.base_joint_dropout_probability
            + (1.0 - size_score) * self.profile.small_person_dropout_weight
            + overlap * self.profile.overlap_dropout_weight
        )
        jitter_x = bbox_width * self.profile.coordinate_jitter_bbox_fraction
        jitter_y = bbox_height * self.profile.coordinate_jitter_bbox_fraction

        output: list[list[float]] = []
        for index, point in enumerate(world_points):
            if _blocked_by_partition(camera, point, self.scene):
                output.append([0.0, 0.0, 0.0])
                continue
            projected = camera.project(point)
            if projected is None:
                output.append([0.0, 0.0, 0.0])
                continue
            u, v, _depth = projected
            if not (0.0 <= u < camera.width and 0.0 <= v < camera.height):
                output.append([0.0, 0.0, 0.0])
                continue

            dropout = base_dropout
            if index <= 4:
                dropout *= self.profile.face_dropout_multiplier
            if state.rng.random() < min(0.95, dropout):
                output.append([0.0, 0.0, 0.0])
                continue

            confidence = base_confidence + state.rng.gauss(0.0, self.profile.confidence_jitter)
            confidence = max(0.05, min(1.0, confidence))
            output.append(
                [
                    float(u + state.rng.gauss(0.0, jitter_x)),
                    float(v + state.rng.gauss(0.0, jitter_y)),
                    float(confidence),
                ]
            )
        return output


def _association_payload(state: Any | None) -> dict[str, Any]:
    if state is None:
        return {"stage": None, "cost": None, "margin": None, "reciprocal": None}
    cost = getattr(state, "association_cost", None)
    margin = getattr(state, "association_margin", None)
    reciprocal = getattr(state, "association_reciprocal", None)
    return {
        "stage": getattr(state, "association_stage", None),
        "cost": None if cost is None else float(cost),
        "margin": None if margin is None else float(margin),
        "reciprocal": None if reciprocal is None else bool(reciprocal),
    }


def runtime_track_observations(
    world: CrowdedWorld,
    detection_stream: Mapping[str, Any],
    *,
    cameras: Mapping[str, Camera],
    tracker_args: SimpleNamespace,
    scene: Scene | None = None,
    pose_profile: SyntheticPoseProfile | None = None,
    cadence_profile: SyntheticCadenceProfile | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run production SFSORT and return separate runtime and labels ledgers.

    Pose is generated per detector row, then attached to the SFSORT output by
    SFSORT's matched detector-row index. This mirrors the runtime ownership
    boundary: tracking decides which observation exists; pose only decorates it.
    """

    fps = float(detection_stream["fps"])
    frame_period_ms = 1000.0 / fps
    trackers = {
        role: SFSORTTracker(args=tracker_args, frame_rate=round(fps))
        for role in cameras
    }
    pose_observer = SyntheticPoseObserver(
        world,
        cameras=cameras,
        scene=scene,
        profile=pose_profile,
    )
    observations: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    cadence = SyntheticCadenceProfile() if cadence_profile is None else cadence_profile
    cadence_rng = {
        role: random.Random(_derived_seed(world.seed, f"inference-cadence:{role}"))
        for role in cameras
    }
    gap_until_ms = {role: float("-inf") for role in cameras}
    seen_roles: set[str] = set()
    last_frame_index = max(0, len(detection_stream["frames"]) - 1)

    for frame_index, frame_payload in enumerate(detection_stream["frames"]):
        nominal_timestamp_ms = frame_index * frame_period_ms
        for role, camera in cameras.items():
            payload = frame_payload[role]
            timestamp_ms = float(payload.get("source_timestamp_ms", nominal_timestamp_ms))
            first_for_role = str(role) not in seen_roles
            last_for_role = frame_index == last_frame_index
            if (
                not first_for_role
                and not last_for_role
                and timestamp_ms < gap_until_ms[role]
            ):
                continue
            seen_roles.add(str(role))
            detections = np.asarray(payload["rows"], dtype=np.float32)
            actor_ids = [str(value) for value in payload["actors"]]
            if len(actor_ids) != len(detections):
                raise RuntimeError("synthetic actor rows must align with detector rows")
            overlaps = payload.get("appearance_overlap") or [
                {"fraction": 0.0} for _ in actor_ids
            ]
            if len(overlaps) != len(detections):
                raise RuntimeError("synthetic overlap metadata must align with detector rows")
            detector_poses = [
                pose_observer.observe(
                    role=str(role),
                    actor_id=actor_id,
                    timestamp_ms=timestamp_ms,
                    bbox=detections[index, :4],
                    overlap_fraction=float(overlaps[index].get("fraction", 0.0)),
                )
                for index, actor_id in enumerate(actor_ids)
            ]

            tracked = trackers[role].update(detections)
            tracker_state_by_id = {
                int(state.track_id): state for state in trackers[role].tracked_stracks
            }
            for row in tracked:
                detection_index = int(row[7])
                if not 0 <= detection_index < len(detections):
                    raise RuntimeError(
                        "SFSORT output detector index cannot be resolved to the synthetic observation"
                    )
                local_track_id = int(row[4])
                confidence = float(row[5])
                observation = {
                    "slot_id": str(camera.slot_id),
                    "camera_role": str(role),
                    "local_track_id": local_track_id,
                    "timestamp_ms": timestamp_ms,
                    "frame_index": int(frame_index),
                    "bbox": [int(round(float(value))) for value in row[:4]],
                    "frame_size": [int(camera.width), int(camera.height)],
                    "detection_confidence": confidence,
                    "association": _association_payload(
                        tracker_state_by_id.get(local_track_id)
                    ),
                    "pose_keypoints": detector_poses[detection_index],
                }
                if frozenset(observation) != RUNTIME_OBSERVATION_KEYS:
                    raise RuntimeError("Passage runtime observation schema changed unexpectedly")
                observations.append(observation)
                labels.append(
                    {
                        "slot_id": str(camera.slot_id),
                        "camera_role": str(role),
                        "local_track_id": local_track_id,
                        "timestamp_ms": timestamp_ms,
                        "frame_index": int(frame_index),
                        "actor_id": actor_ids[detection_index],
                    }
                )
            if (
                not last_for_role
                and cadence.gap_start_probability > 0.0
                and cadence_rng[role].random() < cadence.gap_start_probability
            ):
                gap_until_ms[role] = timestamp_ms + cadence_rng[role].uniform(
                    cadence.gap_min_ms,
                    cadence.gap_max_ms,
                )
    return observations, labels


def assert_runtime_boundary(observations: Sequence[Mapping[str, Any]]) -> None:
    """Fail closed if synthetic identity/truth leaks into Passage inputs."""

    forbidden = {
        "actor_id",
        "synthetic_actor_id",
        "scorer_actor_id",
        "truth",
        "scenario",
        "direction",
        "transfer",
        "occurrence",
        "world_seed",
    }
    for observation in observations:
        overlap = forbidden.intersection(observation)
        if overlap:
            raise RuntimeError(f"synthetic label leaked into runtime observation: {sorted(overlap)}")
        if frozenset(observation) != RUNTIME_OBSERVATION_KEYS:
            raise RuntimeError("unexpected Passage runtime observation keys")
        pose = observation["pose_keypoints"]
        if not isinstance(pose, list) or len(pose) != len(COCO_KEYPOINT_NAMES):
            raise RuntimeError("runtime pose must contain exactly 17 COCO keypoints")
        for point in pose:
            if not isinstance(point, list) or len(point) != 3:
                raise RuntimeError("runtime pose keypoints must be [x, y, confidence]")
            confidence = float(point[2])
            if not 0.0 <= confidence <= 1.0:
                raise RuntimeError("runtime pose confidence must be within [0, 1]")
