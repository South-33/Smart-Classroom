"""Synthetic bbox+pose observations for active Passage model development.

The generator is mutable. Historical experiment artifacts remain reproducible at
their old paths, but they do not constrain improvements here. Boxes and pose are
derived from one articulated world and then passed through the production-shaped
tracking/matching path.

Synthetic actor IDs are used only inside generation and in the returned label
rows. They are never copied into runtime observations.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import dataclasses
import hashlib
import math
import random
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from ultralytics.engine.results import Boxes
from ultralytics.trackers.track_tracker import TRACKTRACK, TTSTrack
from pipeline.pose.yolo_pose_frame import PoseFrameDetections, match_pose_to_tracks

from pipeline.passage.training.worlds import (
    Actor,
    Camera,
    CrowdedWorld,
    ObservationStressProfile,
    Scene,
    _StressState,
    actor_state,
    ideal_detection,
    stressed_detection,
)
from pipeline.passage.training.geometry import (
    camera_geometry_variant,
    project_visible_body,
    point_visible_to_camera,
)
from pipeline.passage.training.motion import (
    COCO_KEYPOINT_NAMES,
    MotionStyle,
    articulated_actor_frame,
    style_for_actor,
)
from pipeline.passage.training.runtime_tape import (
    CameraSample,
    RUNTIME_OBSERVATION_KEYS,
    RuntimeTape,
    TrackBoundary,
)


COCO_LEFT_RIGHT_PAIRS = (
    (1, 2),
    (3, 4),
    (5, 6),
    (7, 8),
    (9, 10),
    (11, 12),
    (13, 14),
    (15, 16),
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
    """YOLO-style visible/hidden joint envelope, not fitted pose accuracy.

    Reviewed YOLO observations have confident visible upper-body joints and
    uncertain clipped/hidden joints. Keep all 17 estimates; matching and whole
    candidate dropout determine availability. Coordinates remain procedural.
    """

    name: str = "yolo_visibility_semantics_v4"
    full_dropout_probability: float = 0.012
    full_dropout_burst_min_frames: int = 1
    full_dropout_burst_max_frames: int = 3
    base_joint_dropout_probability: float = 0.0
    small_person_dropout_weight: float = 0.0
    overlap_dropout_weight: float = 0.0
    face_dropout_multiplier: float = 1.0
    unprojectable_joint_confidence: float = 0.001
    # Sidecars show pose availability/confidence but provide no external joint
    # ground truth, so ordinary replay must not invent coordinate-error rates.
    # Non-zero coordinate/candidate-box jitter belongs in explicit stress tests.
    coordinate_jitter_bbox_fraction: float = 0.0
    confidence_base: float = 0.76
    confidence_size_gain: float = 0.16
    track_confidence_jitter: float = 0.12
    confidence_jitter: float = 0.14
    overlap_confidence_penalty: float = 0.18
    candidate_box_jitter_fraction: float = 0.0
    # Semantic corruption rates are likewise not identifiable from post-TrackTrack
    # sidecars. Keep them disabled ordinarily and force them in named stresses.
    left_right_swap_probability: float = 0.0
    confidently_wrong_joint_probability: float = 0.0
    candidate_keypoint_permutation_probability: float = 0.0
    image_bounded_joint_confidence: bool = True

    def __post_init__(self) -> None:
        probabilities = (
            self.full_dropout_probability,
            self.base_joint_dropout_probability,
            self.small_person_dropout_weight,
            self.overlap_dropout_weight,
            self.left_right_swap_probability,
            self.confidently_wrong_joint_probability,
            self.candidate_keypoint_permutation_probability,
        )
        if any(not 0.0 <= value <= 1.0 for value in probabilities):
            raise ValueError("synthetic pose probabilities must be within [0, 1]")
        if self.full_dropout_burst_min_frames < 1:
            raise ValueError("full pose dropout burst minimum must be positive")
        if self.full_dropout_burst_max_frames < self.full_dropout_burst_min_frames:
            raise ValueError("full pose dropout burst maximum must be >= minimum")
        if self.coordinate_jitter_bbox_fraction < 0.0:
            raise ValueError("pose coordinate jitter must be non-negative")
        if not 0.0 <= self.confidence_base <= 1.0:
            raise ValueError("pose confidence base must be within [0, 1]")
        if not 0.0 <= self.confidence_size_gain <= 1.0:
            raise ValueError("pose confidence size gain must be within [0, 1]")
        if self.track_confidence_jitter < 0.0:
            raise ValueError("track pose confidence jitter must be non-negative")
        if self.confidence_jitter < 0.0:
            raise ValueError("pose confidence jitter must be non-negative")
        if self.candidate_box_jitter_fraction < 0.0:
            raise ValueError("pose candidate box jitter must be non-negative")
        if not 0.0 < self.unprojectable_joint_confidence <= 1.0:
            raise ValueError("unprojectable joint confidence must be within (0, 1]")


@dataclass(frozen=True, slots=True)
class SyntheticCadenceProfile:
    """Bounded gaps in camera updates processed by the normal stack.

    Frames are skipped before pose and TrackTrack so one stressor exercises tracker
    continuity and PassageNet timing together. The next processed observation
    keeps its real source timestamp; no fake frame, box, or identity is added.
    The envelope is a robustness stress, not a fitted camera law.
    """

    name: str = "recorded_base_cadence_v1"
    gap_start_probability: float = 0.0
    gap_min_ms: float = 0.0
    gap_max_ms: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.gap_start_probability <= 1.0:
            raise ValueError("cadence gap probability must be within [0, 1]")
        if self.gap_min_ms < 0.0:
            raise ValueError("cadence gap minimum must be non-negative")
        if self.gap_max_ms < self.gap_min_ms:
            raise ValueError("cadence gap maximum must be >= minimum")


@dataclass(frozen=True, slots=True)
class SyntheticVisibilityProfile:
    """Optional world-space camera blind regions for reconstructed failures.

    The default profile changes nothing. Bounds are synthetic observation
    geometry, not runtime rules or claims of calibrated wall coordinates.
    """

    name: str = "no_additional_visibility_gate_v1"
    inside_min_center_y_m: float | None = None
    inside_max_center_y_m: float | None = None
    outside_min_center_y_m: float | None = None
    outside_max_center_y_m: float | None = None
    forced_actor_blackout_progress: tuple[
        tuple[str, str, float, float], ...
    ] = ()
    forced_actor_box_crop_progress: tuple[
        tuple[str, str, float, float, float, float, float, float], ...
    ] = ()

    def __post_init__(self) -> None:
        for role in ("inside", "outside"):
            lower = getattr(self, f"{role}_min_center_y_m")
            upper = getattr(self, f"{role}_max_center_y_m")
            for value in (lower, upper):
                if value is not None and not math.isfinite(float(value)):
                    raise ValueError("synthetic visibility bounds must be finite")
            if lower is not None and upper is not None and float(lower) > float(upper):
                raise ValueError("synthetic visibility minimum must be <= maximum")
        for raw in self.forced_actor_blackout_progress:
            if len(raw) != 4:
                raise ValueError(
                    "forced actor blackout rows must be (role, actor_id, start_progress, end_progress)"
                )
            role, actor_id, start, end = raw
            if str(role) not in {"inside", "outside"}:
                raise ValueError(f"unsupported synthetic blackout role: {role!r}")
            if not str(actor_id):
                raise ValueError("synthetic blackout actor id must not be empty")
            if not all(math.isfinite(float(value)) for value in (start, end)):
                raise ValueError("synthetic blackout progress must be finite")
            if not 0.0 <= float(start) < float(end) <= 1.0:
                raise ValueError("synthetic blackout progress must satisfy 0 <= start < end <= 1")
        for raw in self.forced_actor_box_crop_progress:
            if len(raw) != 8:
                raise ValueError(
                    "forced actor box crop rows must be "
                    "(role, actor_id, start_progress, end_progress, "
                    "left, top, right, bottom)"
                )
            role, actor_id, start, end, left, top, right, bottom = raw
            if str(role) not in {"inside", "outside"}:
                raise ValueError(f"unsupported synthetic box crop role: {role!r}")
            if not str(actor_id):
                raise ValueError("synthetic box crop actor id must not be empty")
            if not all(
                math.isfinite(float(value))
                for value in (start, end, left, top, right, bottom)
            ):
                raise ValueError("synthetic box crop values must be finite")
            if not 0.0 <= float(start) < float(end) <= 1.0:
                raise ValueError(
                    "synthetic box crop progress must satisfy 0 <= start < end <= 1"
                )
            crop = tuple(float(value) for value in (left, top, right, bottom))
            if any(value < 0.0 or value >= 0.95 for value in crop):
                raise ValueError("synthetic box crop fractions must be within [0, 0.95)")
            if crop[0] + crop[2] >= 0.95 or crop[1] + crop[3] >= 0.95:
                raise ValueError("synthetic box crop must retain positive box extent")

    def allows(
        self,
        role: str,
        center_y_m: float,
        *,
        actor_id: str | None = None,
        actor_progress: float | None = None,
    ) -> bool:
        if role not in {"inside", "outside"}:
            raise ValueError(f"unsupported synthetic camera role: {role!r}")
        lower = getattr(self, f"{role}_min_center_y_m")
        upper = getattr(self, f"{role}_max_center_y_m")
        if (
            (lower is not None and float(center_y_m) < float(lower))
            or (upper is not None and float(center_y_m) > float(upper))
        ):
            return False
        if actor_id is None or actor_progress is None:
            return True
        for blackout_role, blackout_actor, start, end in self.forced_actor_blackout_progress:
            if (
                str(blackout_role) == str(role)
                and str(blackout_actor) == str(actor_id)
                and float(start) <= float(actor_progress) <= float(end)
            ):
                return False
        return True

    def crop_bbox(
        self,
        role: str,
        bbox: tuple[float, float, float, float],
        *,
        actor_id: str | None = None,
        actor_progress: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Apply one explicit synthetic partial-box window, if configured."""

        if role not in {"inside", "outside"}:
            raise ValueError(f"unsupported synthetic camera role: {role!r}")
        if actor_id is None or actor_progress is None:
            return bbox
        for (
            crop_role,
            crop_actor,
            start,
            end,
            left,
            top,
            right,
            bottom,
        ) in self.forced_actor_box_crop_progress:
            if (
                str(crop_role) != str(role)
                or str(crop_actor) != str(actor_id)
                or not float(start) <= float(actor_progress) <= float(end)
            ):
                continue
            x1, y1, x2, y2 = (float(value) for value in bbox)
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            return (
                x1 + float(left) * width,
                y1 + float(top) * height,
                x2 - float(right) * width,
                y2 - float(bottom) * height,
            )
        return bbox


def _actor_progress(actor: Actor, timestamp_ms: float) -> float:
    duration_ms = max(1e-6, float(actor.end_ms) - float(actor.start_ms))
    return max(
        0.0,
        min(1.0, (float(timestamp_ms) - float(actor.start_ms)) / duration_ms),
    )


@dataclass(frozen=True, slots=True)
class SyntheticDetectorArtifactProfile:
    """Small detector-output artifacts applied before production TrackTrack."""

    name: str = "forced_detector_artifacts_v1"
    duplicate_probability: float = 0.0
    merge_probability: float = 0.0
    duplicate_jitter_fraction: float = 0.012
    merge_min_iou: float = 0.08
    merge_burst_min_frames: int = 1
    merge_burst_max_frames: int = 1

    def __post_init__(self) -> None:
        if not 0.0 <= self.duplicate_probability <= 1.0:
            raise ValueError("duplicate probability must be within [0, 1]")
        if not 0.0 <= self.merge_probability <= 1.0:
            raise ValueError("merge probability must be within [0, 1]")
        if self.duplicate_jitter_fraction < 0.0:
            raise ValueError("duplicate jitter must be non-negative")
        if not 0.0 <= self.merge_min_iou <= 1.0:
            raise ValueError("merge minimum IoU must be within [0, 1]")
        if self.merge_burst_min_frames < 1:
            raise ValueError("merge burst minimum must be positive")
        if self.merge_burst_max_frames < self.merge_burst_min_frames:
            raise ValueError("merge burst maximum must be >= minimum")


@dataclass(slots=True)
class _DetectorArtifactState:
    rng: random.Random
    merge_remaining: int = 0
    merge_sources: tuple[str, str] | None = None


@dataclass(slots=True)
class _PoseState:
    rng: random.Random
    full_dropout_remaining: int = 0
    confidence_bias: float = 0.0


def _derived_seed(base_seed: int, salt: str) -> int:
    digest = hashlib.sha256(f"{int(base_seed)}:{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _normalize_xy(vector: Sequence[float]) -> tuple[float, float]:
    x, y = float(vector[0]), float(vector[1])
    norm = math.hypot(x, y)
    if norm <= 1e-9:
        return (0.0, 1.0)
    return (x / norm, y / norm)


def _box_iou(left: Sequence[float], right: Sequence[float]) -> float:
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, float(left[2]) - float(left[0])) * max(0.0, float(left[3]) - float(left[1]))
    right_area = max(0.0, float(right[2]) - float(right[0])) * max(0.0, float(right[3]) - float(right[1]))
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _detector_artifacts(
    detections: np.ndarray,
    actor_ids: Sequence[str],
    overlaps: Sequence[Mapping[str, Any]],
    *,
    world_seed: int,
    role: str,
    frame_index: int,
    camera: Camera,
    profile: SyntheticDetectorArtifactProfile,
    state: _DetectorArtifactState | None = None,
) -> tuple[np.ndarray, list[str], list[dict[str, Any]], list[tuple[str, ...]]]:
    rows = [np.asarray(row, dtype=np.float32).copy() for row in detections]
    actors = [str(value) for value in actor_ids]
    overlap_rows = [dict(value) for value in overlaps]
    sources: list[tuple[str, ...]] = [(actor_id,) for actor_id in actors]
    rng = (
        state.rng
        if state is not None
        else random.Random(_derived_seed(world_seed, f"detector-artifacts:{role}:{frame_index}"))
    )

    if len(rows) >= 2 and profile.merge_probability > 0.0:
        candidate_pairs = [
            (i, j)
            for i in range(len(rows))
            for j in range(i + 1, len(rows))
            if _box_iou(rows[i][:4], rows[j][:4]) >= profile.merge_min_iou
        ]
        selected_pair: tuple[int, int] | None = None
        if state is not None and state.merge_remaining > 0 and state.merge_sources is not None:
            expected = frozenset(state.merge_sources)
            selected_pair = next(
                (
                    pair
                    for pair in candidate_pairs
                    if frozenset((actors[pair[0]], actors[pair[1]])) == expected
                ),
                None,
            )
            if selected_pair is None:
                state.merge_remaining = 0
                state.merge_sources = None
            else:
                state.merge_remaining -= 1
                if state.merge_remaining == 0:
                    state.merge_sources = None
        if selected_pair is None and candidate_pairs and rng.random() < profile.merge_probability:
            selected_pair = rng.choice(candidate_pairs)
            if state is not None and profile.merge_burst_max_frames > 1:
                burst_frames = rng.randint(
                    profile.merge_burst_min_frames,
                    profile.merge_burst_max_frames,
                )
                state.merge_remaining = burst_frames - 1
                state.merge_sources = (
                    actors[selected_pair[0]],
                    actors[selected_pair[1]],
                )
        if selected_pair is not None:
            left, right = selected_pair
            first, second = rows[left], rows[right]
            left_actor = actors[left]
            right_actor = actors[right]
            merged_sources = tuple(dict.fromkeys((left_actor, right_actor)))
            merged = first.copy()
            merged[0] = min(float(first[0]), float(second[0]))
            merged[1] = min(float(first[1]), float(second[1]))
            merged[2] = max(float(first[2]), float(second[2]))
            merged[3] = max(float(first[3]), float(second[3]))
            merged[4] = max(0.05, min(float(first[4]), float(second[4])) * 0.92)
            keep = [index for index in range(len(rows)) if index not in {left, right}]
            rows = [rows[index] for index in keep] + [merged]
            actors = [actors[index] for index in keep] + [left_actor]
            overlap_rows = [overlap_rows[index] for index in keep] + [
                {"occluder_actor_id": None, "fraction": 1.0}
            ]
            sources = [sources[index] for index in keep] + [merged_sources]

    for index in list(range(len(rows))):
        if profile.duplicate_probability <= 0.0 or rng.random() >= profile.duplicate_probability:
            continue
        row = rows[index].copy()
        width = max(1.0, float(row[2]) - float(row[0]))
        height = max(1.0, float(row[3]) - float(row[1]))
        dx = rng.gauss(0.0, profile.duplicate_jitter_fraction * width)
        dy = rng.gauss(0.0, profile.duplicate_jitter_fraction * height)
        row[0] = max(0.0, float(row[0]) + dx)
        row[1] = max(0.0, float(row[1]) + dy)
        row[2] = min(float(camera.width), float(row[2]) + dx)
        row[3] = min(float(camera.height), float(row[3]) + dy)
        row[4] = max(0.05, float(row[4]) * 0.88)
        rows.append(row)
        actors.append(actors[index])
        overlap_rows.append(dict(overlap_rows[index]))
        sources.append(tuple(sources[index]))

    array = np.asarray(rows, dtype=np.float32)
    if array.size == 0:
        array = np.empty((0, 6), dtype=np.float32)
    return array.reshape(-1, 6), actors, overlap_rows, sources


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
    """Draw deterministic absolute pitch sensitivity without changing camera yaw."""

    output: dict[str, Camera] = {}
    for role, camera in cameras.items():
        low, high = CAMERA_PITCH_ENVELOPE_DEG[str(role)]
        # Preserve the seed namespace so reorganizing code cannot change worlds.
        rng = random.Random(_derived_seed(world_seed, f"successor-camera-pitch:{role}"))
        output[str(role)] = _with_pitch(camera, rng.uniform(low, high))
    return output


def camera_domain_variants(
    cameras: Mapping[str, Camera],
    values: Mapping[str, float],
    *,
    world_seed: int | None = None,
    scene: Scene | None = None,
) -> dict[str, Camera]:
    """Vary one shared mount, then apply explicit family optical overrides.

    The ordinary population uses modest uncertainty around the reported mount,
    sampled independently of actors/labels. Explicit family fields replace the
    corresponding default optical draw, so yaw uncertainty is not added twice.
    Omitting world_seed retains an exact, deterministic diagnostic transform.
    """

    output = dict(cameras)
    randomize_geometry = bool(float(values.get("randomize_geometry", 1.0)))
    if world_seed is not None and randomize_geometry:
        rng = random.Random(_derived_seed(world_seed, "passage-camera-mount:v1"))
        shift_x, shift_y = rng.uniform(-0.02, 0.02), rng.uniform(-0.005, 0.005)
        shift_z, spacing_scale = rng.uniform(-0.08, 0.08), rng.uniform(0.8, 1.2)
        if scene is not None and scene.camera_origins:
            # Lens fronts at the glass cannot move through a fixed pane. Vary
            # height/lateral mounting and optics; longitudinal spacing requires
            # a corresponding physical mount/glass reconstruction first.
            shift_y, spacing_scale = 0.0, 1.0
        center_y = sum(camera.origin[1] for camera in cameras.values()) / len(cameras)
        output = {
            role: dataclasses.replace(camera, origin=(
                camera.origin[0] + shift_x,
                center_y + (camera.origin[1] - center_y) * spacing_scale + shift_y,
                camera.origin[2] + shift_z,
            ))
            for role, camera in cameras.items()
        }
    for role in ("inside", "outside"):
        prefix = role + "_"
        role_values = {}
        if world_seed is not None and randomize_geometry:
            rng = random.Random(_derived_seed(world_seed, f"passage-camera-optics:v1:{role}"))
            camera = cameras[role]
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, camera.forward[2]))))
            fov_range = 10.0 if role == "inside" else 4.0
            role_values = {
                "yaw_offset_deg": rng.uniform(-5.0, 5.0),
                "pitch_deg": pitch + rng.uniform(-5.0, 5.0),
                "hfov_deg": camera.hfov_deg + rng.uniform(-fov_range, fov_range),
            }
        role_values.update({
            key[len(prefix):]: float(value)
            for key, value in values.items()
            if key.startswith(prefix)
        })
        if not role_values:
            continue
        output[role] = camera_geometry_variant(
            output[role],
            yaw_offset_deg=role_values.get("yaw_offset_deg", 0.0),
            pitch_deg=role_values.get("pitch_deg"),
            hfov_deg=role_values.get("hfov_deg"),
        )
    return output



def _motion_styles_for_world(
    world: CrowdedWorld,
    overrides: Mapping[str, MotionStyle] | None = None,
) -> dict[str, MotionStyle]:
    styles = {
        actor.actor_id: style_for_actor(world_seed=world.seed, actor_id=actor.actor_id)
        for actor in world.actors
    }
    if overrides is not None:
        unknown = set(overrides) - set(styles)
        if unknown:
            raise ValueError(f"motion style override references unknown actors: {sorted(unknown)!r}")
        styles.update({str(actor_id): style for actor_id, style in overrides.items()})
    return styles


def _motion_styles_from_stream(
    world: CrowdedWorld, detection_stream: Mapping[str, Any]
) -> dict[str, MotionStyle]:
    raw = detection_stream.get("motion_styles")
    if not isinstance(raw, Mapping):
        return _motion_styles_for_world(world)
    overrides: dict[str, MotionStyle] = {}
    for actor_id, payload in raw.items():
        if not isinstance(payload, Mapping):
            continue
        overrides[str(actor_id)] = MotionStyle(**dict(payload))
    return _motion_styles_for_world(world, overrides)


class SyntheticPoseObserver:
    """Project articulated actors into noisy production-shaped COCO keypoints."""

    def __init__(
        self,
        world: CrowdedWorld,
        *,
        cameras: Mapping[str, Camera],
        scene: Scene | None = None,
        profile: SyntheticPoseProfile | None = None,
        motion_styles: Mapping[str, MotionStyle] | None = None,
        visibility_profile: SyntheticVisibilityProfile | None = None,
    ) -> None:
        self.world = world
        self.cameras = cameras
        self.scene = Scene() if scene is None else scene
        self.profile = SyntheticPoseProfile() if profile is None else profile
        self.visibility = (
            SyntheticVisibilityProfile()
            if visibility_profile is None
            else visibility_profile
        )
        self.actors = {actor.actor_id: actor for actor in world.actors}
        self.styles = _motion_styles_for_world(world, motion_styles)
        self._states: dict[tuple[str, str], _PoseState] = {}

    def _state(self, role: str, actor_id: str) -> _PoseState:
        key = (str(role), str(actor_id))
        state = self._states.get(key)
        if state is None:
            rng = random.Random(
                _derived_seed(self.world.seed, f"pose:{role}:{actor_id}")
            )
            state = _PoseState(
                rng=rng,
                confidence_bias=max(
                    -0.35,
                    min(
                        0.35,
                        rng.gauss(0.0, self.profile.track_confidence_jitter),
                    ),
                ),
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
        frame = articulated_actor_frame(
            actor,
            timestamp_ms=float(timestamp_ms),
            style=self.styles[actor.actor_id],
        )
        if frame is None:
            return [[0.0, 0.0, 0.0] for _ in COCO_KEYPOINT_NAMES]
        if not self.visibility.allows(
            str(role),
            float(frame.center[1]),
            actor_id=actor.actor_id,
            actor_progress=_actor_progress(actor, timestamp_ms),
        ):
            return [[0.0, 0.0, 0.0] for _ in COCO_KEYPOINT_NAMES]
        world_points = frame.keypoints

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
        base_confidence = (
            self.profile.confidence_base
            + self.profile.confidence_size_gain * math.sqrt(size_score)
            + state.confidence_bias
        )
        base_confidence -= overlap * self.profile.overlap_confidence_penalty
        base_dropout = (
            self.profile.base_joint_dropout_probability
            + (1.0 - size_score) * self.profile.small_person_dropout_weight
            + overlap * self.profile.overlap_dropout_weight
        )
        jitter_x = bbox_width * self.profile.coordinate_jitter_bbox_fraction
        jitter_y = bbox_height * self.profile.coordinate_jitter_bbox_fraction

        # Camera rays through nearer bodies hide individual landmarks rather
        # than uniformly lowering every joint whenever two rectangles overlap.
        occluders = []
        for other in self.world.actors:
            if other.actor_id == actor.actor_id:
                continue
            other_state = actor_state(other, timestamp_ms)
            if other_state is not None:
                center = other_state[0]
                top = other.height * (.8 if getattr(other, "seated", False) else 1.0)
                occluders.append((center[0], center[1], top))

        def body_occludes(point):
            dx, dy, dz = (point[i] - camera.origin[i] for i in range(3))
            floor_length_squared = dx * dx + dy * dy
            for ox, oy, top in occluders:
                fraction = ((ox - camera.origin[0]) * dx + (oy - camera.origin[1]) * dy) / max(1e-9, floor_length_squared)
                if not 0.0 < fraction < .98:
                    continue
                ray_z = camera.origin[2] + fraction * dz
                radius = .11 if ray_z > top * .88 else .22
                if (0.0 <= ray_z <= top and
                        math.hypot(camera.origin[0] + fraction * dx - ox,
                                   camera.origin[1] + fraction * dy - oy) < radius):
                    return True
            return False

        output: list[list[float]] = []
        for index, point in enumerate(world_points):
            projected = camera.project(point)
            if projected is None:
                # YOLO pose emits a full 17-keypoint tensor once a candidate is
                # matched. The coarse synthetic camera can make an articulated
                # point unprojectable/occluded even though the detector box is
                # valid; represent that uncertainty as a very-low-confidence
                # guess instead of changing the runtime presence bit.
                output.append(
                    [
                        float((x1 + x2) * 0.5),
                        float((y1 + y2) * 0.5),
                        float(self.profile.unprojectable_joint_confidence),
                    ]
                )
                continue
            u, v, _depth = projected
            if self.profile.image_bounded_joint_confidence and (
                not (0.0 <= u <= float(camera.width) and 0.0 <= v <= float(camera.height))
                or not point_visible_to_camera(camera, point, self.scene)
                or body_occludes(point)
            ):
                # Production full-frame pose restoration is image-bounded. A
                # physically off-frame synthetic joint must not re-enter the
                # model as a confident frame-edge landmark after coordinate
                # clipping. Keep the 17-keypoint presence contract, but make
                # the hidden joint an explicitly uncertain image-bounded estimate.
                output.append(
                    [
                        float(max(0.0, min(camera.width, u))),
                        float(max(0.0, min(camera.height, v))),
                        float(self.profile.unprojectable_joint_confidence),
                    ]
                )
                continue

            dropout = base_dropout
            if index <= 4:
                dropout *= self.profile.face_dropout_multiplier
            if state.rng.random() < min(0.95, dropout):
                output.append([0.0, 0.0, 0.0])
                continue

            confidence = base_confidence + state.rng.gauss(0.0, self.profile.confidence_jitter)
            if index <= 4:
                # Facing away and the far-side eye/ear remain uncertain even
                # though their estimated coordinates are still present.
                view = (camera.origin[0] - frame.center[0], camera.origin[1] - frame.center[1])
                view_norm = max(1e-9, math.hypot(*view))
                facing = sum(a * b for a, b in zip(frame.body_heading, view)) / view_norm
                side = (-frame.body_heading[1] * view[0] + frame.body_heading[0] * view[1]) / view_norm
                hidden_face = facing < -.2 or (index in (1, 3) and side < -.25) or (index in (2, 4) and side > .25)
                if hidden_face:
                    confidence *= .15
            confidence = max(0.05, min(1.0, confidence))
            output.append(
                [
                    float(u + state.rng.gauss(0.0, jitter_x)),
                    float(v + state.rng.gauss(0.0, jitter_y)),
                    float(confidence),
                ]
            )

        if state.rng.random() < self.profile.left_right_swap_probability:
            for left_index, right_index in COCO_LEFT_RIGHT_PAIRS:
                output[left_index], output[right_index] = output[right_index], output[left_index]

        if state.rng.random() < self.profile.confidently_wrong_joint_probability:
            visible = [index for index, point in enumerate(output) if point[2] > 0.0]
            if visible:
                index = state.rng.choice(visible)
                output[index] = [
                    state.rng.uniform(x1, x2),
                    state.rng.uniform(y1, y2),
                    state.rng.uniform(0.72, 0.98),
                ]
        return output

    def candidate(
        self,
        *,
        role: str,
        actor_id: str,
        timestamp_ms: float,
        overlap_fraction: float = 0.0,
    ) -> tuple[list[float], float, list[list[float]]] | None:
        """Generate one pose-model candidate independently of detector rows.

        The candidate box comes from the physical actor/body projection, not
        from the person detector observation.  The production matcher later
        decides whether it decorates any tracker-owned person.
        """

        camera = self.cameras[str(role)]
        actor = self.actors.get(str(actor_id))
        if actor is None:
            raise KeyError(f"unknown synthetic actor: {actor_id}")
        frame = articulated_actor_frame(
            actor,
            timestamp_ms=float(timestamp_ms),
            style=self.styles[actor.actor_id],
        )
        if frame is None:
            return None
        if not self.visibility.allows(
            str(role),
            float(frame.center[1]),
            actor_id=actor.actor_id,
            actor_progress=_actor_progress(actor, timestamp_ms),
        ):
            return None
        projected = project_visible_body(camera, frame.surface_points, self.scene)
        if projected is None:
            return None
        bbox = [float(value) for value in projected.bbox]
        pose = self.observe(
            role=str(role),
            actor_id=str(actor_id),
            timestamp_ms=float(timestamp_ms),
            bbox=bbox,
            overlap_fraction=overlap_fraction,
        )
        state = self._state(str(role), str(actor_id))
        width = max(1.0, bbox[2] - bbox[0])
        height = max(1.0, bbox[3] - bbox[1])
        jitter = self.profile.candidate_box_jitter_fraction
        dx = state.rng.gauss(0.0, jitter * width)
        dy = state.rng.gauss(0.0, jitter * height)
        ds = state.rng.gauss(0.0, jitter * 0.5)
        cx = (bbox[0] + bbox[2]) * 0.5 + dx
        cy = (bbox[1] + bbox[3]) * 0.5 + dy
        scale = max(0.88, min(1.12, 1.0 + ds))
        half_width = width * 0.5 * scale
        half_height = height * 0.5 * scale
        candidate_box = [
            max(0.0, cx - half_width),
            max(0.0, cy - half_height),
            min(float(camera.width), cx + half_width),
            min(float(camera.height), cy + half_height),
        ]
        confidences = [float(point[2]) for point in pose if float(point[2]) > 0.0]
        confidence = max(0.05, min(0.99, sum(confidences) / len(confidences))) if confidences else 0.05
        return candidate_box, confidence, pose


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


def _pose_frame_detections(
    observer: SyntheticPoseObserver,
    world: CrowdedWorld,
    *,
    role: str,
    timestamp_ms: float,
    overlap_by_actor: Mapping[str, float],
) -> PoseFrameDetections:
    """Build a full-frame pose candidate set without detector-row linkage."""

    candidates: list[tuple[str, list[float], float, list[list[float]]]] = []
    for actor in world.actors:
        candidate = observer.candidate(
            role=str(role),
            actor_id=str(actor.actor_id),
            timestamp_ms=float(timestamp_ms),
            overlap_fraction=float(overlap_by_actor.get(str(actor.actor_id), 0.0)),
        )
        if candidate is None:
            continue
        box, confidence, keypoints = candidate
        candidates.append((str(actor.actor_id), box, confidence, keypoints))

    if len(candidates) >= 2 and observer.profile.candidate_keypoint_permutation_probability > 0.0:
        rng = random.Random(
            _derived_seed(
                world.seed,
                f"pose-candidate-permutation:{role}:{float(timestamp_ms):.6f}",
            )
        )
        if rng.random() < observer.profile.candidate_keypoint_permutation_probability:
            keypoints = [candidate[3] for candidate in candidates]
            keypoints = keypoints[1:] + keypoints[:1]
            candidates = [
                (actor_id, box, confidence, wrong_keypoints)
                for (actor_id, box, confidence, _), wrong_keypoints in zip(
                    candidates, keypoints, strict=True
                )
            ]

    if not candidates:
        return PoseFrameDetections(
            boxes=np.empty((0, 4), dtype=np.float32),
            confidences=np.empty((0,), dtype=np.float32),
            keypoints=np.empty((0, len(COCO_KEYPOINT_NAMES), 3), dtype=np.float32),
        )
    return PoseFrameDetections(
        boxes=np.asarray([candidate[1] for candidate in candidates], dtype=np.float32),
        confidences=np.asarray([candidate[2] for candidate in candidates], dtype=np.float32),
        keypoints=np.asarray([candidate[3] for candidate in candidates], dtype=np.float32),
    )


def _intersection_fraction(target: Sequence[float], occluder: Sequence[float]) -> float:
    x1 = max(float(target[0]), float(occluder[0]))
    y1 = max(float(target[1]), float(occluder[1]))
    x2 = min(float(target[2]), float(occluder[2]))
    y2 = min(float(target[3]), float(occluder[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    target_area = max(1.0, float(target[2]) - float(target[0])) * max(
        1.0, float(target[3]) - float(target[1])
    )
    return intersection / target_area


def passage_detection_frame_count(world: CrowdedWorld, *, fps: float) -> int:
    if fps <= 0.0:
        raise ValueError("synthetic FPS must be positive")
    frame_period_ms = 1000.0 / float(fps)
    final_ms = max((float(actor.end_ms) for actor in world.actors), default=0.0)
    return int(math.ceil(final_ms / frame_period_ms)) + 1


def generate_passage_detection_stream(
    world: CrowdedWorld,
    *,
    cameras: Mapping[str, Camera],
    scene: Scene,
    fps: float = 30.0,
    stress_profile: ObservationStressProfile | None = None,
    pair_source_skew_ms: Sequence[float] | None = None,
    motion_styles: Mapping[str, MotionStyle] | None = None,
    visibility_profile: SyntheticVisibilityProfile | None = None,
) -> dict[str, Any]:
    """Generate detector rows from the same articulated bodies used for pose.

    This is the active Stage-A generator. Historical world definitions still
    provide travel and truth, while body orientation, proportions, arm motion,
    crouch/jump/skip stress, detector boxes, and pose all share one 3D frame.
    """

    frame_period_ms = 1000.0 / float(fps)
    frame_count = passage_detection_frame_count(world, fps=fps)
    if pair_source_skew_ms is not None and len(pair_source_skew_ms) != frame_count:
        raise ValueError(
            "pair_source_skew_ms must contain exactly one signed A-minus-B skew per frame"
        )

    styles = _motion_styles_for_world(world, motion_styles)
    visibility = SyntheticVisibilityProfile() if visibility_profile is None else visibility_profile
    stress_states: dict[tuple[str, str], _StressState] = {}
    for role in cameras:
        for actor in world.actors:
            stress_states[(str(role), actor.actor_id)] = _StressState(
                random.Random(_derived_seed(world.seed, f"detector:{role}:{actor.actor_id}"))
            )

    frames: list[dict[str, dict[str, Any]]] = []
    digest = hashlib.sha256()
    occlusion_drops: Counter[str] = Counter()
    visibility_drops: Counter[str] = Counter()
    stress_drops: Counter[str] = Counter()
    max_simultaneous: Counter[str] = Counter()
    for frame_index in range(frame_count):
        nominal_ms = frame_index * frame_period_ms
        frame_payload: dict[str, dict[str, Any]] = {}
        for role, camera in cameras.items():
            role_name = str(role)
            timestamp_ms = nominal_ms
            if pair_source_skew_ms is not None:
                signed_skew = float(pair_source_skew_ms[frame_index])
                timestamp_ms += (0.5 if role_name == "inside" else -0.5) * signed_skew

            candidates: list[dict[str, Any]] = []
            for actor in world.actors:
                body = articulated_actor_frame(
                    actor,
                    timestamp_ms=timestamp_ms,
                    style=styles[actor.actor_id],
                )
                if body is None:
                    continue
                if not visibility.allows(
                    role_name,
                    float(body.center[1]),
                    actor_id=actor.actor_id,
                    actor_progress=_actor_progress(actor, timestamp_ms),
                ):
                    visibility_drops[role_name] += 1
                    continue
                projected = project_visible_body(camera, body.surface_points, scene)
                if stress_profile is None:
                    row = ideal_detection(projected, camera)
                    stress_dropped = False
                else:
                    row, stress_dropped = stressed_detection(
                        projected,
                        camera,
                        profile=stress_profile,
                        state=stress_states[(role_name, actor.actor_id)],
                    )
                if stress_dropped:
                    stress_drops[role_name] += 1
                if not len(row):
                    continue
                bbox = visibility.crop_bbox(
                    role_name,
                    tuple(float(value) for value in row[0, :4]),
                    actor_id=actor.actor_id,
                    actor_progress=_actor_progress(actor, timestamp_ms),
                )
                if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
                    continue
                hips = body.keypoints[11:13]
                torso = tuple((hips[0][index] + hips[1][index]) * 0.5 for index in range(3))
                torso_image = camera.project(torso)
                if torso_image is None:
                    continue
                candidates.append(
                    {
                        "actor_id": actor.actor_id,
                        "bbox": bbox,
                        "confidence": float(row[0, 4]),
                        "depth": float(torso_image[2]),
                    }
                )

            max_simultaneous[role_name] = max(
                int(max_simultaneous[role_name]), len(candidates)
            )
            kept: list[dict[str, Any]] = []
            for candidate in sorted(candidates, key=lambda value: float(value["depth"])):
                overlaps = [
                    (
                        _intersection_fraction(candidate["bbox"], nearer["bbox"]),
                        nearer,
                    )
                    for nearer in kept
                ]
                covered, occluder = (
                    max(overlaps, key=lambda item: item[0]) if overlaps else (0.0, None)
                )
                if covered >= 0.72:
                    occlusion_drops[role_name] += 1
                    continue
                item = dict(candidate)
                item["confidence"] = max(
                    0.05, float(candidate["confidence"]) - 0.18 * covered
                )
                item["appearance_overlap"] = {
                    "occluder_actor_id": None if occluder is None else occluder["actor_id"],
                    "fraction": float(covered),
                }
                kept.append(item)

            rows = np.asarray(
                [
                    (*item["bbox"], float(item["confidence"]), 0.0)
                    for item in kept
                ],
                dtype=np.float32,
            )
            if rows.size == 0:
                rows = np.empty((0, 6), dtype=np.float32)
            actors = [str(item["actor_id"]) for item in kept]
            crowd_overlap = [
                max(
                    (
                        _intersection_fraction(item["bbox"], other["bbox"])
                        for other in kept
                        if other is not item
                    ),
                    default=0.0,
                )
                for item in kept
            ]
            payload = {
                "rows": rows,
                "actors": actors,
                "appearance_overlap": [item["appearance_overlap"] for item in kept],
                "crowd_overlap_fraction": crowd_overlap,
                "source_timestamp_ms": float(timestamp_ms),
            }
            frame_payload[role_name] = payload
            digest.update(role_name.encode("utf-8"))
            digest.update(frame_index.to_bytes(4, "little", signed=False))
            digest.update(rows.tobytes())
            digest.update("|".join(actors).encode("utf-8"))
        frames.append(frame_payload)

    return {
        "fps": float(fps),
        "frames": frames,
        "digest_sha256": digest.hexdigest(),
        "max_simultaneous_detections": dict(max_simultaneous),
        "occlusion_drops": dict(occlusion_drops),
        "visibility_drops": dict(visibility_drops),
        "stress_drops": dict(stress_drops),
        "visibility_profile": dataclasses.asdict(visibility),
        "stress_profile": (
            None if stress_profile is None else dataclasses.asdict(stress_profile)
        ),
        "motion_styles": {
            actor_id: dataclasses.asdict(style) for actor_id, style in styles.items()
        },
    }


def runtime_track_replay(
    world: CrowdedWorld,
    detection_stream: Mapping[str, Any],
    *,
    cameras: Mapping[str, Camera],
    tracker_args: SimpleNamespace,
    scene: Scene | None = None,
    pose_profile: SyntheticPoseProfile | None = None,
    cadence_profile: SyntheticCadenceProfile | None = None,
    detector_artifact_profile: SyntheticDetectorArtifactProfile | None = None,
    visibility_profile: SyntheticVisibilityProfile | None = None,
    retire_tracks: bool = True,
    include_pose: bool = True,
) -> tuple[RuntimeTape, list[dict[str, Any]]]:
    """Replay synthetic detections through production tracking and pose matching.

    Detector rows enter production TrackTrack. Independently generated full-frame
    pose candidates then enter the production one-to-one pose matcher. Synthetic
    actor identity remains in a scorer-only ledger and is never used to repair
    tracker fragments or choose a pose match.

    When ``retire_tracks`` is true, the synthetic camera continues with empty
    post-roll frames until TrackTrack actually expires its lost tracks. When false,
    live tracks at the clip boundary are explicitly censored instead of being
    treated as deaths.
    """

    fps = float(detection_stream["fps"])
    frame_period_ms = 1000.0 / fps
    # Ultralytics track IDs use a process-global counter. Synthetic replay is a
    # deterministic isolated experiment, so start each replay from the same ID
    # state instead of leaking IDs from a previous generated world.
    TTSTrack.reset_id()
    trackers = {
        role: TRACKTRACK(args=tracker_args)
        for role in cameras
    }
    pose_observer = (
        SyntheticPoseObserver(
            world,
            cameras=cameras,
            scene=scene,
            profile=pose_profile,
            motion_styles=_motion_styles_from_stream(world, detection_stream),
            visibility_profile=visibility_profile,
        )
        if include_pose
        else None
    )
    observations: list[dict[str, Any]] = []
    labels: list[dict[str, Any]] = []
    boundaries: list[TrackBoundary] = []
    camera_samples: list[CameraSample] = []
    cadence = SyntheticCadenceProfile() if cadence_profile is None else cadence_profile
    cadence_rng = {
        role: random.Random(_derived_seed(world.seed, f"inference-cadence:{role}"))
        for role in cameras
    }
    detector_artifact_states = {
        str(role): _DetectorArtifactState(
            random.Random(_derived_seed(world.seed, f"detector-artifact-state:{role}"))
        )
        for role in cameras
    }
    gap_until_ms = {role: float("-inf") for role in cameras}
    seen_roles: set[str] = set()
    last_timestamp_ms = {str(role): 0.0 for role in cameras}
    last_processed_frame = {str(role): -1 for role in cameras}

    def known_track_ids(role: str) -> set[int]:
        tracker = trackers[role]
        return {
            int(state.track_id)
            for state in (*tracker.tracked_stracks, *tracker.lost_stracks)
        }

    def process_role(
        *,
        role: str,
        camera: Camera,
        frame_index: int,
        timestamp_ms: float,
        payload: Mapping[str, Any],
    ) -> None:
        camera_samples.append(
            CameraSample(
                slot_id=str(camera.slot_id),
                camera_role=str(role),
                timestamp_ms=float(timestamp_ms),
                frame_index=int(frame_index),
            )
        )
        raw_detections = np.asarray(payload.get("rows", ()), dtype=np.float32)
        if raw_detections.size == 0:
            raw_detections = np.empty((0, 6), dtype=np.float32)
        else:
            raw_detections = raw_detections.reshape(-1, 6)
        raw_actor_ids = [str(value) for value in payload.get("actors", ())]
        if len(raw_actor_ids) != len(raw_detections):
            raise RuntimeError("synthetic actor rows must align with detector rows")
        raw_overlaps = payload.get("appearance_overlap") or [
            {"fraction": 0.0} for _ in raw_actor_ids
        ]
        if len(raw_overlaps) != len(raw_detections):
            raise RuntimeError("synthetic overlap metadata must align with detector rows")

        pose_overlap_by_actor = {
            actor_id: float(raw_overlaps[index].get("fraction", 0.0))
            for index, actor_id in enumerate(raw_actor_ids)
        }
        detections = raw_detections
        actor_ids = list(raw_actor_ids)
        overlaps = [dict(value) for value in raw_overlaps]
        detection_sources: list[tuple[str, ...]] = [
            (actor_id,) for actor_id in actor_ids
        ]
        if detector_artifact_profile is not None and len(detections):
            detections, actor_ids, overlaps, detection_sources = _detector_artifacts(
                detections,
                actor_ids,
                overlaps,
                world_seed=world.seed,
                role=str(role),
                frame_index=frame_index,
                camera=camera,
                profile=detector_artifact_profile,
                state=detector_artifact_states[str(role)],
            )

        before = known_track_ids(role)
        tracker_boxes = Boxes(
            detections,
            orig_shape=(int(camera.height), int(camera.width)),
        )
        tracked = trackers[role].update(tracker_boxes, img=None)
        after = known_track_ids(role)
        for retired_id in sorted(before - after):
            boundaries.append(
                TrackBoundary(
                    slot_id=str(camera.slot_id),
                    camera_role=str(role),
                    local_track_id=retired_id,
                    kind="retired",
                    timestamp_ms=float(timestamp_ms),
                    frame_index=int(frame_index),
                )
            )

        tracker_state_by_id = {
            int(state.track_id): state for state in trackers[role].tracked_stracks
        }
        pose_matches: dict[int, tuple[tuple[float, float, float], ...]] = {}
        if len(tracked) and pose_observer is not None:
            pose_detections = _pose_frame_detections(
                pose_observer,
                world,
                role=str(role),
                timestamp_ms=timestamp_ms,
                overlap_by_actor=pose_overlap_by_actor,
            )
            track_boxes = {
                int(row[4]): tuple(float(value) for value in row[:4])
                for row in tracked
            }
            pose_matches = match_pose_to_tracks(
                pose_detections,
                track_boxes,
                detector_shape=(int(camera.height), int(camera.width)),
                original_shape=(int(camera.height), int(camera.width)),
            )
        for row in tracked:
            detection_index = int(row[7])
            if not 0 <= detection_index < len(detections):
                raise RuntimeError(
                    "TrackTrack output detector index cannot be resolved to the synthetic observation"
                )
            local_track_id = int(row[4])
            confidence = float(row[5])
            matched_pose = pose_matches.get(local_track_id)
            observation = {
                "slot_id": str(camera.slot_id),
                "camera_role": str(role),
                "local_track_id": local_track_id,
                "timestamp_ms": float(timestamp_ms),
                "frame_index": int(frame_index),
                "bbox": [int(round(float(value))) for value in row[:4]],
                "frame_size": [int(camera.width), int(camera.height)],
                "detection_confidence": confidence,
                "association": _association_payload(
                    tracker_state_by_id.get(local_track_id)
                ),
                "pose_keypoints": (
                    [[0.0, 0.0, 0.0] for _ in COCO_KEYPOINT_NAMES]
                    if matched_pose is None
                    else [list(point) for point in matched_pose]
                ),
            }
            if frozenset(observation) != RUNTIME_OBSERVATION_KEYS:
                raise RuntimeError("Passage runtime observation schema changed unexpectedly")
            observations.append(observation)
            sources = detection_sources[detection_index]
            labels.append(
                {
                    "slot_id": str(camera.slot_id),
                    "camera_role": str(role),
                    "local_track_id": local_track_id,
                    "timestamp_ms": float(timestamp_ms),
                    "frame_index": int(frame_index),
                    "actor_id": sources[0] if len(sources) == 1 else None,
                    "actor_ids": list(sources),
                }
            )
        last_timestamp_ms[str(role)] = max(last_timestamp_ms[str(role)], float(timestamp_ms))
        last_processed_frame[str(role)] = max(last_processed_frame[str(role)], int(frame_index))

    def maybe_process(
        *,
        role: str,
        camera: Camera,
        frame_index: int,
        timestamp_ms: float,
        payload: Mapping[str, Any],
    ) -> bool:
        first_for_role = str(role) not in seen_roles
        if not first_for_role and timestamp_ms < gap_until_ms[role]:
            return False
        seen_roles.add(str(role))
        process_role(
            role=role,
            camera=camera,
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            payload=payload,
        )
        if (
            cadence.gap_start_probability > 0.0
            and cadence_rng[role].random() < cadence.gap_start_probability
        ):
            gap_until_ms[role] = timestamp_ms + cadence_rng[role].uniform(
                cadence.gap_min_ms,
                cadence.gap_max_ms,
            )
        return True

    for frame_index, frame_payload in enumerate(detection_stream["frames"]):
        nominal_timestamp_ms = frame_index * frame_period_ms
        for role, camera in cameras.items():
            payload = frame_payload[role]
            timestamp_ms = float(payload.get("source_timestamp_ms", nominal_timestamp_ms))
            maybe_process(
                role=str(role),
                camera=camera,
                frame_index=frame_index,
                timestamp_ms=timestamp_ms,
                payload=payload,
            )

    if retire_tracks and any(known_track_ids(str(role)) for role in cameras):
        max_timeout_updates = max(
            int(getattr(tracker_args, "marginal_timeout", 45) or 0),
            int(getattr(tracker_args, "central_timeout", 45) or 0),
            1,
        )
        # This is only a safety bound. The loop exits as soon as production
        # TrackTrack has no active/lost tracks. A 100% cadence-gap stress still has
        # enough wall time to execute every required tracker update.
        maximum_postroll_ms = max(
            5_000.0,
            (max_timeout_updates + 3)
            * (frame_period_ms + max(0.0, cadence.gap_max_ms))
            + 1_000.0,
        )
        first_postroll_frame = len(detection_stream["frames"])
        postroll_start_ms = first_postroll_frame * frame_period_ms
        frame_index = first_postroll_frame
        empty_payload = {
            "rows": np.empty((0, 6), dtype=np.float32),
            "actors": [],
            "appearance_overlap": [],
        }
        while any(known_track_ids(str(role)) for role in cameras):
            nominal_timestamp_ms = frame_index * frame_period_ms
            if nominal_timestamp_ms - postroll_start_ms > maximum_postroll_ms:
                break
            for role, camera in cameras.items():
                if not known_track_ids(str(role)):
                    continue
                maybe_process(
                    role=str(role),
                    camera=camera,
                    frame_index=frame_index,
                    timestamp_ms=nominal_timestamp_ms,
                    payload=empty_payload,
                )
            frame_index += 1

    for role, camera in cameras.items():
        for track_id in sorted(known_track_ids(str(role))):
            boundaries.append(
                TrackBoundary(
                    slot_id=str(camera.slot_id),
                    camera_role=str(role),
                    local_track_id=track_id,
                    kind="censored",
                    timestamp_ms=float(last_timestamp_ms[str(role)]),
                    frame_index=max(0, last_processed_frame[str(role)]),
                )
            )

    # Observations and scorer labels stay in the same production replay order.
    # Never reorder runtime rows using scorer-only identity.
    boundaries.sort(
        key=lambda boundary: (
            boundary.timestamp_ms,
            boundary.slot_id,
            boundary.local_track_id,
            boundary.kind,
        )
    )
    camera_samples.sort(
        key=lambda sample: (sample.timestamp_ms, sample.slot_id, sample.frame_index)
    )
    return RuntimeTape(
        tuple(observations),
        tuple(boundaries),
        camera_samples=tuple(camera_samples),
    ), labels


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
