from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Hashable, Literal

from ..continuity import ContinuityUpdate


CameraRole = Literal["inside", "outside"]
CAMERA_ROLES: tuple[CameraRole, ...] = ("inside", "outside")
SCENE_FEATURE_SCHEMA_VERSION = 2
BODY_RELATION_FEATURE_SCHEMA_VERSION = 1
LIFECYCLE_FEATURE_SCHEMA_VERSION = 1

VISIBLE_CELL_FEATURES: tuple[str, ...] = (
    "count",
    "confidence",
    "area",
    "box_height",
    "foot_y",
    "velocity_x",
    "velocity_y",
    "scale_change",
    "track_age",
    "association_reciprocal",
    "association_cost",
    "association_margin",
)
MISSING_CELL_FEATURES: tuple[str, ...] = (
    "count",
    "area",
    "box_height",
    "foot_y",
    "velocity_x",
    "velocity_y",
    "scale_change",
    "track_age",
    "missing_age",
)
CAMERA_GLOBAL_FEATURES: tuple[str, ...] = (
    "visible_count",
    "missing_count",
    "birth_count",
    "loss_count",
    "mean_visible_confidence",
    "source_observed",
    "source_age",
)
VISIBLE_ONLY_CAMERA_GLOBAL_FEATURES: tuple[str, ...] = (
    "visible_count",
    "mean_visible_confidence",
    "source_observed",
    "source_age",
)


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


@dataclass(frozen=True, slots=True)
class SceneFeatureConfig:
    """Small production-owned numeric passage feature schema."""

    grid_rows: int = 4
    grid_cols: int = 4
    count_scale: float = 4.0
    velocity_scale_per_second: float = 2.0
    scale_change_scale_per_second: float = 2.0
    track_age_scale_ms: float = 4_000.0
    missing_age_scale_ms: float = 2_000.0
    source_age_scale_ms: float = 100.0
    # The recurrent passage model already owns temporal memory.  Experiments
    # can therefore omit ContinuityOwner's retained-missing tracklets and the
    # derived birth/loss pulses instead of encoding tracker fragmentation twice.
    # Default True preserves compatibility with historical schema-v2 4x4/1x1 checkpoints.
    include_track_memory: bool = True

    def __post_init__(self) -> None:
        if self.grid_rows < 1 or self.grid_cols < 1:
            raise ValueError("scene feature grid dimensions must be positive")
        if min(
            self.count_scale,
            self.velocity_scale_per_second,
            self.scale_change_scale_per_second,
            self.track_age_scale_ms,
            self.missing_age_scale_ms,
            self.source_age_scale_ms,
        ) <= 0:
            raise ValueError("scene feature scales must be positive")

    @property
    def cell_count(self) -> int:
        return self.grid_rows * self.grid_cols

    @property
    def camera_feature_count(self) -> int:
        # Visible and retained-missing tracklets use separate banks. Keeping
        # missing state separate avoids averaging a live person together with
        # the last geometry of a recently lost track while preserving the
        # fixed-size, permutation-invariant scene representation.
        missing = self.cell_count * len(MISSING_CELL_FEATURES) if self.include_track_memory else 0
        return self.cell_count * len(VISIBLE_CELL_FEATURES) + missing + len(self.camera_global_features)

    @property
    def camera_global_features(self) -> tuple[str, ...]:
        return CAMERA_GLOBAL_FEATURES if self.include_track_memory else VISIBLE_ONLY_CAMERA_GLOBAL_FEATURES

    @property
    def feature_count(self) -> int:
        return len(CAMERA_ROLES) * self.camera_feature_count

    @property
    def feature_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for role in CAMERA_ROLES:
            for row in range(self.grid_rows):
                for col in range(self.grid_cols):
                    names.extend(
                        f"{role}.visible.r{row}c{col}.{name}"
                        for name in VISIBLE_CELL_FEATURES
                    )
            if self.include_track_memory:
                for row in range(self.grid_rows):
                    for col in range(self.grid_cols):
                        names.extend(
                            f"{role}.missing.r{row}c{col}.{name}"
                            for name in MISSING_CELL_FEATURES
                        )
            names.extend(f"{role}.global.{name}" for name in self.camera_global_features)
        return tuple(names)


@dataclass(frozen=True, slots=True)
class SceneTrack:
    key: Hashable
    center_x: float
    center_y: float
    confidence: float
    area: float
    box_height: float
    foot_y: float
    velocity_x_per_s: float
    velocity_y_per_s: float
    scale_change_per_s: float
    age_ms: float
    visible: bool
    missing_ms: float
    association_reciprocal: bool | None = None
    association_cost: float | None = None
    association_margin: float | None = None


@dataclass(frozen=True, slots=True)
class SceneCamera:
    camera_role: CameraRole
    source_observed: bool
    source_age_ms: float
    tracks: tuple[SceneTrack, ...] = ()


@dataclass(frozen=True, slots=True)
class SceneBodyEndpoint:
    key: Hashable
    embedding_age_ms: float
    observation_age_ms: float
    embedding_samples: int
    center_x: float
    center_y: float
    box_width: float
    box_height: float
    foot_y: float
    velocity_x_per_s: float
    velocity_y_per_s: float
    scale_change_per_s: float
    age_ms: float
    tracker_confidence: float
    association_cost: float | None
    association_margin: float | None
    association_reciprocal: bool | None


@dataclass(frozen=True, slots=True)
class SceneBodyRelation:
    """Bounded anonymous body evidence carried on the shared passage clock."""

    inside: SceneBodyEndpoint
    outside: SceneBodyEndpoint
    similarity: float

    @property
    def inside_key(self) -> Hashable:
        return self.inside.key

    @property
    def outside_key(self) -> Hashable:
        return self.outside.key


BODY_RELATION_ENDPOINT_FEATURES: tuple[str, ...] = (
    "embedding_age",
    "observation_age",
    "embedding_samples",
    "center_x",
    "center_y",
    "box_width",
    "box_height",
    "foot_y",
    "velocity_x",
    "velocity_y",
    "scale_change",
    "track_age",
    "tracker_confidence",
    "association_reciprocal",
    "association_cost",
    "association_margin",
)
BODY_RELATION_FEATURES: tuple[str, ...] = (
    "similarity",
    *(f"inside.{name}" for name in BODY_RELATION_ENDPOINT_FEATURES),
    *(f"outside.{name}" for name in BODY_RELATION_ENDPOINT_FEATURES),
)


@dataclass(frozen=True, slots=True)
class SceneBodyRelationFeatureConfig:
    max_relations: int = 64
    evidence_age_scale_ms: float = 10_000.0
    track_age_scale_ms: float = 4_000.0
    embedding_sample_scale: float = 5.0
    velocity_scale_per_second: float = 2.0
    scale_change_scale_per_second: float = 2.0

    def __post_init__(self) -> None:
        if self.max_relations <= 0:
            raise ValueError("max_relations must be positive")
        if min(
            self.evidence_age_scale_ms,
            self.track_age_scale_ms,
            self.embedding_sample_scale,
            self.velocity_scale_per_second,
            self.scale_change_scale_per_second,
        ) <= 0.0:
            raise ValueError("body relation feature scales must be positive")

    @property
    def relation_feature_count(self) -> int:
        return len(BODY_RELATION_FEATURES)


class SceneBodyRelationPacker:
    """Convert shared body relations to a fixed numeric set plus mask.

    Relation order never depends on similarity. The keys are used only for a
    deterministic sort and are not emitted to the model. A future set/graph
    encoder can therefore consume the rows without learning accidental tracker
    ID values or owning a private relation builder.
    """

    def __init__(self, config: SceneBodyRelationFeatureConfig | None = None) -> None:
        self.config = config or SceneBodyRelationFeatureConfig()

    def pack(
        self,
        relations: tuple[SceneBodyRelation, ...],
    ) -> tuple[tuple[tuple[float, ...], ...], tuple[bool, ...]]:
        ordered = sorted(
            relations,
            key=lambda relation: (str(relation.inside_key), str(relation.outside_key)),
        )
        if len(ordered) > self.config.max_relations:
            raise ValueError(
                "body relation set exceeds the configured hard bound; "
                "do not silently similarity-rank or drop relations"
            )
        rows = [self._pack_relation(relation) for relation in ordered]
        zero = (0.0,) * self.config.relation_feature_count
        missing = self.config.max_relations - len(rows)
        return (
            tuple(rows) + (zero,) * missing,
            (True,) * len(rows) + (False,) * missing,
        )

    def _pack_relation(self, relation: SceneBodyRelation) -> tuple[float, ...]:
        return (
            _clip(relation.similarity, -1.0, 1.0),
            *self._pack_endpoint(relation.inside),
            *self._pack_endpoint(relation.outside),
        )

    def _pack_endpoint(self, endpoint: SceneBodyEndpoint) -> tuple[float, ...]:
        config = self.config
        association_cost = endpoint.association_cost
        association_margin = endpoint.association_margin
        return (
            _clip(endpoint.embedding_age_ms / config.evidence_age_scale_ms, 0.0, 1.0),
            _clip(endpoint.observation_age_ms / config.evidence_age_scale_ms, 0.0, 1.0),
            _clip(endpoint.embedding_samples / config.embedding_sample_scale, 0.0, 1.0),
            _clip(endpoint.center_x, 0.0, 1.0),
            _clip(endpoint.center_y, 0.0, 1.0),
            _clip(endpoint.box_width, 0.0, 1.0),
            _clip(endpoint.box_height, 0.0, 1.0),
            _clip(endpoint.foot_y, 0.0, 1.0),
            _clip(
                endpoint.velocity_x_per_s / config.velocity_scale_per_second,
                -1.0,
                1.0,
            ),
            _clip(
                endpoint.velocity_y_per_s / config.velocity_scale_per_second,
                -1.0,
                1.0,
            ),
            _clip(
                endpoint.scale_change_per_s / config.scale_change_scale_per_second,
                -1.0,
                1.0,
            ),
            _clip(endpoint.age_ms / config.track_age_scale_ms, 0.0, 1.0),
            _clip(endpoint.tracker_confidence, 0.0, 1.0),
            1.0 if endpoint.association_reciprocal is True else 0.0,
            (
                0.0
                if association_cost is None or not math.isfinite(float(association_cost))
                else _clip(float(association_cost), 0.0, 1.0)
            ),
            (
                0.0
                if association_margin is None or not math.isfinite(float(association_margin))
                else _clip(float(association_margin), 0.0, 1.0)
            ),
        )


LIFECYCLE_EVENT_KINDS: tuple[str, ...] = (
    "bootstrap",
    "appeared",
    "disappeared",
    "reappeared",
)
LIFECYCLE_FEATURES: tuple[str, ...] = (
    *(f"kind.{kind}" for kind in LIFECYCLE_EVENT_KINDS),
    "role.inside",
    "role.outside",
    "center_x",
    "center_y",
    "area",
    "box_height",
    "foot_y",
    "velocity_x",
    "velocity_y",
    "scale_change",
    "track_age",
    "missing_age",
    "tracker_confidence",
    "association_reciprocal",
    "association_cost",
    "association_margin",
)


@dataclass(frozen=True, slots=True)
class SceneLifecycleFeatureConfig:
    """Fixed bound and normalization for anonymous camera-local lifecycle events."""

    max_events: int = 32
    velocity_scale_per_second: float = 2.0
    scale_change_scale_per_second: float = 2.0
    track_age_scale_ms: float = 4_000.0
    missing_age_scale_ms: float = 2_000.0

    def __post_init__(self) -> None:
        if self.max_events <= 0:
            raise ValueError("lifecycle max_events must be positive")
        if min(
            self.velocity_scale_per_second,
            self.scale_change_scale_per_second,
            self.track_age_scale_ms,
            self.missing_age_scale_ms,
        ) <= 0.0:
            raise ValueError("lifecycle feature scales must be positive")

    @property
    def event_feature_count(self) -> int:
        return len(LIFECYCLE_FEATURES)


class SceneLifecyclePacker:
    """Emit sparse anonymous track lifecycle changes on the passage model clock.

    Continuity keys are used only to detect state transitions and establish a
    deterministic order. They are never part of the numeric model input. A
    camera that was not observed on a tick does not create synthetic losses.
    """

    def __init__(self, config: SceneLifecycleFeatureConfig | None = None) -> None:
        self.config = config or SceneLifecycleFeatureConfig()
        self._previous: dict[CameraRole, dict[Hashable, SceneTrack]] = {
            role: {} for role in CAMERA_ROLES
        }
        self._initialized_roles: set[CameraRole] = set()

    def reset(self) -> None:
        for values in self._previous.values():
            values.clear()
        self._initialized_roles.clear()

    def pack(
        self,
        frame: SceneFrame,
    ) -> tuple[tuple[tuple[float, ...], ...], tuple[bool, ...]]:
        events: list[tuple[CameraRole, str, Hashable, SceneTrack]] = []
        cameras = {camera.camera_role: camera for camera in frame.cameras}
        if len(cameras) != len(frame.cameras):
            raise ValueError("scene lifecycle frame contains duplicate camera roles")

        for role in CAMERA_ROLES:
            camera = cameras.get(role)
            if camera is None or not camera.source_observed:
                continue
            current = {track.key: track for track in camera.tracks}
            previous = self._previous[role]
            if role not in self._initialized_roles:
                events.extend(
                    (role, "bootstrap", key, track)
                    for key, track in current.items()
                    if track.visible
                )
                self._initialized_roles.add(role)
            else:
                for key, track in current.items():
                    prior = previous.get(key)
                    if prior is None:
                        kind = "appeared" if track.visible else "disappeared"
                        events.append((role, kind, key, track))
                    elif prior.visible and not track.visible:
                        events.append((role, "disappeared", key, track))
                    elif not prior.visible and track.visible:
                        events.append((role, "reappeared", key, track))
                for key, prior in previous.items():
                    if key not in current and prior.visible:
                        # A long source gap can skip the retained-missing phase.
                        # Preserve the last known endpoint instead of silently
                        # losing the lifecycle transition.
                        events.append((role, "disappeared", key, prior))
            self._previous[role] = current

        kind_order = {kind: index for index, kind in enumerate(LIFECYCLE_EVENT_KINDS)}
        role_order = {role: index for index, role in enumerate(CAMERA_ROLES)}
        events.sort(key=lambda item: (role_order[item[0]], kind_order[item[1]], str(item[2])))
        if len(events) > self.config.max_events:
            raise ValueError(
                "lifecycle event set exceeds the configured hard bound; "
                "do not silently rank or drop track transitions"
            )
        rows = tuple(self._pack_event(role, kind, track) for role, kind, _key, track in events)
        zero = (0.0,) * self.config.event_feature_count
        missing = self.config.max_events - len(rows)
        return rows + (zero,) * missing, (True,) * len(rows) + (False,) * missing

    def _pack_event(
        self,
        role: CameraRole,
        kind: str,
        track: SceneTrack,
    ) -> tuple[float, ...]:
        config = self.config
        association_cost = track.association_cost
        association_margin = track.association_margin
        return (
            *(1.0 if kind == value else 0.0 for value in LIFECYCLE_EVENT_KINDS),
            1.0 if role == "inside" else 0.0,
            1.0 if role == "outside" else 0.0,
            _clip(track.center_x, 0.0, 1.0),
            _clip(track.center_y, 0.0, 1.0),
            _clip(track.area, 0.0, 1.0),
            _clip(track.box_height, 0.0, 1.0),
            _clip(track.foot_y, 0.0, 1.0),
            _clip(track.velocity_x_per_s / config.velocity_scale_per_second, -1.0, 1.0),
            _clip(track.velocity_y_per_s / config.velocity_scale_per_second, -1.0, 1.0),
            _clip(
                track.scale_change_per_s / config.scale_change_scale_per_second,
                -1.0,
                1.0,
            ),
            _clip(track.age_ms / config.track_age_scale_ms, 0.0, 1.0),
            _clip(track.missing_ms / config.missing_age_scale_ms, 0.0, 1.0),
            _clip(track.confidence, 0.0, 1.0),
            1.0 if track.association_reciprocal is True else 0.0,
            (
                0.0
                if association_cost is None or not math.isfinite(float(association_cost))
                else _clip(float(association_cost), 0.0, 1.0)
            ),
            (
                0.0
                if association_margin is None or not math.isfinite(float(association_margin))
                else _clip(float(association_margin), 0.0, 1.0)
            ),
        )


@dataclass(frozen=True, slots=True)
class SceneFrame:
    timestamp_ms: float
    cameras: tuple[SceneCamera, ...]
    body_relations: tuple[SceneBodyRelation, ...] = ()


@dataclass(frozen=True, slots=True)
class SceneFeatureSample:
    """One fixed-clock numeric passage sample."""

    timestamp_ms: float
    values: tuple[float, ...]
    # Body continuity is optional evidence. Feature-v2 models and historical
    # tracker-boundary replays legitimately construct scene-only samples.
    body_relation_values: tuple[tuple[float, ...], ...] = ()
    body_relation_mask: tuple[bool, ...] = ()
    lifecycle_values: tuple[tuple[float, ...], ...] = ()
    lifecycle_mask: tuple[bool, ...] = ()


class SceneFeaturePacker:
    """Pack one causal two-camera scene without pixels or identity."""

    def __init__(self, config: SceneFeatureConfig | None = None) -> None:
        self.config = config or SceneFeatureConfig()
        self._previous_visible: dict[CameraRole, set[Hashable]] = {
            role: set() for role in CAMERA_ROLES
        }

    def reset(self) -> None:
        for values in self._previous_visible.values():
            values.clear()

    def pack(self, frame: SceneFrame) -> tuple[float, ...]:
        by_role = {camera.camera_role: camera for camera in frame.cameras}
        if len(by_role) != len(frame.cameras):
            raise ValueError("scene frame contains a duplicate camera role")
        features: list[float] = []
        for role in CAMERA_ROLES:
            camera = by_role.get(
                role,
                SceneCamera(
                    camera_role=role,
                    source_observed=False,
                    source_age_ms=self.config.source_age_scale_ms,
                ),
            )
            features.extend(self._pack_camera(camera))
        if len(features) != self.config.feature_count:
            raise RuntimeError("scene feature packer emitted an unexpected feature count")
        return tuple(features)

    def _pack_camera(self, camera: SceneCamera) -> list[float]:
        config = self.config
        visible_tracks = (
            tuple(track for track in camera.tracks if track.visible)
            if camera.source_observed
            else ()
        )
        missing_tracks = (
            tuple(track for track in camera.tracks if not track.visible)
            if camera.source_observed and config.include_track_memory
            else ()
        )
        current_keys = {track.key for track in visible_tracks}
        previous_keys = self._previous_visible[camera.camera_role]
        births = current_keys - previous_keys
        losses = previous_keys - current_keys if camera.source_observed else set()
        if camera.source_observed:
            self._previous_visible[camera.camera_role] = set(current_keys)

        visible_cells: list[list[list[float]]] = [[] for _ in range(config.cell_count)]
        missing_cells: list[list[list[float]]] = [[] for _ in range(config.cell_count)]
        confidence_sum = 0.0
        for track in visible_tracks:
            center_x = _clip(track.center_x, 0.0, 1.0)
            center_y = _clip(track.center_y, 0.0, 1.0)
            row = min(config.grid_rows - 1, int(center_y * config.grid_rows))
            col = min(config.grid_cols - 1, int(center_x * config.grid_cols))
            margin = track.association_margin
            safe_margin = (
                0.0
                if margin is None or not math.isfinite(float(margin))
                else _clip(float(margin), 0.0, 1.0)
            )
            cost = track.association_cost
            safe_cost = (
                0.0
                if cost is None or not math.isfinite(float(cost))
                else _clip(float(cost), 0.0, 1.0)
            )
            confidence = _clip(track.confidence, 0.0, 1.0)
            visible_cells[row * config.grid_cols + col].append(
                [
                    confidence,
                    _clip(track.area, 0.0, 1.0),
                    _clip(track.box_height, 0.0, 1.0),
                    _clip(track.foot_y, 0.0, 1.0),
                    _clip(
                        track.velocity_x_per_s / config.velocity_scale_per_second,
                        -1.0,
                        1.0,
                    ),
                    _clip(
                        track.velocity_y_per_s / config.velocity_scale_per_second,
                        -1.0,
                        1.0,
                    ),
                    _clip(
                        track.scale_change_per_s / config.scale_change_scale_per_second,
                        -1.0,
                        1.0,
                    ),
                    _clip(track.age_ms / config.track_age_scale_ms, 0.0, 1.0),
                    1.0 if track.association_reciprocal is True else 0.0,
                    safe_cost,
                    safe_margin,
                ]
            )
            confidence_sum += confidence

        for track in missing_tracks:
            center_x = _clip(track.center_x, 0.0, 1.0)
            center_y = _clip(track.center_y, 0.0, 1.0)
            row = min(config.grid_rows - 1, int(center_y * config.grid_rows))
            col = min(config.grid_cols - 1, int(center_x * config.grid_cols))
            missing_cells[row * config.grid_cols + col].append(
                [
                    _clip(track.area, 0.0, 1.0),
                    _clip(track.box_height, 0.0, 1.0),
                    _clip(track.foot_y, 0.0, 1.0),
                    _clip(
                        track.velocity_x_per_s / config.velocity_scale_per_second,
                        -1.0,
                        1.0,
                    ),
                    _clip(
                        track.velocity_y_per_s / config.velocity_scale_per_second,
                        -1.0,
                        1.0,
                    ),
                    _clip(
                        track.scale_change_per_s / config.scale_change_scale_per_second,
                        -1.0,
                        1.0,
                    ),
                    _clip(track.age_ms / config.track_age_scale_ms, 0.0, 1.0),
                    _clip(track.missing_ms / config.missing_age_scale_ms, 0.0, 1.0),
                ]
            )

        features: list[float] = []
        for values in visible_cells:
            if not values:
                features.extend([0.0] * len(VISIBLE_CELL_FEATURES))
                continue
            features.append(_clip(len(values) / config.count_scale, 0.0, 1.0))
            for column in range(len(VISIBLE_CELL_FEATURES) - 1):
                features.append(sum(row[column] for row in values) / len(values))

        if config.include_track_memory:
            for values in missing_cells:
                if not values:
                    features.extend([0.0] * len(MISSING_CELL_FEATURES))
                    continue
                features.append(_clip(len(values) / config.count_scale, 0.0, 1.0))
                for column in range(len(MISSING_CELL_FEATURES) - 1):
                    features.append(sum(row[column] for row in values) / len(values))

        source_observed = bool(camera.source_observed)
        global_values = {
            "visible_count": _clip(len(current_keys) / config.count_scale, 0.0, 1.0),
            "missing_count": _clip(len(missing_tracks) / config.count_scale, 0.0, 1.0),
            "birth_count": _clip(len(births) / config.count_scale, 0.0, 1.0),
            "loss_count": _clip(len(losses) / config.count_scale, 0.0, 1.0),
            "mean_visible_confidence": (
                confidence_sum / max(1, len(visible_tracks)) if source_observed else 0.0
            ),
            "source_observed": 1.0 if source_observed else 0.0,
            "source_age": _clip(camera.source_age_ms / config.source_age_scale_ms, 0.0, 1.0),
        }
        features.extend(global_values[name] for name in config.camera_global_features)
        return features


class SceneFeatureStream:
    """Sample and retain the one production passage feature stream.

    Sampling happens before the stateful packer. That matters because births
    and losses are defined on the model clock, not on every camera tick. Live,
    replay, and synthetic training therefore see the same causal semantics.
    """

    def __init__(
        self,
        *,
        sample_hz: float = 15.0,
        history_ms: float = 4_000.0,
        config: SceneFeatureConfig | None = None,
        body_relation_config: SceneBodyRelationFeatureConfig | None = None,
        lifecycle_config: SceneLifecycleFeatureConfig | None = None,
    ) -> None:
        if sample_hz <= 0.0:
            raise ValueError("scene feature sample_hz must be positive")
        if history_ms <= 0.0:
            raise ValueError("scene feature history_ms must be positive")
        self.sample_hz = float(sample_hz)
        self.history_ms = float(history_ms)
        self.sample_interval_ms = 1_000.0 / self.sample_hz
        self.history_steps = int(math.ceil(self.history_ms * self.sample_hz / 1_000.0)) + 1
        self.packer = SceneFeaturePacker(config)
        self.body_relation_packer = SceneBodyRelationPacker(body_relation_config)
        self.lifecycle_packer = SceneLifecyclePacker(lifecycle_config)
        self._samples: deque[SceneFeatureSample] = deque(maxlen=self.history_steps)
        self._next_sample_ms: float | None = None
        self._last_observed_ms: float | None = None

    @property
    def config(self) -> SceneFeatureConfig:
        return self.packer.config

    @property
    def latest(self) -> SceneFeatureSample | None:
        return None if not self._samples else self._samples[-1]

    @property
    def samples(self) -> tuple[SceneFeatureSample, ...]:
        return tuple(self._samples)

    def reset(self) -> None:
        self.packer.reset()
        self.lifecycle_packer.reset()
        self._samples.clear()
        self._next_sample_ms = None
        self._last_observed_ms = None

    def observe(self, frame: SceneFrame) -> SceneFeatureSample | None:
        timestamp_ms = float(frame.timestamp_ms)
        if not math.isfinite(timestamp_ms):
            raise ValueError("scene feature timestamp must be finite")
        if self._last_observed_ms is not None and timestamp_ms < self._last_observed_ms - 1e-6:
            raise ValueError("scene feature timestamps must be monotonic")
        self._last_observed_ms = timestamp_ms

        if self._next_sample_ms is not None and timestamp_ms < self._next_sample_ms - 1e-6:
            return None

        body_relation_values, body_relation_mask = self.body_relation_packer.pack(
            frame.body_relations
        )
        lifecycle_values, lifecycle_mask = self.lifecycle_packer.pack(frame)
        sample = SceneFeatureSample(
            timestamp_ms=timestamp_ms,
            values=self.packer.pack(frame),
            body_relation_values=body_relation_values,
            body_relation_mask=body_relation_mask,
            lifecycle_values=lifecycle_values,
            lifecycle_mask=lifecycle_mask,
        )
        self._samples.append(sample)
        if self._next_sample_ms is None:
            self._next_sample_ms = timestamp_ms + self.sample_interval_ms
        else:
            while self._next_sample_ms <= timestamp_ms + 1e-6:
                self._next_sample_ms += self.sample_interval_ms
        return sample

    def padded_history(self) -> tuple[tuple[float, ...], ...]:
        """Return a fixed-length zero-left-padded model window."""

        zero = (0.0,) * self.config.feature_count
        missing = self.history_steps - len(self._samples)
        return (zero,) * missing + tuple(sample.values for sample in self._samples)

    def padded_body_relation_history(
        self,
    ) -> tuple[
        tuple[tuple[tuple[float, ...], ...], ...],
        tuple[tuple[bool, ...], ...],
    ]:
        """Return fixed-size left-padded relation-set history and validity mask."""

        config = self.body_relation_packer.config
        zero_row = (0.0,) * config.relation_feature_count
        zero_values = (zero_row,) * config.max_relations
        zero_mask = (False,) * config.max_relations
        missing = self.history_steps - len(self._samples)
        values = (zero_values,) * missing + tuple(
            sample.body_relation_values for sample in self._samples
        )
        masks = (zero_mask,) * missing + tuple(
            sample.body_relation_mask for sample in self._samples
        )
        return values, masks

    def padded_lifecycle_history(
        self,
    ) -> tuple[
        tuple[tuple[tuple[float, ...], ...], ...],
        tuple[tuple[bool, ...], ...],
    ]:
        """Return fixed-size left-padded lifecycle-set history and masks."""

        config = self.lifecycle_packer.config
        zero_row = (0.0,) * config.event_feature_count
        zero_values = (zero_row,) * config.max_events
        zero_mask = (False,) * config.max_events
        missing = self.history_steps - len(self._samples)
        values = (zero_values,) * missing + tuple(
            sample.lifecycle_values for sample in self._samples
        )
        masks = (zero_mask,) * missing + tuple(
            sample.lifecycle_mask for sample in self._samples
        )
        return values, masks


def scene_frame_from_continuity(
    update: ContinuityUpdate,
    *,
    timestamp_ms: float | None = None,
) -> SceneFrame:
    """Adapt the shared continuity boundary to passage numeric features."""

    decision_timestamp_ms = (
        float(timestamp_ms)
        if timestamp_ms is not None
        else max((source.timestamp_ms for source in update.sources), default=0.0)
    )
    tracks_by_role: dict[CameraRole, list[SceneTrack]] = {role: [] for role in CAMERA_ROLES}
    for track in update.tracks:
        area = track.box_width * track.box_height
        tracks_by_role[track.camera_role].append(
            SceneTrack(
                key=(track.slot_id, track.continuity_id),
                center_x=track.center_x,
                center_y=track.center_y,
                confidence=track.tracker_confidence,
                area=area,
                box_height=track.box_height,
                foot_y=track.foot_y,
                velocity_x_per_s=track.velocity_x_per_s,
                velocity_y_per_s=track.velocity_y_per_s,
                scale_change_per_s=track.scale_change_per_s,
                age_ms=track.age_ms,
                visible=track.visible,
                missing_ms=track.missing_ms,
                association_reciprocal=track.association_reciprocal,
                association_cost=track.association_cost,
                association_margin=track.association_margin,
            )
        )
    source_by_role = {source.camera_role: source for source in update.sources}
    cameras = tuple(
        SceneCamera(
            camera_role=role,
            source_observed=role in source_by_role,
            source_age_ms=(
                float("inf")
                if role not in source_by_role
                else max(0.0, decision_timestamp_ms - source_by_role[role].timestamp_ms)
            ),
            tracks=tuple(tracks_by_role[role]),
        )
        for role in CAMERA_ROLES
    )
    body_relations = tuple(
        SceneBodyRelation(
            inside=SceneBodyEndpoint(
                key=(relation.inside.slot_id, relation.inside.continuity_id),
                embedding_age_ms=relation.inside.embedding_age_ms,
                observation_age_ms=relation.inside.observation_age_ms,
                embedding_samples=relation.inside.embedding_samples,
                center_x=relation.inside.center_x,
                center_y=relation.inside.center_y,
                box_width=relation.inside.box_width,
                box_height=relation.inside.box_height,
                foot_y=relation.inside.foot_y,
                velocity_x_per_s=relation.inside.velocity_x_per_s,
                velocity_y_per_s=relation.inside.velocity_y_per_s,
                scale_change_per_s=relation.inside.scale_change_per_s,
                age_ms=relation.inside.age_ms,
                tracker_confidence=relation.inside.tracker_confidence,
                association_cost=relation.inside.association_cost,
                association_margin=relation.inside.association_margin,
                association_reciprocal=relation.inside.association_reciprocal,
            ),
            outside=SceneBodyEndpoint(
                key=(relation.outside.slot_id, relation.outside.continuity_id),
                embedding_age_ms=relation.outside.embedding_age_ms,
                observation_age_ms=relation.outside.observation_age_ms,
                embedding_samples=relation.outside.embedding_samples,
                center_x=relation.outside.center_x,
                center_y=relation.outside.center_y,
                box_width=relation.outside.box_width,
                box_height=relation.outside.box_height,
                foot_y=relation.outside.foot_y,
                velocity_x_per_s=relation.outside.velocity_x_per_s,
                velocity_y_per_s=relation.outside.velocity_y_per_s,
                scale_change_per_s=relation.outside.scale_change_per_s,
                age_ms=relation.outside.age_ms,
                tracker_confidence=relation.outside.tracker_confidence,
                association_cost=relation.outside.association_cost,
                association_margin=relation.outside.association_margin,
                association_reciprocal=relation.outside.association_reciprocal,
            ),
            similarity=relation.similarity,
        )
        for relation in update.body_relations
    )
    return SceneFrame(
        timestamp_ms=decision_timestamp_ms,
        cameras=cameras,
        body_relations=body_relations,
    )
