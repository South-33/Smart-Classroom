from __future__ import annotations

from dataclasses import dataclass
import itertools
from typing import Iterable, Literal, Sequence

import numpy as np

from pipeline.production.types import PersonTrack


CameraRole = Literal["inside", "outside"]


@dataclass(frozen=True, slots=True)
class ContinuityStream:
    """One camera-local tracker update.

    This boundary deliberately carries no frame pixels, enrolled identity, or
    passage decision state.
    """

    slot_id: str
    camera_role: CameraRole
    frame_index: int
    timestamp_ms: float
    frame_size: tuple[int, int]
    tracks: tuple[PersonTrack, ...]


@dataclass(frozen=True, slots=True)
class ContinuityTrack:
    """Anonymous bounded tracklet state shared by downstream consumers."""

    continuity_id: str
    slot_id: str
    camera_role: CameraRole
    raw_track_id: int
    frame_index: int
    timestamp_ms: float
    last_observed_at_ms: float
    visible: bool
    missing_ms: float
    bbox: tuple[int, int, int, int]
    center_x: float
    center_y: float
    box_width: float
    box_height: float
    foot_y: float
    velocity_x_per_s: float
    velocity_y_per_s: float
    scale_change_per_s: float
    age_ms: float
    observations: int
    tracker_confidence: float
    association_stage: str | None
    association_cost: float | None
    association_margin: float | None
    association_reciprocal: bool | None
    pose_present: bool = False
    recent_pose: bool = False
    pose_age_ms: float | None = None
    visibility_age_ms: float = 0.0
    visibility_observations: int = 0


@dataclass(frozen=True, slots=True)
class ContinuitySource:
    slot_id: str
    camera_role: CameraRole
    frame_index: int
    timestamp_ms: float


@dataclass(frozen=True, slots=True)
class ContinuityBodyEndpoint:
    """Last bounded physical state associated with one private body gallery."""

    continuity_id: str
    slot_id: str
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
class ContinuityBodyRelation:
    """Soft anonymous body-ReID evidence for one cross-camera tracklet pair.

    This is not a same-person decision. Raw embeddings and galleries stay
    private to ``ContinuityOwner``; consumers receive only a bounded similarity
    summary plus the last physical endpoint state needed to interpret it after
    the normal short missing-track memory has expired.
    """

    inside: ContinuityBodyEndpoint
    outside: ContinuityBodyEndpoint
    similarity: float

    @property
    def inside_continuity_id(self) -> str:
        return self.inside.continuity_id

    @property
    def inside_slot_id(self) -> str:
        return self.inside.slot_id

    @property
    def outside_continuity_id(self) -> str:
        return self.outside.continuity_id

    @property
    def outside_slot_id(self) -> str:
        return self.outside.slot_id

    @property
    def inside_embedding_age_ms(self) -> float:
        return self.inside.embedding_age_ms

    @property
    def outside_embedding_age_ms(self) -> float:
        return self.outside.embedding_age_ms

    @property
    def inside_observation_age_ms(self) -> float:
        return self.inside.observation_age_ms

    @property
    def outside_observation_age_ms(self) -> float:
        return self.outside.observation_age_ms

    @property
    def inside_embedding_samples(self) -> int:
        return self.inside.embedding_samples

    @property
    def outside_embedding_samples(self) -> int:
        return self.outside.embedding_samples


@dataclass(frozen=True, slots=True)
class ContinuityUpdate:
    sources: tuple[ContinuitySource, ...]
    tracks: tuple[ContinuityTrack, ...]
    body_relations: tuple[ContinuityBodyRelation, ...] = ()

    @property
    def observed_slots(self) -> tuple[str, ...]:
        return tuple(source.slot_id for source in self.sources)


@dataclass(slots=True)
class _Tracklet:
    continuity_id: str
    slot_id: str
    camera_role: CameraRole
    raw_track_id: int
    first_timestamp_ms: float
    last_timestamp_ms: float
    frame_index: int
    bbox: tuple[int, int, int, int]
    frame_size: tuple[int, int]
    tracker_confidence: float
    association_stage: str | None
    association_cost: float | None
    association_margin: float | None
    association_reciprocal: bool | None
    pose_present: bool
    last_pose_timestamp_ms: float | None
    observations: int = 1
    visible: bool = True
    visibility_started_ms: float = 0.0
    visibility_observations: int = 1
    velocity_x_per_s: float = 0.0
    velocity_y_per_s: float = 0.0
    scale_change_per_s: float = 0.0

    def update(self, stream: ContinuityStream, track: PersonTrack) -> None:
        if not self.visible:
            self.visibility_started_ms = float(stream.timestamp_ms)
            self.visibility_observations = 0
        self.visible = True
        old_center_x, old_center_y, _old_width, old_height, _old_foot = _geometry(
            self.bbox,
            self.frame_size,
        )
        new_center_x, new_center_y, _new_width, new_height, _new_foot = _geometry(
            track.bbox,
            stream.frame_size,
        )
        elapsed_s = max(0.0, (stream.timestamp_ms - self.last_timestamp_ms) / 1_000.0)
        if elapsed_s > 0.0:
            self.velocity_x_per_s = (new_center_x - old_center_x) / elapsed_s
            self.velocity_y_per_s = (new_center_y - old_center_y) / elapsed_s
            self.scale_change_per_s = (new_height - old_height) / elapsed_s
        self.last_timestamp_ms = float(stream.timestamp_ms)
        self.frame_index = int(stream.frame_index)
        self.bbox = track.bbox
        self.frame_size = stream.frame_size
        self.tracker_confidence = float(track.confidence)
        self.association_stage = track.association_stage
        self.association_cost = track.association_cost
        self.association_margin = track.association_margin
        self.association_reciprocal = track.association_reciprocal
        self.pose_present = track.pose_keypoints is not None
        if self.pose_present:
            self.last_pose_timestamp_ms = float(stream.timestamp_ms)
        self.observations += 1
        self.visibility_observations += 1


@dataclass(slots=True)
class _BodyEvidence:
    tracklet: _Tracklet
    samples: list[tuple[float, np.ndarray]]


class ContinuityOwner:
    """Own anonymous physical continuity and optional soft body evidence.

    TrackTrack still owns observation association. This class adds only normalized
    trajectory state and a bounded missing-track memory so recognition,
    passage, and diagnostics can consume the same physical features. Optional
    body embeddings stay private here and are exposed only as soft anonymous
    cross-camera relation summaries. This owner never decides a passage or
    enrolled identity.
    """

    def __init__(
        self,
        *,
        run_id: str | None = None,
        missing_retention_ms: float = 2_000.0,
        body_evidence_retention_ms: float = 10_000.0,
        recent_pose_halo_ms: float = 200.0,
        body_gallery_size: int = 5,
        body_similarity_top_k: int = 5,
        max_body_tracklets_per_role: int = 8,
    ) -> None:
        if missing_retention_ms <= 0.0:
            raise ValueError("missing_retention_ms must be positive")
        if body_evidence_retention_ms <= 0.0:
            raise ValueError("body_evidence_retention_ms must be positive")
        if recent_pose_halo_ms <= 0.0:
            raise ValueError("recent_pose_halo_ms must be positive")
        if body_gallery_size <= 0:
            raise ValueError("body_gallery_size must be positive")
        if body_similarity_top_k <= 0:
            raise ValueError("body_similarity_top_k must be positive")
        if max_body_tracklets_per_role <= 0:
            raise ValueError("max_body_tracklets_per_role must be positive")
        self.run_id = None if run_id is None else str(run_id)
        self.missing_retention_ms = float(missing_retention_ms)
        self.body_evidence_retention_ms = float(body_evidence_retention_ms)
        self.recent_pose_halo_ms = float(recent_pose_halo_ms)
        self.body_gallery_size = int(body_gallery_size)
        self.body_similarity_top_k = int(body_similarity_top_k)
        self.max_body_tracklets_per_role = int(max_body_tracklets_per_role)
        self._tracklets: dict[tuple[str, int], _Tracklet] = {}
        self._tracklets_by_continuity: dict[str, _Tracklet] = {}
        self._body_evidence: dict[str, _BodyEvidence] = {}
        self._body_embedding_dim: int | None = None
        self._next_continuity = itertools.count()

    def observe(self, streams: Iterable[ContinuityStream]) -> ContinuityUpdate:
        prepared = tuple(streams)
        observed_slots = {stream.slot_id for stream in prepared}
        active_keys: set[tuple[str, int]] = set()

        for stream in prepared:
            width, height = stream.frame_size
            if width <= 0 or height <= 0:
                raise ValueError("continuity frame size must be positive")
            for track in stream.tracks:
                key = (stream.slot_id, int(track.track_id))
                active_keys.add(key)
                tracklet = self._tracklets.get(key)
                if tracklet is None:
                    tracklet = self._new_tracklet(stream, track)
                    self._tracklets[key] = tracklet
                    self._tracklets_by_continuity[tracklet.continuity_id] = tracklet
                else:
                    tracklet.update(stream, track)

        now_by_slot = {stream.slot_id: float(stream.timestamp_ms) for stream in prepared}
        for key, tracklet in list(self._tracklets.items()):
            if key[0] not in observed_slots or key in active_keys:
                continue
            # Recent-pose state covers estimator flicker only. A missing person
            # observation immediately breaks the halo, even though the short
            # tracklet itself remains retained for physical continuity.
            tracklet.pose_present = False
            tracklet.last_pose_timestamp_ms = None
            tracklet.visible = False
            missing_ms = max(0.0, now_by_slot[key[0]] - tracklet.last_timestamp_ms)
            if missing_ms > self.missing_retention_ms:
                self._tracklets.pop(key, None)
                self._tracklets_by_continuity.pop(tracklet.continuity_id, None)

        snapshots: list[ContinuityTrack] = []
        for key, tracklet in sorted(self._tracklets.items()):
            if key[0] not in observed_slots:
                continue
            timestamp_ms = now_by_slot[key[0]]
            snapshots.append(
                self._snapshot(
                    tracklet,
                    timestamp_ms=timestamp_ms,
                    visible=key in active_keys,
                )
            )
        decision_timestamp_ms = max(now_by_slot.values(), default=None)
        return ContinuityUpdate(
            sources=tuple(
                ContinuitySource(
                    slot_id=stream.slot_id,
                    camera_role=stream.camera_role,
                    frame_index=stream.frame_index,
                    timestamp_ms=stream.timestamp_ms,
                )
                for stream in sorted(prepared, key=lambda item: item.slot_id)
            ),
            tracks=tuple(snapshots),
            body_relations=(
                ()
                if decision_timestamp_ms is None
                else self.body_relations(timestamp_ms=decision_timestamp_ms)
            ),
        )

    def clear(self) -> None:
        self._tracklets.clear()
        self._tracklets_by_continuity.clear()
        self._body_evidence.clear()
        self._body_embedding_dim = None

    def continuity_id_for_raw(self, slot_id: str, raw_track_id: int) -> str | None:
        """Return the current anonymous continuity token for one raw tracker ID."""

        tracklet = self._tracklets.get((str(slot_id), int(raw_track_id)))
        return None if tracklet is None else tracklet.continuity_id

    def record_body_embedding(
        self,
        continuity_id: str,
        *,
        timestamp_ms: float,
        embedding: Sequence[float] | np.ndarray,
    ) -> bool:
        """Cache one body embedding without exposing it outside this owner.

        The caller must bind the result to the continuity token captured when
        the crop/request was created. A late result for an expired or reused raw
        tracker ID is therefore dropped instead of being attached by raw ID.
        """

        tracklet = self._tracklets_by_continuity.get(str(continuity_id))
        if tracklet is None:
            return False
        timestamp = float(timestamp_ms)
        if not np.isfinite(timestamp):
            raise ValueError("body embedding timestamp must be finite")
        if (
            timestamp < tracklet.first_timestamp_ms - 1e-6
            or timestamp > tracklet.last_timestamp_ms + 1e-6
        ):
            return False

        vector = np.asarray(embedding, dtype=np.float32)
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError("body embedding must be a non-empty 1-D vector")
        if not bool(np.isfinite(vector).all()):
            raise ValueError("body embedding must contain only finite values")
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            raise ValueError("body embedding norm must be positive")
        if self._body_embedding_dim is None:
            self._body_embedding_dim = int(vector.size)
        elif int(vector.size) != self._body_embedding_dim:
            raise ValueError("body embedding dimension changed within one continuity owner")

        normalized = np.ascontiguousarray(vector / norm, dtype=np.float32)
        state = self._body_evidence.get(tracklet.continuity_id)
        if state is None:
            state = _BodyEvidence(tracklet=tracklet, samples=[])
            self._body_evidence[tracklet.continuity_id] = state
        state.samples.append((timestamp, normalized))
        state.samples.sort(key=lambda item: item[0])
        if len(state.samples) > self.body_gallery_size:
            del state.samples[: len(state.samples) - self.body_gallery_size]
        return True

    def body_relations(self, *, timestamp_ms: float) -> tuple[ContinuityBodyRelation, ...]:
        """Publish bounded cached cross-camera body evidence at one decision clock."""

        timestamp = float(timestamp_ms)
        if not np.isfinite(timestamp):
            raise ValueError("body relation timestamp must be finite")
        self._prune_body_evidence(timestamp)
        inside = self._body_states_for_role("inside")
        outside = self._body_states_for_role("outside")
        relations: list[ContinuityBodyRelation] = []
        for inside_state in inside:
            for outside_state in outside:
                inside_latest = inside_state.samples[-1][0]
                outside_latest = outside_state.samples[-1][0]
                relations.append(
                    ContinuityBodyRelation(
                        inside=self._body_endpoint(
                            inside_state,
                            timestamp_ms=timestamp,
                            latest_embedding_ms=inside_latest,
                        ),
                        outside=self._body_endpoint(
                            outside_state,
                            timestamp_ms=timestamp,
                            latest_embedding_ms=outside_latest,
                        ),
                        similarity=self._body_similarity(inside_state, outside_state),
                    )
                )
        relations.sort(
            key=lambda relation: (
                relation.inside_slot_id,
                relation.inside_continuity_id,
                relation.outside_slot_id,
                relation.outside_continuity_id,
            )
        )
        return tuple(relations)

    @staticmethod
    def _body_endpoint(
        state: _BodyEvidence,
        *,
        timestamp_ms: float,
        latest_embedding_ms: float,
    ) -> ContinuityBodyEndpoint:
        tracklet = state.tracklet
        center_x, center_y, box_width, box_height, foot_y = _geometry(
            tracklet.bbox,
            tracklet.frame_size,
        )
        return ContinuityBodyEndpoint(
            continuity_id=tracklet.continuity_id,
            slot_id=tracklet.slot_id,
            embedding_age_ms=max(0.0, timestamp_ms - latest_embedding_ms),
            observation_age_ms=max(0.0, timestamp_ms - tracklet.last_timestamp_ms),
            embedding_samples=len(state.samples),
            center_x=center_x,
            center_y=center_y,
            box_width=box_width,
            box_height=box_height,
            foot_y=foot_y,
            velocity_x_per_s=tracklet.velocity_x_per_s,
            velocity_y_per_s=tracklet.velocity_y_per_s,
            scale_change_per_s=tracklet.scale_change_per_s,
            age_ms=max(0.0, tracklet.last_timestamp_ms - tracklet.first_timestamp_ms),
            tracker_confidence=tracklet.tracker_confidence,
            association_cost=tracklet.association_cost,
            association_margin=tracklet.association_margin,
            association_reciprocal=tracklet.association_reciprocal,
        )

    def _prune_body_evidence(self, timestamp_ms: float) -> None:
        cutoff = float(timestamp_ms) - self.body_evidence_retention_ms
        for continuity_id, state in list(self._body_evidence.items()):
            state.samples[:] = [
                (sample_ms, vector)
                for sample_ms, vector in state.samples
                if sample_ms >= cutoff - 1e-6
            ]
            if not state.samples:
                self._body_evidence.pop(continuity_id, None)

    def _body_states_for_role(self, role: CameraRole) -> tuple[_BodyEvidence, ...]:
        states = [
            state
            for state in self._body_evidence.values()
            if state.tracklet.camera_role == role and state.samples
        ]
        states.sort(
            key=lambda state: (
                -state.tracklet.last_timestamp_ms,
                state.tracklet.slot_id,
                state.tracklet.continuity_id,
            )
        )
        return tuple(states[: self.max_body_tracklets_per_role])

    def _body_similarity(self, first: _BodyEvidence, second: _BodyEvidence) -> float:
        first_gallery = np.stack([vector for _timestamp, vector in first.samples])
        second_gallery = np.stack([vector for _timestamp, vector in second.samples])
        scores = np.sort((first_gallery @ second_gallery.T).reshape(-1))[::-1]
        count = min(self.body_similarity_top_k, int(scores.size))
        return float(np.mean(scores[:count]))

    def _new_tracklet(self, stream: ContinuityStream, track: PersonTrack) -> _Tracklet:
        return _Tracklet(
            continuity_id=self._new_continuity_id(),
            slot_id=stream.slot_id,
            camera_role=stream.camera_role,
            raw_track_id=int(track.track_id),
            first_timestamp_ms=float(stream.timestamp_ms),
            last_timestamp_ms=float(stream.timestamp_ms),
            frame_index=int(stream.frame_index),
            bbox=track.bbox,
            frame_size=stream.frame_size,
            tracker_confidence=float(track.confidence),
            association_stage=track.association_stage,
            association_cost=track.association_cost,
            association_margin=track.association_margin,
            association_reciprocal=track.association_reciprocal,
            pose_present=track.pose_keypoints is not None,
            last_pose_timestamp_ms=(
                float(stream.timestamp_ms) if track.pose_keypoints is not None else None
            ),
            visible=True,
            visibility_started_ms=float(stream.timestamp_ms),
            visibility_observations=1,
        )

    def _snapshot(
        self,
        tracklet: _Tracklet,
        *,
        timestamp_ms: float,
        visible: bool,
    ) -> ContinuityTrack:
        center_x, center_y, box_width, box_height, foot_y = _geometry(
            tracklet.bbox,
            tracklet.frame_size,
        )
        missing_ms = 0.0 if visible else max(0.0, timestamp_ms - tracklet.last_timestamp_ms)
        pose_age_ms = (
            None
            if tracklet.last_pose_timestamp_ms is None
            else max(0.0, float(timestamp_ms) - tracklet.last_pose_timestamp_ms)
        )
        pose_present = bool(visible and tracklet.pose_present)
        recent_pose = bool(
            visible
            and pose_age_ms is not None
            and pose_age_ms <= self.recent_pose_halo_ms + 1e-6
        )
        return ContinuityTrack(
            continuity_id=tracklet.continuity_id,
            slot_id=tracklet.slot_id,
            camera_role=tracklet.camera_role,
            raw_track_id=tracklet.raw_track_id,
            frame_index=tracklet.frame_index,
            timestamp_ms=float(timestamp_ms),
            last_observed_at_ms=tracklet.last_timestamp_ms,
            visible=visible,
            missing_ms=missing_ms,
            bbox=tracklet.bbox,
            center_x=center_x,
            center_y=center_y,
            box_width=box_width,
            box_height=box_height,
            foot_y=foot_y,
            velocity_x_per_s=tracklet.velocity_x_per_s,
            velocity_y_per_s=tracklet.velocity_y_per_s,
            scale_change_per_s=tracklet.scale_change_per_s,
            age_ms=max(0.0, tracklet.last_timestamp_ms - tracklet.first_timestamp_ms),
            observations=tracklet.observations,
            visibility_age_ms=(
                max(0.0, tracklet.last_timestamp_ms - tracklet.visibility_started_ms)
                if visible
                else 0.0
            ),
            visibility_observations=(tracklet.visibility_observations if visible else 0),
            tracker_confidence=tracklet.tracker_confidence,
            association_stage=tracklet.association_stage,
            association_cost=tracklet.association_cost,
            association_margin=tracklet.association_margin,
            association_reciprocal=tracklet.association_reciprocal,
            pose_present=pose_present,
            recent_pose=recent_pose,
            pose_age_ms=pose_age_ms,
        )

    def _new_continuity_id(self) -> str:
        suffix = next(self._next_continuity)
        prefix = "continuity" if self.run_id is None else f"continuity:{self.run_id}"
        return f"{prefix}:{suffix}"


def _geometry(
    bbox: tuple[int, int, int, int],
    frame_size: tuple[int, int],
) -> tuple[float, float, float, float, float]:
    width, height = frame_size
    x1, y1, x2, y2 = bbox
    box_width = max(0, x2 - x1) / width
    box_height = max(0, y2 - y1) / height
    return (
        ((x1 + x2) * 0.5) / width,
        ((y1 + y2) * 0.5) / height,
        box_width,
        box_height,
        y2 / height,
    )
