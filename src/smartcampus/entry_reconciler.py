from __future__ import annotations

from dataclasses import asdict, dataclass, field
import uuid


ENTRY = "entry"
INSIDE = "inside"
OUTSIDE = "outside"
PENDING = "pending"
PROVISIONAL = "provisional"
CONFIRMED = "confirmed"
REJECTED = "rejected"
EXPIRED = "expired"


@dataclass(slots=True)
class ReconcilerConfig:
    confirmation_window_ms: float = 2 * 60 * 60 * 1000.0
    inside_confirm_window_ms: float = 60 * 1000.0
    medium_inside_confirm_window_ms: float = 45 * 1000.0
    inside_presence_stale_ms: float = 60 * 1000.0
    contradiction_window_ms: float = 10 * 60 * 1000.0
    min_pending_confidence: float = 0.25
    min_confirmable_pending_confidence: float = 0.45
    strong_pending_confidence: float = 0.80
    provisional_settlement_ms: float = 10 * 60 * 1000.0
    direct_confirm_threshold: float = 0.98
    allow_direct_confirmation: bool = False
    inside_confirm_threshold: float = 0.72
    outside_reject_threshold: float = 0.72
    ambiguous_candidate_gap_ms: float = 30 * 1000.0
    match_recency_weight: float = 0.88
    allow_anonymous_handoff: bool = True
    anonymous_confirm_window_ms: float = 30 * 1000.0
    anonymous_min_confidence: float = 0.45
    anonymous_match_penalty: float = 0.04
    identity_episode_merge_ms: float = 60 * 1000.0
    motion_handoff_window_ms: float = 8 * 1000.0
    motion_min_pending_confidence: float = 0.01
    motion_min_confirmable_pending_confidence: float = 0.01
    min_handoff_delay_ms: float = 100.0
    max_lateral_distance_m: float = 0.85


@dataclass(slots=True)
class EntryHypothesis:
    camera_id: str
    track_id: int
    timestamp_ms: float
    frame_index: int
    confidence: float
    identity_key: str | None = None
    label: str | None = None
    evidence: str = ""
    source: str = "passage"
    event_id: str | None = None
    handoff_x_m: float | None = None
    door_id: str | None = None


@dataclass(slots=True)
class PresenceObservation:
    camera_id: str
    camera_role: str
    timestamp_ms: float
    frame_index: int
    confidence: float
    identity_key: str | None = None
    label: str | None = None
    track_id: int | None = None
    evidence: str = ""
    doorway_arrival: bool = False
    handoff_x_m: float | None = None
    door_id: str | None = None


@dataclass(slots=True)
class ReconciledEntryEvent:
    event_id: str
    status: str
    direction: str
    confidence: float
    created_at_ms: float
    updated_at_ms: float
    first_seen_frame_index: int
    last_update_frame_index: int
    doorway_camera_id: str
    doorway_track_id: int
    identity_key: str | None
    label: str | None
    source: str = "passage"
    evidence: list[dict[str, object]] = field(default_factory=list)
    confirmed_by_camera_id: str | None = None
    confirmed_by_track_id: int | None = None
    rejected_by_camera_id: str | None = None
    rejected_by_track_id: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class DoorEntryReconciler:
    """Reconcile uncertain doorway observations with later room-presence evidence.

    This intentionally does not force every doorway track into entry/not-entry.
    A partial doorway observation becomes a pending entry hypothesis; a later
    inside-camera observation for the same identity confirms it. Ambiguous or
    unidentifiable hypotheses can stay pending and then expire instead of
    creating a wrong count.
    """

    def __init__(self, config: ReconcilerConfig | None = None) -> None:
        self.config = config or ReconcilerConfig()
        self.events: dict[str, ReconciledEntryEvent] = {}
        self._pending_by_identity: dict[str, list[str]] = {}
        self._pending_unidentified: list[str] = []
        self._last_inside_seen_by_identity: dict[str, float] = {}
        self._consumed_inside_tracks: set[tuple[str, int]] = set()

    def add_entry_hypothesis(self, hypothesis: EntryHypothesis) -> ReconciledEntryEvent | None:
        confidence = max(0.0, min(1.0, float(hypothesis.confidence)))
        minimum_confidence = (
            self.config.motion_min_pending_confidence
            if hypothesis.source == "paired_motion"
            else self.config.min_pending_confidence
        )
        if confidence < minimum_confidence:
            return None
        identity_key = _clean_key(hypothesis.identity_key)
        if identity_key is not None:
            merged = self._merge_identity_episode(identity_key, hypothesis, confidence)
            if merged is not None:
                return merged

        event_id = hypothesis.event_id or f"entry-{uuid.uuid4().hex[:12]}"
        status = (
            CONFIRMED
            if self.config.allow_direct_confirmation and confidence >= self.config.direct_confirm_threshold
            else PENDING
        )
        event = ReconciledEntryEvent(
            event_id=event_id,
            status=status,
            direction=ENTRY,
            confidence=confidence,
            created_at_ms=float(hypothesis.timestamp_ms),
            updated_at_ms=float(hypothesis.timestamp_ms),
            first_seen_frame_index=int(hypothesis.frame_index),
            last_update_frame_index=int(hypothesis.frame_index),
            doorway_camera_id=hypothesis.camera_id,
            doorway_track_id=int(hypothesis.track_id),
            identity_key=identity_key,
            label=hypothesis.label,
            source=hypothesis.source,
            evidence=[
                {
                    "kind": (
                        "outside_motion_approach"
                        if hypothesis.source == "paired_motion"
                        else "doorway_hypothesis"
                    ),
                    "camera_id": hypothesis.camera_id,
                    "track_id": int(hypothesis.track_id),
                    "timestamp_ms": float(hypothesis.timestamp_ms),
                    "frame_index": int(hypothesis.frame_index),
                    "confidence": confidence,
                    "evidence": hypothesis.evidence,
                }
            ],
        )
        self.events[event_id] = event
        if event.status in {PENDING, PROVISIONAL}:
            if event.identity_key is not None:
                self._pending_by_identity.setdefault(event.identity_key, []).append(event_id)
            else:
                self._pending_unidentified.append(event_id)
        return event

    def _merge_identity_episode(
        self,
        identity_key: str,
        hypothesis: EntryHypothesis,
        confidence: float,
    ) -> ReconciledEntryEvent | None:
        timestamp_ms = float(hypothesis.timestamp_ms)
        group = _camera_group(hypothesis.camera_id)
        for event in self._open_candidates(identity_key, timestamp_ms, window_ms=self.config.identity_episode_merge_ms):
            if event.status != PENDING:
                continue
            if event.source != hypothesis.source:
                continue
            if _camera_group(event.doorway_camera_id) != group:
                continue
            event.confidence = max(event.confidence, confidence)
            event.updated_at_ms = max(event.updated_at_ms, timestamp_ms)
            event.last_update_frame_index = max(event.last_update_frame_index, int(hypothesis.frame_index))
            event.evidence.append(
                {
                    "kind": "merged_doorway_hypothesis",
                    "camera_id": hypothesis.camera_id,
                    "track_id": int(hypothesis.track_id),
                    "timestamp_ms": timestamp_ms,
                    "frame_index": int(hypothesis.frame_index),
                    "confidence": confidence,
                    "evidence": hypothesis.evidence,
                    "reason": "same identity and doorway within one physical entry episode",
                }
            )
            return event
        return None

    def observe_presence(self, observation: PresenceObservation) -> list[ReconciledEntryEvent]:
        identity_key = _clean_key(observation.identity_key)
        if identity_key is None:
            return []
        if observation.camera_role == "inside_cam":
            previous_inside_ms = self._last_inside_seen_by_identity.get(identity_key)
            updated = self._confirm_from_inside(identity_key, observation, previous_inside_ms=previous_inside_ms)
            self._last_inside_seen_by_identity[identity_key] = max(
                float(observation.timestamp_ms),
                float(previous_inside_ms if previous_inside_ms is not None else observation.timestamp_ms),
            )
            return updated
        if observation.camera_role == "outside_cam":
            return self._reject_from_outside(identity_key, observation)
        return []

    def observe_doorway_arrival(self, observation: PresenceObservation) -> list[ReconciledEntryEvent]:
        """Confirm one pending approach with one new inside doorway arrival.

        Unlike generic presence reconciliation, this path may be anonymous. The
        motion classifier has already established that the inside track starts
        at the doorway handoff and moves away into the room.
        """

        if observation.camera_role != "inside_cam" or not observation.doorway_arrival:
            return []
        if observation.confidence < self.config.inside_confirm_threshold:
            return []
        if observation.track_id is None:
            return []
        observation_key = (observation.camera_id, int(observation.track_id))
        if observation_key in self._consumed_inside_tracks:
            return []
        candidate = self._motion_handoff_candidate(observation)
        if candidate is None:
            return []

        identity_key = _clean_key(observation.identity_key)
        if candidate.identity_key is None and identity_key is not None:
            self._attach_identity(candidate, identity_key)
        candidate.status = CONFIRMED
        candidate.updated_at_ms = float(observation.timestamp_ms)
        candidate.last_update_frame_index = int(observation.frame_index)
        candidate.confidence = _combine_confidence(candidate.confidence, observation.confidence)
        candidate.confirmed_by_camera_id = observation.camera_id
        candidate.confirmed_by_track_id = int(observation.track_id)
        candidate.label = observation.label or candidate.label
        candidate.evidence.append(_observation_evidence("inside_motion_confirmation", observation))
        self._drop_pending_index(candidate)
        self._consumed_inside_tracks.add(observation_key)
        return [candidate]

    def _motion_handoff_candidate(self, observation: PresenceObservation) -> ReconciledEntryEvent | None:
        timestamp_ms = float(observation.timestamp_ms)
        identity_key = _clean_key(observation.identity_key)
        camera_group = _camera_group(observation.camera_id)
        window_ms = min(self.config.confirmation_window_ms, self.config.motion_handoff_window_ms)
        candidates: list[ReconciledEntryEvent] = []
        for event in self.events.values():
            if event.status != PENDING:
                continue
            if _camera_group(event.doorway_camera_id) != camera_group:
                continue
            age_ms = timestamp_ms - event.created_at_ms
            if age_ms < self.config.min_handoff_delay_ms or age_ms > window_ms:
                continue

            # Door ID matching
            first_ev = event.evidence[0] if event.evidence else {}
            event_door = first_ev.get("door_id")
            if observation.door_id is not None and event_door is not None:
                if str(observation.door_id) != str(event_door):
                    continue

            # Spatio-temporal lateral position matching (|x_out - x_in| <= max_lateral_distance_m)
            event_x = first_ev.get("handoff_x_m")
            if observation.handoff_x_m is not None and event_x is not None:
                dx = abs(float(observation.handoff_x_m) - float(event_x))
                if dx > self.config.max_lateral_distance_m:
                    continue

            minimum_confidence = (
                self.config.motion_min_confirmable_pending_confidence
                if event.source == "paired_motion"
                else self.config.min_confirmable_pending_confidence
            )
            if event.confidence < minimum_confidence:
                continue
            if identity_key is not None and event.identity_key not in {None, identity_key}:
                continue
            candidates.append(event)
        if not candidates:
            return None

        identity_matches = [event for event in candidates if identity_key is not None and event.identity_key == identity_key]
        if len(identity_matches) == 1:
            return identity_matches[0]
        if len(identity_matches) > 1:
            candidates = identity_matches

        # The physical pilot normally passes one person at a time. Anonymous
        # arrivals therefore consume pending approaches FIFO. A duplicate or
        # fragmented inside track cannot consume another event because its
        # (camera, track) key is remembered above.
        candidates.sort(key=lambda event: (event.created_at_ms, event.event_id))
        return candidates[0]

    def prune_stale_events(self, now_ms: float) -> int:
        """Evict stale terminal events older than confirmation_window_ms to prevent memory leaks."""
        ttl_ms = self.config.confirmation_window_ms
        expired_ids = [
            event_id for event_id, event in self.events.items()
            if event.status in {CONFIRMED, REJECTED, EXPIRED} and (now_ms - event.updated_at_ms) > ttl_ms
        ]
        for event_id in expired_ids:
            del self.events[event_id]
        return len(expired_ids)

    def expire_stale(self, now_ms: float) -> list[ReconciledEntryEvent]:
        updated = self.finalize_provisional(now_ms)
        expired: list[ReconciledEntryEvent] = []
        for event in list(self.events.values()):
            if event.status != PENDING:
                continue
            if now_ms - event.created_at_ms <= self.config.confirmation_window_ms:
                continue
            event.status = EXPIRED
            event.updated_at_ms = float(now_ms)
            event.evidence.append(
                {
                    "kind": "expired",
                    "timestamp_ms": float(now_ms),
                    "reason": "no matching inside-camera observation in confirmation window",
                }
            )
            self._drop_pending_index(event)
            expired.append(event)
        return updated + expired

    def finalize_provisional(self, now_ms: float) -> list[ReconciledEntryEvent]:
        finalized: list[ReconciledEntryEvent] = []
        for event in list(self.events.values()):
            if event.status != PROVISIONAL:
                continue
            if now_ms - event.updated_at_ms < self.config.provisional_settlement_ms:
                continue
            event.status = CONFIRMED
            event.updated_at_ms = float(now_ms)
            event.last_update_frame_index = max(event.last_update_frame_index, event.first_seen_frame_index)
            event.evidence.append(
                {
                    "kind": "settled_confirmation",
                    "timestamp_ms": float(now_ms),
                    "reason": "inside-camera confirmation survived the contradiction window",
                }
            )
            self._drop_pending_index(event)
            finalized.append(event)
        return finalized

    def pending_events(self) -> list[ReconciledEntryEvent]:
        return [event for event in self.events.values() if event.status == PENDING]

    def confirmed_events(self) -> list[ReconciledEntryEvent]:
        return [event for event in self.events.values() if event.status == CONFIRMED]

    def _confirm_from_inside(
        self,
        identity_key: str,
        observation: PresenceObservation,
        *,
        previous_inside_ms: float | None,
    ) -> list[ReconciledEntryEvent]:
        if observation.confidence < self.config.inside_confirm_threshold:
            return []
        if not observation.doorway_arrival:
            return []
        matched = []
        candidate = self._best_inside_candidate(identity_key, observation, previous_inside_ms=previous_inside_ms)
        if candidate is not None:
            event = candidate
            if (
                previous_inside_ms is not None
                and previous_inside_ms >= event.created_at_ms - self.config.inside_presence_stale_ms
            ):
                return []
            if event.identity_key is None:
                self._attach_identity(event, identity_key)
            event.status = PROVISIONAL
            event.updated_at_ms = float(observation.timestamp_ms)
            event.last_update_frame_index = int(observation.frame_index)
            event.confidence = _combine_confidence(event.confidence, observation.confidence)
            event.confirmed_by_camera_id = observation.camera_id
            event.confirmed_by_track_id = observation.track_id
            event.label = observation.label or event.label
            event.evidence.append(_observation_evidence("inside_provisional_confirmation", observation))
            matched.append(event)
        return matched

    def _reject_from_outside(self, identity_key: str, observation: PresenceObservation) -> list[ReconciledEntryEvent]:
        if observation.confidence < self.config.outside_reject_threshold:
            return []
        rejected = []
        observation_group = _camera_group(observation.camera_id)
        for event in self._open_candidates(
            identity_key,
            observation.timestamp_ms,
            window_ms=self.config.contradiction_window_ms,
        ):
            if event.status not in {PENDING, PROVISIONAL}:
                continue
            if _camera_group(event.doorway_camera_id) != observation_group:
                continue
            event.status = REJECTED
            event.updated_at_ms = float(observation.timestamp_ms)
            event.last_update_frame_index = int(observation.frame_index)
            event.confidence = min(event.confidence, 1.0 - observation.confidence)
            event.rejected_by_camera_id = observation.camera_id
            event.rejected_by_track_id = observation.track_id
            event.evidence.append(_observation_evidence("outside_rejection", observation))
            self._drop_pending_index(event)
            rejected.append(event)
        return rejected

    def _best_inside_candidate(
        self,
        identity_key: str,
        observation: PresenceObservation,
        *,
        previous_inside_ms: float | None,
    ) -> ReconciledEntryEvent | None:
        candidates: list[tuple[float, float, bool, ReconciledEntryEvent]] = []
        max_window = min(self.config.confirmation_window_ms, self.config.inside_confirm_window_ms)
        observation_group = _camera_group(observation.camera_id)
        for event in self._open_candidates(identity_key, observation.timestamp_ms, window_ms=max_window):
            if event.status != PENDING:
                continue
            if _camera_group(event.doorway_camera_id) != observation_group:
                continue
            if event.confidence < self.config.min_confirmable_pending_confidence:
                continue
            if previous_inside_ms is not None and previous_inside_ms >= event.created_at_ms - self.config.inside_presence_stale_ms:
                continue
            age_ms = float(observation.timestamp_ms) - event.created_at_ms
            allowed_window = (
                min(self.config.confirmation_window_ms, self.config.inside_confirm_window_ms)
                if event.confidence >= self.config.strong_pending_confidence
                else min(self.config.confirmation_window_ms, self.config.medium_inside_confirm_window_ms)
            )
            if age_ms > allowed_window:
                continue
            recency = 1.0 - min(1.0, age_ms / max(1.0, allowed_window))
            recency_weight = max(0.0, min(1.0, self.config.match_recency_weight))
            score = (recency_weight * recency) + ((1.0 - recency_weight) * event.confidence)
            candidates.append((score, age_ms, False, event))

        if self.config.allow_anonymous_handoff:
            anonymous_window = min(
                self.config.confirmation_window_ms,
                self.config.inside_confirm_window_ms,
                self.config.anonymous_confirm_window_ms,
            )
            for event in self._open_unidentified_candidates(observation.timestamp_ms, window_ms=anonymous_window):
                if event.status != PENDING:
                    continue
                if _camera_group(event.doorway_camera_id) != observation_group:
                    continue
                if event.confidence < self.config.anonymous_min_confidence:
                    continue
                if previous_inside_ms is not None and previous_inside_ms >= event.created_at_ms - self.config.inside_presence_stale_ms:
                    continue
                age_ms = float(observation.timestamp_ms) - event.created_at_ms
                if age_ms > anonymous_window:
                    continue
                recency = 1.0 - min(1.0, age_ms / max(1.0, anonymous_window))
                recency_weight = max(0.0, min(1.0, self.config.match_recency_weight))
                score = (recency_weight * recency) + ((1.0 - recency_weight) * event.confidence)
                score -= max(0.0, min(1.0, self.config.anonymous_match_penalty))
                candidates.append((score, age_ms, True, event))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], -item[1], item[3].created_at_ms), reverse=True)
        best_score, best_age_ms, best_anonymous, best_event = candidates[0]
        if self._has_ambiguous_blocker(identity_key, observation.timestamp_ms, best_event, camera_group=observation_group):
            return None
        if len(candidates) >= 2:
            _, second_age_ms, second_anonymous, second_event = candidates[1]
            close_in_time = abs(best_event.created_at_ms - second_event.created_at_ms) <= self.config.ambiguous_candidate_gap_ms
            close_score = best_score - candidates[1][0] < 0.04
            if close_in_time or close_score:
                return None
        return best_event

    def _has_ambiguous_blocker(
        self,
        identity_key: str,
        timestamp_ms: float,
        best_event: ReconciledEntryEvent,
        *,
        camera_group: str,
    ) -> bool:
        best_age_ms = timestamp_ms - best_event.created_at_ms
        for event in self._open_candidates(identity_key, timestamp_ms, window_ms=self.config.inside_confirm_window_ms):
            if event.event_id == best_event.event_id or event.status != PENDING:
                continue
            if _camera_group(event.doorway_camera_id) != camera_group:
                continue
            age_ms = timestamp_ms - event.created_at_ms
            close_to_best = abs(event.created_at_ms - best_event.created_at_ms) <= self.config.ambiguous_candidate_gap_ms
            closer_to_arrival = 0.0 <= age_ms < best_age_ms
            if close_to_best or closer_to_arrival:
                return True
        for event in self._open_unidentified_candidates(timestamp_ms, window_ms=self.config.inside_confirm_window_ms):
            if event.event_id == best_event.event_id:
                continue
            if _camera_group(event.doorway_camera_id) != camera_group:
                continue
            close_to_best = abs(event.created_at_ms - best_event.created_at_ms) <= self.config.ambiguous_candidate_gap_ms
            if close_to_best:
                return True
        return False

    def _open_candidates(
        self,
        identity_key: str,
        timestamp_ms: float,
        *,
        window_ms: float | None = None,
    ) -> list[ReconciledEntryEvent]:
        max_window = self.config.confirmation_window_ms if window_ms is None else window_ms
        candidates = []
        for event_id in list(self._pending_by_identity.get(identity_key, [])):
            event = self.events.get(event_id)
            if event is None or event.status not in {PENDING, PROVISIONAL}:
                continue
            if event.created_at_ms <= timestamp_ms <= event.created_at_ms + max_window:
                candidates.append(event)
        return sorted(candidates, key=lambda event: (event.created_at_ms, event.confidence), reverse=True)

    def _open_unidentified_candidates(self, timestamp_ms: float, *, window_ms: float) -> list[ReconciledEntryEvent]:
        candidates = []
        for event_id in list(self._pending_unidentified):
            event = self.events.get(event_id)
            if event is None or event.status not in {PENDING, PROVISIONAL}:
                continue
            if event.created_at_ms <= timestamp_ms <= event.created_at_ms + window_ms:
                candidates.append(event)
        return sorted(candidates, key=lambda event: (event.created_at_ms, event.confidence), reverse=True)

    def _drop_pending_index(self, event: ReconciledEntryEvent) -> None:
        if event.identity_key is None:
            self._pending_unidentified = [
                event_id for event_id in self._pending_unidentified if event_id != event.event_id
            ]
            return
        event_ids = self._pending_by_identity.get(event.identity_key)
        if not event_ids:
            return
        self._pending_by_identity[event.identity_key] = [event_id for event_id in event_ids if event_id != event.event_id]
        if not self._pending_by_identity[event.identity_key]:
            del self._pending_by_identity[event.identity_key]

    def _attach_identity(self, event: ReconciledEntryEvent, identity_key: str) -> None:
        self._pending_unidentified = [
            event_id for event_id in self._pending_unidentified if event_id != event.event_id
        ]
        event.identity_key = identity_key
        self._pending_by_identity.setdefault(identity_key, []).append(event.event_id)
        event.evidence.append(
            {
                "kind": "anonymous_identity_handoff",
                "identity_key": identity_key,
                "reason": "inside doorway arrival resolved an unidentified outside doorway hypothesis",
            }
        )


def identity_key_from_snapshot(
    *,
    decision_label: str | None,
    guest_memory_id: str | None,
    label: str | None,
) -> str | None:
    if decision_label:
        return f"student:{decision_label}"
    if guest_memory_id:
        return f"guest:{guest_memory_id}"
    if label and not label.lower().startswith("guest"):
        return f"student:{label}"
    return None


def _clean_key(identity_key: str | None) -> str | None:
    if identity_key is None:
        return None
    cleaned = str(identity_key).strip()
    return cleaned or None


def _camera_group(camera_id: str | None) -> str:
    if camera_id is None:
        return ""
    return str(camera_id).split(":", 1)[0].strip()


def _combine_confidence(left: float, right: float) -> float:
    left = max(0.0, min(1.0, float(left)))
    right = max(0.0, min(1.0, float(right)))
    return 1.0 - ((1.0 - left) * (1.0 - right))


def _observation_evidence(kind: str, observation: PresenceObservation) -> dict[str, object]:
    return {
        "kind": kind,
        "camera_id": observation.camera_id,
        "camera_role": observation.camera_role,
        "track_id": observation.track_id,
        "timestamp_ms": float(observation.timestamp_ms),
        "frame_index": int(observation.frame_index),
        "confidence": float(observation.confidence),
        "identity_key": observation.identity_key,
        "label": observation.label,
        "evidence": observation.evidence,
        "doorway_arrival": observation.doorway_arrival,
    }
