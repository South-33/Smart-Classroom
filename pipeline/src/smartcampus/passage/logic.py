from __future__ import annotations

from dataclasses import dataclass, field, replace
import itertools
from typing import Iterable, Literal, Sequence


MotionState = Literal[
    "approach_handoff",
    "emerge_handoff",
    "pass_by",
    "retreat",
    "wait",
    "other",
    "uncertain",
]
PassageDirection = Literal["entry", "exit"]
PassageStatus = Literal["pending", "confirmed", "expired", "ambiguous"]
PassageIdentityStatus = Literal["provisional", "verified", "conflict"]

# Bounded passage history. Status shows the last 20 events and identity
# backfill only needs recent crossings, so an appliance running for weeks must
# not accumulate every event ever confirmed.
MAX_EVENT_HISTORY = 500
# SFSORT keeps a missing track recoverable for roughly 45 camera frames. Keep
# its passage hypothesis through the same short detector gap, but not beyond a
# real local-track retirement.
IDENTITY_LINK_MISSING_TTL_MS = 2_000.0


def doorway_position_from_image(
    bbox: Sequence[int | float],
    frame_size: tuple[int, int],
    doorway_line: Sequence[float] | None,
) -> float | None:
    """Return a 0..1 lateral coordinate in *one camera's image plane*.

    ``doorway_line`` is two normalized image points, ordered from one side of
    the doorway to the other.  This deliberately does not reconstruct a
    bird's-eye location: the foot of the observed person box is projected onto
    the line exactly as the camera sees it.  That keeps a calibration portable
    across lens perspectives while still rejecting incompatible handoffs.
    """
    if doorway_line is None or len(doorway_line) != 4:
        return None
    width, height = frame_size
    if width <= 0 or height <= 0:
        return None
    x1, _y1, x2, y2 = (float(value) for value in bbox)
    start_x, start_y, end_x, end_y = (float(value) for value in doorway_line)
    axis_x = end_x - start_x
    axis_y = end_y - start_y
    length_sq = axis_x * axis_x + axis_y * axis_y
    if length_sq <= 1e-9:
        return None
    point_x = ((x1 + x2) * 0.5) / width
    point_y = y2 / height
    coordinate = ((point_x - start_x) * axis_x + (point_y - start_y) * axis_y) / length_sq
    return min(1.0, max(0.0, coordinate))


@dataclass(frozen=True, slots=True)
class TrackObservation:
    """One timestamped pose/tracking observation for the motion model.

    ``doorway_position`` is a site-calibrated floor coordinate along the
    doorway, normalized to 0..1. It is optional while a site is uncalibrated.
    The learned motion model consumes these observations; it never receives a
    cross-camera track identifier because tracker IDs are local to a camera.
    """

    slot_id: str
    camera_role: Literal["inside", "outside"]
    track_id: int
    timestamp_ms: float
    frame_index: int
    bbox: tuple[int, int, int, int]
    frame_size: tuple[int, int]
    pose_keypoints: tuple[tuple[float, float, float], ...] | None = None
    pose_direction: str | None = None
    identity_label: str | None = None
    identity_confident: bool = False
    doorway_position: float | None = None


@dataclass(frozen=True, slots=True)
class MotionEvidence:
    """A causal motion-classifier result for one local camera track."""

    slot_id: str
    camera_role: Literal["inside", "outside"]
    track_id: int
    timestamp_ms: float
    state: MotionState
    confidence: float
    doorway_position: float | None = None
    identity_label: str | None = None
    identity_confident: bool = False

    def __post_init__(self) -> None:
        if self.camera_role not in {"inside", "outside"}:
            raise ValueError("camera_role must be inside or outside")
        if self.state not in {
            "approach_handoff",
            "emerge_handoff",
            "pass_by",
            "retreat",
            "wait",
            "other",
            "uncertain",
        }:
            raise ValueError(f"Unsupported motion state: {self.state}")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if self.doorway_position is not None and not 0.0 <= self.doorway_position <= 1.0:
            raise ValueError("doorway_position must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class PassageEvent:
    event_id: str
    direction: PassageDirection
    status: PassageStatus
    timestamp_ms: float
    identity_label: str | None
    confidence: float
    reason: str
    source: MotionEvidence
    arrival: MotionEvidence | None = None

    def payload(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "direction": self.direction,
            "status": self.status,
            "timestamp_ms": round(self.timestamp_ms, 3),
            "identity_label": self.identity_label,
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "source": _evidence_payload(self.source),
            "arrival": None if self.arrival is None else _evidence_payload(self.arrival),
        }


@dataclass(frozen=True, slots=True)
class PassageIdentityLink:
    """A passage-derived identity hypothesis for one exact camera-local track."""

    event_id: str
    slot_id: str
    track_id: int
    label: str
    confidence: float
    linked_at_ms: float
    last_seen_at_ms: float
    status: PassageIdentityStatus = "provisional"
    observed_label: str | None = None
    resolved_at_ms: float | None = None

    def payload(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "linked_at_ms": round(self.linked_at_ms, 3),
            "last_seen_at_ms": round(self.last_seen_at_ms, 3),
            "status": self.status,
            "observed_label": self.observed_label,
            "resolved_at_ms": (
                None if self.resolved_at_ms is None else round(self.resolved_at_ms, 3)
            ),
        }


@dataclass(frozen=True, slots=True)
class PassagePolicy:
    enabled: bool = False
    shadow_only: bool = True
    minimum_transition_ms: float = 100.0
    maximum_transition_ms: float = 8_000.0
    maximum_lateral_delta: float = 0.35
    minimum_confidence: float = 0.70
    pending_ttl_ms: float = 12_000.0

    def __post_init__(self) -> None:
        if self.minimum_transition_ms < 0:
            raise ValueError("minimum_transition_ms must be non-negative")
        if self.maximum_transition_ms <= self.minimum_transition_ms:
            raise ValueError("maximum_transition_ms must exceed minimum_transition_ms")
        if not 0.0 <= self.maximum_lateral_delta <= 1.0:
            raise ValueError("maximum_lateral_delta must be between 0 and 1")
        if not 0.0 <= self.minimum_confidence <= 1.0:
            raise ValueError("minimum_confidence must be between 0 and 1")
        if self.pending_ttl_ms < self.maximum_transition_ms:
            raise ValueError("pending_ttl_ms must cover maximum_transition_ms")


@dataclass(frozen=True, slots=True)
class HandoffZone:
    """Camera-plane region where a track may cross the camera blind spot.

    The zone is deliberately site-calibrated. A generic pose direction cannot
    distinguish a doorway crossing from walking past the camera; a track must
    begin or end large and close to the known handoff edge before it can become
    cross-camera evidence.
    """

    minimum_x: float
    maximum_x: float
    minimum_foot_y: float = 0.80
    maximum_foot_y: float = 1.05
    minimum_box_height: float = 0.50

    def __post_init__(self) -> None:
        values = (
            self.minimum_x,
            self.maximum_x,
            self.minimum_foot_y,
            self.maximum_foot_y,
            self.minimum_box_height,
        )
        if any(not 0.0 <= value <= 1.05 for value in values):
            raise ValueError("Handoff-zone coordinates must be normalized")
        if self.minimum_x >= self.maximum_x:
            raise ValueError("Handoff-zone x range is empty")
        if self.minimum_foot_y >= self.maximum_foot_y:
            raise ValueError("Handoff-zone foot range is empty")

    def contains(self, observation: TrackObservation) -> bool:
        width, height = observation.frame_size
        if width <= 0 or height <= 0:
            return False
        x1, _y1, x2, y2 = observation.bbox
        center_x = (x1 + x2) * 0.5 / width
        foot_y = y2 / height
        box_height = max(0, y2 - observation.bbox[1]) / height
        return (
            self.minimum_x <= center_x <= self.maximum_x
            and self.minimum_foot_y <= foot_y <= self.maximum_foot_y
            and box_height >= self.minimum_box_height
        )


@dataclass(slots=True)
class _LocalTrack:
    first: TrackObservation
    last: TrackObservation
    observations: int = 1
    emergence_candidate: TrackObservation | None = None
    emerged: bool = False


class HandoffTransitionDetector:
    """Convert local track endpoints into conservative handoff evidence.

    This detector is causal and model-free. It emits ``emerge_handoff`` only
    after a new track is stable for a few frames, and ``approach_handoff`` only
    after a track has actually disappeared. The opposite camera must still
    provide compatible evidence through :class:`PassageReconciler`.
    """

    def __init__(
        self,
        zones: dict[str, HandoffZone],
        *,
        missing_after_ms: float = 220.0,
        minimum_observations: int = 3,
    ) -> None:
        if set(zones) != {"inside", "outside"}:
            raise ValueError("Handoff zones are required for inside and outside")
        if missing_after_ms <= 0:
            raise ValueError("missing_after_ms must be positive")
        if minimum_observations < 1:
            raise ValueError("minimum_observations must be positive")
        self.zones = dict(zones)
        self.missing_after_ms = float(missing_after_ms)
        self.minimum_observations = int(minimum_observations)
        self._tracks: dict[tuple[str, int], _LocalTrack] = {}

    def observe(
        self,
        observations: Iterable[TrackObservation],
        *,
        timestamp_ms: float,
    ) -> tuple[MotionEvidence, ...]:
        prepared = list(observations)
        active = {(item.slot_id, item.track_id) for item in prepared}
        emitted = self._finish_missing(active, timestamp_ms)
        for observation in prepared:
            key = (observation.slot_id, observation.track_id)
            local = self._tracks.get(key)
            if local is None:
                local = _LocalTrack(first=observation, last=observation)
                self._tracks[key] = local
            else:
                local.last = observation
                local.observations += 1
            if not local.emerged:
                still_starting = (
                    observation.timestamp_ms - local.first.timestamp_ms
                    <= self.missing_after_ms
                )
                if (
                    local.emergence_candidate is None
                    and still_starting
                    and self.zones[observation.camera_role].contains(observation)
                ):
                    local.emergence_candidate = observation
            if (
                not local.emerged
                and local.observations >= self.minimum_observations
                and local.emergence_candidate is not None
            ):
                local.emerged = True
                emitted.append(
                    self._evidence(
                        local.emergence_candidate,
                        state="emerge_handoff",
                        observations=local.observations,
                    )
                )
        return tuple(sorted(emitted, key=lambda item: item.timestamp_ms))

    def flush(self, timestamp_ms: float) -> tuple[MotionEvidence, ...]:
        emitted = self._finish_missing(set(), timestamp_ms, force=True)
        return tuple(sorted(emitted, key=lambda item: item.timestamp_ms))

    def _finish_missing(
        self,
        active: set[tuple[str, int]],
        timestamp_ms: float,
        *,
        force: bool = False,
    ) -> list[MotionEvidence]:
        emitted: list[MotionEvidence] = []
        for key, local in list(self._tracks.items()):
            if key in active:
                continue
            if not force and timestamp_ms - local.last.timestamp_ms < self.missing_after_ms:
                continue
            self._tracks.pop(key, None)
            if (
                local.observations >= self.minimum_observations
                and self.zones[local.last.camera_role].contains(local.last)
            ):
                emitted.append(
                    self._evidence(
                        local.last,
                        state="approach_handoff",
                        observations=local.observations,
                    )
                )
        return emitted

    def _evidence(
        self,
        observation: TrackObservation,
        *,
        state: MotionState,
        observations: int,
    ) -> MotionEvidence:
        width, height = observation.frame_size
        box_height = max(0, observation.bbox[3] - observation.bbox[1]) / max(1, height)
        confidence = min(
            0.98,
            0.72
            + min(0.16, box_height * 0.16)
            + min(0.10, observations / 100.0),
        )
        return MotionEvidence(
            slot_id=observation.slot_id,
            camera_role=observation.camera_role,
            track_id=observation.track_id,
            timestamp_ms=observation.timestamp_ms,
            state=state,
            confidence=confidence,
            doorway_position=observation.doorway_position,
            identity_label=observation.identity_label,
            identity_confident=observation.identity_confident,
        )


@dataclass(slots=True)
class Occupant:
    occupant_id: str
    entered_at_ms: float
    identity_label: str | None = None
    identity_uncertain: bool = False
    arrival_slot_id: str | None = None
    arrival_track_id: int | None = None
    confidence: float = 0.0
    last_seen_at_ms: float | None = None
    source: str = "handoff"


@dataclass(slots=True)
class OccupancyLedger:
    """Durable known-person occupancy with conservative identity attribution.

    Anonymous crossings are retained internally only as linkage candidates so
    a later accepted face can attach to the correct crossing. They never
    become durable room occupancy on their own. An ambiguous exit also never
    removes an arbitrary named person from the trusted roster.
    """

    total: int = 0
    occupants: dict[str, Occupant] = field(default_factory=dict)
    _next_occupant: itertools.count = field(default_factory=itertools.count, repr=False)

    def apply(self, event: PassageEvent) -> None:
        if event.status != "confirmed":
            return
        if event.direction == "entry":
            arrival_slot_id = None if event.arrival is None else event.arrival.slot_id
            arrival_track_id = None if event.arrival is None else event.arrival.track_id
            # A presence fallback may have created the named occupant before
            # the opposite-camera endpoint arrives.  Reuse that record rather
            # than double-counting the same person.
            if event.identity_label:
                existing = next(
                    (
                        occupant
                        for occupant in self.occupants.values()
                        if occupant.identity_label == event.identity_label
                    ),
                    None,
                )
                if existing is not None:
                    existing.confidence = max(existing.confidence, event.confidence)
                    existing.last_seen_at_ms = event.timestamp_ms
                    existing.identity_uncertain = False
                    return
            linked_anonymous = next(
                (
                    occupant
                    for occupant in self.occupants.values()
                    if (
                        event.identity_label
                        and occupant.identity_label is None
                        and occupant.arrival_slot_id == arrival_slot_id
                        and occupant.arrival_track_id == arrival_track_id
                    )
                ),
                None,
            )
            if linked_anonymous is not None:
                linked_anonymous.identity_label = event.identity_label
                linked_anonymous.identity_uncertain = False
                linked_anonymous.confidence = max(
                    linked_anonymous.confidence,
                    event.confidence,
                )
                linked_anonymous.last_seen_at_ms = event.timestamp_ms
                linked_anonymous.source = "handoff"
                self._refresh_total()
                return
            occupant_id = f"occupant-{next(self._next_occupant)}"
            self.occupants[occupant_id] = Occupant(
                occupant_id=occupant_id,
                entered_at_ms=event.timestamp_ms,
                identity_label=event.identity_label,
                arrival_slot_id=arrival_slot_id,
                arrival_track_id=arrival_track_id,
                confidence=event.confidence,
                last_seen_at_ms=event.timestamp_ms,
                source="handoff",
            )
            self._refresh_total()
            return

        matching = [
            occupant
            for occupant in self.occupants.values()
            if event.identity_label and occupant.identity_label == event.identity_label
        ]
        removed = False
        if len(matching) == 1:
            self.occupants.pop(matching[0].occupant_id, None)
            removed = True
        else:
            anonymous = [
                occupant
                for occupant in self.occupants.values()
                if occupant.identity_label is None
            ]
            if anonymous:
                oldest = min(anonymous, key=lambda occupant: occupant.entered_at_ms)
                self.occupants.pop(oldest.occupant_id, None)
                removed = True
            elif self.occupants:
                for occupant in self.occupants.values():
                    occupant.identity_uncertain = True
        if removed:
            self._refresh_total()

    def resolve_identity(self, slot_id: str, track_id: int, label: str) -> bool:
        """Attach later face evidence to the specific inside arrival track."""
        if any(occupant.identity_label == label for occupant in self.occupants.values()):
            return False
        candidates = [
            occupant
            for occupant in self.occupants.values()
            if (
                occupant.identity_label is None
                and occupant.arrival_slot_id == slot_id
                and occupant.arrival_track_id == track_id
            )
        ]
        if len(candidates) != 1:
            return False
        candidates[0].identity_label = label
        candidates[0].identity_uncertain = False
        candidates[0].source = "handoff"
        self._refresh_total()
        return True

    def ensure_identity(
        self,
        label: str,
        *,
        timestamp_ms: float,
        confidence: float,
        arrival_slot_id: str | None = None,
        arrival_track_id: int | None = None,
    ) -> bool:
        """Keep a recognized person on the roster when entry evidence was missed.

        This is deliberately a presence fallback, not an implicit passage
        event.  It makes a known person visible on the kiosk as soon as the
        inside camera recognizes them, while cross-camera endpoint evidence
        remains responsible for count changes and exits.
        """
        normalized = str(label).strip()
        if not normalized:
            return False
        bounded_confidence = min(1.0, max(0.0, float(confidence)))
        existing = next(
            (
                occupant
                for occupant in self.occupants.values()
                if occupant.identity_label == normalized
            ),
            None,
        )
        if existing is not None:
            changed = existing.identity_uncertain
            existing.identity_uncertain = False
            existing.confidence = max(existing.confidence, bounded_confidence)
            existing.last_seen_at_ms = timestamp_ms
            return changed

        linked_anonymous = next(
            (
                occupant
                for occupant in self.occupants.values()
                if (
                    occupant.identity_label is None
                    and arrival_slot_id is not None
                    and occupant.arrival_slot_id == arrival_slot_id
                    and occupant.arrival_track_id == arrival_track_id
                )
            ),
            None,
        )
        if linked_anonymous is not None:
            linked_anonymous.identity_label = normalized
            linked_anonymous.identity_uncertain = False
            linked_anonymous.confidence = bounded_confidence
            linked_anonymous.last_seen_at_ms = timestamp_ms
            linked_anonymous.source = "inside_presence"
            self._refresh_total()
            return True

        occupant_id = f"occupant-{next(self._next_occupant)}"
        self.occupants[occupant_id] = Occupant(
            occupant_id=occupant_id,
            entered_at_ms=timestamp_ms,
            identity_label=normalized,
            confidence=bounded_confidence,
            last_seen_at_ms=timestamp_ms,
            source="inside_presence",
        )
        self._refresh_total()
        return True

    def remove_identity(self, label: str) -> bool:
        """Remove one named occupant after a confident outside sighting.

        Camera presence is stronger evidence about a known person's current
        side than a stale ledger entry. Only the exact named occupant is
        removed; an outside sighting never guesses which anonymous occupant
        left.
        """
        normalized = str(label).strip()
        matching = [
            occupant_id
            for occupant_id, occupant in self.occupants.items()
            if occupant.identity_label == normalized
        ]
        if len(matching) != 1:
            return False
        self.occupants.pop(matching[0], None)
        self._refresh_total()
        return True

    def _refresh_total(self) -> None:
        # Only an accepted identity earns durable occupancy. Anonymous
        # candidates may remain briefly for late identity linking, but they
        # must never keep the room occupied after their live track disappears.
        self.total = sum(
            occupant.identity_label is not None for occupant in self.occupants.values()
        )

    def payload(self) -> dict[str, object]:
        named = sorted(
            occupant.identity_label
            for occupant in self.occupants.values()
            if occupant.identity_label and not occupant.identity_uncertain
        )
        uncertain = sorted(
            occupant.identity_label
            for occupant in self.occupants.values()
            if occupant.identity_label and occupant.identity_uncertain
        )
        named_details = sorted(
            (
                {
                    "label": occupant.identity_label,
                    "confidence": round(occupant.confidence, 4),
                    "source": occupant.source,
                    "last_seen_at_ms": (
                        None
                        if occupant.last_seen_at_ms is None
                        else round(occupant.last_seen_at_ms, 3)
                    ),
                }
                for occupant in self.occupants.values()
                if occupant.identity_label and not occupant.identity_uncertain
            ),
            key=lambda item: str(item["label"]).casefold(),
        )
        return {
            "total": self.total,
            "named": named,
            "named_details": named_details,
            # Anonymous presence is a current-camera fact, never durable
            # ledger state. Consumers combine this trusted roster with live
            # inside-camera tracks when they need a current room count.
            "anonymous": 0,
            "uncertain": uncertain,
        }


class PassageReconciler:
    """One-to-one, capture-timestamped entry/exit reconciler.

    It accepts local motion evidence only. Cross-camera identity association is
    deliberately performed here, after timing, direction and doorway position
    have been checked, instead of teaching a classifier an unreliable camera
    offset.
    """

    def __init__(self, policy: PassagePolicy | None = None) -> None:
        self.policy = policy or PassagePolicy()
        self.occupancy = OccupancyLedger()
        self._pending: list[PassageEvent] = []
        self._events: list[PassageEvent] = []
        self._next_event = itertools.count()
        self._recently_consumed: dict[tuple[str, int], tuple[float, MotionState]] = {}
        self._track_identities: dict[tuple[str, int], tuple[str, float | None]] = {}
        self._identity_links: dict[tuple[str, int], PassageIdentityLink] = {}

    @property
    def events(self) -> tuple[PassageEvent, ...]:
        return tuple(self._events)

    def advance(self, now_ms: float) -> tuple[PassageEvent, ...]:
        """Advance time-dependent passage state even when the doorway is quiet."""
        if not self.policy.enabled:
            return ()
        self._prune_track_identities(now_ms)
        return tuple(self._expire(now_ms))

    def observe(self, evidence: MotionEvidence) -> tuple[PassageEvent, ...]:
        """Ingest evidence and return events emitted by this observation."""
        emitted = list(self.advance(evidence.timestamp_ms))
        if not self.policy.enabled or evidence.confidence < self.policy.minimum_confidence:
            return tuple(emitted)
        known_label = _known_label(evidence)
        if known_label is not None:
            self._remember_track_identity(
                evidence.slot_id,
                evidence.track_id,
                known_label,
                evidence.timestamp_ms,
            )
        else:
            evidence = self._enrich_evidence(evidence)
        direction = _direction_for(evidence)
        if direction is None:
            return tuple(emitted)
        key = (evidence.slot_id, evidence.track_id)
        consumed = self._recently_consumed.get(key)
        if (
            consumed is not None
            and evidence.state == consumed[1]
            and evidence.timestamp_ms - consumed[0] < 2_000.0
        ):
            return tuple(emitted)

        matched = self._best_pending(direction, evidence)
        if matched is None:
            self._upsert_pending(direction, evidence)
            return tuple(emitted)
        self._pending.remove(matched)
        source, arrival = (
            (evidence, matched.source)
            if evidence.state == "approach_handoff"
            else (matched.source, evidence)
        )
        event = self._confirm(matched, source, arrival)
        self._record_event(event)
        self._link_unidentified_endpoint(event)
        self._recently_consumed[(source.slot_id, source.track_id)] = (
            event.timestamp_ms,
            source.state,
        )
        self._recently_consumed[(arrival.slot_id, arrival.track_id)] = (
            event.timestamp_ms,
            arrival.state,
        )
        if not self.policy.shadow_only:
            self.occupancy.apply(event)
        emitted.append(event)
        return tuple(emitted)

    def resolve_identity(
        self,
        slot_id: str,
        track_id: int,
        label: str,
        *,
        timestamp_ms: float | None = None,
    ) -> bool:
        """Remember a track identity and backfill matching passage history.

        Face evidence can become accepted before or after the precise frame on
        which a handoff is confirmed.  Keeping the identity on the local track
        lets later motion evidence inherit it, while replacing immutable saved
        events makes the public passage history converge to the same answer.
        """
        if not self.policy.enabled:
            return False
        normalized = str(label).strip()
        if not normalized:
            return False
        key = (slot_id, track_id)
        link_changed = self._resolve_identity_link(
            key,
            normalized,
            timestamp_ms=timestamp_ms,
        )
        existing = self._track_identities.get(key)
        if existing is not None and existing[0] != normalized:
            return link_changed
        remembered = self._remember_track_identity(
            slot_id,
            track_id,
            normalized,
            timestamp_ms,
        )
        history_changed = False
        if remembered:
            # A track gaining its label is the only time saved history can
            # change: observe() enriches later evidence at creation time. The
            # engine calls resolve_identity for every accepted snapshot while a
            # locked person stays visible, so repeat calls must not re-walk the
            # whole history.
            pending = [self._enrich_event(event) for event in self._pending]
            events = [self._enrich_event(event) for event in self._events]
            history_changed = pending != self._pending or events != self._events
            self._pending = pending
            self._events = events
        occupancy_changed = False
        if not self.policy.shadow_only:
            occupancy_changed = self.occupancy.resolve_identity(slot_id, track_id, normalized)
        return link_changed or remembered or history_changed or occupancy_changed

    def track_identity_link(self, slot_id: str, track_id: int) -> dict[str, object] | None:
        """Return the non-authoritative passage identity attached to an active track."""
        link = self._identity_links.get((slot_id, track_id))
        return None if link is None else link.payload()

    def retain_identity_links(
        self,
        active_tracks: set[tuple[str, int]],
        *,
        timestamp_ms: float,
    ) -> None:
        """Keep active/recoverable hypotheses and drop retired tracker endpoints."""
        retained: dict[tuple[str, int], PassageIdentityLink] = {}
        for key, link in self._identity_links.items():
            if key in active_tracks:
                retained[key] = replace(link, last_seen_at_ms=timestamp_ms)
            elif timestamp_ms - link.last_seen_at_ms <= IDENTITY_LINK_MISSING_TTL_MS:
                retained[key] = link
        self._identity_links = retained

    def ensure_inside_identity(
        self,
        label: str,
        *,
        timestamp_ms: float,
        confidence: float,
        arrival_slot_id: str | None = None,
        arrival_track_id: int | None = None,
    ) -> bool:
        """Add/update a named in-room presence without inventing a crossing."""
        if not self.policy.enabled or self.policy.shadow_only:
            return False
        return self.occupancy.ensure_identity(
            label,
            timestamp_ms=timestamp_ms,
            confidence=confidence,
            arrival_slot_id=arrival_slot_id,
            arrival_track_id=arrival_track_id,
        )

    def ensure_outside_identity(self, label: str) -> bool:
        """Clear a stale named presence when that person is seen outside."""
        if not self.policy.enabled or self.policy.shadow_only:
            return False
        return self.occupancy.remove_identity(label)

    def snapshot(self) -> dict[str, object]:
        events = [event.payload() for event in self._events[-20:]]
        return {
            "enabled": self.policy.enabled,
            "shadow_only": self.policy.shadow_only,
            "mode": "handoff_zones",
            "pending": len(self._pending),
            "events": events,
            "last_event": None if not events else events[-1],
            "occupancy": self.occupancy.payload(),
        }

    def _remember_track_identity(
        self,
        slot_id: str,
        track_id: int,
        label: str,
        timestamp_ms: float | None,
    ) -> bool:
        key = (slot_id, track_id)
        previous = self._track_identities.get(key)
        if previous is not None and previous[0] != label:
            return False
        changed = previous is None
        previous_seen = None if previous is None else previous[1]
        if timestamp_ms is None:
            last_seen = previous_seen
        elif previous_seen is None:
            last_seen = timestamp_ms
        else:
            last_seen = max(previous_seen, timestamp_ms)
        self._track_identities[key] = (label, last_seen)
        return changed

    def _link_unidentified_endpoint(self, event: PassageEvent) -> None:
        if event.status != "confirmed" or event.arrival is None or not event.identity_label:
            return
        endpoints = (event.source, event.arrival)
        unidentified = [endpoint for endpoint in endpoints if _known_label(endpoint) is None]
        identified = [endpoint for endpoint in endpoints if _known_label(endpoint) is not None]
        if len(unidentified) != 1 or len(identified) != 1:
            return
        endpoint = unidentified[0]
        key = (endpoint.slot_id, endpoint.track_id)
        self._identity_links[key] = PassageIdentityLink(
            event_id=event.event_id,
            slot_id=endpoint.slot_id,
            track_id=endpoint.track_id,
            label=event.identity_label,
            confidence=event.confidence,
            linked_at_ms=event.timestamp_ms,
            last_seen_at_ms=event.timestamp_ms,
        )

    def _resolve_identity_link(
        self,
        key: tuple[str, int],
        observed_label: str,
        *,
        timestamp_ms: float | None,
    ) -> bool:
        link = self._identity_links.get(key)
        if link is None or link.status != "provisional":
            return False
        status: PassageIdentityStatus = (
            "verified" if link.label == observed_label else "conflict"
        )
        self._identity_links[key] = replace(
            link,
            status=status,
            observed_label=observed_label,
            resolved_at_ms=timestamp_ms,
        )
        return True

    def _enrich_evidence(self, evidence: MotionEvidence) -> MotionEvidence:
        if _known_label(evidence) is not None:
            return evidence
        identity = self._track_identities.get((evidence.slot_id, evidence.track_id))
        if identity is None:
            return evidence
        label, last_seen = identity
        self._track_identities[(evidence.slot_id, evidence.track_id)] = (
            label,
            evidence.timestamp_ms
            if last_seen is None
            else max(last_seen, evidence.timestamp_ms),
        )
        return replace(evidence, identity_label=label, identity_confident=True)

    def _enrich_event(self, event: PassageEvent) -> PassageEvent:
        source = self._enrich_evidence(event.source)
        arrival = None if event.arrival is None else self._enrich_evidence(event.arrival)
        labels = {
            label
            for label in (
                event.identity_label,
                _known_label(source),
                None if arrival is None else _known_label(arrival),
            )
            if label is not None
        }
        identity_label = next(iter(labels)) if len(labels) == 1 else None
        if (
            source == event.source
            and arrival == event.arrival
            and identity_label == event.identity_label
        ):
            return event
        return replace(
            event,
            source=source,
            arrival=arrival,
            identity_label=identity_label,
        )

    def _prune_track_identities(self, now_ms: float) -> None:
        cutoff_ms = now_ms - max(60_000.0, self.policy.pending_ttl_ms * 2.0)
        self._track_identities = {
            key: identity
            for key, identity in self._track_identities.items()
            if identity[1] is None or identity[1] >= cutoff_ms
        }

    def _upsert_pending(self, direction: PassageDirection, evidence: MotionEvidence) -> None:
        for index, existing in enumerate(self._pending):
            if (
                existing.direction == direction
                and existing.source.slot_id == evidence.slot_id
                and existing.source.track_id == evidence.track_id
            ):
                self._pending[index] = PassageEvent(
                    event_id=existing.event_id,
                    direction=direction,
                    status="pending",
                    timestamp_ms=evidence.timestamp_ms,
                    identity_label=_known_label(evidence),
                    confidence=max(existing.confidence, evidence.confidence),
                    reason="awaiting compatible opposite-camera evidence",
                    source=evidence,
                )
                return
        self._pending.append(
            PassageEvent(
                event_id=f"passage-{next(self._next_event)}",
                direction=direction,
                status="pending",
                timestamp_ms=evidence.timestamp_ms,
                identity_label=_known_label(evidence),
                confidence=evidence.confidence,
                reason="awaiting compatible opposite-camera evidence",
                source=evidence,
            )
        )

    def _best_pending(
        self,
        direction: PassageDirection,
        arrival: MotionEvidence,
    ) -> PassageEvent | None:
        candidates: list[tuple[float, PassageEvent]] = []
        for pending in self._pending:
            if pending.direction != direction:
                continue
            if pending.source.camera_role == arrival.camera_role:
                continue
            if pending.source.state == arrival.state:
                continue
            earlier, later = (
                (arrival, pending.source)
                if arrival.state == "approach_handoff"
                else (pending.source, arrival)
            )
            delta_ms = later.timestamp_ms - earlier.timestamp_ms
            if not self.policy.minimum_transition_ms <= delta_ms <= self.policy.maximum_transition_ms:
                continue
            identity_cost = _identity_cost(pending.source, arrival)
            if identity_cost is None:
                continue
            lateral_cost = _lateral_cost(
                pending.source.doorway_position,
                arrival.doorway_position,
                self.policy.maximum_lateral_delta,
            )
            if lateral_cost is None:
                continue
            time_cost = delta_ms / self.policy.maximum_transition_ms
            candidates.append((time_cost + lateral_cost + identity_cost, pending))
        return None if not candidates else min(candidates, key=lambda item: item[0])[1]

    def _record_event(self, event: PassageEvent) -> None:
        """Append one finished event and keep the history bounded."""
        self._events.append(event)
        if len(self._events) > MAX_EVENT_HISTORY:
            del self._events[: len(self._events) - MAX_EVENT_HISTORY]

    def _confirm(
        self,
        pending: PassageEvent,
        source: MotionEvidence,
        arrival: MotionEvidence,
    ) -> PassageEvent:
        label = _merged_label(source, arrival)
        return PassageEvent(
            event_id=pending.event_id,
            direction=pending.direction,
            status="confirmed",
            timestamp_ms=arrival.timestamp_ms,
            identity_label=label,
            confidence=min(pending.confidence, arrival.confidence),
            reason="matched timestamped handoff evidence",
            source=source,
            arrival=arrival,
        )

    def _expire(self, now_ms: float) -> list[PassageEvent]:
        retained: list[PassageEvent] = []
        expired: list[PassageEvent] = []
        for pending in self._pending:
            if now_ms - pending.timestamp_ms <= self.policy.pending_ttl_ms:
                retained.append(pending)
                continue
            event = PassageEvent(
                event_id=pending.event_id,
                direction=pending.direction,
                status="expired",
                timestamp_ms=now_ms,
                identity_label=pending.identity_label,
                confidence=pending.confidence,
                reason="no compatible opposite-camera evidence before expiry",
                source=pending.source,
            )
            self._record_event(event)
            expired.append(event)
        self._pending = retained
        self._recently_consumed = {
            key: consumed
            for key, consumed in self._recently_consumed.items()
            if now_ms - consumed[0] < 2_000.0
        }
        return expired


def _direction_for(evidence: MotionEvidence) -> PassageDirection | None:
    if evidence.state == "approach_handoff":
        return "entry" if evidence.camera_role == "outside" else "exit"
    if evidence.state == "emerge_handoff":
        return "entry" if evidence.camera_role == "inside" else "exit"
    return None


def _known_label(evidence: MotionEvidence) -> str | None:
    return evidence.identity_label if evidence.identity_confident else None


def _merged_label(first: MotionEvidence, second: MotionEvidence) -> str | None:
    first_label = _known_label(first)
    second_label = _known_label(second)
    if first_label and second_label:
        return first_label if first_label == second_label else None
    return first_label or second_label


def _identity_cost(first: MotionEvidence, second: MotionEvidence) -> float | None:
    first_label = _known_label(first)
    second_label = _known_label(second)
    if first_label and second_label and first_label != second_label:
        return None
    return 0.0 if first_label or second_label else 0.15


def _lateral_cost(
    first: float | None,
    second: float | None,
    maximum_delta: float,
) -> float | None:
    if first is None or second is None:
        return 0.10
    delta = abs(first - second)
    if delta > maximum_delta:
        return None
    return delta / max(0.001, maximum_delta)


def _evidence_payload(evidence: MotionEvidence) -> dict[str, object]:
    return {
        "slot_id": evidence.slot_id,
        "camera_role": evidence.camera_role,
        "track_id": evidence.track_id,
        "timestamp_ms": round(evidence.timestamp_ms, 3),
        "state": evidence.state,
        "confidence": round(evidence.confidence, 4),
        "doorway_position": evidence.doorway_position,
        "identity_label": _known_label(evidence),
    }
