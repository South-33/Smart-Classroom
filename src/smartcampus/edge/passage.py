from __future__ import annotations

from dataclasses import dataclass, field
import itertools
from typing import Literal, Sequence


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
    cross-camera track identifier because ByteTrack IDs are local to a camera.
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


@dataclass(slots=True)
class Occupant:
    occupant_id: str
    entered_at_ms: float
    identity_label: str | None = None
    identity_uncertain: bool = False
    arrival_slot_id: str | None = None
    arrival_track_id: int | None = None


@dataclass(slots=True)
class OccupancyLedger:
    """Occupancy count with conservative identity attribution.

    Count changes and identity changes are intentionally separate. An
    anonymous crossing can be counted now and identified later; an ambiguous
    exit never removes an arbitrary named person from the roster.
    """

    total: int = 0
    occupants: dict[str, Occupant] = field(default_factory=dict)
    _next_occupant: itertools.count = field(default_factory=itertools.count, repr=False)

    def apply(self, event: PassageEvent) -> None:
        if event.status != "confirmed":
            return
        if event.direction == "entry":
            occupant_id = f"occupant-{next(self._next_occupant)}"
            self.occupants[occupant_id] = Occupant(
                occupant_id=occupant_id,
                entered_at_ms=event.timestamp_ms,
                identity_label=event.identity_label,
                arrival_slot_id=None if event.arrival is None else event.arrival.slot_id,
                arrival_track_id=None if event.arrival is None else event.arrival.track_id,
            )
            self.total += 1
            return

        matching = [
            occupant
            for occupant in self.occupants.values()
            if event.identity_label and occupant.identity_label == event.identity_label
        ]
        if len(matching) == 1:
            self.occupants.pop(matching[0].occupant_id, None)
        else:
            anonymous = [
                occupant
                for occupant in self.occupants.values()
                if occupant.identity_label is None
            ]
            if anonymous:
                oldest = min(anonymous, key=lambda occupant: occupant.entered_at_ms)
                self.occupants.pop(oldest.occupant_id, None)
            else:
                for occupant in self.occupants.values():
                    occupant.identity_uncertain = True
        self.total = max(0, self.total - 1)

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
        return True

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
        return {
            "total": self.total,
            "named": named,
            "anonymous": sum(
                occupant.identity_label is None for occupant in self.occupants.values()
            ),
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
        self._recently_consumed: dict[tuple[str, int], float] = {}

    @property
    def events(self) -> tuple[PassageEvent, ...]:
        return tuple(self._events)

    def observe(self, evidence: MotionEvidence) -> tuple[PassageEvent, ...]:
        """Ingest evidence and return events emitted by this observation."""
        if not self.policy.enabled or evidence.confidence < self.policy.minimum_confidence:
            return ()
        emitted = self._expire(evidence.timestamp_ms)
        direction = _direction_for(evidence)
        if direction is None:
            return tuple(emitted)
        key = (evidence.slot_id, evidence.track_id)
        consumed_at = self._recently_consumed.get(key)
        if consumed_at is not None and evidence.timestamp_ms - consumed_at < 2_000.0:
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
        self._events.append(event)
        self._recently_consumed[(source.slot_id, source.track_id)] = event.timestamp_ms
        self._recently_consumed[(arrival.slot_id, arrival.track_id)] = event.timestamp_ms
        if not self.policy.shadow_only:
            self.occupancy.apply(event)
        emitted.append(event)
        return tuple(emitted)

    def resolve_identity(self, slot_id: str, track_id: int, label: str) -> bool:
        if not self.policy.enabled or self.policy.shadow_only:
            return False
        return self.occupancy.resolve_identity(slot_id, track_id, label)

    def snapshot(self) -> dict[str, object]:
        return {
            "enabled": self.policy.enabled,
            "shadow_only": self.policy.shadow_only,
            "pending": len(self._pending),
            "events": [event.payload() for event in self._events[-20:]],
            "occupancy": self.occupancy.payload(),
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
            self._events.append(event)
            expired.append(event)
        self._pending = retained
        self._recently_consumed = {
            key: timestamp
            for key, timestamp in self._recently_consumed.items()
            if now_ms - timestamp < 2_000.0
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
