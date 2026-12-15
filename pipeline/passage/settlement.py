"""Anonymous Passage lifecycle evidence settlement shared by live and replay.

This module is intentionally runtime-safe.  It knows only camera-local lifecycle
evidence and time.  It has no actor truth, identity, face, embedding, or
cross-camera person stitching surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence


DecisionBoundary = Literal["start", "end"]
Direction = Literal["entry", "exit"]


@dataclass(frozen=True, slots=True)
class BoundaryPrediction:
    """One runtime-safe positive model decision before event settlement."""

    stream_id: str
    evidence_id: str
    camera_role: str
    local_track_id: int
    boundary: DecisionBoundary
    evidence_timestamp_ms: float
    decision_timestamp_ms: float

    @property
    def direction(self) -> Direction:
        return predicted_direction(
            camera_role=self.camera_role,
            boundary=self.boundary,
        )

    @property
    def endpoint(self) -> Literal["source", "destination"]:
        return "source" if self.boundary == "end" else "destination"


@dataclass(frozen=True, slots=True)
class SettledEvent:
    stream_id: str
    direction: Direction
    emitted_at_ms: float
    evidence_ids: tuple[str, ...]
    evidence_timestamps_ms: tuple[float, ...]
    settlement: Literal["paired", "single", "ambiguous_single", "ambiguous_cardinality"]
    corroborating_evidence_ids: tuple[str, ...] = ()


def predicted_direction(*, camera_role: str, boundary: DecisionBoundary) -> Direction:
    role = str(camera_role).strip().casefold()
    if role not in {"inside", "outside"}:
        raise ValueError(f"unsupported Passage camera role: {camera_role!r}")
    if boundary == "start":
        return "entry" if role == "inside" else "exit"
    if boundary == "end":
        return "exit" if role == "inside" else "entry"
    raise ValueError(f"unsupported Passage lifecycle boundary: {boundary!r}")


class AnonymousBoundarySettler:
    """Incrementally settle anonymous lifecycle evidence in source time.

    A source-end and destination-start collapse only when they are the unique
    compatible pending pair.  Crowded ambiguity is remembered and never repaired
    with hidden identity.  Expired evidence emits as a single event, matching the
    offline settlement contract exactly.
    """

    def __init__(
        self,
        *,
        settle_ms: float,
        collapse_balanced_ambiguity: bool = False,
    ) -> None:
        if settle_ms < 0.0:
            raise ValueError("settlement duration must be non-negative")
        self.settle_ms = float(settle_ms)
        self.collapse_balanced_ambiguity = bool(collapse_balanced_ambiguity)
        self._pending: list[BoundaryPrediction] = []
        self._ambiguous_evidence_ids: set[str] = set()

    def _compatible(self, left: BoundaryPrediction, right: BoundaryPrediction) -> bool:
        return (
            left.stream_id == right.stream_id
            and left.direction == right.direction
            and left.endpoint != right.endpoint
            and abs(left.decision_timestamp_ms - right.decision_timestamp_ms)
            <= self.settle_ms + 1e-9
        )

    def _mark_current_ambiguity(self) -> None:
        for stream_id in sorted({item.stream_id for item in self._pending}):
            for direction in ("entry", "exit"):
                group = [
                    item
                    for item in self._pending
                    if item.stream_id == stream_id and item.direction == direction
                ]
                pairs = [
                    (left, right)
                    for left in group
                    for right in group
                    if left.evidence_id < right.evidence_id
                    and self._compatible(left, right)
                ]
                if len(pairs) <= 1:
                    continue
                for left, right in pairs:
                    self._ambiguous_evidence_ids.add(left.evidence_id)
                    self._ambiguous_evidence_ids.add(right.evidence_id)

    def _pair_unique(self, now_ms: float) -> SettledEvent | None:
        for stream_id in sorted({item.stream_id for item in self._pending}):
            for direction in ("entry", "exit"):
                group = [
                    item
                    for item in self._pending
                    if item.stream_id == stream_id and item.direction == direction
                ]
                sources = [item for item in group if item.endpoint == "source"]
                destinations = [item for item in group if item.endpoint == "destination"]
                pairs = [
                    (source, destination)
                    for source in sources
                    for destination in destinations
                    if self._compatible(source, destination)
                ]
                if len(pairs) != 1:
                    continue
                source, destination = pairs[0]
                if sum(self._compatible(source, item) for item in destinations) != 1:
                    continue
                if sum(self._compatible(item, destination) for item in sources) != 1:
                    continue
                self._pending.remove(source)
                self._pending.remove(destination)
                self._ambiguous_evidence_ids.discard(source.evidence_id)
                self._ambiguous_evidence_ids.discard(destination.evidence_id)
                return SettledEvent(
                    stream_id=stream_id,
                    direction=direction,  # type: ignore[arg-type]
                    emitted_at_ms=max(
                        float(now_ms),
                        source.decision_timestamp_ms,
                        destination.decision_timestamp_ms,
                    ),
                    evidence_ids=tuple(sorted((source.evidence_id, destination.evidence_id))),
                    evidence_timestamps_ms=tuple(
                        sorted((source.evidence_timestamp_ms, destination.evidence_timestamp_ms))
                    ),
                    settlement="paired",
                )
        return None

    def _pair_all_unique(self, now_ms: float) -> list[SettledEvent]:
        output: list[SettledEvent] = []
        while True:
            event = self._pair_unique(now_ms)
            if event is None:
                return output
            output.append(event)

    def _balanced_complete_component(
        self,
        seed: BoundaryPrediction,
    ) -> tuple[list[BoundaryPrediction], list[BoundaryPrediction]] | None:
        """Return a dense balanced ambiguity component without inventing a pairing."""

        component = {seed.evidence_id: seed}
        changed = True
        while changed:
            changed = False
            for candidate in self._pending:
                if candidate.stream_id != seed.stream_id or candidate.direction != seed.direction:
                    continue
                if candidate.evidence_id in component:
                    continue
                if any(self._compatible(candidate, member) for member in component.values()):
                    component[candidate.evidence_id] = candidate
                    changed = True

        sources = sorted(
            (item for item in component.values() if item.endpoint == "source"),
            key=lambda item: (item.evidence_timestamp_ms, item.evidence_id),
        )
        destinations = sorted(
            (item for item in component.values() if item.endpoint == "destination"),
            key=lambda item: (item.evidence_timestamp_ms, item.evidence_id),
        )
        if len(sources) < 2 or len(sources) != len(destinations):
            return None
        if not all(self._compatible(source, destination) for source in sources for destination in destinations):
            return None
        return sources, destinations

    def _collapse_balanced_component(
        self,
        seed: BoundaryPrediction,
        now_ms: float,
    ) -> list[SettledEvent] | None:
        component = self._balanced_complete_component(seed)
        if component is None:
            return None
        sources, destinations = component
        for item in (*sources, *destinations):
            self._pending.remove(item)
            self._ambiguous_evidence_ids.discard(item.evidence_id)
        corroborating_ids = tuple(item.evidence_id for item in destinations)
        return [
            SettledEvent(
                stream_id=source.stream_id,
                direction=source.direction,
                emitted_at_ms=float(now_ms),
                evidence_ids=(source.evidence_id,),
                evidence_timestamps_ms=(source.evidence_timestamp_ms,),
                settlement="ambiguous_cardinality",
                corroborating_evidence_ids=corroborating_ids,
            )
            for source in sources
        ]

    def advance(self, now_ms: float) -> tuple[SettledEvent, ...]:
        """Advance the settlement clock and emit every event now decidable."""

        output: list[SettledEvent] = []
        while True:
            expired = [
                item
                for item in self._pending
                if item.decision_timestamp_ms + self.settle_ms <= now_ms + 1e-9
            ]
            if not expired:
                break
            item = min(
                expired,
                key=lambda value: (value.decision_timestamp_ms, value.evidence_id),
            )
            deadline = item.decision_timestamp_ms + self.settle_ms
            if self.collapse_balanced_ambiguity:
                collapsed = self._collapse_balanced_component(item, deadline)
                if collapsed is not None:
                    output.extend(collapsed)
                    output.extend(self._pair_all_unique(deadline))
                    continue
            competing = [
                other
                for other in self._pending
                if other is not item and self._compatible(item, other)
            ]
            self._pending.remove(item)
            was_ambiguous = item.evidence_id in self._ambiguous_evidence_ids
            self._ambiguous_evidence_ids.discard(item.evidence_id)
            output.append(
                SettledEvent(
                    stream_id=item.stream_id,
                    direction=item.direction,
                    emitted_at_ms=deadline,
                    evidence_ids=(item.evidence_id,),
                    evidence_timestamps_ms=(item.evidence_timestamp_ms,),
                    settlement=(
                        "ambiguous_single"
                        if competing or was_ambiguous
                        else "single"
                    ),
                )
            )
            output.extend(self._pair_all_unique(deadline))
        output.extend(self._pair_all_unique(now_ms))
        output.sort(
            key=lambda event: (
                event.emitted_at_ms,
                event.stream_id,
                event.direction,
                event.evidence_ids,
            )
        )
        return tuple(output)

    def observe(self, prediction: BoundaryPrediction) -> tuple[SettledEvent, ...]:
        """Add one causal positive decision and emit events made decidable by it."""

        output = list(self.advance(prediction.decision_timestamp_ms))
        self._pending.append(prediction)
        self._mark_current_ambiguity()
        output.extend(self._pair_all_unique(prediction.decision_timestamp_ms))
        output.sort(
            key=lambda event: (
                event.emitted_at_ms,
                event.stream_id,
                event.direction,
                event.evidence_ids,
            )
        )
        return tuple(output)

    def finish(self) -> tuple[SettledEvent, ...]:
        """Flush every pending item at its normal deadline (offline/replay only)."""

        output: list[SettledEvent] = []
        while self._pending:
            next_deadline = min(
                item.decision_timestamp_ms + self.settle_ms for item in self._pending
            )
            output.extend(self.advance(next_deadline))
        output.sort(
            key=lambda event: (
                event.emitted_at_ms,
                event.stream_id,
                event.direction,
                event.evidence_ids,
            )
        )
        return tuple(output)


def settle_boundary_predictions(
    predictions: Sequence[BoundaryPrediction],
    *,
    settle_ms: float,
) -> tuple[SettledEvent, ...]:
    """Settle a finite prediction sequence with the live incremental contract."""

    settler = AnonymousBoundarySettler(settle_ms=settle_ms)
    emitted: list[SettledEvent] = []
    for prediction in sorted(
        predictions,
        key=lambda item: (item.decision_timestamp_ms, item.evidence_id),
    ):
        emitted.extend(settler.observe(prediction))
    emitted.extend(settler.finish())
    emitted.sort(
        key=lambda event: (
            event.emitted_at_ms,
            event.stream_id,
            event.direction,
            event.evidence_ids,
        )
    )
    return tuple(emitted)
