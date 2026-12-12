from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import threading
from typing import Any, Iterable, Mapping

from pipeline.recognition.live import RecognitionSnapshot


IDENTITY_EVIDENCE_RETENTION_MS = 15_000.0


@dataclass(frozen=True, slots=True)
class PassageIdentityEvidence:
    slot_id: str
    track_id: int
    timestamp_ms: float
    label: str
    score: float | None


class PassageIdentityResolver:
    """Attach identity only from the causal Passage endpoint tracks.

    Passage itself remains anonymous. Recognition evidence is retained briefly
    by camera-local tracker ID, then joined to the source and destination
    endpoint IDs that Passage already used to confirm the crossing. One named
    endpoint is enough because it is the actual local track that caused the
    crossing support. If both endpoints are named, they must agree. This avoids
    assigning a nearby classroom identity to an unrelated anonymous event.
    """

    def __init__(self, *, retention_ms: float = IDENTITY_EVIDENCE_RETENTION_MS) -> None:
        if retention_ms <= 0:
            raise ValueError("retention_ms must be positive")
        self.retention_ms = float(retention_ms)
        self._evidence: deque[PassageIdentityEvidence] = deque()
        self._waiting: dict[str, set[int]] = {}
        self._decisions: dict[str, dict[str, Any]] = {}
        self._cutoff_ms = -math.inf
        self._lock = threading.Lock()

    def observe(
        self,
        slot_id: str,
        snapshots: Iterable[RecognitionSnapshot],
        *,
        now_ms: float,
    ) -> None:
        slot = str(slot_id).upper()
        if not slot:
            return
        rows: list[PassageIdentityEvidence] = []
        waiting = set()
        for snapshot in snapshots:
            label = str(snapshot.decision_label or "").strip()
            if getattr(snapshot, "association_ambiguous", False):
                continue
            if snapshot.decision_status != "accepted" or not label:
                if getattr(snapshot, "face_work_status", None) in {"waiting_id", "waiting_pad"}:
                    waiting.add(snapshot.track_id)
                continue
            rows.append(
                PassageIdentityEvidence(
                    slot_id=slot,
                    track_id=int(snapshot.track_id),
                    timestamp_ms=float(snapshot.timestamp_ms),
                    label=label,
                    score=(
                        None
                        if snapshot.decision_score is None
                        else float(snapshot.decision_score)
                    ),
                )
            )
        with self._lock:
            self._waiting[slot] = waiting
            self._cutoff_ms = float(now_ms) - self.retention_ms
            self._evidence = deque(e for e in self._evidence if e.timestamp_ms >= self._cutoff_ms)
            self._evidence.extend(rows)

    def resolve_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            return {**event, **(self._decision_locked(event) or {})}

    def _decision_locked(self, event: Mapping[str, Any]) -> dict[str, Any] | None:
        if str(event.get("identity_label") or "").strip():
            return {}
        label = None
        scores = []
        for side in ("source", "arrival"):
            endpoint = self._endpoint(event.get(side))
            if endpoint is None:
                continue
            slot, track, timestamp = endpoint
            if timestamp + self.retention_ms < self._cutoff_ms:
                continue
            if track in self._waiting.get(slot, ()):
                return None
            nearest = None
            best_delta = math.inf
            for evidence in self._evidence:
                if evidence.slot_id != slot or evidence.track_id != track:
                    continue
                delta = abs(evidence.timestamp_ms - timestamp)
                if not math.isfinite(delta) or delta > self.retention_ms:
                    continue
                if label is not None and evidence.label != label:
                    return {}
                label = evidence.label
                if delta < best_delta:
                    nearest, best_delta = evidence.score, delta
            if nearest is not None:
                scores.append(nearest)
        if label is None:
            return None
        return {
            "identity_label": label,
            "identity_source": "passage_endpoint_tracks",
            "identity_confidence": min(scores, default=None),
        }

    def resolve_snapshot(self, passage: Mapping[str, Any]) -> dict[str, Any]:
        resolved = dict(passage)
        retained = {}

        def resolve(event: Mapping[str, Any]) -> dict[str, Any]:
            event_id = str(event.get("event_id") or "")
            if event.get("identity_label"):
                return dict(event)
            decision = self._decisions.get(event_id)
            if decision is None:
                decision = self._decision_locked(event)
            # Freeze a match or conflict for this ring entry. No evidence yet can still resolve.
            if event_id and decision is not None:
                retained[event_id] = decision
            return {**event, **(decision or {})}

        with self._lock:
            events = passage.get("events")
            if isinstance(events, list):
                resolved["events"] = [resolve(e) if isinstance(e, Mapping) else e for e in events]
            last = passage.get("last_event")
            if isinstance(last, Mapping):
                resolved["last_event"] = resolve(last)
            self._decisions = retained
        return resolved

    @staticmethod
    def _endpoint(value: Any) -> tuple[str, int, float] | None:
        if not isinstance(value, Mapping):
            return None
        slot_id = str(value.get("slot_id") or "").upper()
        try:
            track_id = int(value.get("track_id"))
            timestamp_ms = float(
                value.get("evidence_timestamp_ms")
                if value.get("evidence_timestamp_ms") is not None
                else value.get("timestamp_ms")
            )
        except (TypeError, ValueError, OverflowError):
            return None
        if slot_id not in {"A", "B"} or not math.isfinite(timestamp_ms):
            return None
        return slot_id, track_id, timestamp_ms
