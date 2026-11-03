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
        for snapshot in snapshots:
            label = str(snapshot.decision_label or "").strip()
            if snapshot.decision_status != "accepted" or not label:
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
            self._prune_locked(float(now_ms))
            self._evidence.extend(rows)

    def resolve_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        resolved = dict(event)
        existing = str(resolved.get("identity_label") or "").strip()
        if existing:
            return resolved
        endpoints = [
            endpoint
            for endpoint in (
                self._endpoint(resolved.get("source")),
                self._endpoint(resolved.get("arrival")),
            )
            if endpoint is not None
        ]
        if not endpoints:
            return resolved
        with self._lock:
            endpoint_evidence = [
                evidence
                for endpoint in endpoints
                for evidence in (self._nearest_locked(endpoint),)
                if evidence is not None
            ]
        labels = {evidence.label for evidence in endpoint_evidence}
        if len(labels) != 1:
            return resolved
        label = next(iter(labels))
        resolved["identity_label"] = label
        resolved["identity_source"] = "passage_endpoint_tracks"
        scores = [
            evidence.score
            for evidence in endpoint_evidence
            if evidence.score is not None
        ]
        resolved["identity_confidence"] = min(scores) if scores else None
        return resolved

    def resolve_snapshot(self, passage: Mapping[str, Any]) -> dict[str, Any]:
        resolved = dict(passage)
        raw_events = passage.get("events")
        if isinstance(raw_events, list):
            resolved["events"] = [
                self.resolve_event(event) if isinstance(event, Mapping) else event
                for event in raw_events
            ]
        raw_last = passage.get("last_event")
        if isinstance(raw_last, Mapping):
            resolved["last_event"] = self.resolve_event(raw_last)
        return resolved

    def _prune_locked(self, now_ms: float) -> None:
        cutoff = float(now_ms) - self.retention_ms
        self._evidence = deque(
            evidence
            for evidence in self._evidence
            if evidence.timestamp_ms >= cutoff
        )

    def _nearest_locked(
        self,
        endpoint: tuple[str, int, float],
    ) -> PassageIdentityEvidence | None:
        slot_id, track_id, timestamp_ms = endpoint
        best: PassageIdentityEvidence | None = None
        best_delta = math.inf
        for evidence in self._evidence:
            if evidence.slot_id != slot_id or evidence.track_id != track_id:
                continue
            delta = abs(evidence.timestamp_ms - timestamp_ms)
            if delta > self.retention_ms or delta >= best_delta:
                continue
            best = evidence
            best_delta = delta
        return best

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
        except (TypeError, ValueError):
            return None
        if slot_id not in {"A", "B"} or not math.isfinite(timestamp_ms):
            return None
        return slot_id, track_id, timestamp_ms
