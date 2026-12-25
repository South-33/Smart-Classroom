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
    source: str = "direct"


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
        self._evidence: dict[tuple[str, int], deque[PassageIdentityEvidence]] = {}
        self._ambiguous_tracks: dict[tuple[str, int], float] = {}
        self._waiting: dict[str, set[int]] = {}
        self._decisions: dict[str, dict[str, Any]] = {}
        self._handoff_events: set[str] = set()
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
        ambiguous: list[tuple[int, float]] = []
        waiting = set()
        for snapshot in snapshots:
            label = str(snapshot.decision_label or "").strip()
            if getattr(snapshot, "association_ambiguous", False):
                ambiguous.append((int(snapshot.track_id), float(snapshot.timestamp_ms)))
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
            self._prune_locked()
            for track_id, ts in ambiguous:
                key = (slot, track_id)
                prev = self._ambiguous_tracks.get(key)
                if prev is None or ts > prev:
                    self._ambiguous_tracks[key] = ts
            for row in rows:
                self._append_evidence_locked(row)

    def _prune_locked(self) -> None:
        cutoff = self._cutoff_ms
        expired_ambig = [k for k, ts in self._ambiguous_tracks.items() if ts < cutoff]
        for key in expired_ambig:
            del self._ambiguous_tracks[key]
        empty_keys: list[tuple[str, int]] = []
        for key, bucket in self._evidence.items():
            while bucket and bucket[0].timestamp_ms < cutoff:
                bucket.popleft()
            if not bucket:
                empty_keys.append(key)
            elif any(e.timestamp_ms < cutoff for e in bucket):
                kept = deque(e for e in bucket if e.timestamp_ms >= cutoff)
                if kept:
                    self._evidence[key] = kept
                else:
                    empty_keys.append(key)
        for key in empty_keys:
            self._evidence.pop(key, None)

    def _append_evidence_locked(self, row: PassageIdentityEvidence) -> None:
        key = (row.slot_id, row.track_id)
        bucket = self._evidence.get(key)
        if bucket is None:
            self._evidence[key] = deque((row,))
            return
        if (
            len(bucket) >= 2
            and bucket[-1].label == row.label
            and bucket[-1].score == row.score
            and bucket[-1].source == row.source
            and bucket[-2].label == row.label
            and bucket[-2].score == row.score
            and bucket[-2].source == row.source
            and row.timestamp_ms >= bucket[-1].timestamp_ms
        ):
            bucket[-1] = row
            return
        if (
            row.source == "passage_handoff"
            and any(
                e.source == "passage_handoff"
                and e.label == row.label
                and e.timestamp_ms == row.timestamp_ms
                for e in bucket
            )
        ):
            return
        bucket.append(row)

    def _record_causal_handoff_locked(
        self,
        event: Mapping[str, Any],
        decision: Mapping[str, Any],
    ) -> None:
        """Propagate one causal hop across a clean dual-corroborated crossing."""
        if (
            decision.get("identity_source") != "passage_endpoint_tracks"
            or not decision.get("identity_label")
            or event.get("status") != "confirmed"
            or event.get("reason") != "dual_corroborated"
        ):
            return
        event_id = str(event.get("event_id") or "")
        if event_id and event_id in self._handoff_events:
            return
        src = self._endpoint(event.get("source"))
        arr = self._endpoint(event.get("arrival"))
        if src is None or arr is None:
            return
        if (src[0], src[1]) in self._ambiguous_tracks or (arr[0], arr[1]) in self._ambiguous_tracks:
            return
        label = str(decision["identity_label"])
        confidence = decision.get("identity_confidence")
        for slot, track, ts in (src, arr):
            if ts < self._cutoff_ms:
                continue
            self._append_evidence_locked(
                PassageIdentityEvidence(
                    slot_id=slot,
                    track_id=track,
                    timestamp_ms=ts,
                    label=label,
                    score=None if confidence is None else float(confidence),
                    source="passage_handoff",
                )
            )
        if event_id:
            self._handoff_events.add(event_id)

    def resolve_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            return {**event, **(self._decision_locked(event) or {})}

    def _decision_locked(self, event: Mapping[str, Any]) -> dict[str, Any] | None:
        if str(event.get("identity_label") or "").strip():
            return {}
        label = None
        scores = []
        used_direct = False
        for side in ("source", "arrival"):
            endpoint = self._endpoint(event.get(side))
            if endpoint is None:
                continue
            slot, track, timestamp = endpoint
            if timestamp + self.retention_ms < self._cutoff_ms:
                continue
            if track in self._waiting.get(slot, ()):
                return None
            key = (slot, track)
            bucket = self._evidence.get(key)
            if not bucket:
                continue
            track_is_ambiguous = key in self._ambiguous_tracks
            nearest = None
            best_delta = math.inf
            for evidence in bucket:
                if evidence.source == "passage_handoff" and track_is_ambiguous:
                    continue
                delta = abs(evidence.timestamp_ms - timestamp)
                if not math.isfinite(delta) or delta > self.retention_ms:
                    continue
                if label is not None and evidence.label != label:
                    return {}
                label = evidence.label
                if evidence.source == "direct":
                    used_direct = True
                if delta < best_delta:
                    nearest, best_delta = evidence.score, delta
            if nearest is not None:
                scores.append(nearest)
        if label is None:
            return None
        return {
            "identity_label": label,
            "identity_source": (
                "passage_endpoint_tracks" if used_direct else "passage_endpoint_handoff"
            ),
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
                self._record_causal_handoff_locked(event, decision)
            return {**event, **(decision or {})}

        with self._lock:
            events = passage.get("events")
            if isinstance(events, list):
                resolved["events"] = [resolve(e) if isinstance(e, Mapping) else e for e in events]
            last = passage.get("last_event")
            if isinstance(last, Mapping):
                resolved["last_event"] = resolve(last)
            self._decisions = retained
            self._handoff_events.intersection_update(retained)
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
