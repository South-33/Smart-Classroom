"""Qualification runtime for the short-track Passage residual candidate.

The primary one-second model owns normal lifecycle decisions. A separately
trained shorter-horizon model is consulted only when a track retires before the
primary start horizon. The remaining settlement policy is fixed here so the
candidate cannot drift through independent production config knobs.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..types import PersonTrack
from .pilot_runtime import PassagePilotRuntime
from .scene_boundary import DUPLICATE_GUARD_MS, SceneBoundaryResidual
from .settlement import SettledEvent


@dataclass(frozen=True, slots=True)
class _ClosedLifecycleEpisode:
    start_ms: float
    close_ms: float
    production_event_count: int
    production_entry_count: int
    production_exit_count: int
    cardinality_counts: tuple[int, int] | None = None
    cardinality_confidence: tuple[float, float] | None = None
    cardinality_total: int | None = None
    cardinality_total_confidence: float | None = None


class PassageRetirementResidualRuntime(PassagePilotRuntime):
    """One reproducible model/runtime policy for qualification."""

    POLICY_VERSION = "retirement-residual-v1"
    SCENE_POLICY_VERSION = "retirement-residual-scene-v2"
    SCENE_CARDINALITY_POLICY_VERSION = "retirement-residual-scene-cardinality-v3"
    SCENE_TOTAL_CARDINALITY_POLICY_VERSION = "retirement-residual-scene-total-cardinality-v4"
    SCENE_HYBRID_CARDINALITY_POLICY_VERSION = "retirement-residual-scene-hybrid-cardinality-v7"
    UNPAIRED_OUTSIDE_END_MIN_CONFIDENCE = 0.85

    def __init__(
        self,
        *,
        parent_model_path: str | Path,
        retirement_start_model_path: str | Path,
        scene_boundary_model_path: str | Path | None = None,
        scene_cardinality_model_path: str | Path | None = None,
        run_id: str,
        candidate_id: str | None = None,
    ) -> None:
        super().__init__(
            model_path=parent_model_path,
            retirement_start_model_path=retirement_start_model_path,
            run_id=run_id,
            collapse_balanced_ambiguity=True,
            suppress_unpaired_outside_start=True,
            unpaired_outside_end_min_confidence=(
                self.UNPAIRED_OUTSIDE_END_MIN_CONFIDENCE
            ),
            candidate_id=candidate_id,
        )
        if scene_cardinality_model_path is not None and scene_boundary_model_path is None:
            raise ValueError("scene cardinality requires the paired scene-boundary model")
        self.scene_boundary: SceneBoundaryResidual | None = (
            None
            if scene_boundary_model_path is None
            else SceneBoundaryResidual(
                checkpoint_path=scene_boundary_model_path,
                run_id=run_id,
                cardinality_checkpoint_path=scene_cardinality_model_path,
            )
        )
        self.scene_boundary_model_path = (
            None
            if scene_boundary_model_path is None
            else Path(scene_boundary_model_path).expanduser().resolve()
        )
        self.scene_boundary_model_sha256 = (
            None if self.scene_boundary is None else self.scene_boundary.sha256
        )
        self.scene_cardinality_model_path = (
            None
            if scene_cardinality_model_path is None
            else Path(scene_cardinality_model_path).expanduser().resolve()
        )
        self.scene_cardinality_model_sha256 = (
            None
            if self.scene_boundary is None
            else self.scene_boundary.cardinality_model_sha256
        )
        self._scene_rescue_count = 0
        self._scene_cardinality_rescue_count = 0
        self._scene_cardinality_evaluation_count = 0
        self._scene_cardinality_low_confidence_count = 0
        self._scene_cardinality_ambiguous_candidate_count = 0
        self._scene_cardinality_outside_scope_count = 0
        self._scene_cardinality_duplicate_override_count = 0
        self._scene_cardinality_zero_veto_count = 0
        self._scene_duplicate_suppressed_count = 0
        self._scene_primary_owned_suppressed_count = 0
        self._scene_outside_lifecycle_suppressed_count = 0
        self._scene_pending_events: list[SettledEvent] = []
        self._scene_closed_episodes: deque[_ClosedLifecycleEpisode] = deque(maxlen=64)
        self._scene_lifecycle_start_ms: float | None = None
        self._scene_lifecycle_start_primary_event_total = 0
        self._scene_lifecycle_start_primary_direction_totals = (0, 0)
        self._scene_tracks_only_latched = False
        self._scene_lifecycle_close_total = 0
        self._primary_event_total = 0
        self._primary_direction_totals = {"entry": 0, "exit": 0}
        self._scene_previous_primary_event_total = 0
        self._scene_previous_primary_direction_totals = (0, 0)
        self._primary_pending_single_events: list[dict[str, Any]] = []
        self._cardinality_single_veto_count = 0
        self._cardinality_single_release_count = 0
        if candidate_id is None:
            residual_sha = self.retirement_start_model_sha256
            if residual_sha is None:
                raise RuntimeError("retirement residual model hash was not resolved")
            suffix = ""
            if self.scene_boundary_model_sha256 is not None:
                suffix = f"-{self.scene_boundary_model_sha256[:12]}"
            if self.scene_cardinality_model_sha256 is not None:
                suffix += f"-{self.scene_cardinality_model_sha256[:12]}"
            self.candidate_id = (
                f"retirement-residual-{self.model_sha256[:12]}-{residual_sha[:12]}{suffix}"
            )

    @staticmethod
    def _payload_evidence_times(payload: Mapping[str, Any]) -> list[float]:
        output: list[float] = []
        for key in ("source", "arrival"):
            endpoint = payload.get(key)
            if not isinstance(endpoint, Mapping):
                continue
            value = endpoint.get("evidence_timestamp_ms")
            if isinstance(value, (int, float)):
                output.append(float(value))
        return sorted(output)

    @staticmethod
    def _payload_event_time(payload: Mapping[str, Any]) -> float:
        value = payload.get("timestamp_ms")
        if not isinstance(value, (int, float)):
            raise RuntimeError("Passage event payload is missing timestamp_ms")
        return float(value)

    def _remember_event_payload(self, payload: Mapping[str, Any]) -> None:
        cardinality_runtime = (
            None
            if getattr(self, "scene_boundary", None) is None
            else getattr(self.scene_boundary, "cardinality", None)
        )
        if (
            cardinality_runtime is not None
            and payload.get("settlement") in {"single", "ambiguous_single"}
        ):
            self._primary_pending_single_events.append(dict(payload))
            return
        super()._remember_event_payload(payload)

    def _emit_primary_payload(self, payload: Mapping[str, Any], *, emitted_at_ms: float) -> None:
        stored = dict(payload)
        stored["emitted_at_ms"] = round(
            max(float(stored.get("emitted_at_ms") or 0.0), float(emitted_at_ms)),
            3,
        )
        before = self._event_count
        super()._remember_event_payload(stored)
        self._record_primary_events(before)

    def _pending_singles_for_episode(self, start_ms: float, close_ms: float) -> list[dict[str, Any]]:
        return [
            payload
            for payload in self._primary_pending_single_events
            if float(start_ms) - 1e-9
            <= self._payload_event_time(payload)
            <= float(close_ms) + 1e-9
        ]

    def _release_pending_singles(
        self,
        *,
        start_ms: float,
        close_ms: float,
        base_counts: tuple[int, int],
        cardinality_counts: tuple[int, int] | None,
        cardinality_confidence: tuple[float, float] | None,
        cardinality_total: int | None = None,
        cardinality_total_confidence: float | None = None,
    ) -> None:
        if not self._primary_pending_single_events:
            return
        cardinality_runtime = (
            None if self.scene_boundary is None else getattr(self.scene_boundary, "cardinality", None)
        )
        stale = [
            payload
            for payload in self._primary_pending_single_events
            if self._payload_event_time(payload) < float(start_ms) - 1e-9
        ]
        for payload in stale:
            self._emit_primary_payload(payload, emitted_at_ms=close_ms)
            self._primary_pending_single_events.remove(payload)
            self._cardinality_single_release_count += 1

        episode_payloads = self._pending_singles_for_episode(start_ms, close_ms)
        if not episode_payloads:
            return
        accepted: set[int] = set()
        cardinality_mode = str(getattr(cardinality_runtime, "mode", "directional"))
        if (
            cardinality_mode == "total"
            and cardinality_runtime is not None
            and cardinality_total is not None
            and cardinality_total_confidence is not None
            and float(cardinality_total_confidence) >= cardinality_runtime.confidence_threshold
        ):
            allowance = max(0, int(cardinality_total) - int(sum(base_counts)))
            ranked = sorted(
                episode_payloads,
                key=lambda payload: (
                    -float(payload.get("confidence") or 0.0),
                    self._payload_event_time(payload),
                ),
            )
            accepted.update(id(payload) for payload in ranked[:allowance])
        elif cardinality_mode == "total":
            # Weak total-count evidence must not reduce primary recall.
            accepted.update(id(payload) for payload in episode_payloads)
        else:
            for direction_index, direction in enumerate(("entry", "exit")):
                direction_payloads = [
                    payload for payload in episode_payloads if payload.get("direction") == direction
                ]
                if not direction_payloads:
                    continue
                allowance = len(direction_payloads)
                if (
                    cardinality_runtime is not None
                    and cardinality_counts is not None
                    and cardinality_confidence is not None
                    and float(cardinality_confidence[direction_index])
                    >= cardinality_runtime.confidence_threshold
                ):
                    predicted_count = int(cardinality_counts[direction_index])
                    overflow_class = getattr(
                        cardinality_runtime,
                        "directional_overflow_class",
                        None,
                    )
                    if overflow_class is not None and predicted_count == int(overflow_class):
                        # V2 class 2 means 2+, so it supplies a lower bound but no
                        # upper event budget. Primary single evidence must not be
                        # discarded merely because the count head cannot represent 3+.
                        allowance = len(direction_payloads)
                    else:
                        allowance = max(
                            0,
                            predicted_count - int(base_counts[direction_index]),
                        )
                ranked = sorted(
                    direction_payloads,
                    key=lambda payload: (
                        -float(payload.get("confidence") or 0.0),
                        self._payload_event_time(payload),
                    ),
                )
                accepted.update(id(payload) for payload in ranked[:allowance])

            if (
                cardinality_mode == "hybrid"
                and cardinality_runtime is not None
                and cardinality_total is not None
                and cardinality_total_confidence is not None
                and float(cardinality_total_confidence)
                >= cardinality_runtime.confidence_threshold
            ):
                # Directional cardinality owns per-direction permission. The total
                # head may only reduce the number of already-permitted singles to
                # the remaining episode budget; it cannot add or redirect an event.
                total_allowance = max(0, int(cardinality_total) - int(sum(base_counts)))
                accepted_payloads = [
                    payload for payload in episode_payloads if id(payload) in accepted
                ]
                if len(accepted_payloads) > total_allowance:
                    ranked = sorted(
                        accepted_payloads,
                        key=lambda payload: (
                            -float(payload.get("confidence") or 0.0),
                            self._payload_event_time(payload),
                        ),
                    )
                    accepted = {
                        id(payload) for payload in ranked[:total_allowance]
                    }

        for payload in episode_payloads:
            self._primary_pending_single_events.remove(payload)
            if id(payload) in accepted:
                self._emit_primary_payload(payload, emitted_at_ms=close_ms)
                self._cardinality_single_release_count += 1
            else:
                self._cardinality_single_veto_count += 1

    def _scene_duplicate(self, candidate: SettledEvent) -> bool:
        if candidate.evidence_timestamps_ms:
            candidate_time = sum(float(value) for value in candidate.evidence_timestamps_ms) / len(
                candidate.evidence_timestamps_ms
            )
        else:
            candidate_time = float(candidate.emitted_at_ms)
        candidate_times = sorted(float(value) for value in candidate.evidence_timestamps_ms)
        for existing in self._events:
            if existing.get("direction") != candidate.direction:
                continue
            existing_time = existing.get("timestamp_ms")
            if isinstance(existing_time, (int, float)) and abs(
                float(existing_time) - candidate_time
            ) <= DUPLICATE_GUARD_MS:
                return True
            if existing.get("settlement") != "paired" or candidate.settlement != "paired":
                continue
            existing_times = self._payload_evidence_times(existing)
            if len(existing_times) != 2 or len(candidate_times) != 2:
                continue
            if any(
                abs(left - right) <= DUPLICATE_GUARD_MS
                for left, right in zip(existing_times, candidate_times, strict=True)
            ):
                return True
        return False

    @staticmethod
    def _scene_event_time(candidate: SettledEvent) -> float:
        if candidate.evidence_timestamps_ms:
            return sum(float(value) for value in candidate.evidence_timestamps_ms) / len(
                candidate.evidence_timestamps_ms
            )
        return float(candidate.emitted_at_ms)

    def _emit_scene_event(
        self,
        event: SettledEvent,
        *,
        reason: str = "scene_boundary_pair_residual",
        cardinality: _ClosedLifecycleEpisode | None = None,
        allow_duplicate: bool = False,
    ) -> None:
        if self.scene_boundary is None:
            return
        evidence = self.scene_boundary.pop_event_evidence(event)
        if event.settlement != "paired":
            return
        is_duplicate = self._scene_duplicate(event)
        if is_duplicate and not allow_duplicate:
            self._scene_duplicate_suppressed_count += 1
            return
        if allow_duplicate and is_duplicate:
            self._scene_cardinality_duplicate_override_count += 1
        source = next((item for item in evidence if item.get("endpoint") == "source"), None)
        arrival = next((item for item in evidence if item.get("endpoint") == "destination"), None)
        if source is None or arrival is None:
            raise RuntimeError("paired scene event is missing anonymous source/destination evidence")
        probabilities = [float(item["crossing_probability"]) for item in evidence]
        confidence = min(probabilities) if probabilities else 0.0
        timestamp_ms = self._scene_event_time(event)
        payload = {
            "event_id": f"passage:{self.run_id}:{self._event_count}",
            "revision": 1,
            "direction": event.direction,
            "status": "confirmed",
            "timestamp_ms": round(float(timestamp_ms), 3),
            "emitted_at_ms": round(float(event.emitted_at_ms), 3),
            "identity_label": None,
            "confidence": round(float(confidence), 6),
            "reason": reason,
            "settlement": "paired",
            "corroborating_evidence_ids": list(event.corroborating_evidence_ids),
            "source": source,
            "arrival": arrival,
            "evidence_ids": list(event.evidence_ids),
        }
        if cardinality is not None:
            if (
                cardinality.cardinality_total is not None
                and cardinality.cardinality_counts is not None
            ):
                payload["anonymous_cardinality"] = {
                    "mode": "hybrid",
                    "counts": list(cardinality.cardinality_counts),
                    "directional_confidence": [
                        round(float(value), 6)
                        for value in (cardinality.cardinality_confidence or ())
                    ],
                    "total": int(cardinality.cardinality_total),
                    "total_confidence": round(
                        float(cardinality.cardinality_total_confidence or 0.0), 6
                    ),
                }
            elif cardinality.cardinality_total is not None:
                payload["anonymous_cardinality"] = {
                    "mode": "total",
                    "total": int(cardinality.cardinality_total),
                    "confidence": round(
                        float(cardinality.cardinality_total_confidence or 0.0), 6
                    ),
                }
            else:
                payload["anonymous_cardinality"] = {
                    "mode": "directional",
                    "counts": list(cardinality.cardinality_counts or ()),
                    "confidence": [
                        round(float(value), 6)
                        for value in (cardinality.cardinality_confidence or ())
                    ],
                }
        self._event_count += 1
        self._scene_rescue_count += 1
        if cardinality is not None:
            self._scene_cardinality_rescue_count += 1
        self._events.append(payload)

    def _discard_scene_event(self, event: SettledEvent) -> None:
        if self.scene_boundary is not None:
            self.scene_boundary.pop_event_evidence(event)

    def _queue_scene_events(self, events: Sequence[SettledEvent]) -> None:
        for event in events:
            if event.settlement != "paired":
                self._discard_scene_event(event)
                continue
            self._scene_pending_events.append(event)

    def _primary_busy(self) -> bool:
        return bool(self._tracks) or self._settler.pending_count > 0

    def _scene_episode_has_deferred_single(self, now_ms: float) -> bool:
        start_ms = self._scene_lifecycle_start_ms
        if start_ms is None:
            return False
        return bool(self._pending_singles_for_episode(start_ms, now_ms))

    def _scene_settlement_busy(self) -> bool:
        if self._settler.pending_count > 0:
            return True
        return self.scene_boundary is not None and self.scene_boundary.pending_count > 0

    def _closed_episode_for(self, event: SettledEvent) -> _ClosedLifecycleEpisode | None:
        event_time = self._scene_event_time(event)
        for episode in reversed(self._scene_closed_episodes):
            if episode.start_ms - 1e-9 <= event_time <= episode.close_ms + 1e-9:
                return episode
        return None

    @staticmethod
    def _defer_scene_event(event: SettledEvent, close_ms: float) -> SettledEvent:
        return SettledEvent(
            stream_id=event.stream_id,
            direction=event.direction,
            emitted_at_ms=max(float(event.emitted_at_ms), float(close_ms)),
            evidence_ids=event.evidence_ids,
            evidence_timestamps_ms=event.evidence_timestamps_ms,
            settlement=event.settlement,
            corroborating_evidence_ids=event.corroborating_evidence_ids,
        )

    def _partial_cardinality_direction(
        self,
        episode: _ClosedLifecycleEpisode,
    ) -> str | None:
        if episode.production_event_count != 1:
            self._scene_cardinality_outside_scope_count += 1
            return None
        cardinality_runtime = (
            None
            if self.scene_boundary is None
            else getattr(self.scene_boundary, "cardinality", None)
        )
        if cardinality_runtime is None:
            self._scene_cardinality_outside_scope_count += 1
            return None
        mode = str(getattr(cardinality_runtime, "mode", "directional"))
        if mode == "total":
            if episode.cardinality_total != 2:
                self._scene_cardinality_outside_scope_count += 1
                return None
            if episode.cardinality_total_confidence is None:
                self._scene_cardinality_outside_scope_count += 1
                return None
            if (
                float(episode.cardinality_total_confidence)
                < cardinality_runtime.confidence_threshold
            ):
                self._scene_cardinality_low_confidence_count += 1
                return None
            # Total cardinality grants one event budget only. Direction still comes
            # exclusively from the single compatible paired scene event.
            return "*"

        counts = episode.cardinality_counts
        confidence = episode.cardinality_confidence
        directional_deficit: str | None = None
        if counts is not None and confidence is not None and sum(counts) == 2:
            baseline = (episode.production_entry_count, episode.production_exit_count)
            deficits = (
                max(0, int(counts[0]) - int(baseline[0])),
                max(0, int(counts[1]) - int(baseline[1])),
            )
            if sum(deficits) == 1:
                index = 0 if deficits[0] else 1
                directional_deficit = ("entry", "exit")[index]
                if float(confidence[index]) >= cardinality_runtime.confidence_threshold:
                    return directional_deficit

        if mode == "hybrid":
            if (
                episode.cardinality_total == 2
                and episode.cardinality_total_confidence is not None
                and float(episode.cardinality_total_confidence)
                >= cardinality_runtime.confidence_threshold
            ):
                # The total head supplies the high-confidence event budget. When the
                # directional argmax has exactly one deficit, use it only to select
                # which already-paired scene direction may spend that budget. This
                # avoids requiring both independent direction heads to be >= the
                # permission threshold for a coupled two-event episode.
                if directional_deficit is not None:
                    return directional_deficit
                # If the directional argmax cannot disambiguate, keep the older
                # fallback: exactly one paired scene event may supply the direction.
                return "*"
            if episode.cardinality_total == 2 and episode.cardinality_total_confidence is not None:
                self._scene_cardinality_low_confidence_count += 1
            else:
                self._scene_cardinality_outside_scope_count += 1
            return None

        if counts is not None and confidence is not None and sum(counts) == 2:
            self._scene_cardinality_low_confidence_count += 1
        else:
            self._scene_cardinality_outside_scope_count += 1
        return None

    def _zero_cardinality_veto(self, episode: _ClosedLifecycleEpisode) -> bool:
        """Veto a scene-only rescue only on a high-confidence zero-count prediction."""

        if episode.production_event_count != 0:
            return False
        counts = episode.cardinality_counts
        confidence = episode.cardinality_confidence
        cardinality_runtime = (
            None
            if self.scene_boundary is None
            else getattr(self.scene_boundary, "cardinality", None)
        )
        if cardinality_runtime is not None and getattr(cardinality_runtime, "mode", "directional") == "total":
            return bool(
                episode.cardinality_total == 0
                and episode.cardinality_total_confidence is not None
                and float(episode.cardinality_total_confidence)
                >= cardinality_runtime.confidence_threshold
            )
        if counts != (0, 0) or confidence is None or cardinality_runtime is None:
            return False
        threshold = float(cardinality_runtime.confidence_threshold)
        return all(float(value) >= threshold for value in confidence)

    def _record_primary_events(self, previous_event_count: int) -> None:
        added = max(0, self._event_count - int(previous_event_count))
        if added == 0:
            return
        self._primary_event_total += added
        new_events = list(self._events)[-added:]
        for payload in new_events:
            direction = str(payload.get("direction") or "")
            if direction in self._primary_direction_totals:
                self._primary_direction_totals[direction] += 1

    def _flush_scene_pending(self, now_ms: float) -> None:
        if self.scene_boundary is None or not self._scene_pending_events:
            return
        remaining: list[SettledEvent] = []
        ready_positive: dict[tuple[float, float], tuple[_ClosedLifecycleEpisode, list[SettledEvent]]] = {}
        for event in self._scene_pending_events:
            episode = self._closed_episode_for(event)
            if episode is not None:
                if episode.production_event_count > 0:
                    cardinality_runtime = getattr(self.scene_boundary, "cardinality", None)
                    if cardinality_runtime is None:
                        self._scene_primary_owned_suppressed_count += 1
                        self._discard_scene_event(event)
                        continue
                    if self.scene_boundary.pending_count > 0:
                        remaining.append(event)
                        continue
                    key = (episode.start_ms, episode.close_ms)
                    bucket = ready_positive.get(key)
                    if bucket is None:
                        bucket = (episode, [])
                        ready_positive[key] = bucket
                    bucket[1].append(event)
                    continue
                if self._zero_cardinality_veto(episode):
                    self._scene_cardinality_zero_veto_count += 1
                    self._discard_scene_event(event)
                    continue
                deferred = self._defer_scene_event(event, episode.close_ms)
                self._emit_scene_event(deferred)
                continue

            event_time = self._scene_event_time(event)
            if (
                self._scene_lifecycle_start_ms is not None
                and self._scene_lifecycle_start_ms - 1e-9 <= event_time <= float(now_ms) + 1e-9
            ):
                remaining.append(event)
                continue

            self._scene_outside_lifecycle_suppressed_count += 1
            self._discard_scene_event(event)

        for episode, events in ready_positive.values():
            missing_direction = self._partial_cardinality_direction(episode)
            if missing_direction is None:
                candidate_events = []
            elif missing_direction == "*":
                candidate_events = list(events)
                cardinality_runtime = getattr(self.scene_boundary, "cardinality", None)
                if (
                    str(getattr(cardinality_runtime, "mode", "directional")) == "hybrid"
                    and len(candidate_events) > 1
                ):
                    nonduplicates = [
                        event for event in candidate_events if not self._scene_duplicate(event)
                    ]
                    if nonduplicates:
                        candidate_events = nonduplicates
            else:
                candidate_events = [
                    event for event in events if event.direction == missing_direction
                ]
            if missing_direction is not None:
                self._scene_cardinality_evaluation_count += 1
            accepted = candidate_events[0] if len(candidate_events) == 1 else None
            if missing_direction is not None and accepted is None:
                self._scene_cardinality_ambiguous_candidate_count += 1
            for event in events:
                if event is accepted:
                    deferred = self._defer_scene_event(event, episode.close_ms)
                    self._emit_scene_event(
                        deferred,
                        reason="scene_cardinality_pair_residual",
                        cardinality=episode,
                        # Only the directional head can justify overriding the
                        # same-direction duplicate guard. A total-count fallback
                        # grants event budget but has no directional evidence.
                        allow_duplicate=missing_direction != "*",
                    )
                else:
                    self._scene_primary_owned_suppressed_count += 1
                    self._discard_scene_event(event)
        self._scene_pending_events = remaining

    def _update_scene_lifecycle(self, timestamp_ms: float) -> None:
        if self.scene_boundary is None:
            return
        now_ms = float(timestamp_ms)
        busy = self._primary_busy()
        settlement_busy = self._scene_settlement_busy()
        if not busy:
            self._scene_tracks_only_latched = False
        if (
            busy
            and self._scene_lifecycle_start_ms is None
            and (not self._scene_tracks_only_latched or settlement_busy)
        ):
            self._scene_lifecycle_start_ms = now_ms
            self._scene_lifecycle_start_primary_event_total = (
                self._scene_previous_primary_event_total
            )
            self._scene_lifecycle_start_primary_direction_totals = (
                self._scene_previous_primary_direction_totals[0],
                self._scene_previous_primary_direction_totals[1],
            )
        should_close = self._scene_lifecycle_start_ms is not None and (
            not busy
            or (
                not settlement_busy
                and self._scene_episode_has_deferred_single(now_ms)
            )
        )
        if should_close:
            close_with_tracks = busy
            base_entry_count = max(
                0,
                self._primary_direction_totals["entry"]
                - self._scene_lifecycle_start_primary_direction_totals[0],
            )
            base_exit_count = max(
                0,
                self._primary_direction_totals["exit"]
                - self._scene_lifecycle_start_primary_direction_totals[1],
            )
            base_event_count = max(
                0,
                self._primary_event_total
                - self._scene_lifecycle_start_primary_event_total,
            )
            cardinality_counts = None
            cardinality_confidence = None
            cardinality_total = None
            cardinality_total_confidence = None
            cardinality_runtime = getattr(self.scene_boundary, "cardinality", None)
            pending_singles = self._pending_singles_for_episode(
                self._scene_lifecycle_start_ms,
                now_ms,
            )
            has_scene_candidate = any(
                self._scene_lifecycle_start_ms - 1e-9
                <= self._scene_event_time(event)
                <= now_ms + 1e-9
                for event in self._scene_pending_events
            )
            if (
                cardinality_runtime is not None
                and (
                    base_event_count == 1
                    or bool(pending_singles)
                    or (base_event_count == 0 and has_scene_candidate)
                )
            ):
                result = self.scene_boundary.predict_cardinality(
                    start_ms=self._scene_lifecycle_start_ms,
                    close_ms=now_ms,
                )
                if result is not None:
                    if hasattr(result, "counts"):
                        cardinality_counts = result.counts
                        cardinality_confidence = result.confidence
                    if hasattr(result, "total_count"):
                        cardinality_total = int(result.total_count)
                        cardinality_total_confidence = float(
                            getattr(result, "total_confidence", result.confidence)
                        )
            self._release_pending_singles(
                start_ms=self._scene_lifecycle_start_ms,
                close_ms=now_ms,
                base_counts=(base_entry_count, base_exit_count),
                cardinality_counts=cardinality_counts,
                cardinality_confidence=cardinality_confidence,
                cardinality_total=cardinality_total,
                cardinality_total_confidence=cardinality_total_confidence,
            )
            entry_count = max(
                0,
                self._primary_direction_totals["entry"]
                - self._scene_lifecycle_start_primary_direction_totals[0],
            )
            exit_count = max(
                0,
                self._primary_direction_totals["exit"]
                - self._scene_lifecycle_start_primary_direction_totals[1],
            )
            production_event_count = max(
                0,
                self._primary_event_total
                - self._scene_lifecycle_start_primary_event_total,
            )
            self._scene_closed_episodes.append(
                _ClosedLifecycleEpisode(
                    start_ms=self._scene_lifecycle_start_ms,
                    close_ms=now_ms,
                    production_event_count=production_event_count,
                    production_entry_count=entry_count,
                    production_exit_count=exit_count,
                    cardinality_counts=cardinality_counts,
                    cardinality_confidence=cardinality_confidence,
                    cardinality_total=cardinality_total,
                    cardinality_total_confidence=cardinality_total_confidence,
                )
            )
            self._scene_lifecycle_close_total += 1
            self._scene_lifecycle_start_ms = None
            self._scene_tracks_only_latched = close_with_tracks
        self._flush_scene_pending(now_ms)
        self._scene_previous_primary_event_total = self._primary_event_total
        self._scene_previous_primary_direction_totals = (
            self._primary_direction_totals["entry"],
            self._primary_direction_totals["exit"],
        )

    def observe_stream(
        self,
        *,
        slot_id: str,
        camera_role: str,
        timestamp_ms: float,
        frame_index: int,
        frame_size: tuple[int, int],
        person_tracks: Sequence[PersonTrack],
        tracker_lifecycle: Mapping[str, Any],
    ) -> None:
        before_primary_events = self._event_count
        super().observe_stream(
            slot_id=slot_id,
            camera_role=camera_role,
            timestamp_ms=timestamp_ms,
            frame_index=frame_index,
            frame_size=frame_size,
            person_tracks=person_tracks,
            tracker_lifecycle=tracker_lifecycle,
        )
        self._record_primary_events(before_primary_events)
        if self.scene_boundary is not None:
            with self._lock:
                self._queue_scene_events(
                    self.scene_boundary.observe_stream(
                        slot_id=slot_id,
                        camera_role=camera_role,
                        timestamp_ms=timestamp_ms,
                        frame_size=frame_size,
                        person_tracks=person_tracks,
                    )
                )

    def advance(self, timestamp_ms: float) -> None:
        before_primary_events = self._event_count
        super().advance(timestamp_ms)
        self._record_primary_events(before_primary_events)
        if self.scene_boundary is not None:
            with self._lock:
                self._queue_scene_events(self.scene_boundary.advance(float(timestamp_ms)))
                self._update_scene_lifecycle(float(timestamp_ms))

    def snapshot(self) -> dict[str, Any]:
        payload = super().snapshot()
        payload["mode"] = "retirement_residual"
        payload["parent_model_sha256"] = self.model_sha256
        payload["retirement_start_model_sha256"] = self.retirement_start_model_sha256
        payload["scene_boundary_model_sha256"] = self.scene_boundary_model_sha256
        payload["scene_cardinality_model_sha256"] = self.scene_cardinality_model_sha256
        policy = {
            "version": (
                self.POLICY_VERSION
                if self.scene_boundary is None
                else (
                    (
                        self.SCENE_TOTAL_CARDINALITY_POLICY_VERSION
                        if (
                            self.scene_cardinality_model_sha256 is not None
                            and getattr(
                                getattr(self.scene_boundary, "cardinality", None),
                                "mode",
                                "directional",
                            )
                            == "total"
                        )
                        else (
                            self.SCENE_HYBRID_CARDINALITY_POLICY_VERSION
                            if (
                                self.scene_cardinality_model_sha256 is not None
                                and getattr(
                                    getattr(self.scene_boundary, "cardinality", None),
                                    "mode",
                                    "directional",
                                )
                                == "hybrid"
                            )
                            else self.SCENE_CARDINALITY_POLICY_VERSION
                        )
                    )
                    if self.scene_cardinality_model_sha256 is not None
                    else self.SCENE_POLICY_VERSION
                )
            ),
            "collapse_balanced_ambiguity": True,
            "suppress_unpaired_outside_start": True,
            "unpaired_outside_end_min_confidence": (
                self.UNPAIRED_OUTSIDE_END_MIN_CONFIDENCE
            ),
            "retirement_start_observe_seconds": self.retirement_start_observe_seconds,
        }
        if self.scene_boundary is not None:
            policy["scene_boundary"] = {
                "path": str(self.scene_boundary_model_path),
                "sha256": self.scene_boundary_model_sha256,
                "threshold": self.scene_boundary.threshold,
                "paired_only": True,
                "rescue_policy": "lifecycle_residual",
                "rescue_total": self._scene_rescue_count,
                "duplicate_suppressed_total": self._scene_duplicate_suppressed_count,
                "primary_owned_suppressed_total": (
                    self._scene_primary_owned_suppressed_count
                ),
                "outside_lifecycle_suppressed_total": (
                    self._scene_outside_lifecycle_suppressed_count
                ),
                "buffered_scene_events": len(self._scene_pending_events),
                "closed_lifecycle_episodes": len(self._scene_closed_episodes),
                "lifecycle_close_total": self._scene_lifecycle_close_total,
                "lifecycle_active": self._scene_lifecycle_start_ms is not None,
                "lifecycle_start_ms": self._scene_lifecycle_start_ms,
                "buffered_primary_single_events": len(self._primary_pending_single_events),
                "cardinality_single_veto_total": self._cardinality_single_veto_count,
                "cardinality_single_release_total": self._cardinality_single_release_count,
                "prediction_total": self.scene_boundary.prediction_count,
                "paired_event_total": self.scene_boundary.paired_event_count,
                "pending_boundary_evidence": self.scene_boundary.pending_count,
                "inference_total": self.scene_boundary.inference_count,
                "inference_seconds": self.scene_boundary.inference_seconds,
                "recent_lifecycle_episodes": [
                    {
                        "start_ms": round(float(episode.start_ms), 3),
                        "close_ms": round(float(episode.close_ms), 3),
                        "production_counts": [
                            int(episode.production_entry_count),
                            int(episode.production_exit_count),
                        ],
                        "cardinality_counts": (
                            None
                            if episode.cardinality_counts is None
                            else [int(value) for value in episode.cardinality_counts]
                        ),
                        "cardinality_confidence": (
                            None
                            if episode.cardinality_confidence is None
                            else [
                                round(float(value), 6)
                                for value in episode.cardinality_confidence
                            ]
                        ),
                        "cardinality_total": episode.cardinality_total,
                        "cardinality_total_confidence": (
                            None
                            if episode.cardinality_total_confidence is None
                            else round(float(episode.cardinality_total_confidence), 6)
                        ),
                    }
                    for episode in list(self._scene_closed_episodes)[-8:]
                ],
            }
            cardinality_runtime = getattr(self.scene_boundary, "cardinality", None)
            if cardinality_runtime is not None:
                policy["scene_boundary"]["cardinality"] = {
                    "path": str(self.scene_cardinality_model_path),
                    "sha256": self.scene_cardinality_model_sha256,
                    "mode": getattr(cardinality_runtime, "mode", "directional"),
                    "rescue_policy": (
                        "partial_lifecycle_total_cardinality"
                        if getattr(cardinality_runtime, "mode", "directional") == "total"
                        else (
                            "partial_lifecycle_hybrid_cardinality"
                            if getattr(cardinality_runtime, "mode", "directional") == "hybrid"
                            else "partial_lifecycle_cardinality"
                        )
                    ),
                    "confidence_threshold": cardinality_runtime.confidence_threshold,
                    "rescue_total": self._scene_cardinality_rescue_count,
                    "evaluation_total": self._scene_cardinality_evaluation_count,
                    "low_confidence_total": self._scene_cardinality_low_confidence_count,
                    "ambiguous_candidate_total": (
                        self._scene_cardinality_ambiguous_candidate_count
                    ),
                    "duplicate_override_total": (
                        self._scene_cardinality_duplicate_override_count
                    ),
                    "zero_veto_total": self._scene_cardinality_zero_veto_count,
                    "outside_scope_total": self._scene_cardinality_outside_scope_count,
                    "inference_total": cardinality_runtime.inference_count,
                    "inference_seconds": cardinality_runtime.inference_seconds,
                }
        payload["retirement_residual_policy"] = policy
        return payload
