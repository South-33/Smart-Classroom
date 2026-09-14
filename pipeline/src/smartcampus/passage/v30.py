"""Frozen V30 passage primitives inherited by the current V32 runtime.

These classes are the single implementation used by live passage detection and
validation.  They contain no actor truth and consume only causal track geometry,
raw-lineage metadata and PersonViT embeddings.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .logic import HandoffZone, MotionEvidence, PassageEvent, PassagePolicy, PassageReconciler, TrackObservation

@dataclass(slots=True)
class AppearanceTrackletState:
    prototype: np.ndarray
    gallery: list[np.ndarray]
    last_seen_ms: float
    observations: int = 1


class AppearanceTrackletStabilizer:
    """Camera-local PersonViT stabilization inherited by production V32.

    Raw tracker IDs are treated as continuity hints, not authoritative person
    identities. A raw ID may keep its local identity across short gaps when
    appearance agrees. Otherwise the observation is matched against recently
    seen local appearance prototypes or starts a new local generation.

    It is a passage-local identity layer only; SFSORT remains the production tracker.
    """

    def __init__(
        self,
        *,
        match_threshold: float,
        continuation_threshold: float,
        minimum_margin: float,
        stitch_window_ms: float,
        raw_trust_gap_ms: float,
        id_base: int,
        gallery_size: int = 5,
        gallery_top_k: int = 0,
        gallery_novelty_similarity: float = 0.9995,
    ) -> None:
        if gallery_size <= 0:
            raise ValueError("gallery_size must be positive")
        if gallery_top_k < 0:
            raise ValueError("gallery_top_k must be non-negative")
        self.match_threshold = float(match_threshold)
        self.continuation_threshold = float(continuation_threshold)
        self.minimum_margin = float(minimum_margin)
        self.stitch_window_ms = float(stitch_window_ms)
        self.raw_trust_gap_ms = float(raw_trust_gap_ms)
        self.gallery_size = int(gallery_size)
        self.gallery_top_k = int(gallery_top_k)
        self.gallery_novelty_similarity = float(gallery_novelty_similarity)
        self.next_id = int(id_base)
        self.raw_binding: dict[int, int] = {}
        self.raw_last_seen_ms: dict[int, float] = {}
        self.states: dict[int, AppearanceTrackletState] = {}

    @staticmethod
    def _normalized(vector: np.ndarray) -> np.ndarray:
        value = np.asarray(vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(value))
        if norm <= 1e-12:
            return value
        return value / norm

    def _new_identity(self, embedding: np.ndarray, timestamp_ms: float) -> int:
        identity = self.next_id
        self.next_id += 1
        normalized = self._normalized(embedding)
        self.states[identity] = AppearanceTrackletState(
            prototype=normalized,
            gallery=[np.ascontiguousarray(normalized)],
            last_seen_ms=float(timestamp_ms),
        )
        return identity

    def _state_similarity(
        self,
        current: np.ndarray,
        state: AppearanceTrackletState,
    ) -> float:
        if self.gallery_top_k <= 0 or not state.gallery:
            return float(np.dot(current, state.prototype))
        scores = np.sort(
            np.asarray([float(np.dot(current, exemplar)) for exemplar in state.gallery])
        )[::-1]
        count = min(self.gallery_top_k, len(scores))
        return float(np.mean(scores[:count]))

    def _update(self, identity: int, embedding: np.ndarray, timestamp_ms: float) -> None:
        state = self.states[identity]
        current = self._normalized(embedding)
        # A short cumulative prototype is deliberately conservative. It avoids
        # letting one bad frame overwrite the local appearance history while
        # still adapting across the five measured samples used by the probe.
        count = min(8, state.observations)
        state.prototype = self._normalized(state.prototype * count + current)
        if (
            not state.gallery
            or max(float(np.dot(current, exemplar)) for exemplar in state.gallery)
            < self.gallery_novelty_similarity
        ):
            state.gallery.append(np.ascontiguousarray(current))
            if len(state.gallery) > self.gallery_size:
                del state.gallery[: len(state.gallery) - self.gallery_size]
        state.observations = min(8, state.observations + 1)
        state.last_seen_ms = float(timestamp_ms)

    def assign(
        self,
        *,
        raw_track_id: int,
        embedding: np.ndarray,
        timestamp_ms: float,
        occupied: set[int],
    ) -> int:
        current = self._normalized(embedding)
        prior_identity = self.raw_binding.get(raw_track_id)
        prior_seen = self.raw_last_seen_ms.get(raw_track_id)
        raw_gap = None if prior_seen is None else float(timestamp_ms) - prior_seen
        self.raw_last_seen_ms[raw_track_id] = float(timestamp_ms)

        if prior_identity is not None and prior_identity not in occupied:
            state = self.states.get(prior_identity)
            if state is not None and raw_gap is not None and raw_gap <= self.raw_trust_gap_ms:
                similarity = self._state_similarity(current, state)
                if similarity >= self.continuation_threshold:
                    self._update(prior_identity, current, timestamp_ms)
                    return prior_identity

        ranked: list[tuple[float, int]] = []
        for identity, state in self.states.items():
            if identity in occupied:
                continue
            if float(timestamp_ms) - state.last_seen_ms > self.stitch_window_ms:
                continue
            ranked.append((self._state_similarity(current, state), identity))
        ranked.sort(reverse=True)
        if ranked and ranked[0][0] >= self.match_threshold:
            second = ranked[1][0] if len(ranked) > 1 else -1.0
            if ranked[0][0] - second >= self.minimum_margin:
                identity = ranked[0][1]
                self.raw_binding[raw_track_id] = identity
                self._update(identity, current, timestamp_ms)
                return identity

        identity = self._new_identity(current, timestamp_ms)
        self.raw_binding[raw_track_id] = identity
        return identity

def release_delayed_emergence_evidence(
    evidences: Sequence[MotionEvidence],
    *,
    now_ms: float,
    delay_ms: float,
    pending: list[tuple[float, MotionEvidence]],
) -> list[MotionEvidence]:
    """Release passage evidence while causally delaying arrival decisions.

    Capture timestamps remain unchanged. Only ``emerge_handoff`` evidence is
    held, allowing a live local track to accumulate a short appearance gallery
    before cross-camera reconciliation. A zero delay is exactly pass-through.
    """

    if delay_ms < 0:
        raise ValueError("delay_ms must be non-negative")
    ready: list[MotionEvidence] = []
    retained: list[tuple[float, MotionEvidence]] = []
    for release_ms, evidence in pending:
        if release_ms <= float(now_ms) + 1e-9:
            ready.append(evidence)
        else:
            retained.append((release_ms, evidence))
    pending[:] = retained
    for evidence in evidences:
        if delay_ms > 0 and evidence.state == "emerge_handoff":
            pending.append((float(evidence.timestamp_ms) + float(delay_ms), evidence))
        else:
            ready.append(evidence)
    ready.sort(key=lambda item: item.timestamp_ms)
    return ready

class AppearancePassageReconciler(PassageReconciler):
    """V30 pairwise passage gate over camera-local appearance galleries."""

    def __init__(
        self,
        policy: PassagePolicy,
        *,
        galleries: dict[tuple[str, int], list[np.ndarray]],
        match_threshold: float,
        top_k: int,
        appearance_weight: float,
        reject_active_source: bool = False,
        defer_better_active_arrival: bool = False,
        ignore_same_lineage_active_arrival: bool = False,
        ignore_preexisting_active_arrival_for_entry: bool = False,
        reject_preexisting_arrival_lineage: bool = False,
        minimum_entry_transition_ms: float = 0.0,
        maximum_entry_transition_ms: float | None = None,
        minimum_exit_transition_ms: float = 0.0,
        entry_lineage_source_dedup_ms: float = 0.0,
        exit_lineage_source_dedup_ms: float = 0.0,
        entry_lineage_source_dedup_similarity_threshold: float | None = None,
        exit_lineage_source_dedup_similarity_threshold: float | None = None,
        entry_lineage_pair_dedup_ms: float = 0.0,
        entry_lineage_source_repeat_ms: float = 0.0,
        entry_lineage_source_similarity_threshold: float | None = None,
        exit_lineage_pair_dedup_ms: float = 0.0,
        exit_lineage_overlap_dedup_source_similarity_threshold: float | None = None,
        capture_pair_diagnostics: bool = False,
        physical_entry_gate_model: dict[str, Any] | None = None,
        physical_entry_gate_threshold: float | None = None,
        physical_entry_gate_appearance_threshold: float | None = None,
        physical_entry_gate_appearance_override_threshold: float | None = None,
        physical_exit_gate_model: dict[str, Any] | None = None,
        physical_exit_gate_threshold: float | None = None,
        observation_payloads: list[dict[str, Any]] | None = None,
        run_id: str | None = None,
    ) -> None:
        super().__init__(policy, run_id=run_id)
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.galleries = galleries
        self.match_threshold = float(match_threshold)
        self.top_k = int(top_k)
        self.appearance_weight = float(appearance_weight)
        self.reject_active_source = bool(reject_active_source)
        self.defer_better_active_arrival = bool(defer_better_active_arrival)
        self.ignore_same_lineage_active_arrival = bool(ignore_same_lineage_active_arrival)
        self.ignore_preexisting_active_arrival_for_entry = bool(
            ignore_preexisting_active_arrival_for_entry
        )
        self.reject_preexisting_arrival_lineage = bool(reject_preexisting_arrival_lineage)
        self.minimum_entry_transition_ms = float(minimum_entry_transition_ms)
        self.maximum_entry_transition_ms = (
            float(policy.maximum_transition_ms)
            if maximum_entry_transition_ms is None
            else float(maximum_entry_transition_ms)
        )
        self.entry_base_reconciler = PassageReconciler(
            dataclasses.replace(policy, maximum_transition_ms=self.maximum_entry_transition_ms)
        )
        self.minimum_exit_transition_ms = float(minimum_exit_transition_ms)
        self.entry_lineage_source_dedup_ms = float(entry_lineage_source_dedup_ms)
        self.exit_lineage_source_dedup_ms = float(exit_lineage_source_dedup_ms)
        self.entry_lineage_source_dedup_similarity_threshold = (
            None
            if entry_lineage_source_dedup_similarity_threshold is None
            else float(entry_lineage_source_dedup_similarity_threshold)
        )
        self.exit_lineage_source_dedup_similarity_threshold = (
            None
            if exit_lineage_source_dedup_similarity_threshold is None
            else float(exit_lineage_source_dedup_similarity_threshold)
        )
        self.entry_lineage_pair_dedup_ms = float(entry_lineage_pair_dedup_ms)
        self.entry_lineage_source_repeat_ms = float(entry_lineage_source_repeat_ms)
        self.entry_lineage_source_similarity_threshold = (
            None
            if entry_lineage_source_similarity_threshold is None
            else float(entry_lineage_source_similarity_threshold)
        )
        self.exit_lineage_pair_dedup_ms = float(exit_lineage_pair_dedup_ms)
        self.exit_lineage_overlap_dedup_source_similarity_threshold = (
            None
            if exit_lineage_overlap_dedup_source_similarity_threshold is None
            else float(exit_lineage_overlap_dedup_source_similarity_threshold)
        )
        self.capture_pair_diagnostics = bool(capture_pair_diagnostics)
        self.pair_diagnostics: list[dict[str, Any]] = []
        self.active_track_keys: set[tuple[str, int]] = set()
        self.track_lineages: dict[tuple[str, int], int] = {}
        self.lineage_first_seen_ms: dict[tuple[str, int], float] = {}
        self.consumed_source_lineages: dict[
            tuple[str, str, int], tuple[float, tuple[np.ndarray, ...]]
        ] = {}
        self.consumed_entry_lineage_pairs: dict[
            tuple[str, int, str, int], tuple[float, float, tuple[np.ndarray, ...]]
        ] = {}
        self.consumed_exit_lineage_pairs: dict[
            tuple[str, int, str, int],
            list[tuple[float, float, tuple[np.ndarray, ...]]],
        ] = defaultdict(list)
        self.consumed_exit_lineage_pair_timestamps: dict[
            tuple[str, int, str, int], float
        ] = {}
        self.physical_entry_gate_model = physical_entry_gate_model
        self.physical_entry_gate_threshold = (
            None if physical_entry_gate_threshold is None else float(physical_entry_gate_threshold)
        )
        self.physical_entry_gate_appearance_threshold = (
            None
            if physical_entry_gate_appearance_threshold is None
            else float(physical_entry_gate_appearance_threshold)
        )
        self.physical_entry_gate_appearance_override_threshold = (
            None
            if physical_entry_gate_appearance_override_threshold is None
            else float(physical_entry_gate_appearance_override_threshold)
        )
        self.physical_exit_gate_model = physical_exit_gate_model
        self.physical_exit_gate_threshold = (
            None if physical_exit_gate_threshold is None else float(physical_exit_gate_threshold)
        )
        self.observation_payloads = observation_payloads if observation_payloads is not None else []
        if self.physical_entry_gate_model is not None and self.physical_entry_gate_threshold is None:
            raise ValueError("physical entry gate model requires a threshold")
        if (
            self.physical_entry_gate_appearance_override_threshold is not None
            and self.physical_entry_gate_appearance_threshold is None
        ):
            raise ValueError("physical entry appearance override requires an appearance threshold")
        if self.physical_exit_gate_model is not None and self.physical_exit_gate_threshold is None:
            raise ValueError("physical exit gate model requires a threshold")

    def _prune_source_lineage_dedup(self, reference_ms: float) -> None:
        """Drop consumed raw source IDs once no configured guard can use them."""

        maximum_window_ms = max(
            self.entry_lineage_source_dedup_ms,
            self.exit_lineage_source_dedup_ms,
        )
        if maximum_window_ms <= 0.0:
            self.consumed_source_lineages.clear()
            return
        self.consumed_source_lineages = {
            key: consumed
            for key, consumed in self.consumed_source_lineages.items()
            if float(reference_ms) - float(consumed[0]) < maximum_window_ms - 1e-9
        }

    def _record_event(self, event: PassageEvent) -> None:
        super()._record_event(event)
        if event.status != "confirmed" or event.arrival is None:
            return
        self._prune_source_lineage_dedup(float(event.source.timestamp_ms))
        source_key = (event.source.slot_id, int(event.source.track_id))
        source_lineage = self.track_lineages.get(source_key)
        source_gallery = tuple(
            np.ascontiguousarray(item.copy())
            for item in self.galleries.get(source_key, ())
        )
        if source_lineage is not None:
            source_dedup_ms = (
                self.entry_lineage_source_dedup_ms
                if event.direction == "entry"
                else self.exit_lineage_source_dedup_ms
            )
            if source_dedup_ms > 0.0:
                self.consumed_source_lineages[
                    (event.direction, event.source.slot_id, int(source_lineage))
                ] = (float(event.source.timestamp_ms), source_gallery)
        arrival_lineage = self.track_lineages.get((event.arrival.slot_id, int(event.arrival.track_id)))
        if source_lineage is None or arrival_lineage is None:
            return
        lineage_pair = (
            event.source.slot_id,
            int(source_lineage),
            event.arrival.slot_id,
            int(arrival_lineage),
        )
        if event.direction == "entry" and self.entry_lineage_pair_dedup_ms > 0.0:
            self.consumed_entry_lineage_pairs[lineage_pair] = (
                float(event.timestamp_ms),
                float(event.source.timestamp_ms),
                source_gallery,
            )
        if (
            event.direction == "exit"
            and self.exit_lineage_pair_dedup_ms > 0.0
        ):
            self.consumed_exit_lineage_pair_timestamps[lineage_pair] = float(event.timestamp_ms)
        if (
            event.direction == "exit"
            and self.exit_lineage_overlap_dedup_source_similarity_threshold is not None
        ):
            self.consumed_exit_lineage_pairs[lineage_pair].append(
                (
                    float(event.source.timestamp_ms),
                    float(event.arrival.timestamp_ms),
                    source_gallery,
                )
            )

    @staticmethod
    def _motion_features(
        observations: Sequence[dict[str, Any]],
        *,
        slot_id: str,
        endpoint_ms: float,
        track_id: int | None = None,
        raw_track_id: int | None = None,
    ) -> dict[str, float | int | None]:
        rows = [
            item
            for item in observations
            if item["slot_id"] == slot_id
            and (
                (raw_track_id is not None and int(item.get("raw_track_id", -1)) == int(raw_track_id))
                or (raw_track_id is None and track_id is not None and int(item["track_id"]) == int(track_id))
            )
            and endpoint_ms - 600.0 - 1e-9 <= float(item["timestamp_ms"]) <= endpoint_ms + 1e-9
        ]
        rows.sort(key=lambda item: float(item["timestamp_ms"]))
        if not rows:
            return {
                "observation_count": 0,
                "span_ms": 0.0,
                "dx_over_median_width": 0.0,
                "left_step_fraction": 0.5,
                "endpoint_aspect": 0.0,
            }

        values: list[tuple[float, float, float, float]] = []
        for item in rows:
            x1, _y1, x2, y2 = (float(value) for value in item["bbox"])
            y1 = float(item["bbox"][1])
            frame_width, _frame_height = (
                (float(value) for value in item.get("frame_size", (1920, 1080)))
            )
            width = max(1.0, x2 - x1)
            height = max(1.0, y2 - y1)
            values.append(
                (
                    (x1 + x2) / (2.0 * frame_width),
                    width / frame_width,
                    width / height,
                    float(item["timestamp_ms"]),
                )
            )
        widths = np.asarray([item[1] for item in values], dtype=np.float64)
        centers = np.asarray([item[0] for item in values], dtype=np.float64)
        steps = np.diff(centers)
        dx = float(values[-1][0] - values[0][0])
        return {
            "observation_count": len(rows),
            "span_ms": float(values[-1][3] - values[0][3]),
            "dx_over_median_width": dx / max(float(np.median(widths)), 1e-9),
            "left_step_fraction": 0.5 if not len(steps) else float(np.mean(steps < 0.0)),
            "endpoint_aspect": float(values[-1][2]),
        }

    def _physical_exit_score(
        self,
        approach: MotionEvidence,
        emerge: MotionEvidence,
        base_cost: float,
    ) -> tuple[float, dict[str, Any]]:
        model = self.physical_exit_gate_model
        if model is None:
            raise RuntimeError("physical exit score requested without a model")
        expected_features = [
            "base_cost",
            "gap_s",
            "source_selected_toward_edge_widths",
            "source_selected_toward_step_fraction",
            "source_selected_motion_is_stable",
            "source_stable_span_s",
            "source_raw_span_s",
            "source_endpoint_aspect",
            "source_confidence",
            "arrival_confidence",
        ]
        if list(model.get("feature_names") or []) != expected_features:
            raise RuntimeError("physical exit gate feature contract mismatch")
        stable = self._motion_features(
            self.observation_payloads,
            slot_id=approach.slot_id,
            track_id=int(approach.track_id),
            endpoint_ms=float(approach.timestamp_ms),
        )
        raw_track_id = self.track_lineages.get((approach.slot_id, int(approach.track_id)))
        raw = self._motion_features(
            self.observation_payloads,
            slot_id=approach.slot_id,
            raw_track_id=raw_track_id,
            endpoint_ms=float(approach.timestamp_ms),
        )
        use_stable = (
            float(stable["span_ms"] or 0.0) >= 400.0
            and int(stable["observation_count"] or 0) >= 10
        )
        selected = stable if use_stable else raw
        toward = -float(selected["dx_over_median_width"] or 0.0)
        step = float(selected["left_step_fraction"] if selected["left_step_fraction"] is not None else 0.5)
        vector = np.asarray(
            [
                float(base_cost),
                (float(emerge.timestamp_ms) - float(approach.timestamp_ms)) / 1000.0,
                toward,
                step,
                float(use_stable),
                float(stable["span_ms"] or 0.0) / 1000.0,
                float(raw["span_ms"] or 0.0) / 1000.0,
                float(stable["endpoint_aspect"] or 0.0),
                float(approach.confidence),
                float(emerge.confidence),
            ],
            dtype=np.float64,
        )
        mean = np.asarray(model["mean"], dtype=np.float64)
        scale = np.asarray(model["scale"], dtype=np.float64)
        weights = np.asarray(model["weights"], dtype=np.float64)
        standardized = (vector - mean) / scale
        logit = float(np.clip(weights[0] + standardized @ weights[1:], -30.0, 30.0))
        score = float(1.0 / (1.0 + np.exp(-logit)))
        return score, {
            "score": score,
            "threshold": self.physical_exit_gate_threshold,
            "features": dict(zip(expected_features, (float(value) for value in vector), strict=True)),
            "raw_track_id": raw_track_id,
        }

    def _physical_entry_score(
        self,
        approach: MotionEvidence,
        emerge: MotionEvidence,
        base_cost: float,
    ) -> tuple[float, dict[str, Any]]:
        model = self.physical_entry_gate_model
        if model is None:
            raise RuntimeError("physical entry score requested without a model")
        expected_features = [
            "base_cost",
            "gap_s",
            "source_selected_toward_edge_widths",
            "source_selected_toward_step_fraction",
            "source_selected_motion_is_stable",
            "source_stable_span_s",
            "source_raw_span_s",
            "source_endpoint_aspect",
            "source_confidence",
            "arrival_confidence",
        ]
        if list(model.get("feature_names") or []) != expected_features:
            raise RuntimeError("physical entry gate feature contract mismatch")
        stable = self._motion_features(
            self.observation_payloads,
            slot_id=approach.slot_id,
            track_id=int(approach.track_id),
            endpoint_ms=float(approach.timestamp_ms),
        )
        raw_track_id = self.track_lineages.get((approach.slot_id, int(approach.track_id)))
        raw = self._motion_features(
            self.observation_payloads,
            slot_id=approach.slot_id,
            raw_track_id=raw_track_id,
            endpoint_ms=float(approach.timestamp_ms),
        )
        use_stable = (
            float(stable["span_ms"] or 0.0) >= 400.0
            and int(stable["observation_count"] or 0) >= 10
        )
        selected = stable if use_stable else raw
        toward = float(selected["dx_over_median_width"] or 0.0)
        left_step = float(
            selected["left_step_fraction"] if selected["left_step_fraction"] is not None else 0.5
        )
        step = 1.0 - left_step
        vector = np.asarray(
            [
                float(base_cost),
                (float(emerge.timestamp_ms) - float(approach.timestamp_ms)) / 1000.0,
                toward,
                step,
                float(use_stable),
                float(stable["span_ms"] or 0.0) / 1000.0,
                float(raw["span_ms"] or 0.0) / 1000.0,
                float(stable["endpoint_aspect"] or 0.0),
                float(approach.confidence),
                float(emerge.confidence),
            ],
            dtype=np.float64,
        )
        mean = np.asarray(model["mean"], dtype=np.float64)
        scale = np.asarray(model["scale"], dtype=np.float64)
        weights = np.asarray(model["weights"], dtype=np.float64)
        standardized = (vector - mean) / scale
        logit = float(np.clip(weights[0] + standardized @ weights[1:], -30.0, 30.0))
        score = float(1.0 / (1.0 + np.exp(-logit)))
        return score, {
            "score": score,
            "threshold": self.physical_entry_gate_threshold,
            "features": dict(zip(expected_features, (float(value) for value in vector), strict=True)),
            "raw_track_id": raw_track_id,
        }

    @staticmethod
    def _score(
        first_gallery: Sequence[np.ndarray],
        second_gallery: Sequence[np.ndarray],
        *,
        top_k: int,
    ) -> float | None:
        if not first_gallery or not second_gallery:
            return None
        first = np.asarray(first_gallery, dtype=np.float32)
        second = np.asarray(second_gallery, dtype=np.float32)
        scores = np.sort((first @ second.T).reshape(-1))[::-1]
        count = min(int(top_k), len(scores))
        return float(np.mean(scores[:count]))

    def _pair_cost(
        self,
        direction: str,
        first: MotionEvidence,
        second: MotionEvidence,
    ) -> float | None:
        approach = first if first.state == "approach_handoff" else second
        emerge = second if first.state == "approach_handoff" else first
        approach_key = (approach.slot_id, approach.track_id)
        emerge_key = (emerge.slot_id, emerge.track_id)
        appearance_score: float | None = None
        base: float | None = None
        competitors: list[dict[str, Any]] = []
        physical_entry_gate: dict[str, Any] | None = None
        physical_exit_gate: dict[str, Any] | None = None
        entry_dedup_source_similarity: float | None = None
        source_dedup_similarity: float | None = None
        reason = "accepted"

        def finish(value: float | None, rejection_reason: str | None = None) -> float | None:
            if rejection_reason is not None:
                reason_value = rejection_reason
            else:
                reason_value = reason
            if self.capture_pair_diagnostics:
                self.pair_diagnostics.append(
                    {
                        "direction": direction,
                        "reason": reason_value,
                        "cost": value,
                        "base_cost": base,
                        "appearance_score": appearance_score,
                        "gap_ms": float(emerge.timestamp_ms) - float(approach.timestamp_ms),
                        "approach": {
                            "slot_id": approach.slot_id,
                            "camera_role": approach.camera_role,
                            "track_id": approach.track_id,
                            "timestamp_ms": float(approach.timestamp_ms),
                            "confidence": float(approach.confidence),
                        },
                        "emerge": {
                            "slot_id": emerge.slot_id,
                            "camera_role": emerge.camera_role,
                            "track_id": emerge.track_id,
                            "timestamp_ms": float(emerge.timestamp_ms),
                            "confidence": float(emerge.confidence),
                        },
                        "approach_gallery_size": len(self.galleries.get(approach_key, ())),
                        "emerge_gallery_size": len(self.galleries.get(emerge_key, ())),
                        "active_source": approach_key in self.active_track_keys,
                        "approach_lineage": self.track_lineages.get(approach_key),
                        "emerge_lineage": self.track_lineages.get(emerge_key),
                        "competitors": competitors,
                        "entry_dedup_source_similarity": entry_dedup_source_similarity,
                        "source_dedup_similarity": source_dedup_similarity,
                        "physical_entry_gate": physical_entry_gate,
                        "physical_exit_gate": physical_exit_gate,
                    }
                )
            return value

        if self.reject_active_source and approach_key in self.active_track_keys:
            return finish(None, "active_source")
        source_dedup_ms = (
            self.entry_lineage_source_dedup_ms
            if direction == "entry"
            else self.exit_lineage_source_dedup_ms
        )
        source_dedup_similarity_threshold = (
            self.entry_lineage_source_dedup_similarity_threshold
            if direction == "entry"
            else self.exit_lineage_source_dedup_similarity_threshold
        )
        if source_dedup_ms > 0.0:
            source_lineage = self.track_lineages.get(approach_key)
            if source_lineage is not None:
                consumed_source = self.consumed_source_lineages.get(
                    (direction, approach.slot_id, int(source_lineage))
                )
                if (
                    consumed_source is not None
                    and abs(float(approach.timestamp_ms) - consumed_source[0])
                    < source_dedup_ms - 1e-9
                ):
                    if source_dedup_similarity_threshold is None:
                        return finish(None, f"{direction}_consumed_source_lineage")
                    source_dedup_similarity = self._score(
                        consumed_source[1],
                        self.galleries.get(approach_key, ()),
                        top_k=self.top_k,
                    )
                    if (
                        source_dedup_similarity is not None
                        and source_dedup_similarity >= source_dedup_similarity_threshold
                    ):
                        return finish(None, f"{direction}_consumed_source_lineage")
        if (
            direction == "entry"
            and emerge.timestamp_ms - approach.timestamp_ms
            < self.minimum_entry_transition_ms - 1e-9
        ):
            return finish(None, "entry_minimum_transition")
        if direction == "entry" and self.entry_lineage_pair_dedup_ms > 0.0:
            source_lineage = self.track_lineages.get(approach_key)
            arrival_lineage = self.track_lineages.get(emerge_key)
            if source_lineage is not None and arrival_lineage is not None:
                lineage_pair = (
                    approach.slot_id,
                    int(source_lineage),
                    emerge.slot_id,
                    int(arrival_lineage),
                )
                consumed = self.consumed_entry_lineage_pairs.get(lineage_pair)
                if (
                    consumed is not None
                    and emerge.timestamp_ms - consumed[0] < self.entry_lineage_pair_dedup_ms - 1e-9
                    and abs(approach.timestamp_ms - consumed[1])
                    <= self.entry_lineage_source_repeat_ms + 1e-9
                ):
                    entry_dedup_source_similarity = self._score(
                        consumed[2],
                        self.galleries.get(approach_key, ()),
                        top_k=self.top_k,
                    )
                    if (
                        self.entry_lineage_source_similarity_threshold is None
                        or (
                            entry_dedup_source_similarity is not None
                            and entry_dedup_source_similarity
                            >= self.entry_lineage_source_similarity_threshold
                        )
                    ):
                        return finish(None, "entry_consumed_lineage_pair")
        if direction == "exit" and self.exit_lineage_pair_dedup_ms > 0.0:
            source_lineage = self.track_lineages.get(approach_key)
            arrival_lineage = self.track_lineages.get(emerge_key)
            if source_lineage is not None and arrival_lineage is not None:
                lineage_pair = (
                    approach.slot_id,
                    int(source_lineage),
                    emerge.slot_id,
                    int(arrival_lineage),
                )
                consumed_ms = self.consumed_exit_lineage_pair_timestamps.get(lineage_pair)
                if (
                    consumed_ms is not None
                    and emerge.timestamp_ms - consumed_ms
                    < self.exit_lineage_pair_dedup_ms - 1e-9
                ):
                    return finish(None, "exit_consumed_lineage_pair")
        if (
            direction == "exit"
            and self.exit_lineage_overlap_dedup_source_similarity_threshold is not None
        ):
            source_lineage = self.track_lineages.get(approach_key)
            arrival_lineage = self.track_lineages.get(emerge_key)
            if source_lineage is not None and arrival_lineage is not None:
                lineage_pair = (
                    approach.slot_id,
                    int(source_lineage),
                    emerge.slot_id,
                    int(arrival_lineage),
                )
                consumed = self.consumed_exit_lineage_pairs.get(lineage_pair, [])
                # Once a previous transition ends before this source endpoint, it
                # cannot overlap any future pair and can be dropped. This keeps
                # the research guard bounded without introducing a time window.
                consumed = [item for item in consumed if item[1] >= approach.timestamp_ms - 1e-9]
                self.consumed_exit_lineage_pairs[lineage_pair] = consumed
                for prior_source_ms, prior_arrival_ms, prior_source_gallery in consumed:
                    overlaps = (
                        approach.timestamp_ms <= prior_arrival_ms + 1e-9
                        and prior_source_ms <= emerge.timestamp_ms + 1e-9
                    )
                    if not overlaps:
                        continue
                    exit_dedup_source_similarity = self._score(
                        prior_source_gallery,
                        self.galleries.get(approach_key, ()),
                        top_k=self.top_k,
                    )
                    if (
                        exit_dedup_source_similarity is not None
                        and exit_dedup_source_similarity
                        >= self.exit_lineage_overlap_dedup_source_similarity_threshold
                    ):
                        return finish(None, "exit_consumed_lineage_overlap")
        if (
            direction == "exit"
            and emerge.timestamp_ms - approach.timestamp_ms
            < self.minimum_exit_transition_ms - 1e-9
        ):
            return finish(None, "exit_minimum_transition")
        if self.reject_preexisting_arrival_lineage:
            emerge_lineage = self.track_lineages.get(emerge_key)
            if emerge_lineage is not None:
                first_seen_ms = self.lineage_first_seen_ms.get((emerge.slot_id, emerge_lineage))
                if first_seen_ms is not None and first_seen_ms < approach.timestamp_ms - 1e-9:
                    return finish(None, "preexisting_arrival_lineage")
        base = (
            self.entry_base_reconciler._pair_cost(direction, first, second)  # type: ignore[arg-type]
            if direction == "entry"
            else super()._pair_cost(direction, first, second)  # type: ignore[arg-type]
        )
        if base is None:
            return finish(None, "base_gate")
        appearance_score = self._score(
            self.galleries.get((first.slot_id, first.track_id), ()),
            self.galleries.get((second.slot_id, second.track_id), ()),
            top_k=self.top_k,
        )
        if appearance_score is None:
            return finish(None, "missing_gallery")
        physical_override = False
        if direction == "entry" and self.physical_entry_gate_model is not None:
            physical_score, physical_entry_gate = self._physical_entry_score(approach, emerge, base)
            if physical_score < float(self.physical_entry_gate_threshold):
                return finish(None, "physical_entry_below_threshold")
            if self.physical_entry_gate_appearance_threshold is not None:
                appearance_override = (
                    self.physical_entry_gate_appearance_override_threshold is not None
                    and physical_score
                    >= self.physical_entry_gate_appearance_override_threshold
                )
                if (
                    appearance_score < self.physical_entry_gate_appearance_threshold
                    and not appearance_override
                ):
                    return finish(None, "physical_entry_appearance_below_threshold")
                physical_override = True
        if direction == "exit" and self.physical_exit_gate_model is not None:
            physical_score, physical_exit_gate = self._physical_exit_score(approach, emerge, base)
            if physical_score < float(self.physical_exit_gate_threshold):
                return finish(None, "physical_exit_below_threshold")
            physical_override = True
        if not physical_override and appearance_score < self.match_threshold:
            return finish(None, "appearance_below_threshold")
        if self.defer_better_active_arrival:
            approach_gallery = self.galleries.get(approach_key, ())
            emerge_lineage = self.track_lineages.get(emerge_key)
            for active_key in sorted(self.active_track_keys):
                if active_key == emerge_key:
                    continue
                if active_key[0] != emerge.slot_id:
                    continue
                active_lineage = self.track_lineages.get(active_key)
                if (
                    self.ignore_same_lineage_active_arrival
                    and emerge_lineage is not None
                    and active_lineage == emerge_lineage
                ):
                    continue
                active_first_seen_ms = (
                    None
                    if active_lineage is None
                    else self.lineage_first_seen_ms.get((active_key[0], active_lineage))
                )
                if (
                    direction == "entry"
                    and self.ignore_preexisting_active_arrival_for_entry
                    and active_first_seen_ms is not None
                    and active_first_seen_ms < approach.timestamp_ms - 1e-9
                ):
                    competitors.append(
                        {
                            "slot_id": active_key[0],
                            "track_id": active_key[1],
                            "lineage": active_lineage,
                            "appearance_score": None,
                            "first_seen_ms": active_first_seen_ms,
                            "ignored_preexisting": True,
                        }
                    )
                    continue
                competitor_score = self._score(
                    approach_gallery,
                    self.galleries.get(active_key, ()),
                    top_k=self.top_k,
                )
                if competitor_score is not None:
                    competitors.append(
                        {
                            "slot_id": active_key[0],
                            "track_id": active_key[1],
                            "lineage": active_lineage,
                            "appearance_score": competitor_score,
                            "first_seen_ms": active_first_seen_ms,
                            "ignored_preexisting": False,
                        }
                    )
                    if competitor_score > appearance_score + 1e-9:
                        return finish(None, "better_active_arrival")
        return finish(base + self.appearance_weight * (1.0 - appearance_score))

def _metrics(observation: TrackObservation) -> tuple[float, float, float]:
    width, height = observation.frame_size
    x1, y1, x2, y2 = observation.bbox
    center_x = (x1 + x2) * 0.5 / max(1.0, float(width))
    foot_y = y2 / max(1.0, float(height))
    box_height = max(0.0, float(y2 - y1)) / max(1.0, float(height))
    return center_x, foot_y, box_height

@dataclass(slots=True)
class EnvelopeTrack:
    first: TrackObservation
    last: TrackObservation
    observations: int = 1
    start_window: list[TrackObservation] = field(default_factory=list)
    tail_window: deque[TrackObservation] = field(default_factory=deque)
    emerged: bool = False


class EndpointEnvelopeTransitionDetector:
    """V30 causal endpoint-envelope detector."""

    def __init__(
        self,
        *,
        history_window_ms: float,
        missing_after_ms: float,
        minimum_observations: int,
        emerge_min_height: float,
        emerge_min_foot_y: float,
        inside_approach_min_height: float,
        inside_approach_min_foot_y: float,
        inside_approach_min_box_aspect_ratio: float,
        inside_approach_min_last_box_aspect_ratio: float,
        outside_approach_min_height: float,
        outside_approach_min_foot_y: float,
        outside_approach_min_center_x: float,
        fallback_zones: Mapping[str, HandoffZone] | None = None,
    ) -> None:
        self.history_window_ms = float(history_window_ms)
        self.missing_after_ms = float(missing_after_ms)
        self.minimum_observations = int(minimum_observations)
        self.emerge_min_height = float(emerge_min_height)
        self.emerge_min_foot_y = float(emerge_min_foot_y)
        self.inside_approach_min_height = float(inside_approach_min_height)
        self.inside_approach_min_foot_y = float(inside_approach_min_foot_y)
        self.inside_approach_min_box_aspect_ratio = float(
            inside_approach_min_box_aspect_ratio
        )
        self.inside_approach_min_last_box_aspect_ratio = float(
            inside_approach_min_last_box_aspect_ratio
        )
        self.outside_approach_min_height = float(outside_approach_min_height)
        self.outside_approach_min_foot_y = float(outside_approach_min_foot_y)
        self.outside_approach_min_center_x = float(outside_approach_min_center_x)
        self.fallback_zones = None if fallback_zones is None else dict(fallback_zones)
        self._tracks: dict[tuple[str, int], EnvelopeTrack] = {}

    @staticmethod
    def _evidence(
        observation: TrackObservation,
        *,
        state: str,
        timestamp_ms: float,
        observations: int,
        max_height: float,
    ) -> MotionEvidence:
        confidence = min(
            0.98,
            0.72 + min(0.16, max_height * 0.16) + min(0.10, observations / 100.0),
        )
        return MotionEvidence(
            slot_id=observation.slot_id,
            camera_role=observation.camera_role,
            track_id=observation.track_id,
            timestamp_ms=float(timestamp_ms),
            state=state,  # type: ignore[arg-type]
            confidence=confidence,
            doorway_position=None,
            identity_label=observation.identity_label,
            identity_confident=observation.identity_confident,
        )

    def _emerge_candidate(self, local: EnvelopeTrack) -> MotionEvidence | None:
        if local.emerged or local.observations < self.minimum_observations:
            return None
        metrics = [(_metrics(item), item) for item in local.start_window]
        qualifying = [
            (values, item)
            for values, item in metrics
            if values[2] >= self.emerge_min_height and values[1] >= self.emerge_min_foot_y
        ]
        geometry_qualifying: list[tuple[tuple[float, float, float], TrackObservation]] = []
        if self.fallback_zones is not None:
            geometry_qualifying = [
                (_metrics(item), item)
                for item in local.start_window
                if item.timestamp_ms - local.first.timestamp_ms <= self.missing_after_ms
                and self.fallback_zones[item.camera_role].contains(item)
            ]
        if qualifying:
            _values, representative = max(qualifying, key=lambda pair: pair[0][2])
            evidence_timestamp = local.first.timestamp_ms
        elif geometry_qualifying:
            _values, representative = geometry_qualifying[0]
            evidence_timestamp = representative.timestamp_ms
        else:
            return None
        local.emerged = True
        max_height = max(values[2] for values, _item in metrics)
        return self._evidence(
            representative,
            state="emerge_handoff",
            timestamp_ms=evidence_timestamp,
            observations=local.observations,
            max_height=max_height,
        )

    def _approach_candidate(self, local: EnvelopeTrack) -> MotionEvidence | None:
        if local.observations < self.minimum_observations:
            return None
        metrics = [(_metrics(item), item) for item in local.tail_window]
        if not metrics:
            return None
        if local.last.camera_role == "inside":
            if self.inside_approach_min_box_aspect_ratio > 0.0:
                max_aspect_ratio = max(
                    max(0.0, float(item.bbox[2] - item.bbox[0]))
                    / max(1.0, float(item.bbox[3] - item.bbox[1]))
                    for _values, item in metrics
                )
                if max_aspect_ratio < self.inside_approach_min_box_aspect_ratio:
                    return None
            if self.inside_approach_min_last_box_aspect_ratio > 0.0:
                last_aspect_ratio = (
                    max(0.0, float(local.last.bbox[2] - local.last.bbox[0]))
                    / max(1.0, float(local.last.bbox[3] - local.last.bbox[1]))
                )
                if last_aspect_ratio < self.inside_approach_min_last_box_aspect_ratio:
                    return None
            qualifying = [
                (values, item)
                for values, item in metrics
                if values[2] >= self.inside_approach_min_height
                and values[1] >= self.inside_approach_min_foot_y
            ]
        else:
            qualifying = [
                (values, item)
                for values, item in metrics
                if values[2] >= self.outside_approach_min_height
                and values[1] >= self.outside_approach_min_foot_y
                and values[0] >= self.outside_approach_min_center_x
            ]
        if qualifying:
            _values, representative = max(qualifying, key=lambda pair: pair[0][2])
        elif (
            self.fallback_zones is not None
            and self.fallback_zones[local.last.camera_role].contains(local.last)
        ):
            representative = local.last
        else:
            return None
        max_height = max(values[2] for values, _item in metrics)
        return self._evidence(
            representative,
            state="approach_handoff",
            timestamp_ms=local.last.timestamp_ms,
            observations=local.observations,
            max_height=max_height,
        )

    def observe(
        self,
        observations: Iterable[TrackObservation],
        *,
        timestamp_ms: float,
        observed_slots: Iterable[str] | None = None,
    ) -> tuple[MotionEvidence, ...]:
        prepared = list(observations)
        active = {(item.slot_id, item.track_id) for item in prepared}
        observed = None if observed_slots is None else set(observed_slots)
        emitted = self._finish_missing(active, timestamp_ms, observed_slots=observed)
        for observation in prepared:
            key = (observation.slot_id, observation.track_id)
            local = self._tracks.get(key)
            if local is None:
                local = EnvelopeTrack(first=observation, last=observation)
                local.start_window.append(observation)
                local.tail_window.append(observation)
                self._tracks[key] = local
            else:
                local.last = observation
                local.observations += 1
                if observation.timestamp_ms - local.first.timestamp_ms <= self.history_window_ms:
                    local.start_window.append(observation)
                local.tail_window.append(observation)
                while (
                    local.tail_window
                    and observation.timestamp_ms - local.tail_window[0].timestamp_ms
                    > self.history_window_ms
                ):
                    local.tail_window.popleft()
            candidate = self._emerge_candidate(local)
            if candidate is not None:
                emitted.append(candidate)
        emitted.sort(key=lambda item: item.timestamp_ms)
        return tuple(emitted)

    def _finish_missing(
        self,
        active: set[tuple[str, int]],
        timestamp_ms: float,
        *,
        force: bool = False,
        observed_slots: set[str] | None = None,
    ) -> list[MotionEvidence]:
        emitted: list[MotionEvidence] = []
        for key, local in list(self._tracks.items()):
            if key in active:
                continue
            if not force and observed_slots is not None and key[0] not in observed_slots:
                continue
            if not force and timestamp_ms - local.last.timestamp_ms < self.missing_after_ms:
                continue
            self._tracks.pop(key, None)
            candidate = self._approach_candidate(local)
            if candidate is not None:
                emitted.append(candidate)
        return emitted

    def flush(self, timestamp_ms: float) -> tuple[MotionEvidence, ...]:
        emitted = self._finish_missing(set(), timestamp_ms, force=True)
        emitted.sort(key=lambda item: item.timestamp_ms)
        return tuple(emitted)
