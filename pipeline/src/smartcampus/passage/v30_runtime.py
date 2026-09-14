"""Bounded coordinator for the V30 base runtime inherited by production V32.

This module contains only causal runtime state. It preserves the frozen V30
semantics that V32 extends while adding rolling pruning for a long-lived service.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .logic import HandoffZone, MotionEvidence, PassageEvent, PassagePolicy, TrackObservation
from .v30 import (
    AppearancePassageReconciler,
    AppearanceTrackletStabilizer,
    EndpointEnvelopeTransitionDetector,
    release_delayed_emergence_evidence,
)
from .production_profile import (
    PRODUCTION_PASSAGE_CANDIDATE_ID,
    PRODUCTION_PASSAGE_MODE,
    PRODUCTION_PASSAGE_PROFILE,
    PRODUCTION_PASSAGE_PROFILE_SHA256,
)
from .v30_profile import V30_CANDIDATE_ID

V30_EMBED_INTERVAL_MS = 100.0
V30_MAX_EMBED_BATCH = 8
V30_PERSONVIT_SCHEDULE_ID = "endpoint_demand_v1"


@dataclass(frozen=True, slots=True)
class V30Track:
    slot_id: str
    camera_role: str
    raw_track_id: int
    timestamp_ms: float
    frame_index: int
    bbox: tuple[int, int, int, int]
    frame_size: tuple[int, int]
    embedding: np.ndarray | None = None
    identity_label: str | None = None
    identity_confident: bool = False


@dataclass(frozen=True, slots=True)
class V30EmbeddingScheduleDecision:
    """One PersonViT scheduling decision for a due raw track."""

    tier: float
    age_ms: float
    reason: str

    @property
    def priority(self) -> tuple[float, float]:
        return (self.tier, -self.age_ms)


class V30PassageRuntime:
    """One long-lived V30 state machine for the installed two-camera doorway."""

    def __init__(
        self,
        *,
        zones: dict[str, HandoffZone],
        shadow_only: bool,
        run_id: str | None = None,
        research_profile: Mapping[str, Any] | None = None,
        research_candidate_id: str | None = None,
    ) -> None:
        if (research_profile is None) != (research_candidate_id is None):
            raise ValueError(
                "research_profile and research_candidate_id must be supplied together"
            )
        profile: Mapping[str, Any] = (
            PRODUCTION_PASSAGE_PROFILE if research_profile is None else research_profile
        )
        local = profile["local_appearance"]
        endpoint = profile["endpoint_detector"]
        pairing = profile["passage_pairing"]
        appearance = profile["appearance_gallery"]
        turnover = profile["local_turnover_suppression"]
        source = profile["source_continuity"]
        entry_gate = profile["physical_entry_gate"]
        exit_gate = profile["physical_exit_gate"]

        self.profile = profile
        self.candidate_id = (
            PRODUCTION_PASSAGE_CANDIDATE_ID
            if research_candidate_id is None
            else str(research_candidate_id)
        )
        self.profile_sha256 = (
            PRODUCTION_PASSAGE_PROFILE_SHA256
            if research_candidate_id is None
            else None
        )
        self.mode = (
            PRODUCTION_PASSAGE_MODE
            if research_candidate_id is None
            else (
                "v30_personvit"
                if self.candidate_id == V30_CANDIDATE_ID
                else "research_personvit"
            )
        )
        self.source_history_ms = float(appearance["source_history_ms"])
        self.novelty_similarity = float(appearance["novelty_similarity"])
        self.decision_delay_ms = float(pairing["decision_delay_ms"])
        self.turnover = turnover
        self.source = source
        self.embed_interval_ms = V30_EMBED_INTERVAL_MS
        self.max_embed_batch = V30_MAX_EMBED_BATCH

        policy = PassagePolicy(
            enabled=True,
            shadow_only=bool(shadow_only),
            minimum_transition_ms=float(pairing["minimum_transition_ms"]),
            maximum_transition_ms=float(pairing["maximum_transition_ms"]),
            maximum_lateral_delta=float(pairing["maximum_lateral_delta"]),
            minimum_confidence=float(pairing["minimum_confidence"]),
            pending_ttl_ms=float(pairing["pending_ttl_ms"]),
        )
        detector_kwargs = dict(
            history_window_ms=float(endpoint["history_window_ms"]),
            missing_after_ms=float(endpoint["missing_after_ms"]),
            minimum_observations=int(endpoint["minimum_observations"]),
            emerge_min_height=float(endpoint["emerge_any_role"]["minimum_max_box_height"]),
            emerge_min_foot_y=float(endpoint["emerge_any_role"]["minimum_max_foot_y"]),
            inside_approach_min_height=float(endpoint["inside_approach"]["minimum_max_box_height"]),
            inside_approach_min_foot_y=float(endpoint["inside_approach"]["minimum_max_foot_y"]),
            inside_approach_min_box_aspect_ratio=float(endpoint["inside_approach"].get("minimum_box_aspect_ratio", 0.0)),
            inside_approach_min_last_box_aspect_ratio=float(endpoint["inside_approach"].get("minimum_last_box_aspect_ratio", 0.0)),
            outside_approach_min_height=float(endpoint["outside_approach"]["minimum_max_box_height"]),
            outside_approach_min_foot_y=float(endpoint["outside_approach"]["minimum_max_foot_y"]),
            outside_approach_min_center_x=float(endpoint["outside_approach"]["minimum_max_center_x"]),
            fallback_zones=zones,
        )
        self.transition = EndpointEnvelopeTransitionDetector(**detector_kwargs)
        self.raw_transition = EndpointEnvelopeTransitionDetector(**detector_kwargs)
        self.galleries: dict[tuple[str, int], list[np.ndarray]] = defaultdict(list)
        self.gallery_entries: dict[tuple[str, int], list[tuple[float, np.ndarray]]] = defaultdict(list)
        self._gallery_expirations: list[tuple[float, tuple[str, int]]] = []
        self.observation_payloads: deque[dict[str, object]] = deque()
        self.stabilizers = {
            "inside": AppearanceTrackletStabilizer(
                match_threshold=float(local["match_threshold"]),
                continuation_threshold=float(local["continuation_threshold"]),
                minimum_margin=float(local["minimum_margin"]),
                stitch_window_ms=float(local["stitch_window_ms"]),
                raw_trust_gap_ms=float(local["raw_trust_gap_ms"]),
                id_base=2_000_000,
                gallery_size=int(local["gallery_size"]),
                gallery_top_k=int(local["gallery_top_k"]),
                gallery_novelty_similarity=float(local["gallery_novelty_similarity"]),
            ),
            "outside": AppearanceTrackletStabilizer(
                match_threshold=float(local["match_threshold"]),
                continuation_threshold=float(local["continuation_threshold"]),
                minimum_margin=float(local["minimum_margin"]),
                stitch_window_ms=float(local["stitch_window_ms"]),
                raw_trust_gap_ms=float(local["raw_trust_gap_ms"]),
                id_base=3_000_000,
                gallery_size=int(local["gallery_size"]),
                gallery_top_k=int(local["gallery_top_k"]),
                gallery_novelty_similarity=float(local["gallery_novelty_similarity"]),
            ),
        }
        self.reconciler = AppearancePassageReconciler(
            policy,
            galleries=self.galleries,
            match_threshold=float(pairing["personvit_match_threshold"]),
            top_k=int(pairing["personvit_top_k"]),
            appearance_weight=float(pairing["appearance_weight"]),
            reject_active_source=bool(pairing["reject_active_source"]),
            defer_better_active_arrival=bool(pairing["defer_better_active_arrival"]),
            ignore_same_lineage_active_arrival=bool(pairing["ignore_same_raw_lineage_active_arrival"]),
            ignore_preexisting_active_arrival_for_entry=bool(pairing["ignore_preexisting_active_arrival_for_entry"]),
            minimum_entry_transition_ms=float(entry_gate["minimum_transition_ms"]),
            maximum_entry_transition_ms=float(entry_gate["maximum_transition_ms"]),
            entry_lineage_source_dedup_ms=float(
                entry_gate.get("lineage_source_dedup_ms", 0.0)
            ),
            exit_lineage_source_dedup_ms=float(
                exit_gate.get("lineage_source_dedup_ms", 0.0)
            ),
            entry_lineage_source_dedup_similarity_threshold=(
                None
                if entry_gate.get("lineage_source_dedup_similarity_threshold") is None
                else float(entry_gate["lineage_source_dedup_similarity_threshold"])
            ),
            exit_lineage_source_dedup_similarity_threshold=(
                None
                if exit_gate.get("lineage_source_dedup_similarity_threshold") is None
                else float(exit_gate["lineage_source_dedup_similarity_threshold"])
            ),
            entry_lineage_pair_dedup_ms=float(entry_gate["lineage_pair_dedup_ms"]),
            entry_lineage_source_repeat_ms=float(entry_gate["lineage_source_repeat_ms"]),
            entry_lineage_source_similarity_threshold=(
                None
                if entry_gate.get("lineage_source_similarity_threshold") is None
                else float(entry_gate["lineage_source_similarity_threshold"])
            ),
            exit_lineage_pair_dedup_ms=float(exit_gate.get("lineage_pair_dedup_ms", 0.0)),
            exit_lineage_overlap_dedup_source_similarity_threshold=float(exit_gate["lineage_overlap_dedup_source_similarity_threshold"]),
            physical_entry_gate_model=entry_gate["model"],
            physical_entry_gate_threshold=float(entry_gate["threshold"]),
            physical_entry_gate_appearance_threshold=float(entry_gate["appearance_threshold"]),
            physical_entry_gate_appearance_override_threshold=(
                None
                if entry_gate.get("appearance_override_physical_threshold") is None
                else float(entry_gate["appearance_override_physical_threshold"])
            ),
            physical_exit_gate_model=exit_gate["model"],
            physical_exit_gate_threshold=float(exit_gate["threshold"]),
            observation_payloads=self.observation_payloads,
            run_id=run_id,
        )

        self.delayed: list[tuple[float, MotionEvidence]] = []
        self.stable_evidence_history: list[MotionEvidence] = []
        self.stable_raw_at_timestamp: dict[tuple[str, int, float], int] = {}
        self.raw_stable_at_timestamp: dict[tuple[str, int, float], int] = {}
        self.raw_source_contested: set[tuple[str, int]] = set()
        self.raw_source_history_contested: set[tuple[str, int]] = set()
        self.raw_last_seen_by_slot_id: dict[tuple[str, int], float] = {}
        self.raw_stable_history: dict[tuple[str, int], deque[tuple[float, int]]] = defaultdict(deque)
        self.raw_timed_emergence_objects: dict[int, MotionEvidence] = {}
        self.stable_generation: dict[tuple[str, int], int] = {}
        self.stable_last_seen_ms: dict[tuple[str, int], float] = {}
        self.generation_at_timestamp: dict[tuple[str, int, float], int] = {}
        self.raw_to_stable: dict[tuple[str, int], int] = {}
        self.last_embedding_ms: dict[tuple[str, int], float] = {}
        self.embedding_hot_until_ms: dict[tuple[str, int], float] = {}
        self.embedding_schedule_counts: Counter[str] = Counter()
        self._stable_raw_expirations: list[tuple[float, tuple[str, int, float]]] = []
        self._raw_stable_expirations: list[tuple[float, tuple[str, int, float]]] = []
        self._generation_expirations: list[tuple[float, tuple[str, int, float]]] = []
        self.suppressed_turnover_count = 0
        self.suppressed_stable_source_count = 0

    @staticmethod
    def _raw_proxy_id(role: str, raw_track_id: int) -> int:
        return (8_000_000 if role == "inside" else 9_000_000) + int(raw_track_id)

    def stable_id_for_raw(self, slot_id: str, raw_track_id: int) -> int | None:
        return self.raw_to_stable.get((slot_id, int(raw_track_id)))

    def embedding_due(self, slot_id: str, raw_track_id: int, timestamp_ms: float) -> bool:
        last = self.last_embedding_ms.get((slot_id, int(raw_track_id)))
        return last is None or float(timestamp_ms) - last >= self.embed_interval_ms - 1e-9

    def embedding_age_ms(self, slot_id: str, raw_track_id: int, timestamp_ms: float) -> float:
        last = self.last_embedding_ms.get((slot_id, int(raw_track_id)))
        return float("inf") if last is None else max(0.0, float(timestamp_ms) - last)

    def appearance_relevant(
        self,
        camera_role: str,
        bbox: tuple[int, int, int, int],
        frame_size: tuple[int, int],
    ) -> bool:
        """Return whether this observation can feed any frozen V30 endpoint path.

        This is deliberately a superset.  It includes the state-specific
        endpoint envelopes and the installed geometry fallback, while omitting
        later history/aspect checks that can only reject an endpoint.  The
        scheduler can therefore avoid cold PersonViT refreshes without using
        pose, identity, candidate output, or a newly tuned threshold.
        """

        width, height = frame_size
        if width <= 0 or height <= 0:
            return False
        role = str(camera_role).strip().lower()
        if role not in {"inside", "outside"}:
            return False

        x1, y1, x2, y2 = (float(value) for value in bbox)
        center_x = (x1 + x2) * 0.5 / width
        foot_y = y2 / height
        box_height = max(0.0, y2 - y1) / height
        endpoint = self.profile["endpoint_detector"]

        emerge = endpoint["emerge_any_role"]
        if (
            box_height >= float(emerge["minimum_max_box_height"])
            and foot_y >= float(emerge["minimum_max_foot_y"])
        ):
            return True

        approach = endpoint[f"{role}_approach"]
        if (
            box_height >= float(approach["minimum_max_box_height"])
            and foot_y >= float(approach["minimum_max_foot_y"])
            and (
                role != "outside"
                or center_x >= float(approach["minimum_max_center_x"])
            )
        ):
            return True

        fallback_zones = self.transition.fallback_zones
        if fallback_zones is None:
            return False
        observation = TrackObservation(
            slot_id="schedule",
            camera_role=role,  # type: ignore[arg-type]
            track_id=0,
            timestamp_ms=0.0,
            frame_index=0,
            bbox=bbox,
            frame_size=frame_size,
        )
        return fallback_zones[role].contains(observation)

    def embedding_schedule_decision(
        self,
        slot_id: str,
        raw_track_id: int,
        timestamp_ms: float,
        *,
        camera_role: str,
        bbox: tuple[int, int, int, int],
        frame_size: tuple[int, int],
    ) -> V30EmbeddingScheduleDecision | None:
        """Schedule PersonViT only when frozen V30 appearance can matter.

        New raw tracks still receive one immediate embedding so this remains a
        compute-only change rather than a new stable-lineage detector.  After
        bootstrap, endpoint-relevant tracks keep the frozen 100 ms cadence and
        remain hot through the existing 400 ms decision hold.  Other tracks
        refresh only at the existing 10 s appearance-history lifetime.

        Relevance is latched on every observation before the cadence check, so
        a short endpoint visit between two embedding ticks still receives the
        post-endpoint hold.
        """

        key = (str(slot_id), int(raw_track_id))
        timestamp = float(timestamp_ms)
        if self.appearance_relevant(camera_role, bbox, frame_size):
            self.embedding_hot_until_ms[key] = max(
                self.embedding_hot_until_ms.get(key, float("-inf")),
                timestamp + self.decision_delay_ms,
            )

        if not self.embedding_due(slot_id, raw_track_id, timestamp):
            return None

        self.embedding_schedule_counts["due"] += 1
        age_ms = self.embedding_age_ms(slot_id, raw_track_id, timestamp)
        bootstrap = self.stable_id_for_raw(slot_id, raw_track_id) is None
        hot = timestamp <= self.embedding_hot_until_ms.get(key, float("-inf"))
        if hot:
            self.embedding_schedule_counts["hot_due"] += 1
        cold_due = age_ms >= self.source_history_ms - 1e-9

        if not bootstrap and not hot and not cold_due:
            self.embedding_schedule_counts["cold_skipped"] += 1
            return None

        if bootstrap:
            reason = "bootstrap"
            tier = 0.0
        elif hot:
            reason = "hot"
            tier = 1.0
        else:
            reason = "cold"
            tier = 2.0
        self.embedding_schedule_counts[f"{reason}_eligible"] += 1
        return V30EmbeddingScheduleDecision(tier=tier, age_ms=age_ms, reason=reason)

    def record_embedding_batch(
        self,
        decisions: Sequence[V30EmbeddingScheduleDecision],
        *,
        eligible_count: int,
    ) -> None:
        """Record selected PersonViT work after the shared batch cap is applied."""

        if eligible_count > self.max_embed_batch:
            self.embedding_schedule_counts["saturated_cycles"] += 1
        if not decisions:
            return
        self.embedding_schedule_counts["batch_calls"] += 1
        self.embedding_schedule_counts["selected"] += len(decisions)
        self.embedding_schedule_counts[f"batch_size_{len(decisions)}"] += 1
        for decision in decisions:
            self.embedding_schedule_counts[f"{decision.reason}_selected"] += 1

    def embedding_schedule_snapshot(self) -> dict[str, object]:
        """Return cumulative scheduler work so Jetson cost can be measured directly."""

        return {
            "schedule_id": V30_PERSONVIT_SCHEDULE_ID,
            "hot_refresh_ms": self.embed_interval_ms,
            "hot_hold_ms": self.decision_delay_ms,
            "cold_refresh_ms": self.source_history_ms,
            "maximum_batch": self.max_embed_batch,
            "counts": dict(self.embedding_schedule_counts),
        }

    def resolve_identity(
        self,
        slot_id: str,
        raw_track_id: int,
        label: str,
        *,
        timestamp_ms: float,
    ) -> bool:
        stable = self.stable_id_for_raw(slot_id, raw_track_id)
        if stable is None:
            return False
        return self.reconciler.resolve_identity(
            slot_id,
            stable,
            label,
            timestamp_ms=timestamp_ms,
        )

    def track_identity_link(self, slot_id: str, raw_track_id: int) -> dict[str, object] | None:
        stable = self.stable_id_for_raw(slot_id, raw_track_id)
        if stable is None:
            return None
        return self.reconciler.track_identity_link(slot_id, stable)

    def _append_gallery(
        self,
        key: tuple[str, int],
        timestamp_ms: float,
        embedding: np.ndarray,
    ) -> None:
        normalized = AppearanceTrackletStabilizer._normalized(embedding)
        entries = self.gallery_entries[key]
        cutoff = float(timestamp_ms) - self.source_history_ms
        entries[:] = [(ts, item) for ts, item in entries if ts >= cutoff - 1e-9]
        if not entries or max(float(np.dot(normalized, item)) for _ts, item in entries) < self.novelty_similarity:
            entries.append((float(timestamp_ms), np.ascontiguousarray(normalized)))
            heapq.heappush(self._gallery_expirations, (float(timestamp_ms), key))
        self.galleries[key][:] = [item for _ts, item in entries]

    def _suppress_turnover(self, ready: Sequence[MotionEvidence]) -> list[MotionEvidence]:
        filtered: list[MotionEvidence] = []
        maximum_gap = float(self.turnover["maximum_gap_ms"])
        threshold = float(self.turnover["appearance_threshold"])
        for item in ready:
            if item.state != "emerge_handoff":
                filtered.append(item)
                continue
            generation = self.generation_at_timestamp.get(
                (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3)),
                self.stable_generation.get((item.slot_id, int(item.track_id)), 0),
            )
            if bool(self.turnover["resurrected_local_id_required"]) and generation <= 0:
                filtered.append(item)
                continue
            duplicate = False
            for prior in self.stable_evidence_history:
                if prior.state != "approach_handoff" or prior.slot_id != item.slot_id or prior.track_id == item.track_id:
                    continue
                gap = float(item.timestamp_ms) - float(prior.timestamp_ms)
                if gap < 0.0 or gap > maximum_gap + 1e-9:
                    continue
                score = self.reconciler._score(
                    self.galleries.get((prior.slot_id, int(prior.track_id)), ()),
                    self.galleries.get((item.slot_id, int(item.track_id)), ()),
                    top_k=self.reconciler.top_k,
                )
                if score is not None and score >= threshold:
                    duplicate = True
                    break
            if duplicate:
                self.suppressed_turnover_count += 1
            else:
                filtered.append(item)
        return filtered

    def _prune(self, now_ms: float) -> None:
        history_cutoff = float(now_ms) - self.source_history_ms
        feature_cutoff = float(now_ms) - 2_000.0
        while (
            self.observation_payloads
            and float(self.observation_payloads[0]["timestamp_ms"]) < feature_cutoff
        ):
            self.observation_payloads.popleft()
        self.stable_evidence_history[:] = [
            item for item in self.stable_evidence_history if item.timestamp_ms >= feature_cutoff
        ]

        for expirations, mapping in (
            (self._stable_raw_expirations, self.stable_raw_at_timestamp),
            (self._raw_stable_expirations, self.raw_stable_at_timestamp),
            (self._generation_expirations, self.generation_at_timestamp),
        ):
            while expirations and expirations[0][0] < history_cutoff:
                _timestamp_ms, key = heapq.heappop(expirations)
                mapping.pop(key, None)

        while self._gallery_expirations and self._gallery_expirations[0][0] < history_cutoff:
            _entry_timestamp_ms, key = heapq.heappop(self._gallery_expirations)
            entries = self.gallery_entries.get(key)
            if not entries:
                self.gallery_entries.pop(key, None)
                self.galleries.pop(key, None)
                continue
            entries[:] = [
                (timestamp_ms, item)
                for timestamp_ms, item in entries
                if timestamp_ms >= history_cutoff - 1e-9
            ]
            if not entries:
                self.gallery_entries.pop(key, None)
                self.galleries.pop(key, None)
            else:
                self.galleries[key][:] = [item for _timestamp_ms, item in entries]

        for key, values in list(self.raw_stable_history.items()):
            while values and values[0][0] < history_cutoff:
                values.popleft()
            if not values:
                self.raw_stable_history.pop(key, None)
        for key, last in list(self.raw_last_seen_by_slot_id.items()):
            if last < history_cutoff:
                self.raw_last_seen_by_slot_id.pop(key, None)
        for key, last in list(self.last_embedding_ms.items()):
            if last < history_cutoff:
                self.last_embedding_ms.pop(key, None)
                self.raw_to_stable.pop(key, None)
                self.embedding_hot_until_ms.pop(key, None)
        for stabilizer in self.stabilizers.values():
            live_ids = {
                identity for identity, state in stabilizer.states.items()
                if state.last_seen_ms >= history_cutoff
            }
            for identity in list(stabilizer.states):
                if identity not in live_ids:
                    stabilizer.states.pop(identity, None)
            for raw_id, identity in list(stabilizer.raw_binding.items()):
                if identity not in live_ids:
                    stabilizer.raw_binding.pop(raw_id, None)
                    stabilizer.raw_last_seen_ms.pop(raw_id, None)
        active_delayed = {id(item) for _release, item in self.delayed}
        for object_id in list(self.raw_timed_emergence_objects):
            if object_id not in active_delayed:
                self.raw_timed_emergence_objects.pop(object_id, None)

    def observe_cycle(
        self,
        tracks: Sequence[V30Track],
        *,
        timestamp_ms: float,
        observed_slots: Iterable[str],
    ) -> tuple[PassageEvent, ...]:
        observed_slots = set(observed_slots)
        observations: list[TrackObservation] = []
        raw_observations: list[TrackObservation] = []
        raw_active_keys: set[tuple[str, int]] = set()
        raw_count_by_slot: dict[str, int] = defaultdict(int)
        for track in tracks:
            raw_count_by_slot[track.slot_id] += 1

        isolation_ms = float(self.source.get("source_isolation_history_ms", 0.0))
        if isolation_ms > 0.0:
            current_by_slot: dict[str, set[int]] = defaultdict(set)
            latest_by_slot: dict[str, float] = defaultdict(lambda: float(timestamp_ms))
            role_by_slot: dict[str, str] = {}
            for track in tracks:
                current_by_slot[track.slot_id].add(int(track.raw_track_id))
                latest_by_slot[track.slot_id] = max(latest_by_slot[track.slot_id], float(track.timestamp_ms))
                role_by_slot[track.slot_id] = track.camera_role
            for slot, raw_ids in current_by_slot.items():
                current_ts = latest_by_slot[slot]
                role = role_by_slot[slot]
                for raw_id in raw_ids:
                    current_proxy = (slot, self._raw_proxy_id(role, raw_id))
                    for (prior_slot, prior_raw), prior_seen in list(self.raw_last_seen_by_slot_id.items()):
                        if prior_slot != slot or prior_raw == raw_id or current_ts - prior_seen > isolation_ms:
                            continue
                        self.raw_source_history_contested.add(current_proxy)
                        self.raw_source_history_contested.add((slot, self._raw_proxy_id(role, prior_raw)))
                    self.raw_last_seen_by_slot_id[(slot, raw_id)] = current_ts

        occupied_by_role: dict[str, set[int]] = defaultdict(set)
        for track in sorted(tracks, key=lambda item: (item.slot_id, item.raw_track_id)):
            raw_id = int(track.raw_track_id)
            stable_id = self.stable_id_for_raw(track.slot_id, raw_id)
            if track.embedding is not None:
                stable_id = self.stabilizers[track.camera_role].assign(
                    raw_track_id=raw_id,
                    embedding=track.embedding,
                    timestamp_ms=track.timestamp_ms,
                    occupied=occupied_by_role[track.camera_role],
                )
                self.raw_to_stable[(track.slot_id, raw_id)] = stable_id
                self.last_embedding_ms[(track.slot_id, raw_id)] = float(track.timestamp_ms)
                self._append_gallery((track.slot_id, stable_id), track.timestamp_ms, track.embedding)
                self._append_gallery(
                    (track.slot_id, self._raw_proxy_id(track.camera_role, raw_id)),
                    track.timestamp_ms,
                    track.embedding,
                )
            if stable_id is None:
                continue
            if stable_id in occupied_by_role[track.camera_role] and track.embedding is None:
                # Do not let a stale raw binding represent two simultaneous people.
                # The next bounded embedding cycle resolves the ambiguity.
                continue
            occupied_by_role[track.camera_role].add(stable_id)
            generation_key = (track.slot_id, stable_id)
            previous_seen = self.stable_last_seen_ms.get(generation_key)
            if generation_key not in self.stable_generation:
                self.stable_generation[generation_key] = 0
            elif previous_seen is not None and track.timestamp_ms - previous_seen > self.transition.missing_after_ms + 1e-9:
                self.stable_generation[generation_key] += 1
            self.stable_last_seen_ms[generation_key] = float(track.timestamp_ms)
            self.generation_at_timestamp[(track.slot_id, stable_id, round(float(track.timestamp_ms), 3))] = self.stable_generation[generation_key]

            observation = TrackObservation(
                slot_id=track.slot_id,
                camera_role=track.camera_role,
                track_id=stable_id,
                timestamp_ms=float(track.timestamp_ms),
                frame_index=int(track.frame_index),
                bbox=track.bbox,
                frame_size=track.frame_size,
                identity_label=track.identity_label,
                identity_confident=bool(track.identity_confident),
            )
            observations.append(observation)
            self.observation_payloads.append({
                "slot_id": track.slot_id,
                "camera_role": track.camera_role,
                "track_id": stable_id,
                "raw_track_id": raw_id,
                "timestamp_ms": float(track.timestamp_ms),
                "bbox": list(track.bbox),
                "frame_size": list(track.frame_size),
            })
            rounded = round(float(track.timestamp_ms), 3)
            stable_raw_key = (track.slot_id, stable_id, rounded)
            raw_stable_key = (track.slot_id, raw_id, rounded)
            generation_timestamp_key = (track.slot_id, stable_id, rounded)
            self.stable_raw_at_timestamp[stable_raw_key] = raw_id
            self.raw_stable_at_timestamp[raw_stable_key] = stable_id
            heapq.heappush(
                self._stable_raw_expirations,
                (float(track.timestamp_ms), stable_raw_key),
            )
            heapq.heappush(
                self._raw_stable_expirations,
                (float(track.timestamp_ms), raw_stable_key),
            )
            heapq.heappush(
                self._generation_expirations,
                (float(track.timestamp_ms), generation_timestamp_key),
            )
            self.reconciler.track_lineages[(track.slot_id, stable_id)] = raw_id
            lineage_key = (track.slot_id, raw_id)
            first_seen = self.reconciler.lineage_first_seen_ms.get(lineage_key)
            if first_seen is None or track.timestamp_ms < first_seen:
                self.reconciler.lineage_first_seen_ms[lineage_key] = float(track.timestamp_ms)

            proxy_id = self._raw_proxy_id(track.camera_role, raw_id)
            self.raw_stable_history[(track.slot_id, proxy_id)].append((float(track.timestamp_ms), stable_id))
            raw_active_keys.add((track.slot_id, proxy_id))
            if bool(self.source.get("require_single_active_source_lifetime")) and raw_count_by_slot[track.slot_id] != 1:
                self.raw_source_contested.add((track.slot_id, proxy_id))
            raw_observations.append(replace(observation, track_id=proxy_id, identity_label=None, identity_confident=False))

        self.reconciler.active_track_keys = {
            (item.slot_id, int(item.track_id)) for item in observations
        }
        stable_evidence = self.transition.observe(
            observations,
            timestamp_ms=float(timestamp_ms),
            observed_slots=observed_slots,
        )
        self.stable_evidence_history.extend(stable_evidence)
        shadow = tuple(
            item for item in self.raw_transition.observe(
                raw_observations,
                timestamp_ms=float(timestamp_ms),
                observed_slots=observed_slots,
            )
            if (bool(self.source.get("emit_approach", True)) and item.state == "approach_handoff")
            or (bool(self.source.get("emit_emergence")) and item.state == "emerge_handoff")
        )

        if bool(self.source.get("emit_emergence")) and bool(self.source.get("emergence_use_stable_id")):
            remapped: list[MotionEvidence] = []
            for item in shadow:
                if item.state != "emerge_handoff":
                    remapped.append(item)
                    continue
                raw_id = int(item.track_id) - (8_000_000 if item.camera_role == "inside" else 9_000_000)
                stable_id = self.raw_stable_at_timestamp.get(
                    (item.slot_id, raw_id, round(float(item.timestamp_ms), 3))
                )
                if stable_id is None:
                    continue
                remapped_item = replace(item, track_id=stable_id)
                remapped.append(remapped_item)
                self.raw_timed_emergence_objects[id(remapped_item)] = remapped_item
            shadow = tuple(remapped)

        if bool(self.source.get("timing_drop_if_stable_same_endpoint")) and shadow:
            stable_emergence_keys = {
                (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3))
                for item in stable_evidence if item.state == "emerge_handoff"
            }
            shadow = tuple(
                item for item in shadow
                if self.raw_timed_emergence_objects.get(id(item)) is not item
                or (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3)) not in stable_emergence_keys
            )

        if bool(self.source.get("require_single_active_source_lifetime")):
            shadow = tuple(
                item for item in shadow
                if item.state != "approach_handoff"
                or (item.slot_id, int(item.track_id)) not in self.raw_source_contested
            )
        if isolation_ms > 0.0:
            shadow = tuple(
                item for item in shadow
                if item.state != "approach_handoff"
                or (item.slot_id, int(item.track_id)) not in self.raw_source_history_contested
            )
        if bool(self.source.get("proxy_source_to_stable_fragments")):
            proxied: list[MotionEvidence] = []
            history_ms = float(self.source.get("source_fragment_history_ms", self.source_history_ms))
            for item in shadow:
                if item.state != "approach_handoff":
                    proxied.append(item)
                    continue
                cutoff = float(item.timestamp_ms) - history_ms
                stable_ids: list[int] = []
                for seen_ms, stable_id in self.raw_stable_history.get((item.slot_id, int(item.track_id)), ()):
                    if cutoff - 1e-9 <= seen_ms <= float(item.timestamp_ms) + 1e-9 and stable_id not in stable_ids:
                        stable_ids.append(stable_id)
                if bool(self.source.get("proxy_first_stable_fragment_only")) and stable_ids:
                    stable_ids = stable_ids[:1]
                proxied.extend(replace(item, track_id=stable_id) for stable_id in stable_ids)
            shadow = tuple(proxied)

        shadow_keys = {
            (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3))
            for item in shadow if item.state == "approach_handoff"
        }
        effective_stable: list[MotionEvidence] = []
        for item in stable_evidence:
            if item.state != "approach_handoff":
                effective_stable.append(item)
                continue
            raw_id = self.stable_raw_at_timestamp.get(
                (item.slot_id, int(item.track_id), round(float(item.timestamp_ms), 3))
            )
            if raw_id is None:
                effective_stable.append(item)
                continue
            proxy_id = self._raw_proxy_id(item.camera_role, raw_id)
            still_active = (
                bool(self.source.get("suppress_stable_source_while_raw_active", True))
                and (item.slot_id, proxy_id) in raw_active_keys
                and (
                    bool(self.source.get("suppress_stable_source_while_raw_active_even_if_contested", False))
                    or not bool(self.source.get("require_single_active_source_lifetime"))
                    or (item.slot_id, proxy_id) not in self.raw_source_contested
                )
            )
            replaced_by_shadow = (
                item.slot_id, proxy_id, round(float(item.timestamp_ms), 3)
            ) in shadow_keys
            if still_active or replaced_by_shadow:
                self.suppressed_stable_source_count += 1
            else:
                effective_stable.append(item)

        evidence = tuple(effective_stable) + shadow
        ready = release_delayed_emergence_evidence(
            evidence,
            now_ms=float(timestamp_ms),
            delay_ms=self.decision_delay_ms,
            pending=self.delayed,
        )
        if bool(self.source.get("timing_require_same_lineage_turnover_at_release")):
            filtered: list[MotionEvidence] = []
            for item in ready:
                if item.state != "emerge_handoff" or self.raw_timed_emergence_objects.get(id(item)) is not item:
                    filtered.append(item)
                    continue
                lineage = self.reconciler.track_lineages.get((item.slot_id, int(item.track_id)))
                if lineage is None:
                    continue
                if any(
                    active != (item.slot_id, int(item.track_id))
                    and active[0] == item.slot_id
                    and self.reconciler.track_lineages.get(active) == lineage
                    for active in self.reconciler.active_track_keys
                ):
                    filtered.append(item)
            ready = filtered
        ready = self._suppress_turnover(ready)

        emitted = list(self.reconciler.advance(float(timestamp_ms)))
        emitted.extend(self.reconciler.observe_many(ready))
        self._prune(float(timestamp_ms))
        return tuple(emitted)

    def retain_identity_links(
        self,
        active_raw_tracks: set[tuple[str, int]],
        *,
        timestamp_ms: float,
        observed_slots: set[str],
    ) -> None:
        active_stable = {
            (slot, stable)
            for slot, raw in active_raw_tracks
            if (stable := self.stable_id_for_raw(slot, raw)) is not None
        }
        self.reconciler.retain_identity_links(
            active_stable,
            timestamp_ms=timestamp_ms,
            observed_slots=observed_slots,
        )

    def snapshot(self) -> dict[str, object]:
        payload = self.reconciler.snapshot()
        payload.update({
            "mode": self.mode,
            "candidate_id": self.candidate_id,
            "profile_sha256": self.profile_sha256,
            "personvit_schedule": self.embedding_schedule_snapshot(),
            "active_stable_tracks": len(self.reconciler.active_track_keys),
            "delayed_arrivals": len(self.delayed),
            "appearance_galleries": len(self.galleries),
            "suppressed_turnover": self.suppressed_turnover_count,
            "suppressed_stable_sources": self.suppressed_stable_source_count,
            "embed_interval_ms": self.embed_interval_ms,
            "max_embed_batch": self.max_embed_batch,
        })
        return payload
