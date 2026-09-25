"""Opt-in live runtime for the synthetic-only Passage active residual candidate.

The stable one-second lifecycle model remains the parent.  A separately trained
early-horizon model is evaluated at 2 Hz on outside-camera tracks.  Its early signal
never emits directly: anonymous cross-camera geometry must beat an explicit null,
the candidate is held for one settlement window, parent evidence can supersede it,
and the selected inside source must have retired by the delayed decision.

This module is deliberately not wired into the default production config yet.  It
exists so the exact winning synthetic mechanism can be parity-tested and benchmarked
without replacing the deployed pilot.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from ..types import PersonTrack
from .crosscamera import LinearPairScorer, load_active_residual_scorer, tracklet_vector
from .pilot_runtime import PassagePilotRuntime, load_track_checkpoint
from .settlement import BoundaryPrediction, predicted_direction
from .track_sequence import (
    PassageTrackGRU,
    TrackSequenceBuffer,
    TrackSequenceObservation,
    pack_decision_context,
    pack_track_step,
)


RESIDUAL_DECISION_INTERVAL_MS = 500.0
MIN_RESIDUAL_START_OBSERVE_SECONDS = 0.1
SOURCE_LOOKBACK_MS = 3_000.0
TARGET_HISTORY_MS = 1_000.0
EVENT_ASSOCIATION_MS = 3_000.0
PAIR_HISTORY_MS = 10_000.0


@dataclass(slots=True)
class _ResidualTrack:
    buffer: TrackSequenceBuffer
    next_decision_ms: float


@dataclass(frozen=True, slots=True)
class _RollingState:
    sample_id: str
    slot_id: str
    local_track_id: int
    decision_timestamp_ms: float
    decision_frame_index: int
    proposer_prediction: int
    proposer_probability: float
    pair_gate: bool = False
    source_key: tuple[str, int] | None = None
    source_score: float | None = None
    candidate_count: int = 0

    @property
    def final_decision_timestamp_ms(self) -> float:
        return self.decision_timestamp_ms + EVENT_ASSOCIATION_MS


@dataclass(slots=True)
class _ResidualMachine:
    latch_until_ms: float = float("-inf")
    previous_ready: int | None = None
    proposer_history: deque[tuple[float, int]] = field(default_factory=deque)


@dataclass(frozen=True, slots=True)
class _ParentPositive:
    slot_id: str
    camera_role: str
    local_track_id: int
    boundary: str
    evidence_timestamp_ms: float
    decision_timestamp_ms: float
    direction: str


class PassageActiveResidualRuntime(PassagePilotRuntime):
    """Run the two-horizon active residual candidate with causal delayed confirmation."""

    def __init__(
        self,
        *,
        parent_model_path: str | Path,
        proposer_model_path: str | Path,
        scorer_path: str | Path,
        run_id: str,
        candidate_id: str | None = None,
        sample_hz: float = 10.0,
        history_seconds: float = 5.0,
        min_sequence_steps: int = 2,
        settle_ms: float = 3_000.0,
        require_target_last_positive: bool = False,
    ) -> None:
        super().__init__(
            model_path=parent_model_path,
            run_id=run_id,
            sample_hz=sample_hz,
            history_seconds=history_seconds,
            min_sequence_steps=min_sequence_steps,
            settle_ms=settle_ms,
            candidate_id=candidate_id,
        )
        if abs(float(settle_ms) - EVENT_ASSOCIATION_MS) > 1e-9:
            raise ValueError(
                "active residual Passage currently requires the qualified 3000 ms settlement"
            )
        parent_provenance = self.checkpoint_metadata.get("training_provenance")
        if (
            not isinstance(parent_provenance, Mapping)
            or parent_provenance.get("data_origin") != "synthetic_only"
        ):
            raise ValueError("active residual Passage requires a synthetic-only parent")

        self.proposer_model_path = Path(proposer_model_path).expanduser().resolve()
        (
            self.proposer_model,
            self.proposer_metadata,
            self.proposer_model_sha256,
        ) = load_track_checkpoint(self.proposer_model_path)
        if not isinstance(self.proposer_model, PassageTrackGRU):
            raise ValueError("active residual proposer must be a PassageTrackGRU")
        proposer_provenance = self.proposer_metadata.get("training_provenance")
        if (
            not isinstance(proposer_provenance, Mapping)
            or proposer_provenance.get("data_origin") != "synthetic_only"
        ):
            raise ValueError("active residual proposer must be synthetic-only")
        proposer_horizon = float(
            self.proposer_metadata.get("start_observe_seconds", -1.0)
        )
        if not MIN_RESIDUAL_START_OBSERVE_SECONDS <= proposer_horizon <= history_seconds:
            raise ValueError(
                "active residual proposer start horizon must be within "
                f"{MIN_RESIDUAL_START_OBSERVE_SECONDS:g}..{history_seconds:g} seconds"
            )
        self.residual_start_observe_seconds = proposer_horizon
        self.require_target_last_positive = bool(require_target_last_positive)

        self.scorer_path = Path(scorer_path).expanduser().resolve()
        self.pair_scorer: LinearPairScorer = load_active_residual_scorer(
            self.scorer_path,
            parent_model_sha256=self.model_sha256,
            proposer_model_sha256=self.proposer_model_sha256,
            start_observe_seconds=self.residual_start_observe_seconds,
        )

        self._residual_tracks: dict[tuple[str, int], _ResidualTrack] = {}
        self._pair_history: dict[
            tuple[str, int], deque[TrackSequenceObservation]
        ] = defaultdict(deque)
        self._track_roles: dict[tuple[str, int], str] = {}
        self._new_rolling_states: list[_RollingState] = []
        self._pending_rolling_states: list[_RollingState] = []
        self._residual_machines: dict[tuple[str, int], _ResidualMachine] = {}
        self._parent_positive_history: list[_ParentPositive] = []
        self._retirement_ms: dict[tuple[str, int], float] = {}
        self._consumed_sources: set[tuple[str, int]] = set()
        self._residual_counters: Counter[str] = Counter()

    def _remember_proposer_state(
        self,
        *,
        key: tuple[str, int],
        decision_timestamp_ms: float,
        prediction: int,
    ) -> None:
        machine = self._residual_machines.setdefault(key, _ResidualMachine())
        machine.proposer_history.append((float(decision_timestamp_ms), int(prediction)))
        cutoff_ms = float(decision_timestamp_ms) - PAIR_HISTORY_MS
        while machine.proposer_history and machine.proposer_history[0][0] < cutoff_ms:
            machine.proposer_history.popleft()

    def _target_last_positive_by_deadline(
        self,
        *,
        key: tuple[str, int],
        deadline_ms: float,
    ) -> bool:
        machine = self._residual_machines.get(key)
        if machine is None:
            return False
        eligible = [
            prediction
            for timestamp_ms, prediction in machine.proposer_history
            if timestamp_ms <= float(deadline_ms) + 1e-9
        ]
        return bool(eligible and eligible[-1] == 1)

    def _remember_decision(
        self,
        *,
        slot_id: str,
        camera_role: str,
        local_track_id: int,
        boundary: str,
        evidence_timestamp_ms: float,
        decision_timestamp_ms: float,
        evidence_frame_index: int,
        decision_frame_index: int,
        sequence_steps: int,
        prediction: int,
        probability: float,
    ) -> None:
        super()._remember_decision(
            slot_id=slot_id,
            camera_role=camera_role,
            local_track_id=local_track_id,
            boundary=boundary,
            evidence_timestamp_ms=evidence_timestamp_ms,
            decision_timestamp_ms=decision_timestamp_ms,
            evidence_frame_index=evidence_frame_index,
            decision_frame_index=decision_frame_index,
            sequence_steps=sequence_steps,
            prediction=prediction,
            probability=probability,
        )
        if int(prediction) != 1:
            return
        self._parent_positive_history.append(
            _ParentPositive(
                slot_id=str(slot_id),
                camera_role=str(camera_role),
                local_track_id=int(local_track_id),
                boundary=str(boundary),
                evidence_timestamp_ms=float(evidence_timestamp_ms),
                decision_timestamp_ms=float(decision_timestamp_ms),
                direction=str(
                    predicted_direction(
                        camera_role=camera_role,
                        boundary=boundary,  # type: ignore[arg-type]
                    )
                ),
            )
        )

    def _proposer_prediction(
        self,
        state: _ResidualTrack,
        current: TrackSequenceObservation,
    ) -> tuple[int, float] | None:
        sampled = list(state.buffer.observations)
        if not sampled or abs(sampled[-1].timestamp_ms - current.timestamp_ms) > 1e-6:
            sampled.append(current)
        cutoff_ms = current.timestamp_ms - self.history_seconds * 1_000.0
        while len(sampled) > 1 and sampled[0].timestamp_ms < cutoff_ms:
            sampled.pop(0)
        if len(sampled) < self.min_sequence_steps:
            return None
        features: list[tuple[float, ...]] = []
        previous: TrackSequenceObservation | None = None
        for observation in sampled:
            features.append(pack_track_step(observation, previous=previous))
            previous = observation
        sequence = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        lengths = torch.tensor([sequence.shape[1]], dtype=torch.long)
        context = torch.tensor([pack_decision_context("start")], dtype=torch.float32)
        with torch.inference_mode():
            logits = self.proposer_model(
                sequence,
                lengths,
                decision_context=context,
            )
            probability = float(torch.softmax(logits, dim=-1)[0, 1].item())
            prediction = int(torch.argmax(logits, dim=1).item())
        return prediction, probability

    def _append_pair_observation(
        self,
        *,
        key: tuple[str, int],
        camera_role: str,
        observation: TrackSequenceObservation,
    ) -> None:
        history = self._pair_history[key]
        history.append(observation)
        self._track_roles[key] = str(camera_role)
        cutoff_ms = float(observation.timestamp_ms) - PAIR_HISTORY_MS
        while len(history) > 2 and history[0].timestamp_ms < cutoff_ms:
            history.popleft()

    def _score_pair_state(self, state: _RollingState) -> _RollingState:
        decision_ms = float(state.decision_timestamp_ms)
        target_key = (state.slot_id, state.local_track_id)
        target_rows = [
            row
            for row in self._pair_history.get(target_key, ())
            if decision_ms - TARGET_HISTORY_MS - 1e-9
            <= row.timestamp_ms
            <= decision_ms + 1e-9
        ]
        if len(target_rows) < 2:
            return state
        scored: list[tuple[tuple[str, int], float]] = []
        for source_key, raw_rows in self._pair_history.items():
            if self._track_roles.get(source_key) != "inside" or not raw_rows:
                continue
            eligible = [
                row
                for row in raw_rows
                if decision_ms - SOURCE_LOOKBACK_MS - 1e-9
                <= row.timestamp_ms
                <= decision_ms + 1e-9
            ]
            if not eligible:
                continue
            vector = tracklet_vector(
                eligible,
                target_rows,
                decision_ms=decision_ms,
            )
            scored.append((source_key, self.pair_scorer.score(vector)))
        if not scored:
            return state
        source_key, best_score = max(scored, key=lambda row: row[1])
        return _RollingState(
            sample_id=state.sample_id,
            slot_id=state.slot_id,
            local_track_id=state.local_track_id,
            decision_timestamp_ms=state.decision_timestamp_ms,
            decision_frame_index=state.decision_frame_index,
            proposer_prediction=state.proposer_prediction,
            proposer_probability=state.proposer_probability,
            pair_gate=bool(best_score > 0.0),
            source_key=source_key,
            source_score=float(best_score),
            candidate_count=len(scored),
        )

    def _parent_event_is_novel(self, state: _RollingState) -> bool:
        deadline_ms = state.final_decision_timestamp_ms
        return not any(
            row.direction == "exit"
            and row.decision_timestamp_ms <= deadline_ms + 1e-9
            and abs(row.evidence_timestamp_ms - state.decision_timestamp_ms)
            <= EVENT_ASSOCIATION_MS + 1e-9
            for row in self._parent_positive_history
        )

    def _parent_start_positive(self, state: _RollingState) -> bool:
        deadline_ms = state.final_decision_timestamp_ms
        return any(
            row.slot_id == state.slot_id
            and row.local_track_id == state.local_track_id
            and row.boundary == "start"
            and row.decision_timestamp_ms <= deadline_ms + 1e-9
            for row in self._parent_positive_history
        )

    def _source_consumed_by_parent(
        self,
        source_key: tuple[str, int],
        *,
        deadline_ms: float,
    ) -> bool:
        return any(
            row.slot_id == source_key[0]
            and row.local_track_id == source_key[1]
            and row.camera_role == "inside"
            and row.boundary == "end"
            and row.decision_timestamp_ms <= deadline_ms + 1e-9
            for row in self._parent_positive_history
        )

    def _submit_residual(self, state: _RollingState) -> None:
        evidence_id = state.sample_id
        decision_ms = state.final_decision_timestamp_ms
        prediction = BoundaryPrediction(
            stream_id=self.run_id,
            evidence_id=evidence_id,
            camera_role="outside",
            local_track_id=int(state.local_track_id),
            boundary="start",
            evidence_timestamp_ms=float(state.decision_timestamp_ms),
            decision_timestamp_ms=float(decision_ms),
        )
        self._prediction_evidence[evidence_id] = {
            "evidence_id": evidence_id,
            "slot_id": state.slot_id,
            "camera_role": "outside",
            "local_track_id": int(state.local_track_id),
            "boundary": "start",
            "endpoint": "destination",
            "direction": "exit",
            "evidence_timestamp_ms": round(float(state.decision_timestamp_ms), 3),
            "decision_timestamp_ms": round(float(decision_ms), 3),
            "evidence_frame_index": int(state.decision_frame_index),
            "decision_frame_index": int(state.decision_frame_index),
            "crossing_probability": round(float(state.proposer_probability), 6),
            "reason": "active_residual_gate",
            "pair_score": state.source_score,
            "pair_candidate_count": int(state.candidate_count),
        }
        self._residual_counters["emitted_boundary_evidence"] += 1
        self._remember_events(self._settler.observe(prediction))

    def _finalize_state(self, state: _RollingState) -> None:
        key = (state.slot_id, state.local_track_id)
        machine = self._residual_machines.setdefault(key, _ResidualMachine())
        decision_ms = float(state.decision_timestamp_ms)
        if machine.previous_ready is None:
            machine.previous_ready = int(self._parent_start_positive(state))
        if state.proposer_prediction == 1:
            machine.latch_until_ms = max(
                machine.latch_until_ms,
                decision_ms + EVENT_ASSOCIATION_MS,
            )
            self._residual_counters["proposal_positive_states"] += 1
        latched = decision_ms <= machine.latch_until_ms + 1e-9
        ready = int(latched and self._parent_event_is_novel(state) and state.pair_gate)
        if ready:
            machine.latch_until_ms = float("-inf")
            self._residual_counters["confirmed_states"] += 1
        emit = bool(ready and machine.previous_ready == 0)
        machine.previous_ready = ready
        if not emit:
            return
        self._residual_counters["rising_edges"] += 1
        source_key = state.source_key
        if source_key is None:
            self._residual_counters["suppressed_missing_source"] += 1
            return
        deadline_ms = state.final_decision_timestamp_ms
        if source_key in self._consumed_sources or self._source_consumed_by_parent(
            source_key,
            deadline_ms=deadline_ms,
        ):
            self._residual_counters["suppressed_consumed_source"] += 1
            return
        retirement_ms = self._retirement_ms.get(source_key)
        if retirement_ms is None or retirement_ms > deadline_ms + 1e-9:
            self._residual_counters["suppressed_source_not_retired"] += 1
            return
        if self.require_target_last_positive and not self._target_last_positive_by_deadline(
            key=key,
            deadline_ms=deadline_ms,
        ):
            self._residual_counters["suppressed_target_last_negative"] += 1
            return
        self._consumed_sources.add(source_key)
        self._residual_counters["accepted_unique_source"] += 1
        self._submit_residual(state)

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
        with self._lock:
            slot_id = str(slot_id)
            camera_role = str(camera_role).strip().casefold()
            current_live = self._live_ids(tracker_lifecycle)
            previous_live = self._slot_live_ids.get(slot_id, current_live)

            for track in person_tracks:
                local_track_id = int(track.track_id)
                key = (slot_id, local_track_id)
                observation = TrackSequenceObservation.from_person_track(
                    track,
                    camera_role=camera_role,  # type: ignore[arg-type]
                    timestamp_ms=float(timestamp_ms),
                    frame_size=frame_size,
                )
                self._append_pair_observation(
                    key=key,
                    camera_role=camera_role,
                    observation=observation,
                )
                residual = self._residual_tracks.get(key)
                if residual is None:
                    residual = _ResidualTrack(
                        buffer=TrackSequenceBuffer(
                            sample_hz=self.sample_hz,
                            max_history_seconds=self.history_seconds,
                        ),
                        next_decision_ms=(
                            float(timestamp_ms)
                            + self.residual_start_observe_seconds * 1_000.0
                        ),
                    )
                    self._residual_tracks[key] = residual
                residual.buffer.observe(observation)
                if (
                    camera_role == "outside"
                    and float(timestamp_ms) >= residual.next_decision_ms - 1e-9
                ):
                    result = self._proposer_prediction(residual, observation)
                    residual.next_decision_ms = (
                        float(timestamp_ms) + RESIDUAL_DECISION_INTERVAL_MS
                    )
                    if result is not None:
                        prediction, probability = result
                        self._remember_proposer_state(
                            key=key,
                            decision_timestamp_ms=float(timestamp_ms),
                            prediction=int(prediction),
                        )
                        sample_id = (
                            f"{self.run_id}:{slot_id}:{local_track_id}:rolling-start:"
                            f"{int(frame_index)}:{float(timestamp_ms):.6f}"
                        )
                        self._new_rolling_states.append(
                            _RollingState(
                                sample_id=sample_id,
                                slot_id=slot_id,
                                local_track_id=local_track_id,
                                decision_timestamp_ms=float(timestamp_ms),
                                decision_frame_index=int(frame_index),
                                proposer_prediction=int(prediction),
                                proposer_probability=float(probability),
                            )
                        )
                        self._residual_counters["rolling_states"] += 1

            super().observe_stream(
                slot_id=slot_id,
                camera_role=camera_role,
                timestamp_ms=timestamp_ms,
                frame_index=frame_index,
                frame_size=frame_size,
                person_tracks=person_tracks,
                tracker_lifecycle=tracker_lifecycle,
            )

            for retired_track_id in sorted(previous_live - current_live):
                key = (slot_id, int(retired_track_id))
                self._retirement_ms[key] = float(timestamp_ms)
                self._residual_tracks.pop(key, None)

    def advance(self, timestamp_ms: float) -> None:
        with self._lock:
            now_ms = float(timestamp_ms)
            if self._new_rolling_states:
                self._pending_rolling_states.extend(
                    self._score_pair_state(state)
                    for state in self._new_rolling_states
                )
                self._new_rolling_states.clear()
            matured = sorted(
                (
                    state
                    for state in self._pending_rolling_states
                    if state.final_decision_timestamp_ms <= now_ms + 1e-9
                ),
                key=lambda state: (
                    state.final_decision_timestamp_ms,
                    state.sample_id,
                ),
            )
            matured_ids = {state.sample_id for state in matured}
            if matured_ids:
                self._pending_rolling_states = [
                    state
                    for state in self._pending_rolling_states
                    if state.sample_id not in matured_ids
                ]
            for state in matured:
                self._finalize_state(state)
            # Residual evidence with a decision at ``now_ms`` must enter the shared
            # settler before it advances past that exact timestamp.
            super().advance(now_ms)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            result = super().snapshot()
            result.update(
                {
                    "mode": "active_residual",
                    "parent_model_sha256": self.model_sha256,
                    "rolling_proposer_model_sha256": self.proposer_model_sha256,
                    "pair_scorer_sha256": self.pair_scorer.sha256,
                    "pending_residual_states": len(self._pending_rolling_states),
                    "residual_counters": dict(self._residual_counters),
                    "residual_policy": {
                        "start_observe_seconds": self.residual_start_observe_seconds,
                        "decision_interval_ms": RESIDUAL_DECISION_INTERVAL_MS,
                        "source_lookback_ms": SOURCE_LOOKBACK_MS,
                        "target_history_ms": TARGET_HISTORY_MS,
                        "finalize_delay_ms": EVENT_ASSOCIATION_MS,
                        "requires_source_retirement": True,
                        "requires_target_last_positive": self.require_target_last_positive,
                    },
                }
            )
            return result
