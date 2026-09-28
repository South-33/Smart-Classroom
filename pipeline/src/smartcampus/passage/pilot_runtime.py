"""Live Passage runtime adapter for the anonymous track-sequence classifier.

The filename/class name retain ``pilot`` for deployment compatibility; they do not
freeze the active model or development loop. The runtime consumes only camera-local
production tracks plus SFSORT lifecycle
membership.  Tracker IDs are dictionary/evidence handles only; they are never
model features and are never matched across cameras.  Anonymous lifecycle
decisions are settled by :mod:`smartcampus.passage.settlement`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

import torch

from ..types import PersonTrack
from .settlement import (
    AnonymousBoundarySettler,
    BoundaryPrediction,
    SettledEvent,
)
from .track_sequence import (
    DECISION_CONTEXT_DIM,
    DECISION_CONTEXT_FEATURES,
    DEFAULT_MAX_HISTORY_SECONDS,
    DEFAULT_SAMPLE_HZ,
    PassageRoutedTrackGRU,
    PassageTrackGRU,
    TRACK_STEP_DIM,
    TRACK_STEP_FEATURES,
    TrackSequenceBuffer,
    TrackSequenceObservation,
    passage_crossing_prediction,
    pack_decision_context,
    pack_track_step,
    parameter_count,
)


DEFAULT_START_OBSERVE_SECONDS = 1.0
DEFAULT_SETTLE_MS = 3_000.0
DEFAULT_MIN_SEQUENCE_STEPS = 2
EVENT_HISTORY_LIMIT = 20
DECISION_HISTORY_LIMIT = 40


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_track_checkpoint(
    path: str | Path,
) -> tuple[
    PassageTrackGRU
    | PassageRoutedTrackGRU,
    dict[str, Any],
    str,
]:
    """Load one successor checkpoint and validate the runtime feature contract."""

    target = Path(path).expanduser().resolve()
    payload = torch.load(target, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("Passage checkpoint must be a mapping")
    schema_version = int(payload.get("schema_version", 0))
    if schema_version not in {2, 5}:
        raise ValueError(f"unsupported Passage runtime checkpoint schema: {schema_version}")
    expected = {
        "input_dim": TRACK_STEP_DIM,
        "decision_context_dim": DECISION_CONTEXT_DIM,
        "decision_context_features": list(DECISION_CONTEXT_FEATURES),
        "classes": list(PassageTrackGRU.CLASS_NAMES),
        "features": list(TRACK_STEP_FEATURES),
    }
    mismatches = {
        key: {"expected": value, "actual": payload.get(key)}
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Passage checkpoint contract mismatch: {mismatches}")
    decision_head = str(payload.get("decision_head", ""))
    if decision_head not in PassageTrackGRU.SUPPORTED_DECISION_HEADS:
        raise ValueError(f"unsupported Passage checkpoint decision head: {decision_head!r}")
    hidden_size = int(payload.get("hidden_size", 0))
    if hidden_size < 1:
        raise ValueError("Passage checkpoint hidden_size must be positive")
    if "start_observe_seconds" in payload:
        checkpoint_start_observe_seconds = float(payload["start_observe_seconds"])
        if not 0.1 <= checkpoint_start_observe_seconds <= DEFAULT_MAX_HISTORY_SECONDS:
            raise ValueError(
                "Passage checkpoint start_observe_seconds must be within "
                f"0.1..{DEFAULT_MAX_HISTORY_SECONDS}"
            )
    if "start_on_retirement_fallback" in payload and not isinstance(
        payload["start_on_retirement_fallback"], bool
    ):
        raise ValueError("Passage checkpoint start_on_retirement_fallback must be boolean")
    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("Passage checkpoint is missing state_dict")
    if schema_version == 5:
        route = payload.get("route")
        if not isinstance(route, Mapping):
            raise ValueError("Passage routed checkpoint is missing route metadata")
        route_expected = {
            "camera_role": PassageRoutedTrackGRU.ROUTE_CAMERA_ROLE,
            "boundary": PassageRoutedTrackGRU.ROUTE_BOUNDARY,
        }
        if payload.get("model_kind") != "routed_track_gru":
            raise ValueError("Passage schema-5 checkpoint must use routed_track_gru")
        route_mismatches = {
            key: {"expected": value, "actual": route.get(key)}
            for key, value in route_expected.items()
            if route.get(key) != value
        }
        threshold = float(
            route.get(
                "decision_threshold",
                PassageRoutedTrackGRU.DECISION_THRESHOLD,
            )
        )
        if not 0.0 < threshold < 1.0:
            raise ValueError("Passage routed decision threshold must be within (0, 1)")
        if route_mismatches:
            raise ValueError(
                "Passage routed checkpoint contract mismatch: "
                f"{route_mismatches}"
            )
        for key in ("base_model_sha256", "inside_start_model_sha256"):
            if len(str(payload.get(key, ""))) != 64:
                raise ValueError(f"Passage routed checkpoint is missing {key}")
        base_feature_mode = str(payload.get("base_feature_mode", "bbox_pose"))
        inside_start_feature_mode = str(
            payload.get("inside_start_feature_mode", "bbox_pose")
        )
        for name, value in (
            ("base_feature_mode", base_feature_mode),
            ("inside_start_feature_mode", inside_start_feature_mode),
        ):
            if value not in PassageTrackGRU.FEATURE_MODES:
                raise ValueError(f"unsupported Passage checkpoint {name}: {value!r}")
        model = PassageRoutedTrackGRU(
            hidden_size=hidden_size,
            decision_head=decision_head,
            base_feature_mode=base_feature_mode,
            inside_start_feature_mode=inside_start_feature_mode,
            inside_start_threshold=threshold,
        )
    else:
        feature_mode = str(payload.get("feature_mode", "bbox_pose"))
        if feature_mode not in PassageTrackGRU.FEATURE_MODES:
            raise ValueError(f"unsupported Passage checkpoint feature mode: {feature_mode!r}")
        sequence_pooling = str(payload.get("sequence_pooling", "last"))
        if sequence_pooling not in PassageTrackGRU.SEQUENCE_POOLING_MODES:
            raise ValueError(
                f"unsupported Passage checkpoint sequence pooling: {sequence_pooling!r}"
            )
        encoder_direction = str(payload.get("encoder_direction", "forward"))
        if encoder_direction not in PassageTrackGRU.ENCODER_DIRECTIONS:
            raise ValueError(
                f"unsupported Passage checkpoint encoder direction: {encoder_direction!r}"
            )
        encoder_boundary_conditioning = str(
            payload.get("encoder_boundary_conditioning", "none")
        )
        if (
            encoder_boundary_conditioning
            not in PassageTrackGRU.ENCODER_BOUNDARY_CONDITIONING_MODES
        ):
            raise ValueError(
                "unsupported Passage checkpoint encoder boundary conditioning: "
                f"{encoder_boundary_conditioning!r}"
            )
        input_normalization = str(payload.get("input_normalization", "none"))
        if input_normalization not in PassageTrackGRU.INPUT_NORMALIZATION_MODES:
            raise ValueError(
                "unsupported Passage checkpoint input normalization: "
                f"{input_normalization!r}"
            )
        encoded_normalization = str(payload.get("encoded_normalization", "none"))
        if encoded_normalization not in PassageTrackGRU.ENCODED_NORMALIZATION_MODES:
            raise ValueError(
                "unsupported Passage checkpoint encoded normalization: "
                f"{encoded_normalization!r}"
            )
        model = PassageTrackGRU(
            hidden_size=hidden_size,
            decision_head=decision_head,
            feature_mode=feature_mode,
            sequence_pooling=sequence_pooling,
            encoder_direction=encoder_direction,
            encoder_boundary_conditioning=encoder_boundary_conditioning,
            input_normalization=input_normalization,
            encoded_normalization=encoded_normalization,
        )
    model.load_state_dict(state_dict)
    model.eval()
    metadata = {key: value for key, value in payload.items() if key != "state_dict"}
    return model, metadata, _sha256(target)


@dataclass(slots=True)
class _TrackState:
    buffer: TrackSequenceBuffer
    first_observation: TrackSequenceObservation
    first_frame_index: int
    last_observation: TrackSequenceObservation
    last_frame_index: int
    start_decided: bool = False
    start_censored: bool = False


def _association_decision_summary(
    buffer: TrackSequenceBuffer,
) -> dict[str, float]:
    observations = buffer.observations
    count = max(1, len(observations))
    stages = [observation.association_stage for observation in observations]
    reciprocal = [
        observation.association_reciprocal
        for observation in observations
        if observation.association_reciprocal is not None
    ]
    costs = [
        float(observation.association_cost)
        for observation in observations
        if observation.association_cost is not None
    ]
    margins = [
        float(observation.association_margin)
        for observation in observations
        if observation.association_margin is not None
    ]

    def _last_present(values: Sequence[float | None]) -> float:
        for value in reversed(values):
            if value is not None:
                return float(value)
        return 0.0

    return {
        "stage_low_fraction": sum(stage == "low" for stage in stages) / count,
        "stage_new_fraction": sum(stage == "new" for stage in stages) / count,
        "reciprocal_known_fraction": len(reciprocal) / count,
        "reciprocal_false_fraction": (
            sum(value is False for value in reciprocal) / len(reciprocal)
            if reciprocal
            else 0.0
        ),
        "cost_present_fraction": len(costs) / count,
        "cost_mean": sum(costs) / len(costs) if costs else 0.0,
        "cost_max": max(costs, default=0.0),
        "cost_last": _last_present(
            [observation.association_cost for observation in observations]
        ),
        "margin_present_fraction": len(margins) / count,
        "margin_mean": sum(margins) / len(margins) if margins else 0.0,
        "margin_min": min(margins, default=0.0),
        "margin_last": _last_present(
            [observation.association_margin for observation in observations]
        ),
    }


class PassagePilotRuntime:
    """Run lifecycle classification and anonymous settlement in the live engine."""

    def __init__(
        self,
        *,
        model_path: str | Path,
        run_id: str,
        sample_hz: float = DEFAULT_SAMPLE_HZ,
        history_seconds: float = DEFAULT_MAX_HISTORY_SECONDS,
        start_observe_seconds: float | None = None,
        start_on_retirement_fallback: bool | None = None,
        min_sequence_steps: int = DEFAULT_MIN_SEQUENCE_STEPS,
        settle_ms: float = DEFAULT_SETTLE_MS,
        collapse_balanced_ambiguity: bool = False,
        suppress_unpaired_outside_start: bool = False,
        unpaired_outside_end_min_confidence: float | None = None,
        retirement_start_model_path: str | Path | None = None,
        candidate_id: str | None = None,
    ) -> None:
        if min_sequence_steps < 2:
            raise ValueError("Passage pilot requires at least two sequence steps")
        self.model_path = Path(model_path).expanduser().resolve()
        self.model, self.checkpoint_metadata, self.model_sha256 = load_track_checkpoint(
            self.model_path
        )
        checkpoint_has_start_timing = "start_observe_seconds" in self.checkpoint_metadata
        checkpoint_start_observe_seconds = float(
            self.checkpoint_metadata.get(
                "start_observe_seconds", DEFAULT_START_OBSERVE_SECONDS
            )
        )
        resolved_start_observe_seconds = (
            checkpoint_start_observe_seconds
            if start_observe_seconds is None
            else float(start_observe_seconds)
        )
        if not 0.1 <= resolved_start_observe_seconds <= history_seconds:
            raise ValueError(
                "Passage start observation duration must be within 0.1 seconds and "
                "the configured history duration"
            )
        if (
            checkpoint_has_start_timing
            and start_observe_seconds is not None
            and abs(resolved_start_observe_seconds - checkpoint_start_observe_seconds) > 1e-9
        ):
            raise ValueError(
                "Passage runtime start_observe_seconds does not match the checkpoint-bound "
                "training horizon"
            )
        checkpoint_has_retirement_fallback = (
            "start_on_retirement_fallback" in self.checkpoint_metadata
        )
        checkpoint_retirement_fallback = bool(
            self.checkpoint_metadata.get("start_on_retirement_fallback", False)
        )
        resolved_retirement_fallback = (
            checkpoint_retirement_fallback
            if start_on_retirement_fallback is None
            else bool(start_on_retirement_fallback)
        )
        if (
            checkpoint_has_retirement_fallback
            and start_on_retirement_fallback is not None
            and resolved_retirement_fallback != checkpoint_retirement_fallback
        ):
            raise ValueError(
                "Passage runtime start_on_retirement_fallback does not match the "
                "checkpoint-bound training policy"
            )
        self.run_id = str(run_id)
        self.candidate_id = str(candidate_id or f"track-gru-{self.model_sha256[:12]}")
        self.sample_hz = float(sample_hz)
        self.history_seconds = float(history_seconds)
        self.start_observe_seconds = resolved_start_observe_seconds
        self.start_on_retirement_fallback = resolved_retirement_fallback
        self.min_sequence_steps = int(min_sequence_steps)
        self.settle_ms = float(settle_ms)
        self.collapse_balanced_ambiguity = bool(collapse_balanced_ambiguity)
        self.suppress_unpaired_outside_start = bool(suppress_unpaired_outside_start)
        if unpaired_outside_end_min_confidence is not None and not (
            0.0 <= float(unpaired_outside_end_min_confidence) <= 1.0
        ):
            raise ValueError("unpaired outside-end minimum confidence must be within [0, 1]")
        self.unpaired_outside_end_min_confidence = (
            None
            if unpaired_outside_end_min_confidence is None
            else float(unpaired_outside_end_min_confidence)
        )
        if retirement_start_model_path is not None and self.start_on_retirement_fallback:
            raise ValueError(
                "Passage retirement start specialist cannot be combined with the primary-model "
                "retirement fallback"
            )
        self.retirement_start_model_path: Path | None = None
        self.retirement_start_model = None
        self.retirement_start_model_sha256: str | None = None
        self.retirement_start_observe_seconds: float | None = None
        if retirement_start_model_path is not None:
            fallback_path = Path(retirement_start_model_path).expanduser().resolve()
            fallback_model, fallback_metadata, fallback_sha = load_track_checkpoint(fallback_path)
            fallback_provenance = fallback_metadata.get("training_provenance")
            if (
                not isinstance(fallback_provenance, Mapping)
                or fallback_provenance.get("data_origin") != "synthetic_only"
            ):
                raise ValueError("Passage retirement start specialist must be synthetic-only")
            fallback_horizon = float(
                fallback_metadata.get("start_observe_seconds", DEFAULT_START_OBSERVE_SECONDS)
            )
            if not 0.1 <= fallback_horizon < self.start_observe_seconds:
                raise ValueError(
                    "Passage retirement start specialist horizon must be at least 0.1 seconds "
                    "and shorter than the primary start horizon"
                )
            self.retirement_start_model_path = fallback_path
            self.retirement_start_model = fallback_model
            self.retirement_start_model_sha256 = fallback_sha
            self.retirement_start_observe_seconds = fallback_horizon
        self._settler = AnonymousBoundarySettler(
            settle_ms=self.settle_ms,
            collapse_balanced_ambiguity=self.collapse_balanced_ambiguity,
        )
        self._tracks: dict[tuple[str, int], _TrackState] = {}
        self._slot_initialized: set[str] = set()
        self._slot_live_ids: dict[str, frozenset[int]] = {}
        self._censored_start_ids: set[tuple[str, int]] = set()
        self._prediction_evidence: dict[str, dict[str, Any]] = {}
        self._events: deque[dict[str, Any]] = deque(maxlen=EVENT_HISTORY_LIMIT)
        self._decisions: deque[dict[str, Any]] = deque(maxlen=DECISION_HISTORY_LIMIT)
        self._event_count = 0
        self._decision_count = 0
        self._positive_decision_count = 0
        self._retirement_count = 0
        self._retirement_start_fallback_count = 0
        self._retirement_start_specialist_count = 0
        self._retirement_start_specialist_positive_count = 0
        self._suppressed_unpaired_outside_start_count = 0
        self._suppressed_unpaired_outside_end_count = 0
        self._lock = threading.RLock()

    @staticmethod
    def _live_ids(tracker_lifecycle: Mapping[str, Any]) -> frozenset[int]:
        output: set[int] = set()
        for key in ("active_track_ids", "lost_track_ids"):
            raw = tracker_lifecycle.get(key)
            if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
                raise ValueError(f"Passage tracker lifecycle is missing {key}")
            for value in raw:
                if not isinstance(value, int):
                    raise ValueError("Passage tracker lifecycle IDs must be integers")
                output.add(int(value))
        return frozenset(output)

    def _classify_with_model(
        self,
        state: _TrackState,
        *,
        model,
        camera_role: str,
        boundary: str,
        start_horizon_seconds: float | None = None,
    ) -> tuple[int, float] | None:
        observations = list(state.buffer.observations)
        if start_horizon_seconds is not None:
            cutoff_ms = (
                float(state.first_observation.timestamp_ms)
                + float(start_horizon_seconds) * 1_000.0
            )
            decision_index = next(
                (
                    index
                    for index, observation in enumerate(observations)
                    if float(observation.timestamp_ms) >= cutoff_ms - 1e-9
                ),
                None,
            )
            if decision_index is None:
                return None
            observations = observations[: decision_index + 1]
        if len(observations) < self.min_sequence_steps:
            return None
        features = []
        previous: TrackSequenceObservation | None = None
        for observation in observations:
            features.append(pack_track_step(observation, previous=previous))
            previous = observation
        sequence = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        lengths = torch.tensor([sequence.shape[1]], dtype=torch.long)
        context = torch.tensor([pack_decision_context(boundary)], dtype=torch.float32)
        with torch.inference_mode():
            logits = model(sequence, lengths, decision_context=context)
            probability = float(torch.softmax(logits, dim=-1)[0, 1].item())
            prediction = passage_crossing_prediction(
                model,
                probability,
                camera_role=camera_role,
                boundary=boundary,
            )
        return prediction, probability

    def _classify(
        self,
        state: _TrackState,
        *,
        camera_role: str,
        boundary: str,
    ) -> tuple[int, float] | None:
        return self._classify_with_model(
            state,
            model=self.model,
            camera_role=camera_role,
            boundary=boundary,
        )

    def _prediction(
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
        probability: float,
    ) -> BoundaryPrediction:
        evidence_id = (
            f"{self.run_id}:{slot_id}:{local_track_id}:{boundary}:"
            f"{decision_frame_index}:{decision_timestamp_ms:.6f}"
        )
        prediction = BoundaryPrediction(
            stream_id=self.run_id,
            evidence_id=evidence_id,
            camera_role=camera_role,
            local_track_id=int(local_track_id),
            boundary=boundary,  # type: ignore[arg-type]
            evidence_timestamp_ms=float(evidence_timestamp_ms),
            decision_timestamp_ms=float(decision_timestamp_ms),
        )
        self._prediction_evidence[evidence_id] = {
            "evidence_id": evidence_id,
            "slot_id": slot_id,
            "camera_role": camera_role,
            "local_track_id": int(local_track_id),
            "boundary": boundary,
            "endpoint": prediction.endpoint,
            "direction": prediction.direction,
            "evidence_timestamp_ms": round(float(evidence_timestamp_ms), 3),
            "decision_timestamp_ms": round(float(decision_timestamp_ms), 3),
            "evidence_frame_index": int(evidence_frame_index),
            "decision_frame_index": int(decision_frame_index),
            "crossing_probability": round(float(probability), 6),
        }
        return prediction

    def _remember_decision(
        self,
        *,
        state: _TrackState,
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
        self._decision_count += 1
        self._positive_decision_count += int(prediction == 1)
        self._decisions.append(
            {
                "slot_id": slot_id,
                "camera_role": camera_role,
                "local_track_id": int(local_track_id),
                "boundary": boundary,
                "evidence_timestamp_ms": round(float(evidence_timestamp_ms), 3),
                "decision_timestamp_ms": round(float(decision_timestamp_ms), 3),
                "evidence_frame_index": int(evidence_frame_index),
                "decision_frame_index": int(decision_frame_index),
                "sequence_steps": int(sequence_steps),
                "prediction": int(prediction),
                "prediction_name": PassageTrackGRU.CLASS_NAMES[int(prediction)],
                "crossing_probability": round(float(probability), 6),
                "association": _association_decision_summary(state.buffer),
            }
        )

    def _submit_decision(
        self,
        *,
        state: _TrackState,
        slot_id: str,
        camera_role: str,
        local_track_id: int,
        boundary: str,
        evidence_timestamp_ms: float,
        decision_timestamp_ms: float,
        evidence_frame_index: int,
        decision_frame_index: int,
        model=None,
        start_horizon_seconds: float | None = None,
    ) -> None:
        result = (
            self._classify(
                state,
                camera_role=camera_role,
                boundary=boundary,
            )
            if model is None
            else self._classify_with_model(
                state,
                model=model,
                camera_role=camera_role,
                boundary=boundary,
                start_horizon_seconds=start_horizon_seconds,
            )
        )
        if result is None:
            return
        prediction, probability = result
        self._remember_decision(
            state=state,
            slot_id=slot_id,
            camera_role=camera_role,
            local_track_id=local_track_id,
            boundary=boundary,
            evidence_timestamp_ms=evidence_timestamp_ms,
            decision_timestamp_ms=decision_timestamp_ms,
            evidence_frame_index=evidence_frame_index,
            decision_frame_index=decision_frame_index,
            sequence_steps=len(state.buffer),
            prediction=prediction,
            probability=probability,
        )
        if prediction != 1:
            return
        positive = self._prediction(
            slot_id=slot_id,
            camera_role=camera_role,
            local_track_id=local_track_id,
            boundary=boundary,
            evidence_timestamp_ms=evidence_timestamp_ms,
            decision_timestamp_ms=decision_timestamp_ms,
            evidence_frame_index=evidence_frame_index,
            decision_frame_index=decision_frame_index,
            probability=probability,
        )
        self._remember_events(self._settler.observe(positive))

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
        """Consume one production tracker update for one camera stream."""

        with self._lock:
            slot_id = str(slot_id)
            camera_role = str(camera_role).strip().casefold()
            if camera_role not in {"inside", "outside"}:
                raise ValueError(f"unsupported Passage camera role: {camera_role!r}")
            current_live = self._live_ids(tracker_lifecycle)
            if slot_id not in self._slot_initialized:
                self._slot_initialized.add(slot_id)
                self._censored_start_ids.update(
                    (slot_id, track_id) for track_id in current_live
                )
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
                state = self._tracks.get(key)
                if state is None:
                    start_censored = key in self._censored_start_ids
                    state = _TrackState(
                        buffer=TrackSequenceBuffer(
                            sample_hz=self.sample_hz,
                            max_history_seconds=self.history_seconds,
                        ),
                        first_observation=observation,
                        first_frame_index=int(frame_index),
                        last_observation=observation,
                        last_frame_index=int(frame_index),
                        start_decided=start_censored,
                        start_censored=start_censored,
                    )
                    self._tracks[key] = state
                state.last_observation = observation
                state.last_frame_index = int(frame_index)
                state.buffer.observe(observation)
                if (
                    not state.start_decided
                    and float(timestamp_ms)
                    >= state.first_observation.timestamp_ms
                    + self.start_observe_seconds * 1_000.0
                    - 1e-9
                ):
                    state.buffer.observe(observation, force=True)
                    state.start_decided = True
                    self._submit_decision(
                        state=state,
                        slot_id=slot_id,
                        camera_role=camera_role,
                        local_track_id=local_track_id,
                        boundary="start",
                        evidence_timestamp_ms=state.first_observation.timestamp_ms,
                        decision_timestamp_ms=float(timestamp_ms),
                        evidence_frame_index=state.first_frame_index,
                        decision_frame_index=int(frame_index),
                    )

            for retired_track_id in sorted(previous_live - current_live):
                key = (slot_id, int(retired_track_id))
                state = self._tracks.pop(key, None)
                if state is None:
                    continue
                self._retirement_count += 1
                state.buffer.observe(state.last_observation, force=True)
                if (
                    self.retirement_start_model is not None
                    and not state.start_decided
                    and not state.start_censored
                ):
                    state.start_decided = True
                    self._retirement_start_specialist_count += 1
                    before_positive = self._positive_decision_count
                    self._submit_decision(
                        state=state,
                        slot_id=slot_id,
                        camera_role=camera_role,
                        local_track_id=int(retired_track_id),
                        boundary="start",
                        evidence_timestamp_ms=state.first_observation.timestamp_ms,
                        decision_timestamp_ms=float(timestamp_ms),
                        evidence_frame_index=state.first_frame_index,
                        decision_frame_index=int(frame_index),
                        model=self.retirement_start_model,
                        start_horizon_seconds=self.retirement_start_observe_seconds,
                    )
                    self._retirement_start_specialist_positive_count += int(
                        self._positive_decision_count > before_positive
                    )
                elif (
                    self.start_on_retirement_fallback
                    and not state.start_decided
                    and not state.start_censored
                ):
                    state.start_decided = True
                    self._retirement_start_fallback_count += 1
                    self._submit_decision(
                        state=state,
                        slot_id=slot_id,
                        camera_role=camera_role,
                        local_track_id=int(retired_track_id),
                        boundary="start",
                        evidence_timestamp_ms=state.first_observation.timestamp_ms,
                        decision_timestamp_ms=float(timestamp_ms),
                        evidence_frame_index=state.first_frame_index,
                        decision_frame_index=int(frame_index),
                    )
                self._submit_decision(
                    state=state,
                    slot_id=slot_id,
                    camera_role=camera_role,
                    local_track_id=int(retired_track_id),
                    boundary="end",
                    evidence_timestamp_ms=state.last_observation.timestamp_ms,
                    decision_timestamp_ms=float(timestamp_ms),
                    evidence_frame_index=state.last_frame_index,
                    decision_frame_index=int(frame_index),
                )
                self._censored_start_ids.discard(key)

            self._slot_live_ids[slot_id] = current_live

    def advance(self, timestamp_ms: float) -> None:
        """Advance anonymous settlement after all streams in a batch are observed."""

        with self._lock:
            self._remember_events(self._settler.advance(float(timestamp_ms)))

    def _remember_events(self, events: Sequence[SettledEvent]) -> None:
        for event in events:
            payload = self._settled_event_payload(event)
            if payload is not None:
                self._remember_event_payload(payload)

    def _settled_event_payload(self, event: SettledEvent) -> dict[str, Any] | None:
        """Consume settlement evidence and build one public event without storing it."""

        evidence = [
            self._prediction_evidence.pop(evidence_id, None)
            for evidence_id in event.evidence_ids
        ]
        for evidence_id in event.corroborating_evidence_ids:
            self._prediction_evidence.pop(evidence_id, None)
        evidence = [item for item in evidence if item is not None]
        if (
            self.suppress_unpaired_outside_start
            and event.settlement in {"single", "ambiguous_single"}
            and len(evidence) == 1
            and evidence[0].get("camera_role") == "outside"
            and evidence[0].get("boundary") == "start"
        ):
            self._suppressed_unpaired_outside_start_count += 1
            return None
        if (
            self.unpaired_outside_end_min_confidence is not None
            and event.settlement in {"single", "ambiguous_single"}
            and len(evidence) == 1
            and evidence[0].get("camera_role") == "outside"
            and evidence[0].get("boundary") == "end"
            and float(evidence[0].get("crossing_probability") or 0.0)
            < self.unpaired_outside_end_min_confidence
        ):
            self._suppressed_unpaired_outside_end_count += 1
            return None
        source = next(
            (item for item in evidence if item.get("endpoint") == "source"),
            None,
        )
        arrival = next(
            (item for item in evidence if item.get("endpoint") == "destination"),
            None,
        )
        probabilities = [float(item["crossing_probability"]) for item in evidence]
        confidence = min(probabilities) if probabilities else 0.0
        timestamp_ms = (
            sum(float(value) for value in event.evidence_timestamps_ms)
            / len(event.evidence_timestamps_ms)
            if event.evidence_timestamps_ms
            else float(event.emitted_at_ms)
        )
        return {
            "event_id": f"passage:{self.run_id}:{self._event_count}",
            "revision": 1,
            "direction": event.direction,
            "status": "confirmed",
            "timestamp_ms": round(float(timestamp_ms), 3),
            "emitted_at_ms": round(float(event.emitted_at_ms), 3),
            "identity_label": None,
            "confidence": round(float(confidence), 6),
            "reason": "track_sequence_gru",
            "settlement": event.settlement,
            "corroborating_evidence_ids": list(event.corroborating_evidence_ids),
            "source": source,
            "arrival": arrival,
            "evidence_ids": list(event.evidence_ids),
        }

    def _remember_event_payload(self, payload: Mapping[str, Any]) -> None:
        """Store one already-decided public event payload."""

        stored = dict(payload)
        stored["event_id"] = f"passage:{self.run_id}:{self._event_count}"
        self._event_count += 1
        self._events.append(stored)

    def snapshot(self) -> dict[str, Any]:
        """Return bounded live status safe for recording sidecars and UI."""

        with self._lock:
            events = list(self._events)
            return {
                "enabled": True,
                "mode": "pilot",
                "candidate_id": self.candidate_id,
                "model_sha256": self.model_sha256,
                "model_parameters": parameter_count(self.model),
                "run_id": self.run_id,
                "active_track_buffers": len(self._tracks),
                "pending_boundary_evidence": self._settler.pending_count,
                "decision_history_total": self._decision_count,
                "positive_decision_total": self._positive_decision_count,
                "retirement_total": self._retirement_count,
                "retirement_start_fallback_total": self._retirement_start_fallback_count,
                "retirement_start_specialist_total": self._retirement_start_specialist_count,
                "retirement_start_specialist_positive_total": (
                    self._retirement_start_specialist_positive_count
                ),
                "suppressed_unpaired_outside_start_total": (
                    self._suppressed_unpaired_outside_start_count
                ),
                "suppressed_unpaired_outside_end_total": (
                    self._suppressed_unpaired_outside_end_count
                ),
                "event_history_total": self._event_count,
                "events": events,
                "last_event": None if not events else events[-1],
                "recent_decisions": list(self._decisions),
                "policy": {
                    "sample_hz": self.sample_hz,
                    "history_seconds": self.history_seconds,
                    "start_observe_seconds": self.start_observe_seconds,
                    "start_on_retirement_fallback": self.start_on_retirement_fallback,
                    "min_sequence_steps": self.min_sequence_steps,
                    "settle_ms": self.settle_ms,
                    "collapse_balanced_ambiguity": self.collapse_balanced_ambiguity,
                    "suppress_unpaired_outside_start": self.suppress_unpaired_outside_start,
                    "unpaired_outside_end_min_confidence": (
                        self.unpaired_outside_end_min_confidence
                    ),
                    "retirement_start_model": (
                        None
                        if self.retirement_start_model_path is None
                        else {
                            "path": str(self.retirement_start_model_path),
                            "sha256": self.retirement_start_model_sha256,
                            "start_observe_seconds": self.retirement_start_observe_seconds,
                        }
                    ),
                },
                "ownership": "pilot events only; attendance and occupancy remain independently owned",
            }
