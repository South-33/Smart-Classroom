from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from smartcampus.passage.pilot_runtime import PassagePilotRuntime
from smartcampus.passage.retirement_residual_runtime import (
    PassageRetirementResidualRuntime,
)
from smartcampus.passage.settlement import (
    AnonymousBoundarySettler,
    BoundaryPrediction,
    SettledEvent,
    settle_boundary_predictions,
)
from smartcampus.passage.track_sequence import (
    DECISION_CONTEXT_DIM,
    DECISION_CONTEXT_FEATURES,
    PassageRoutedTrackGRU,
    PassageTrackGRU,
    TRACK_STEP_DIM,
    TRACK_STEP_FEATURES,
)
from smartcampus.types import PersonTrack


class _FakeSceneBoundary:
    def __init__(self) -> None:
        self.threshold = 0.70
        self.prediction_count = 2
        self.paired_event_count = 1
        self.pending_count = 0
        self.inference_count = 0
        self.inference_seconds = 0.0
        self.cardinality = None
        self.cardinality_result = None
        self.evidence = {
            "scene-source": {
                "endpoint": "source",
                "crossing_probability": 0.9,
                "evidence_timestamp_ms": 120.0,
            },
            "scene-arrival": {
                "endpoint": "destination",
                "crossing_probability": 0.8,
                "evidence_timestamp_ms": 180.0,
            },
        }

    def predict_cardinality(self, *, start_ms: float, close_ms: float):
        del start_ms, close_ms
        return self.cardinality_result

    def pop_event_evidence(self, event: SettledEvent) -> list[dict[str, object]]:
        return [
            self.evidence.pop(evidence_id)
            for evidence_id in event.evidence_ids
            if evidence_id in self.evidence
        ]


def _scene_pair(*, emitted_at_ms: float = 150.0) -> SettledEvent:
    return SettledEvent(
        stream_id="retirement-residual-test",
        direction="entry",
        emitted_at_ms=emitted_at_ms,
        evidence_ids=("scene-source", "scene-arrival"),
        evidence_timestamps_ms=(120.0, 180.0),
        settlement="paired",
    )


def _enable_fake_cardinality(
    fake_scene: _FakeSceneBoundary,
    *,
    counts: tuple[int, int] = (2, 0),
    confidence: tuple[float, float] = (0.99, 0.99),
    overflow_class: int | None = None,
) -> None:
    fake_scene.cardinality = SimpleNamespace(
        confidence_threshold=0.90,
        directional_overflow_class=overflow_class,
        inference_count=1,
        inference_seconds=0.001,
    )
    fake_scene.cardinality_result = SimpleNamespace(
        counts=counts,
        confidence=confidence,
    )


def _enable_fake_total_cardinality(
    fake_scene: _FakeSceneBoundary,
    *,
    total_count: int = 2,
    confidence: float = 0.99,
) -> None:
    fake_scene.cardinality = SimpleNamespace(
        mode="total",
        confidence_threshold=0.90,
        inference_count=1,
        inference_seconds=0.001,
    )
    fake_scene.cardinality_result = SimpleNamespace(
        total_count=total_count,
        confidence=confidence,
    )


def _enable_fake_hybrid_cardinality(
    fake_scene: _FakeSceneBoundary,
    *,
    counts: tuple[int, int] = (1, 1),
    directional_confidence: tuple[float, float] = (0.89, 0.99),
    total_count: int = 2,
    total_confidence: float = 0.99,
) -> None:
    fake_scene.cardinality = SimpleNamespace(
        mode="hybrid",
        confidence_threshold=0.90,
        inference_count=1,
        inference_seconds=0.001,
    )
    fake_scene.cardinality_result = SimpleNamespace(
        counts=counts,
        confidence=directional_confidence,
        total_count=total_count,
        total_confidence=total_confidence,
    )


def _primary_payload(
    *,
    direction: str = "entry",
    settlement: str = "single",
    confidence: float = 0.95,
    timestamp_ms: float = 150.0,
) -> dict[str, object]:
    return {
        "event_id": "placeholder",
        "revision": 1,
        "direction": direction,
        "status": "confirmed",
        "timestamp_ms": timestamp_ms,
        "emitted_at_ms": timestamp_ms + 3_000.0,
        "identity_label": None,
        "confidence": confidence,
        "reason": "track_sequence_gru",
        "settlement": settlement,
        "corroborating_evidence_ids": [],
        "source": None,
        "arrival": None,
        "evidence_ids": ["primary"],
    }


def _checkpoint(
    path: Path,
    *,
    crossing: bool,
    start_observe_seconds: float | None = None,
    start_on_retirement_fallback: bool | None = None,
    feature_mode: str = "bbox_pose",
    sequence_pooling: str = "last",
    encoder_direction: str = "forward",
    encoder_boundary_conditioning: str = "none",
    input_normalization: str = "none",
    encoded_normalization: str = "none",
    decision_head: str = "shared_contextual_linear",
) -> Path:
    model = PassageTrackGRU(
        hidden_size=32,
        decision_head=decision_head,
        feature_mode=feature_mode,
        sequence_pooling=sequence_pooling,
        encoder_direction=encoder_direction,
        encoder_boundary_conditioning=encoder_boundary_conditioning,
        input_normalization=input_normalization,
        encoded_normalization=encoded_normalization,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        if decision_head == "boundary_film_mlp":
            model.head[-1].bias[1 if crossing else 0] = 10.0
        elif decision_head == "boundary_film_separate_mlp":
            model.start_head[-1].bias[1 if crossing else 0] = 10.0
            model.end_head[-1].bias[1 if crossing else 0] = 10.0
        else:
            model.head.bias[1 if crossing else 0] = 10.0
    payload = {
            "schema_version": 2,
            "mode": "test",
            "input_dim": TRACK_STEP_DIM,
            "decision_context_dim": DECISION_CONTEXT_DIM,
            "decision_context_features": list(DECISION_CONTEXT_FEATURES),
            "decision_head": decision_head,
            "feature_mode": feature_mode,
            "sequence_pooling": sequence_pooling,
            "encoder_direction": encoder_direction,
            "encoder_boundary_conditioning": encoder_boundary_conditioning,
            "input_normalization": input_normalization,
            "encoded_normalization": encoded_normalization,
            "hidden_size": model.hidden_size,
            "classes": list(PassageTrackGRU.CLASS_NAMES),
            "features": list(TRACK_STEP_FEATURES),
            "training_provenance": {"data_origin": "synthetic_only"},
            "state_dict": model.state_dict(),
        }
    if start_observe_seconds is not None:
        payload["start_observe_seconds"] = float(start_observe_seconds)
    if start_on_retirement_fallback is not None:
        payload["start_on_retirement_fallback"] = bool(start_on_retirement_fallback)
    torch.save(payload, path)
    return path


def test_runtime_loads_bbox_motion_feature_policy(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(
            tmp_path / "bbox-motion.pt",
            crossing=False,
            feature_mode="bbox_motion",
        ),
        run_id="bbox-motion",
    )

    assert isinstance(runtime.model, PassageTrackGRU)
    assert runtime.model.feature_mode == "bbox_motion"
    assert runtime.checkpoint_metadata["feature_mode"] == "bbox_motion"


def test_runtime_loads_phase3_sequence_pooling(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(
            tmp_path / "phase3.pt",
            crossing=False,
            sequence_pooling="phase3",
        ),
        run_id="phase3",
    )

    assert isinstance(runtime.model, PassageTrackGRU)
    assert runtime.model.sequence_pooling == "phase3"
    assert runtime.model.encoded_size == runtime.model.hidden_size * 3
    assert runtime.checkpoint_metadata["sequence_pooling"] == "phase3"


def test_runtime_loads_summary3_residual_sequence_encoder(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(
            tmp_path / "summary3-residual.pt",
            crossing=False,
            sequence_pooling="summary3_residual",
        ),
        run_id="summary3-residual",
    )

    assert isinstance(runtime.model, PassageTrackGRU)
    assert runtime.model.sequence_pooling == "summary3_residual"
    assert runtime.model.summary_encoder is not None
    assert runtime.model.encoded_size == runtime.model.hidden_size
    assert runtime.checkpoint_metadata["sequence_pooling"] == "summary3_residual"


def test_runtime_loads_bidirectional_local_encoder(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(
            tmp_path / "bidirectional.pt",
            crossing=False,
            encoder_direction="bidirectional",
        ),
        run_id="bidirectional",
    )

    assert isinstance(runtime.model, PassageTrackGRU)
    assert runtime.model.encoder_direction == "bidirectional"
    assert runtime.model.encoded_size == runtime.model.hidden_size * 2
    assert runtime.checkpoint_metadata["encoder_direction"] == "bidirectional"


def test_runtime_loads_encoder_boundary_conditioning(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(
            tmp_path / "encoder-boundary.pt",
            crossing=False,
            encoder_boundary_conditioning="append",
        ),
        run_id="encoder-boundary",
    )

    assert isinstance(runtime.model, PassageTrackGRU)
    assert runtime.model.encoder_boundary_conditioning == "append"
    assert runtime.model.gru.input_size == TRACK_STEP_DIM + DECISION_CONTEXT_DIM
    assert runtime.checkpoint_metadata["encoder_boundary_conditioning"] == "append"


def test_runtime_loads_layernorm_input_conditioning(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(
            tmp_path / "layernorm.pt",
            crossing=False,
            input_normalization="layernorm",
        ),
        run_id="layernorm",
    )

    assert isinstance(runtime.model, PassageTrackGRU)
    assert runtime.model.input_normalization == "layernorm"
    assert isinstance(runtime.model.input_norm, torch.nn.LayerNorm)
    assert runtime.checkpoint_metadata["input_normalization"] == "layernorm"


def test_runtime_loads_layernorm_encoded_conditioning(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(
            tmp_path / "encoded-layernorm.pt",
            crossing=False,
            encoded_normalization="layernorm",
        ),
        run_id="encoded-layernorm",
    )

    assert isinstance(runtime.model, PassageTrackGRU)
    assert runtime.model.encoded_normalization == "layernorm"
    assert isinstance(runtime.model.encoded_norm, torch.nn.LayerNorm)
    assert runtime.checkpoint_metadata["encoded_normalization"] == "layernorm"


def test_runtime_loads_boundary_film_mlp_head(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(
            tmp_path / "boundary-film-mlp.pt",
            crossing=True,
            decision_head="boundary_film_mlp",
        ),
        run_id="boundary-film-mlp",
    )

    assert isinstance(runtime.model, PassageTrackGRU)
    assert runtime.model.decision_head == "boundary_film_mlp"
    assert isinstance(runtime.model.head, torch.nn.Sequential)
    assert runtime.checkpoint_metadata["decision_head"] == "boundary_film_mlp"


def test_runtime_loads_boundary_film_separate_mlp_head(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(
            tmp_path / "boundary-film-separate-mlp.pt",
            crossing=True,
            decision_head="boundary_film_separate_mlp",
        ),
        run_id="boundary-film-separate-mlp",
    )

    assert isinstance(runtime.model, PassageTrackGRU)
    assert runtime.model.decision_head == "boundary_film_separate_mlp"
    assert isinstance(runtime.model.start_head, torch.nn.Sequential)
    assert isinstance(runtime.model.end_head, torch.nn.Sequential)
    assert runtime.checkpoint_metadata["decision_head"] == "boundary_film_separate_mlp"


def _routed_checkpoint(
    path: Path,
    *,
    inside_start_feature_mode: str = "bbox_pose",
    decision_threshold: float = 0.5,
) -> Path:
    model = PassageRoutedTrackGRU(
        hidden_size=32,
        inside_start_feature_mode=inside_start_feature_mode,
        inside_start_threshold=decision_threshold,
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.base_model.head.bias[0] = 10.0
        model.inside_start_model.head.bias[1] = 10.0
    payload = {
        "schema_version": 5,
        "mode": "test",
        "model_kind": "routed_track_gru",
        "input_dim": TRACK_STEP_DIM,
        "decision_context_dim": DECISION_CONTEXT_DIM,
        "decision_context_features": list(DECISION_CONTEXT_FEATURES),
        "decision_head": "shared_contextual_linear",
        "base_feature_mode": "bbox_pose",
        "inside_start_feature_mode": inside_start_feature_mode,
        "hidden_size": model.hidden_size,
        "classes": list(PassageTrackGRU.CLASS_NAMES),
        "features": list(TRACK_STEP_FEATURES),
        "route": {
            "camera_role": "inside",
            "boundary": "start",
            "decision_threshold": decision_threshold,
        },
        "base_model_sha256": "a" * 64,
        "inside_start_model_sha256": "b" * 64,
        "state_dict": model.state_dict(),
    }
    torch.save(payload, path)
    return path


def test_runtime_loads_routed_bbox_motion_specialist(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_routed_checkpoint(
            tmp_path / "routed-bbox-motion.pt",
            inside_start_feature_mode="bbox_motion",
        ),
        run_id="routed-bbox-motion",
    )

    assert isinstance(runtime.model, PassageRoutedTrackGRU)
    assert runtime.model.base_model.feature_mode == "bbox_pose"
    assert runtime.model.inside_start_model.feature_mode == "bbox_motion"


def test_runtime_loads_routed_selected_threshold(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_routed_checkpoint(
            tmp_path / "routed-threshold.pt",
            decision_threshold=0.675,
        ),
        run_id="routed-threshold",
    )

    assert isinstance(runtime.model, PassageRoutedTrackGRU)
    assert runtime.model.inside_start_threshold == pytest.approx(0.675)
    assert runtime.checkpoint_metadata["route"]["decision_threshold"] == pytest.approx(
        0.675
    )


def _track(track_id: int, x: int = 100) -> PersonTrack:
    return PersonTrack(
        track_id=track_id,
        bbox=(x, 100, x + 100, 300),
        confidence=0.9,
        pose_keypoints=tuple(
            (float(x + 20 + index), float(130 + index * 3), 0.8)
            for index in range(17)
        ),
    )


def _lifecycle(*ids: int) -> dict[str, list[int]]:
    return {"active_track_ids": list(ids), "lost_track_ids": []}


def test_incremental_settlement_matches_finite_settlement() -> None:
    predictions = (
        BoundaryPrediction("run", "a", "inside", 1, "end", 1000.0, 2500.0),
        BoundaryPrediction("run", "b", "outside", 9, "start", 1200.0, 2200.0),
        BoundaryPrediction("run", "c", "inside", 2, "start", 8000.0, 9000.0),
    )
    expected = settle_boundary_predictions(predictions, settle_ms=3000.0)
    settler = AnonymousBoundarySettler(settle_ms=3000.0)
    actual = []
    for prediction in predictions:
        actual.extend(settler.observe(prediction))
    actual.extend(settler.finish())
    assert tuple(actual) == expected


def test_settlement_collapses_balanced_dense_ambiguity_without_pairing() -> None:
    settler = AnonymousBoundarySettler(
        settle_ms=500.0,
        collapse_balanced_ambiguity=True,
    )
    predictions = (
        BoundaryPrediction("run", "source1", "outside", 1, "end", 900.0, 900.0),
        BoundaryPrediction("run", "source2", "outside", 2, "end", 950.0, 950.0),
        BoundaryPrediction("run", "dest3", "inside", 3, "start", 1000.0, 1000.0),
        BoundaryPrediction("run", "dest4", "inside", 4, "start", 1050.0, 1050.0),
    )
    events = []
    for prediction in predictions:
        events.extend(settler.observe(prediction))
    events.extend(settler.finish())

    assert len(events) == 2
    assert all(event.direction == "entry" for event in events)
    assert all(event.settlement == "ambiguous_cardinality" for event in events)
    assert [event.evidence_ids for event in events] == [("source1",), ("source2",)]
    assert all(
        event.corroborating_evidence_ids == ("dest3", "dest4")
        for event in events
    )


def test_runtime_can_suppress_unpaired_outside_start(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(tmp_path / "crossing.pt", crossing=True),
        run_id="suppress-unpaired-outside-start",
        suppress_unpaired_outside_start=True,
    )
    evidence_id = "outside-start"
    runtime._prediction_evidence[evidence_id] = {
        "evidence_id": evidence_id,
        "slot_id": "B",
        "camera_role": "outside",
        "local_track_id": 1,
        "boundary": "start",
        "endpoint": "destination",
        "direction": "exit",
        "evidence_timestamp_ms": 1000.0,
        "decision_timestamp_ms": 2000.0,
        "evidence_frame_index": 30,
        "decision_frame_index": 60,
        "crossing_probability": 0.99,
    }
    runtime._remember_events(
        (
            SettledEvent(
                stream_id=runtime.run_id,
                direction="exit",
                emitted_at_ms=5000.0,
                evidence_ids=(evidence_id,),
                evidence_timestamps_ms=(1000.0,),
                settlement="single",
            ),
        )
    )

    snapshot = runtime.snapshot()
    assert snapshot["event_history_total"] == 0
    assert snapshot["suppressed_unpaired_outside_start_total"] == 1


def test_runtime_can_threshold_unpaired_outside_end(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(tmp_path / "crossing.pt", crossing=True),
        run_id="threshold-unpaired-outside-end",
        unpaired_outside_end_min_confidence=0.69,
    )
    for evidence_id, probability in (("weak-end", 0.68), ("strong-end", 0.70)):
        runtime._prediction_evidence[evidence_id] = {
            "evidence_id": evidence_id,
            "slot_id": "B",
            "camera_role": "outside",
            "local_track_id": 1,
            "boundary": "end",
            "endpoint": "source",
            "direction": "entry",
            "evidence_timestamp_ms": 1000.0,
            "decision_timestamp_ms": 2000.0,
            "evidence_frame_index": 30,
            "decision_frame_index": 60,
            "crossing_probability": probability,
        }
        runtime._remember_events(
            (
                SettledEvent(
                    stream_id=runtime.run_id,
                    direction="entry",
                    emitted_at_ms=5000.0,
                    evidence_ids=(evidence_id,),
                    evidence_timestamps_ms=(1000.0,),
                    settlement="single",
                ),
            )
        )

    snapshot = runtime.snapshot()
    assert snapshot["event_history_total"] == 1
    assert snapshot["suppressed_unpaired_outside_end_total"] == 1
    assert snapshot["events"][0]["confidence"] == pytest.approx(0.70)


def test_live_pilot_uses_checkpoint_bound_start_horizon_and_rejects_mismatch(
    tmp_path: Path,
) -> None:
    path = _checkpoint(
        tmp_path / "bound-horizon.pt",
        crossing=True,
        start_observe_seconds=1.25,
    )

    runtime = PassagePilotRuntime(model_path=path, run_id="engine-a")

    assert runtime.start_observe_seconds == 1.25
    with pytest.raises(ValueError, match="checkpoint-bound"):
        PassagePilotRuntime(
            model_path=path,
            run_id="engine-b",
            start_observe_seconds=1.0,
        )


def test_live_pilot_routes_only_inside_start_to_specialist(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_routed_checkpoint(tmp_path / "routed.pt"),
        run_id="engine-routed",
        start_observe_seconds=0.1,
    )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_index=0,
        frame_size=(1920, 1080),
        person_tracks=(),
        tracker_lifecycle=_lifecycle(),
    )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=100.0,
        frame_index=1,
        frame_size=(1920, 1080),
        person_tracks=(_track(7),),
        tracker_lifecycle=_lifecycle(7),
    )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=200.0,
        frame_index=2,
        frame_size=(1920, 1080),
        person_tracks=(_track(7, 110),),
        tracker_lifecycle=_lifecycle(7),
    )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=300.0,
        frame_index=3,
        frame_size=(1920, 1080),
        person_tracks=(),
        tracker_lifecycle=_lifecycle(),
    )

    snapshot = runtime.snapshot()
    assert [row["prediction"] for row in snapshot["recent_decisions"]] == [1, 0]


def test_live_pilot_classifies_start_and_real_tracker_retirement(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(tmp_path / "crossing.pt", crossing=True),
        run_id="engine-a",
    )
    # Empty first frame establishes the engine-start censor boundary. Track 7
    # appears later, so its birth is a real observable lifecycle start.
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_index=0,
        frame_size=(1920, 1080),
        person_tracks=(),
        tracker_lifecycle=_lifecycle(),
    )
    for index in range(1, 13):
        timestamp_ms = index * 100.0
        runtime.observe_stream(
            slot_id="A",
            camera_role="inside",
            timestamp_ms=timestamp_ms,
            frame_index=index,
            frame_size=(1920, 1080),
            person_tracks=(_track(7, 100 + index),),
            tracker_lifecycle=_lifecycle(7),
        )
    # Lost is still live Passage state: no end decision yet.
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=1300.0,
        frame_index=13,
        frame_size=(1920, 1080),
        person_tracks=(),
        tracker_lifecycle={"active_track_ids": [], "lost_track_ids": [7]},
    )
    before_retirement = runtime.snapshot()
    assert before_retirement["decision_history_total"] == 1
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=2800.0,
        frame_index=28,
        frame_size=(1920, 1080),
        person_tracks=(),
        tracker_lifecycle=_lifecycle(),
    )
    after_retirement = runtime.snapshot()
    assert after_retirement["decision_history_total"] == 2
    assert after_retirement["retirement_total"] == 1
    assert [row["boundary"] for row in after_retirement["recent_decisions"]] == [
        "start",
        "end",
    ]


def test_live_pilot_can_classify_short_start_at_retirement(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(
            tmp_path / "retirement-start.pt",
            crossing=False,
            start_observe_seconds=1.0,
            start_on_retirement_fallback=True,
        ),
        run_id="engine-retirement-start",
    )
    runtime.observe_stream(
        slot_id="B",
        camera_role="outside",
        timestamp_ms=0.0,
        frame_index=0,
        frame_size=(1920, 1080),
        person_tracks=(),
        tracker_lifecycle=_lifecycle(),
    )
    for frame_index, timestamp_ms in ((1, 100.0), (2, 200.0)):
        runtime.observe_stream(
            slot_id="B",
            camera_role="outside",
            timestamp_ms=timestamp_ms,
            frame_index=frame_index,
            frame_size=(1920, 1080),
            person_tracks=(_track(7, 100 + frame_index),),
            tracker_lifecycle=_lifecycle(7),
        )
    runtime.observe_stream(
        slot_id="B",
        camera_role="outside",
        timestamp_ms=500.0,
        frame_index=5,
        frame_size=(1920, 1080),
        person_tracks=(),
        tracker_lifecycle=_lifecycle(),
    )

    snapshot = runtime.snapshot()
    assert snapshot["decision_history_total"] == 2
    assert [row["boundary"] for row in snapshot["recent_decisions"]] == [
        "start",
        "end",
    ]
    assert snapshot["recent_decisions"][0]["decision_timestamp_ms"] == 500.0
    assert snapshot["retirement_start_fallback_total"] == 1
    assert snapshot["policy"]["start_on_retirement_fallback"] is True


def test_live_pilot_can_use_short_horizon_retirement_start_specialist(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(
            tmp_path / "primary.pt",
            crossing=False,
            start_observe_seconds=1.0,
        ),
        retirement_start_model_path=_checkpoint(
            tmp_path / "retirement-start-specialist.pt",
            crossing=True,
            start_observe_seconds=0.25,
        ),
        run_id="engine-retirement-start-specialist",
    )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_index=0,
        frame_size=(1920, 1080),
        person_tracks=(),
        tracker_lifecycle=_lifecycle(),
    )
    for frame_index, timestamp_ms in ((1, 100.0), (2, 200.0), (3, 300.0), (4, 400.0)):
        runtime.observe_stream(
            slot_id="A",
            camera_role="inside",
            timestamp_ms=timestamp_ms,
            frame_index=frame_index,
            frame_size=(1920, 1080),
            person_tracks=(_track(7, 100 + frame_index),),
            tracker_lifecycle=_lifecycle(7),
        )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=500.0,
        frame_index=5,
        frame_size=(1920, 1080),
        person_tracks=(),
        tracker_lifecycle=_lifecycle(),
    )
    runtime.advance(4_000.0)

    snapshot = runtime.snapshot()
    assert snapshot["retirement_start_fallback_total"] == 0
    assert snapshot["retirement_start_specialist_total"] == 1
    assert snapshot["retirement_start_specialist_positive_total"] == 1
    assert [row["boundary"] for row in snapshot["recent_decisions"]] == ["start", "end"]
    assert [row["prediction"] for row in snapshot["recent_decisions"]] == [1, 0]
    assert len(snapshot["events"]) == 1
    assert snapshot["events"][0]["direction"] == "entry"


def test_retirement_residual_runtime_binds_winning_policy(tmp_path: Path) -> None:
    runtime = PassageRetirementResidualRuntime(
        parent_model_path=_checkpoint(
            tmp_path / "parent.pt",
            crossing=False,
            start_observe_seconds=1.0,
        ),
        retirement_start_model_path=_checkpoint(
            tmp_path / "short.pt",
            crossing=True,
            start_observe_seconds=0.25,
        ),
        run_id="retirement-residual-test",
    )

    snapshot = runtime.snapshot()
    assert snapshot["mode"] == "retirement_residual"
    assert snapshot["candidate_id"].startswith("retirement-residual-")
    assert snapshot["parent_model_sha256"] == snapshot["model_sha256"]
    assert len(snapshot["retirement_start_model_sha256"]) == 64
    assert snapshot["retirement_residual_policy"] == {
        "version": "retirement-residual-v1",
        "collapse_balanced_ambiguity": True,
        "suppress_unpaired_outside_start": True,
        "unpaired_outside_end_min_confidence": 0.85,
        "retirement_start_observe_seconds": 0.25,
    }
    assert snapshot["policy"]["collapse_balanced_ambiguity"] is True
    assert snapshot["policy"]["suppress_unpaired_outside_start"] is True
    assert snapshot["policy"]["unpaired_outside_end_min_confidence"] == pytest.approx(0.85)


def _retirement_residual_runtime(tmp_path: Path) -> PassageRetirementResidualRuntime:
    return PassageRetirementResidualRuntime(
        parent_model_path=_checkpoint(
            tmp_path / "parent.pt",
            crossing=False,
            start_observe_seconds=1.0,
        ),
        retirement_start_model_path=_checkpoint(
            tmp_path / "short.pt",
            crossing=False,
            start_observe_seconds=0.25,
        ),
        run_id="retirement-residual-test",
    )


def test_scene_residual_releases_only_after_zero_event_lifecycle_closes(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._tracks[("A", 1)] = object()  # type: ignore[assignment]

    runtime._update_scene_lifecycle(100.0)
    assert not runtime.snapshot()["events"]
    runtime._scene_pending_events.append(_scene_pair())
    runtime._update_scene_lifecycle(180.0)

    runtime._tracks.clear()
    runtime._update_scene_lifecycle(250.0)
    events = runtime.snapshot()["events"]
    assert len(events) == 1
    assert events[0]["reason"] == "scene_boundary_pair_residual"
    assert events[0]["timestamp_ms"] == pytest.approx(150.0)
    assert events[0]["emitted_at_ms"] == pytest.approx(250.0)


def test_scene_residual_suppresses_episode_owned_by_primary_event(tmp_path: Path) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._tracks[("A", 1)] = object()  # type: ignore[assignment]

    runtime._primary_event_total = 1
    runtime._update_scene_lifecycle(100.0)
    runtime._scene_pending_events.append(_scene_pair())
    runtime._update_scene_lifecycle(180.0)
    runtime._tracks.clear()
    runtime._update_scene_lifecycle(250.0)

    assert not runtime.snapshot()["events"]
    assert runtime._scene_primary_owned_suppressed_count == 1
    assert not fake_scene.evidence


def test_scene_residual_can_match_pair_that_arrives_after_lifecycle_close(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._tracks[("A", 1)] = object()  # type: ignore[assignment]
    runtime._update_scene_lifecycle(100.0)
    runtime._tracks.clear()
    runtime._update_scene_lifecycle(200.0)

    runtime._scene_pending_events.append(_scene_pair(emitted_at_ms=260.0))
    runtime._update_scene_lifecycle(300.0)

    events = runtime.snapshot()["events"]
    assert len(events) == 1
    assert events[0]["emitted_at_ms"] == pytest.approx(260.0)
    assert not fake_scene.evidence


def _prime_partial_cardinality_episode(
    runtime: PassageRetirementResidualRuntime,
    fake_scene: _FakeSceneBoundary,
) -> None:
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._tracks[("A", 1)] = object()  # type: ignore[assignment]
    runtime._update_scene_lifecycle(100.0)
    runtime._primary_event_total = 1
    runtime._primary_direction_totals["exit"] = 1
    runtime._event_count = 1
    runtime._events.append(
        {
            "event_id": "primary-exit",
            "direction": "exit",
            "timestamp_ms": 160.0,
            "settlement": "paired",
        }
    )
    runtime._scene_pending_events.append(_scene_pair())
    fake_scene.pending_count = 1
    runtime._tracks.clear()
    runtime._update_scene_lifecycle(250.0)


def test_scene_cardinality_vetoes_zero_event_scene_rescue_on_confident_zero(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(fake_scene, counts=(0, 0), confidence=(0.99, 0.99))
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._tracks[("A", 1)] = object()  # type: ignore[assignment]
    runtime._update_scene_lifecycle(100.0)
    runtime._scene_pending_events.append(_scene_pair())
    runtime._tracks.clear()

    runtime._update_scene_lifecycle(250.0)

    assert not runtime.snapshot()["events"]
    assert runtime._scene_cardinality_zero_veto_count == 1
    assert not fake_scene.evidence


def test_scene_cardinality_settles_single_while_background_track_persists(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(fake_scene, counts=(1, 0), confidence=(0.99, 0.99))
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._tracks[("A", 99)] = object()  # type: ignore[assignment]
    runtime._update_scene_lifecycle(0.0)
    runtime._remember_event_payload(
        _primary_payload(direction="entry", timestamp_ms=1_000.0)
    )

    runtime._update_scene_lifecycle(4_000.0)

    events = runtime.snapshot()["events"]
    assert len(events) == 1
    assert events[0]["direction"] == "entry"
    assert events[0]["emitted_at_ms"] == pytest.approx(4_000.0)
    assert not runtime._primary_pending_single_events
    assert runtime._scene_lifecycle_start_ms is None


def test_scene_cardinality_preserves_zero_event_scene_rescue_without_confident_zero(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(fake_scene, counts=(0, 0), confidence=(0.89, 0.99))
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._tracks[("A", 1)] = object()  # type: ignore[assignment]
    runtime._update_scene_lifecycle(100.0)
    runtime._scene_pending_events.append(_scene_pair())
    runtime._tracks.clear()

    runtime._update_scene_lifecycle(250.0)

    events = runtime.snapshot()["events"]
    assert len(events) == 1
    assert events[0]["direction"] == "entry"
    assert runtime._scene_cardinality_zero_veto_count == 0


def test_scene_cardinality_repairs_one_missing_direction_after_episode_settles(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(fake_scene, counts=(1, 1), confidence=(0.99, 0.99))
    _prime_partial_cardinality_episode(runtime, fake_scene)

    assert [event["reason"] for event in runtime.snapshot()["events"] if "reason" in event] == []
    fake_scene.pending_count = 0
    runtime._update_scene_lifecycle(251.0)

    events = runtime.snapshot()["events"]
    assert len(events) == 2
    assert events[-1]["direction"] == "entry"
    assert events[-1]["reason"] == "scene_cardinality_pair_residual"
    assert events[-1]["anonymous_cardinality"]["counts"] == [1, 1]
    assert runtime._scene_cardinality_rescue_count == 1


def test_scene_cardinality_count_deficit_can_override_normal_duplicate_guard(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(fake_scene, counts=(2, 0), confidence=(0.99, 0.99))
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._tracks[("A", 1)] = object()  # type: ignore[assignment]
    runtime._update_scene_lifecycle(100.0)
    runtime._primary_event_total = 1
    runtime._primary_direction_totals["entry"] = 1
    runtime._event_count = 1
    runtime._events.append(
        {
            "event_id": "primary-entry",
            "direction": "entry",
            "timestamp_ms": 150.0,
            "settlement": "paired",
        }
    )
    runtime._scene_pending_events.append(_scene_pair(emitted_at_ms=180.0))
    fake_scene.pending_count = 1
    runtime._tracks.clear()
    runtime._update_scene_lifecycle(250.0)

    fake_scene.pending_count = 0
    runtime._update_scene_lifecycle(251.0)

    events = runtime.snapshot()["events"]
    assert len(events) == 2
    assert events[-1]["direction"] == "entry"
    assert events[-1]["reason"] == "scene_cardinality_pair_residual"
    assert runtime._scene_cardinality_duplicate_override_count == 1
    assert runtime._scene_duplicate_suppressed_count == 0


def test_scene_cardinality_rejects_low_confidence_deficit(tmp_path: Path) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(fake_scene, counts=(1, 1), confidence=(0.89, 0.99))
    _prime_partial_cardinality_episode(runtime, fake_scene)

    fake_scene.pending_count = 0
    runtime._update_scene_lifecycle(251.0)

    assert len(runtime.snapshot()["events"]) == 1
    assert runtime._scene_cardinality_rescue_count == 0
    assert runtime._scene_cardinality_low_confidence_count == 1
    assert not fake_scene.evidence


def test_scene_cardinality_rejects_multiple_scene_candidates(tmp_path: Path) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(fake_scene, counts=(1, 1), confidence=(0.99, 0.99))
    _prime_partial_cardinality_episode(runtime, fake_scene)
    runtime._scene_pending_events.append(_scene_pair(emitted_at_ms=175.0))

    fake_scene.pending_count = 0
    runtime._update_scene_lifecycle(251.0)

    assert len(runtime.snapshot()["events"]) == 1
    assert runtime._scene_cardinality_rescue_count == 0
    assert runtime._scene_cardinality_ambiguous_candidate_count == 1
    assert not fake_scene.evidence


def test_scene_total_cardinality_grants_budget_but_scene_pair_owns_direction(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_total_cardinality(fake_scene, total_count=2, confidence=0.99)
    _prime_partial_cardinality_episode(runtime, fake_scene)

    fake_scene.pending_count = 0
    runtime._update_scene_lifecycle(251.0)

    events = runtime.snapshot()["events"]
    assert len(events) == 2
    assert events[-1]["direction"] == "entry"
    assert events[-1]["anonymous_cardinality"] == {
        "mode": "total",
        "total": 2,
        "confidence": 0.99,
    }


def test_scene_total_cardinality_rejects_ambiguous_scene_direction(tmp_path: Path) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_total_cardinality(fake_scene, total_count=2, confidence=0.99)
    _prime_partial_cardinality_episode(runtime, fake_scene)
    second = _scene_pair(emitted_at_ms=175.0)
    fake_scene.evidence["scene-source-2"] = dict(fake_scene.evidence["scene-source"])
    fake_scene.evidence["scene-arrival-2"] = dict(fake_scene.evidence["scene-arrival"])
    runtime._scene_pending_events.append(
        SettledEvent(
            stream_id=second.stream_id,
            direction="exit",
            emitted_at_ms=second.emitted_at_ms,
            evidence_ids=("scene-source-2", "scene-arrival-2"),
            evidence_timestamps_ms=second.evidence_timestamps_ms,
            settlement="paired",
        )
    )

    fake_scene.pending_count = 0
    runtime._update_scene_lifecycle(251.0)

    assert len(runtime.snapshot()["events"]) == 1
    assert runtime._scene_cardinality_ambiguous_candidate_count == 1


def test_scene_total_cardinality_caps_pending_singles_by_total_budget(tmp_path: Path) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_total_cardinality(fake_scene, total_count=1, confidence=0.99)
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._remember_event_payload(_primary_payload(direction="entry", confidence=0.80))
    runtime._remember_event_payload(
        _primary_payload(direction="exit", confidence=0.95, timestamp_ms=175.0)
    )

    runtime._release_pending_singles(
        start_ms=100.0,
        close_ms=250.0,
        base_counts=(0, 0),
        cardinality_counts=None,
        cardinality_confidence=None,
        cardinality_total=1,
        cardinality_total_confidence=0.99,
    )

    events = runtime.snapshot()["events"]
    assert len(events) == 1
    assert events[0]["direction"] == "exit"
    assert runtime._cardinality_single_release_count == 1
    assert runtime._cardinality_single_veto_count == 1


def test_scene_hybrid_cardinality_uses_total_only_as_rescue_fallback(tmp_path: Path) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_hybrid_cardinality(fake_scene)
    _prime_partial_cardinality_episode(runtime, fake_scene)

    fake_scene.pending_count = 0
    runtime._update_scene_lifecycle(251.0)

    events = runtime.snapshot()["events"]
    assert len(events) == 2
    assert events[-1]["direction"] == "entry"
    assert events[-1]["anonymous_cardinality"]["mode"] == "hybrid"
    assert events[-1]["anonymous_cardinality"]["total"] == 2


def test_scene_hybrid_total_permission_uses_directional_argmax_to_disambiguate(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_hybrid_cardinality(
        fake_scene,
        counts=(1, 1),
        directional_confidence=(0.80, 0.99),
        total_count=2,
        total_confidence=0.99,
    )
    _prime_partial_cardinality_episode(runtime, fake_scene)
    fake_scene.evidence.update(
        {
            "scene-source-exit": {
                "endpoint": "source",
                "crossing_probability": 0.9,
                "evidence_timestamp_ms": 125.0,
            },
            "scene-arrival-exit": {
                "endpoint": "destination",
                "crossing_probability": 0.8,
                "evidence_timestamp_ms": 185.0,
            },
        }
    )
    runtime._scene_pending_events.append(
        SettledEvent(
            stream_id="retirement-residual-test",
            direction="exit",
            emitted_at_ms=155.0,
            evidence_ids=("scene-source-exit", "scene-arrival-exit"),
            evidence_timestamps_ms=(125.0, 185.0),
            settlement="paired",
        )
    )

    fake_scene.pending_count = 0
    runtime._update_scene_lifecycle(251.0)

    events = runtime.snapshot()["events"]
    assert len(events) == 2
    assert events[-1]["direction"] == "entry"
    assert runtime._scene_cardinality_rescue_count == 1
    assert runtime._scene_cardinality_ambiguous_candidate_count == 0


def test_scene_hybrid_total_fallback_applies_duplicate_guard_before_ambiguity(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_hybrid_cardinality(
        fake_scene,
        counts=(0, 1),
        directional_confidence=(0.08, 0.08),
        total_count=2,
        total_confidence=0.99,
    )
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._tracks[("A", 1)] = object()  # type: ignore[assignment]
    runtime._update_scene_lifecycle(100.0)
    runtime._primary_event_total = 1
    runtime._primary_direction_totals["exit"] = 1
    runtime._event_count = 1
    runtime._events.append(
        {
            "event_id": "primary-exit",
            "direction": "exit",
            "timestamp_ms": 150.0,
            "settlement": "paired",
        }
    )
    runtime._scene_pending_events.append(_scene_pair(emitted_at_ms=180.0))
    fake_scene.evidence.update(
        {
            "scene-source-exit": {
                "endpoint": "source",
                "crossing_probability": 0.9,
                "evidence_timestamp_ms": 125.0,
            },
            "scene-arrival-exit": {
                "endpoint": "destination",
                "crossing_probability": 0.8,
                "evidence_timestamp_ms": 185.0,
            },
        }
    )
    runtime._scene_pending_events.append(
        SettledEvent(
            stream_id="retirement-residual-test",
            direction="exit",
            emitted_at_ms=185.0,
            evidence_ids=("scene-source-exit", "scene-arrival-exit"),
            evidence_timestamps_ms=(125.0, 185.0),
            settlement="paired",
        )
    )
    fake_scene.pending_count = 1
    runtime._tracks.clear()
    runtime._update_scene_lifecycle(250.0)

    fake_scene.pending_count = 0
    runtime._update_scene_lifecycle(251.0)

    events = runtime.snapshot()["events"]
    assert len(events) == 2
    assert events[-1]["direction"] == "entry"
    assert runtime._scene_cardinality_rescue_count == 1
    assert runtime._scene_cardinality_ambiguous_candidate_count == 0


def test_scene_hybrid_cardinality_keeps_directional_single_cap(tmp_path: Path) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_hybrid_cardinality(
        fake_scene,
        counts=(1, 0),
        directional_confidence=(0.99, 0.99),
        total_count=2,
        total_confidence=0.99,
    )
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._remember_event_payload(_primary_payload(direction="entry", confidence=0.95))

    runtime._release_pending_singles(
        start_ms=100.0,
        close_ms=250.0,
        base_counts=(1, 0),
        cardinality_counts=(1, 0),
        cardinality_confidence=(0.99, 0.99),
        cardinality_total=2,
        cardinality_total_confidence=0.99,
    )

    assert not runtime.snapshot()["events"]
    assert runtime._cardinality_single_veto_count == 1


def test_scene_hybrid_cardinality_total_budget_caps_directionally_permitted_singles(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_hybrid_cardinality(
        fake_scene,
        counts=(1, 1),
        directional_confidence=(0.80, 0.99),
        total_count=2,
        total_confidence=0.99,
    )
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._remember_event_payload(
        _primary_payload(direction="entry", confidence=0.99, timestamp_ms=150.0)
    )
    runtime._remember_event_payload(
        _primary_payload(direction="entry", confidence=0.95, timestamp_ms=175.0)
    )

    runtime._release_pending_singles(
        start_ms=100.0,
        close_ms=250.0,
        base_counts=(0, 1),
        cardinality_counts=(1, 1),
        cardinality_confidence=(0.80, 0.99),
        cardinality_total=2,
        cardinality_total_confidence=0.99,
    )

    events = runtime.snapshot()["events"]
    assert len(events) == 1
    assert events[0]["direction"] == "entry"
    assert events[0]["confidence"] == pytest.approx(0.99)
    assert runtime._cardinality_single_release_count == 1
    assert runtime._cardinality_single_veto_count == 1


def test_scene_hybrid_total_fallback_cannot_override_duplicate_guard(tmp_path: Path) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_hybrid_cardinality(
        fake_scene,
        counts=(1, 0),
        directional_confidence=(0.99, 0.99),
        total_count=2,
        total_confidence=0.99,
    )
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    runtime._tracks[("A", 1)] = object()  # type: ignore[assignment]
    runtime._update_scene_lifecycle(100.0)
    runtime._primary_event_total = 1
    runtime._primary_direction_totals["entry"] = 1
    runtime._event_count = 1
    runtime._events.append(
        {
            "event_id": "primary-entry",
            "direction": "entry",
            "timestamp_ms": 150.0,
            "settlement": "paired",
        }
    )
    runtime._scene_pending_events.append(_scene_pair(emitted_at_ms=180.0))
    fake_scene.pending_count = 1
    runtime._tracks.clear()
    runtime._update_scene_lifecycle(250.0)

    fake_scene.pending_count = 0
    runtime._update_scene_lifecycle(251.0)

    assert len(runtime.snapshot()["events"]) == 1
    assert runtime._scene_duplicate_suppressed_count == 1
    assert runtime._scene_cardinality_duplicate_override_count == 0


def test_scene_cardinality_caps_deferred_single_to_predicted_count(tmp_path: Path) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(fake_scene)
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]

    runtime._remember_event_payload(_primary_payload())
    assert not runtime.snapshot()["events"]
    assert len(runtime._primary_pending_single_events) == 1

    runtime._release_pending_singles(
        start_ms=100.0,
        close_ms=250.0,
        base_counts=(1, 0),
        cardinality_counts=(1, 0),
        cardinality_confidence=(0.99, 0.99),
    )

    assert not runtime.snapshot()["events"]
    assert runtime._cardinality_single_veto_count == 1
    assert runtime._cardinality_single_release_count == 0


def test_scene_cardinality_releases_single_when_count_has_room(tmp_path: Path) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(fake_scene)
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]

    runtime._remember_event_payload(_primary_payload())
    runtime._release_pending_singles(
        start_ms=100.0,
        close_ms=250.0,
        base_counts=(1, 0),
        cardinality_counts=(2, 0),
        cardinality_confidence=(0.99, 0.99),
    )

    events = runtime.snapshot()["events"]
    assert len(events) == 1
    assert events[0]["direction"] == "entry"
    assert events[0]["emitted_at_ms"] == pytest.approx(3_150.0)
    assert runtime._primary_event_total == 1
    assert runtime._primary_direction_totals["entry"] == 1
    assert runtime._cardinality_single_veto_count == 0
    assert runtime._cardinality_single_release_count == 1


def test_scene_cardinality_v2_overflow_does_not_cap_three_pending_singles(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(
        fake_scene,
        counts=(2, 0),
        confidence=(0.99, 0.99),
        overflow_class=2,
    )
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    for timestamp_ms in (150.0, 160.0, 170.0):
        runtime._remember_event_payload(
            _primary_payload(direction="entry", timestamp_ms=timestamp_ms)
        )

    runtime._release_pending_singles(
        start_ms=100.0,
        close_ms=250.0,
        base_counts=(0, 0),
        cardinality_counts=(2, 0),
        cardinality_confidence=(0.99, 0.99),
    )

    assert len(runtime.snapshot()["events"]) == 3
    assert runtime._cardinality_single_release_count == 3
    assert runtime._cardinality_single_veto_count == 0


def test_scene_cardinality_v1_exact_two_still_caps_pending_singles(
    tmp_path: Path,
) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(
        fake_scene,
        counts=(2, 0),
        confidence=(0.99, 0.99),
        overflow_class=None,
    )
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]
    for timestamp_ms in (150.0, 160.0, 170.0):
        runtime._remember_event_payload(
            _primary_payload(direction="entry", timestamp_ms=timestamp_ms)
        )

    runtime._release_pending_singles(
        start_ms=100.0,
        close_ms=250.0,
        base_counts=(0, 0),
        cardinality_counts=(2, 0),
        cardinality_confidence=(0.99, 0.99),
    )

    assert len(runtime.snapshot()["events"]) == 2
    assert runtime._cardinality_single_release_count == 2
    assert runtime._cardinality_single_veto_count == 1


def test_scene_cardinality_does_not_veto_single_on_low_count_confidence(tmp_path: Path) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(fake_scene)
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]

    runtime._remember_event_payload(_primary_payload())
    runtime._release_pending_singles(
        start_ms=100.0,
        close_ms=250.0,
        base_counts=(1, 0),
        cardinality_counts=(1, 0),
        cardinality_confidence=(0.89, 0.99),
    )

    assert len(runtime.snapshot()["events"]) == 1
    assert runtime._cardinality_single_veto_count == 0


def test_scene_cardinality_never_defers_paired_primary_event(tmp_path: Path) -> None:
    runtime = _retirement_residual_runtime(tmp_path)
    fake_scene = _FakeSceneBoundary()
    _enable_fake_cardinality(fake_scene)
    runtime.scene_boundary = fake_scene  # type: ignore[assignment]

    runtime._remember_event_payload(_primary_payload(settlement="paired"))

    assert len(runtime.snapshot()["events"]) == 1
    assert not runtime._primary_pending_single_events


def test_live_pilot_censors_tracks_present_on_first_engine_frame(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(tmp_path / "crossing.pt", crossing=True),
        run_id="engine-a",
    )
    for index in range(12):
        runtime.observe_stream(
            slot_id="B",
            camera_role="outside",
            timestamp_ms=index * 100.0,
            frame_index=index,
            frame_size=(1920, 1080),
            person_tracks=(_track(3, 200 + index),),
            tracker_lifecycle=_lifecycle(3),
        )
    snapshot = runtime.snapshot()
    assert snapshot["decision_history_total"] == 0
    assert snapshot["positive_decision_total"] == 0


def test_live_pilot_pairs_opposite_camera_evidence_without_identity(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(tmp_path / "crossing.pt", crossing=True),
        run_id="engine-a",
        start_observe_seconds=0.1,
    )
    for slot, role in (("A", "inside"), ("B", "outside")):
        runtime.observe_stream(
            slot_id=slot,
            camera_role=role,
            timestamp_ms=0.0,
            frame_index=0,
            frame_size=(1920, 1080),
            person_tracks=(),
            tracker_lifecycle=_lifecycle(),
        )

    # Outside arrival start predicts exit destination.
    runtime.observe_stream(
        slot_id="B",
        camera_role="outside",
        timestamp_ms=100.0,
        frame_index=1,
        frame_size=(1920, 1080),
        person_tracks=(_track(20),),
        tracker_lifecycle=_lifecycle(20),
    )
    runtime.observe_stream(
        slot_id="B",
        camera_role="outside",
        timestamp_ms=200.0,
        frame_index=2,
        frame_size=(1920, 1080),
        person_tracks=(_track(20, 110),),
        tracker_lifecycle=_lifecycle(20),
    )

    # Inside source track starts after boot and then really retires.
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=100.0,
        frame_index=1,
        frame_size=(1920, 1080),
        person_tracks=(_track(10),),
        tracker_lifecycle=_lifecycle(10),
    )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=200.0,
        frame_index=2,
        frame_size=(1920, 1080),
        person_tracks=(_track(10, 90),),
        tracker_lifecycle=_lifecycle(10),
    )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=300.0,
        frame_index=3,
        frame_size=(1920, 1080),
        person_tracks=(),
        tracker_lifecycle=_lifecycle(),
    )
    snapshot = runtime.snapshot()
    events = snapshot["events"]
    assert len(events) == 1
    event = events[0]
    assert event["direction"] == "exit"
    assert event["settlement"] == "paired"
    assert event["identity_label"] is None
    assert event["source"]["slot_id"] == "A"
    assert event["arrival"]["slot_id"] == "B"
    assert event["source"]["local_track_id"] == 10
    assert event["arrival"]["local_track_id"] == 20


def test_non_crossing_checkpoint_never_submits_boundary_evidence(tmp_path: Path) -> None:
    runtime = PassagePilotRuntime(
        model_path=_checkpoint(tmp_path / "negative.pt", crossing=False),
        run_id="engine-a",
        start_observe_seconds=0.1,
    )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=0.0,
        frame_index=0,
        frame_size=(1920, 1080),
        person_tracks=(),
        tracker_lifecycle=_lifecycle(),
    )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=100.0,
        frame_index=1,
        frame_size=(1920, 1080),
        person_tracks=(_track(1),),
        tracker_lifecycle=_lifecycle(1),
    )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=200.0,
        frame_index=2,
        frame_size=(1920, 1080),
        person_tracks=(_track(1, 110),),
        tracker_lifecycle=_lifecycle(1),
    )
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=300.0,
        frame_index=3,
        frame_size=(1920, 1080),
        person_tracks=(),
        tracker_lifecycle=_lifecycle(),
    )
    runtime.advance(4000.0)
    snapshot = runtime.snapshot()
    assert snapshot["decision_history_total"] == 2
    assert snapshot["positive_decision_total"] == 0
    assert snapshot["events"] == []
