from __future__ import annotations

from pathlib import Path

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
