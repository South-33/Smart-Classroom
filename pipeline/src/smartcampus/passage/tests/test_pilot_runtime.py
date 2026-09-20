from __future__ import annotations

from pathlib import Path

import pytest
import torch

from smartcampus.passage.pilot_runtime import PassagePilotRuntime
from smartcampus.passage.settlement import (
    AnonymousBoundarySettler,
    BoundaryPrediction,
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
    feature_mode: str = "bbox_pose",
) -> Path:
    model = PassageTrackGRU(hidden_size=32, feature_mode=feature_mode)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.head.bias[1 if crossing else 0] = 10.0
    payload = {
            "schema_version": 2,
            "mode": "test",
            "input_dim": TRACK_STEP_DIM,
            "decision_context_dim": DECISION_CONTEXT_DIM,
            "decision_context_features": list(DECISION_CONTEXT_FEATURES),
            "decision_head": "shared_contextual_linear",
            "feature_mode": feature_mode,
            "hidden_size": model.hidden_size,
            "classes": list(PassageTrackGRU.CLASS_NAMES),
            "features": list(TRACK_STEP_FEATURES),
            "state_dict": model.state_dict(),
        }
    if start_observe_seconds is not None:
        payload["start_observe_seconds"] = float(start_observe_seconds)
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
