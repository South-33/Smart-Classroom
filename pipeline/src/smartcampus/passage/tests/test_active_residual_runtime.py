from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from smartcampus.passage.active_residual_runtime import PassageActiveResidualRuntime
from smartcampus.passage.crosscamera import (
    TRACKLET_FIELDS,
    load_active_residual_scorer,
)
from smartcampus.passage.track_sequence import (
    DECISION_CONTEXT_DIM,
    DECISION_CONTEXT_FEATURES,
    PassageTrackGRU,
    TRACK_STEP_DIM,
    TRACK_STEP_FEATURES,
)
from smartcampus.types import PersonTrack


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checkpoint(
    path: Path,
    *,
    crossing: bool,
    start_observe_seconds: float,
) -> Path:
    model = PassageTrackGRU(hidden_size=16, decision_head="shared_contextual_linear")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.head.bias[1 if crossing else 0] = 10.0
    torch.save(
        {
            "schema_version": 2,
            "mode": "test",
            "input_dim": TRACK_STEP_DIM,
            "decision_context_dim": DECISION_CONTEXT_DIM,
            "decision_context_features": list(DECISION_CONTEXT_FEATURES),
            "decision_head": "shared_contextual_linear",
            "feature_mode": "bbox_pose",
            "sequence_pooling": "last",
            "encoder_direction": "forward",
            "encoder_boundary_conditioning": "none",
            "input_normalization": "none",
            "encoded_normalization": "none",
            "hidden_size": model.hidden_size,
            "classes": list(PassageTrackGRU.CLASS_NAMES),
            "features": list(TRACK_STEP_FEATURES),
            "start_observe_seconds": float(start_observe_seconds),
            "training_provenance": {"data_origin": "synthetic_only"},
            "state_dict": model.state_dict(),
        },
        path,
    )
    return path


def _scorer(
    path: Path,
    *,
    parent: Path,
    proposer: Path,
    start_observe_seconds: float = 0.5,
    bias: float = 1.0,
    target_role: str = "outside",
) -> Path:
    source_role = "inside" if target_role == "outside" else "outside"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "scorer": {
                    "kind": "robust_scaled_linear_target_set_event_with_null",
                    "fields": list(TRACKLET_FIELDS),
                    "center": [0.0] * len(TRACKLET_FIELDS),
                    "scale": [1.0] * len(TRACKLET_FIELDS),
                    "weight": [0.0] * len(TRACKLET_FIELDS),
                    "bias": float(bias),
                },
                "metadata": {
                    "data_origin": "synthetic_only",
                    "proposal_mode": "active-residual-gate",
                    "parent_model_sha256": _sha256(parent),
                    "rolling_proposer_model_sha256": _sha256(proposer),
                    "rolling_start_observe_seconds": float(start_observe_seconds),
                    "target_role": target_role,
                    "source_role": source_role,
                    "training_scope": "test",
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def test_active_residual_scorer_rejects_role_reversed_ablation(tmp_path: Path) -> None:
    parent = _checkpoint(
        tmp_path / "parent.pt",
        crossing=False,
        start_observe_seconds=1.0,
    )
    proposer = _checkpoint(
        tmp_path / "proposer.pt",
        crossing=True,
        start_observe_seconds=0.25,
    )
    scorer = _scorer(
        tmp_path / "entry-scorer.json",
        parent=parent,
        proposer=proposer,
        start_observe_seconds=0.25,
        target_role="inside",
    )

    with pytest.raises(ValueError, match="target role does not match"):
        load_active_residual_scorer(
            scorer,
            parent_model_sha256=_sha256(parent),
            proposer_model_sha256=_sha256(proposer),
            start_observe_seconds=0.25,
        )


def _track(track_id: int, x: int) -> PersonTrack:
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


def _runtime(
    tmp_path: Path,
    *,
    parent_crossing: bool = False,
    proposer_start_observe_seconds: float = 0.5,
    require_target_last_positive: bool = False,
) -> PassageActiveResidualRuntime:
    parent = _checkpoint(
        tmp_path / "parent.pt",
        crossing=parent_crossing,
        start_observe_seconds=1.0,
    )
    proposer = _checkpoint(
        tmp_path / "proposer.pt",
        crossing=True,
        start_observe_seconds=proposer_start_observe_seconds,
    )
    scorer = _scorer(
        tmp_path / "scorer.json",
        parent=parent,
        proposer=proposer,
        start_observe_seconds=proposer_start_observe_seconds,
    )
    return PassageActiveResidualRuntime(
        parent_model_path=parent,
        proposer_model_path=proposer,
        scorer_path=scorer,
        run_id="run",
        require_target_last_positive=require_target_last_positive,
    )


def _observe_pair(
    runtime: PassageActiveResidualRuntime,
    *,
    timestamp_ms: float,
    frame_index: int,
    source_live: bool,
    target_live: bool = True,
) -> None:
    runtime.observe_stream(
        slot_id="A",
        camera_role="inside",
        timestamp_ms=timestamp_ms,
        frame_index=frame_index,
        frame_size=(1920, 1080),
        person_tracks=((_track(10, 300 - frame_index),) if source_live else ()),
        tracker_lifecycle=(_lifecycle(10) if source_live else _lifecycle()),
    )
    runtime.observe_stream(
        slot_id="B",
        camera_role="outside",
        timestamp_ms=timestamp_ms,
        frame_index=frame_index,
        frame_size=(1920, 1080),
        person_tracks=((_track(20, 100 + frame_index),) if target_live else ()),
        tracker_lifecycle=(_lifecycle(20) if target_live else _lifecycle()),
    )
    runtime.advance(timestamp_ms)


def test_active_residual_recovers_event_after_causal_source_retirement(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    _observe_pair(runtime, timestamp_ms=0.0, frame_index=0, source_live=False, target_live=False)
    for index in range(1, 10):
        _observe_pair(
            runtime,
            timestamp_ms=index * 100.0,
            frame_index=index,
            source_live=True,
        )
    _observe_pair(runtime, timestamp_ms=1_000.0, frame_index=10, source_live=False)
    for index in range(11, 37):
        _observe_pair(
            runtime,
            timestamp_ms=index * 100.0,
            frame_index=index,
            source_live=False,
        )

    before_settlement = runtime.snapshot()
    assert before_settlement["residual_counters"]["accepted_unique_source"] == 1
    assert before_settlement["events"] == []

    runtime.advance(6_600.0)
    snapshot = runtime.snapshot()
    assert len(snapshot["events"]) == 1
    assert snapshot["events"][0]["direction"] == "exit"
    assert snapshot["events"][0]["arrival"]["reason"] == "active_residual_gate"
    assert snapshot["residual_counters"]["emitted_boundary_evidence"] == 1


def test_active_residual_preserves_bidirectional_parent_events(tmp_path: Path) -> None:
    """The residual augmentation is exit-only; the inherited parent is not."""

    runtime = _runtime(tmp_path)
    parent_entry = runtime._prediction(
        slot_id="A",
        camera_role="inside",
        local_track_id=31,
        boundary="start",
        evidence_timestamp_ms=1_000.0,
        decision_timestamp_ms=1_000.0,
        evidence_frame_index=10,
        decision_frame_index=10,
        probability=0.9,
    )
    runtime._remember_events(runtime._settler.observe(parent_entry))
    runtime.advance(4_100.0)

    snapshot = runtime.snapshot()
    assert len(snapshot["events"]) == 1
    assert snapshot["events"][0]["direction"] == "entry"
    assert snapshot["residual_counters"].get("emitted_boundary_evidence", 0) == 0


def test_active_residual_uses_checkpoint_bound_early_horizon(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, proposer_start_observe_seconds=0.25)
    for index in range(4):
        _observe_pair(
            runtime,
            timestamp_ms=index * 100.0,
            frame_index=index,
            source_live=True,
        )

    snapshot = runtime.snapshot()
    assert snapshot["residual_policy"]["start_observe_seconds"] == pytest.approx(0.25)
    assert snapshot["residual_counters"]["rolling_states"] >= 1


def test_active_residual_is_suppressed_when_parent_already_owns_event(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path, parent_crossing=True)
    _observe_pair(runtime, timestamp_ms=0.0, frame_index=0, source_live=False, target_live=False)
    for index in range(1, 10):
        _observe_pair(
            runtime,
            timestamp_ms=index * 100.0,
            frame_index=index,
            source_live=True,
        )
    _observe_pair(runtime, timestamp_ms=1_000.0, frame_index=10, source_live=False)
    for index in range(11, 42):
        _observe_pair(
            runtime,
            timestamp_ms=index * 100.0,
            frame_index=index,
            source_live=False,
        )

    snapshot = runtime.snapshot()
    assert snapshot["residual_counters"].get("emitted_boundary_evidence", 0) == 0
    assert len(snapshot["events"]) == 1
    assert snapshot["events"][0]["settlement"] == "paired"


def test_active_residual_requires_source_retirement_by_final_decision(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    _observe_pair(runtime, timestamp_ms=0.0, frame_index=0, source_live=False, target_live=False)
    for index in range(1, 37):
        _observe_pair(
            runtime,
            timestamp_ms=index * 100.0,
            frame_index=index,
            source_live=True,
        )

    snapshot = runtime.snapshot()
    assert snapshot["residual_counters"]["suppressed_source_not_retired"] >= 1
    assert snapshot["residual_counters"].get("emitted_boundary_evidence", 0) == 0
    assert snapshot["events"] == []


def test_active_residual_can_require_latest_target_state_to_stay_positive(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path, require_target_last_positive=True)

    original = runtime._proposer_prediction

    def _early_positive_then_negative(state, current):  # type: ignore[no-untyped-def]
        result = original(state, current)
        if result is None:
            return None
        return (int(current.timestamp_ms < 1_500.0), result[1])

    runtime._proposer_prediction = _early_positive_then_negative  # type: ignore[method-assign]

    _observe_pair(runtime, timestamp_ms=0.0, frame_index=0, source_live=False, target_live=False)
    for index in range(1, 10):
        _observe_pair(
            runtime,
            timestamp_ms=index * 100.0,
            frame_index=index,
            source_live=True,
        )
    _observe_pair(runtime, timestamp_ms=1_000.0, frame_index=10, source_live=False)
    for index in range(11, 42):
        _observe_pair(
            runtime,
            timestamp_ms=index * 100.0,
            frame_index=index,
            source_live=False,
        )

    snapshot = runtime.snapshot()
    assert snapshot["residual_policy"]["requires_target_last_positive"] is True
    assert snapshot["residual_counters"]["suppressed_target_last_negative"] >= 1
    assert snapshot["residual_counters"].get("emitted_boundary_evidence", 0) == 0
    assert snapshot["events"] == []
