from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest

from pipeline.passage.settlement import (
    AnonymousBoundarySettler,
    BoundaryPrediction,
    settle_boundary_predictions,
)
from pipeline.passage.training.runtime_replay import replay_runtime_tape
from pipeline.passage.training.runtime_tape import (
    RUNTIME_OBSERVATION_KEYS,
    recorded_runtime_tape,
)


def test_anonymous_boundary_settler_polling_invariance_memory_and_causality() -> None:
    rng = np.random.default_rng(202612)
    for collapse in (False, True):
        for _ in range(100):
            preds: list[BoundaryPrediction] = []
            pred_by_id: dict[str, BoundaryPrediction] = {}
            for i in range(int(rng.integers(2, 16))):
                p = BoundaryPrediction(
                    stream_id=str(rng.choice(["door", "side"])),
                    evidence_id=f"e{i:02d}",
                    camera_role=str(rng.choice(["inside", "outside"])),
                    local_track_id=i,
                    boundary=str(rng.choice(["start", "end"])),
                    evidence_timestamp_ms=float(rng.integers(0, 20) * 100),
                    decision_timestamp_ms=float(rng.integers(0, 20) * 100),
                )
                preds.append(p)
                pred_by_id[p.evidence_id] = p
            preds.sort(key=lambda item: (item.decision_timestamp_ms, item.evidence_id))

            def run(poll):
                settler = AnonymousBoundarySettler(settle_ms=500.0, collapse_balanced_ambiguity=collapse)
                output = []
                for prediction in preds:
                    if poll:
                        output.extend(settler.advance(prediction.decision_timestamp_ms))
                    output.extend(settler.observe(prediction))
                if poll:
                    output.extend(settler.advance(50_000.0))
                output.extend(settler.finish())
                assert not settler._ambiguous_evidence_ids
                return sorted(output, key=lambda e: (e.emitted_at_ms, e.stream_id, e.direction, e.evidence_ids))

            events = run(poll=False)
            assert events == run(poll=True)
            if not collapse:
                assert tuple(events) == settle_boundary_predictions(preds, settle_ms=500.0)

            accounted: set[str] = set()
            primary_seen: list[str] = []
            for ev in events:
                primary_seen.extend(ev.evidence_ids)
                accounted.update(ev.evidence_ids)
                accounted.update(ev.corroborating_evidence_ids)
                for eid in ev.evidence_ids:
                    src = pred_by_id[eid]
                    assert src.stream_id == ev.stream_id
                    assert src.direction == ev.direction
                    assert ev.emitted_at_ms >= src.decision_timestamp_ms - 1e-9
                if ev.settlement == "paired":
                    assert len(ev.evidence_ids) == 2
                    a, b = pred_by_id[ev.evidence_ids[0]], pred_by_id[ev.evidence_ids[1]]
                    assert a.endpoint != b.endpoint
                    assert abs(a.decision_timestamp_ms - b.decision_timestamp_ms) <= 500.0 + 1e-9
            assert len(primary_seen) == len(set(primary_seen))
            assert accounted == set(pred_by_id)


@pytest.mark.parametrize("invalid_time", [float("nan"), float("inf"), float("-inf")])
def test_settlement_rejects_non_finite_clocks_without_stranding_evidence(invalid_time: float) -> None:
    with pytest.raises(ValueError, match="duration must be finite"):
        AnonymousBoundarySettler(settle_ms=invalid_time)
    settler = AnonymousBoundarySettler(settle_ms=500.0)
    with pytest.raises(ValueError, match="deadline must be finite"):
        settler.observe(BoundaryPrediction("door", "bad", "outside", 4, "end", 900.0, invalid_time))
    settler.observe(BoundaryPrediction("door", "good", "outside", 5, "end", 1_000.0, 1_000.0))
    assert [event.evidence_ids for event in settler.finish()] == [("good",)]


def _make_sample(
    sample_index: int,
    frame_index: int,
    timestamp_ms: float,
    *,
    run_id: str,
    track_id: int | None,
    active: list[int],
    lost: list[int] | None = None,
) -> dict[str, object]:
    tracks = []
    if track_id is not None:
        tracks.append(
            {
                "track_id": track_id,
                "bbox": [100, 120, 220, 420],
                "confidence": 0.9,
                "timestamp_ms": timestamp_ms,
                "frame_index": frame_index,
                "label": "Alice",
                "is_known": True,
                "embedding": [0.1, 0.2],
            }
        )
    return {
        "sample_index": sample_index,
        "recorded_at_monotonic_ns": int(timestamp_ms * 1_000_000),
        "A": {
            "frame_index": frame_index,
            "captured_at_ns": int(timestamp_ms * 1_000_000),
            "engine_run_id": run_id,
            "tracker_lifecycle": {"active_track_ids": active, "lost_track_ids": lost or []},
        },
        "tracks": {
            "A": {
                "frame_index": frame_index,
                "frame_size": [640, 480],
                "tracks": tracks,
            }
        },
    }


@pytest.mark.parametrize("prior_frame", [0, 10])
def test_recorded_runtime_tape_handles_engine_restart_frame_index_reset(prior_frame: int) -> None:
    samples = [
        _make_sample(0, prior_frame, 1_000.0, run_id="run-1", track_id=4, active=[4]),
        _make_sample(1, 0, 2_000.0, run_id="run-2", track_id=9, active=[9]),
    ]
    tape = recorded_runtime_tape(samples, camera_roles={"A": "inside"})
    assert len(tape.observations) == 2
    assert all(frozenset(obs) == RUNTIME_OBSERVATION_KEYS for obs in tape.observations)
    assert tape.censored_births == frozenset({("A", 4), ("A", 9)})
    assert {(b.local_track_id, b.kind) for b in tape.boundaries} == {
        (4, "censored"),
        (9, "censored"),
    }
    assert tape.crosses_engine_restart
    runtime = Mock()
    with pytest.raises(ValueError, match="split the tape at the engine restart"):
        replay_runtime_tape(runtime, tape)
    assert runtime.mock_calls == []


def test_recorded_runtime_tape_does_not_retire_a_lost_id_from_another_run() -> None:
    samples = [
        _make_sample(0, 10, 1_000.0, run_id="run-1", track_id=4, active=[4]),
        _make_sample(1, 11, 1_100.0, run_id="run-2", track_id=None, active=[], lost=[4]),
        _make_sample(2, 12, 1_200.0, run_id="run-2", track_id=None, active=[]),
    ]
    tape = recorded_runtime_tape(samples, camera_roles={"A": "inside"})
    assert [(b.local_track_id, b.kind) for b in tape.boundaries] == [(4, "censored")]


def test_recorded_runtime_tape_rejects_conflicting_clocks_within_same_run() -> None:
    samples = [
        _make_sample(0, 5, 1_000.0, run_id="run-1", track_id=4, active=[4]),
        _make_sample(1, 5, 1_500.0, run_id="run-1", track_id=4, active=[4]),
    ]
    with pytest.raises(ValueError, match="Conflicting source clocks"):
        recorded_runtime_tape(samples, camera_roles={"A": "inside"})


def test_recorded_runtime_tape_deduplicates_repeated_camera_frames() -> None:
    sample = _make_sample(0, 7, 1_000.0, run_id="run-1", track_id=4, active=[4])
    repeated = _make_sample(1, 7, 1_000.0, run_id="run-1", track_id=4, active=[4])
    tape = recorded_runtime_tape([sample, repeated, repeated], camera_roles={"A": "inside"})
    assert len(tape.observations) == 1
    assert len(tape.camera_samples) == 1


def test_replay_rejects_stalled_or_non_finite_clocks_before_observation() -> None:
    sample = _make_sample(0, 1, 1_000.0, run_id="run-1", track_id=4, active=[4])
    tape = recorded_runtime_tape([sample], camera_roles={"A": "inside"})
    runtime = Mock()
    with pytest.raises(ValueError, match="advance_period_ms"):
        replay_runtime_tape(runtime, tape, advance_period_ms=1e-25)
    with pytest.raises(ValueError, match="flush duration"):
        replay_runtime_tape(runtime, tape, flush_ms=float("nan"))
    assert runtime.mock_calls == []
