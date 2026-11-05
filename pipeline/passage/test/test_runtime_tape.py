from __future__ import annotations

import copy

from pipeline.passage.training.runtime_replay import settled_events_from_snapshot
from pipeline.passage.training.runtime_tape import (
    BoundaryPrediction,
    RUNTIME_OBSERVATION_KEYS,
    lifecycle_windows,
    recorded_runtime_tape,
    settle_boundary_predictions,
)


def test_replay_scoring_time_is_invariant_to_endpoint_identity_metadata() -> None:
    snapshot = {
        "events": [
            {
                "direction": "exit",
                "timestamp_ms": 1_050.0,
                "emitted_at_ms": 1_750.0,
                "settlement": "joint_scene",
                "evidence_ids": ["passage:test:0"],
                "source": {
                    "camera_role": "inside",
                    "evidence_timestamp_ms": 900.0,
                    "track_id": 7,
                },
                "arrival": {
                    "camera_role": "outside",
                    "evidence_timestamp_ms": 1_200.0,
                    "track_id": 12,
                },
            }
        ]
    }

    [event] = settled_events_from_snapshot(snapshot, stream_id="test")

    assert event.evidence_timestamps_ms == (1_050.0,)


def _recording_sample(sample_index: int, timestamp_ms: float) -> dict[str, object]:
    return {
        "sample_index": sample_index,
        "recorded_at_monotonic_ns": int(timestamp_ms * 1_000_000.0),
        "tracks": {
            "A": {
                "frame_index": sample_index,
                "frame_size": [1920, 1080],
                "tracks": [
                    {
                        "track_id": 4,
                        "frame_index": sample_index,
                        "timestamp_ms": timestamp_ms,
                        "bbox": [100, 120, 300, 900],
                        "confidence": 0.91,
                        "label": "Alice",
                        "is_known": True,
                        "decision_label": "Alice",
                        "appearance_identity": {"label": "Alice"},
                        "track_association": {
                            "stage": "high",
                            "cost": 0.12,
                            "margin": 0.42,
                            "reciprocal": True,
                            "ambiguous": False,
                        },
                        "pose_keypoints": [[150.0, 200.0, 0.8] for _ in range(17)],
                    }
                ],
            }
        },
    }


def _set_recorded_lifecycle(
    sample: dict[str, object],
    *,
    run_id: str,
    active: list[int],
    lost: list[int],
    timestamp_ms: float,
) -> None:
    sample["A"] = {
        "frame_index": sample["sample_index"],
        "captured_at_ns": int(timestamp_ms * 1_000_000.0),
        "engine_run_id": run_id,
        "tracker_lifecycle": {
            "active_track_ids": active,
            "lost_track_ids": lost,
        },
    }


def test_recorded_runtime_tape_requires_post_lost_absence_for_retirement() -> None:
    first = _recording_sample(0, 1_000.0)
    second = _recording_sample(1, 1_100.0)
    lost = _recording_sample(2, 1_200.0)
    retired = _recording_sample(3, 1_300.0)
    lost["tracks"]["A"]["tracks"] = []  # type: ignore[index]
    retired["tracks"]["A"]["tracks"] = []  # type: ignore[index]
    _set_recorded_lifecycle(first, run_id="run-1", active=[4], lost=[], timestamp_ms=1_000.0)
    _set_recorded_lifecycle(second, run_id="run-1", active=[4], lost=[], timestamp_ms=1_100.0)
    _set_recorded_lifecycle(lost, run_id="run-1", active=[], lost=[4], timestamp_ms=1_200.0)
    _set_recorded_lifecycle(retired, run_id="run-1", active=[], lost=[], timestamp_ms=1_300.0)

    tape = recorded_runtime_tape([first, second, lost, retired], camera_roles={"A": "inside"})

    assert [(item.kind, item.timestamp_ms) for item in tape.boundaries] == [("retired", 1_300.0)]
    windows, counters = lifecycle_windows(
        tape,
        sample_hz=10.0,
        history_seconds=5.0,
        start_observe_seconds=1.0,
        min_sequence_steps=2,
    )
    assert [window.boundary for window in windows] == ["end"]
    assert windows[0].decision_timestamp_ms == 1_300.0
    assert counters["censored_start"] == 1
    assert counters["censored_end"] == 0


def test_recorded_runtime_tape_keeps_lost_at_clip_end_censored() -> None:
    first = _recording_sample(0, 1_000.0)
    lost = _recording_sample(1, 1_100.0)
    lost["tracks"]["A"]["tracks"] = []  # type: ignore[index]
    _set_recorded_lifecycle(first, run_id="run-1", active=[4], lost=[], timestamp_ms=1_000.0)
    _set_recorded_lifecycle(lost, run_id="run-1", active=[], lost=[4], timestamp_ms=1_100.0)

    tape = recorded_runtime_tape([first, lost], camera_roles={"A": "inside"})

    assert len(tape.boundaries) == 1
    assert tape.boundaries[0].kind == "censored"


def test_recorded_runtime_tape_does_not_retire_across_engine_run_change() -> None:
    first = _recording_sample(0, 1_000.0)
    restarted = _recording_sample(1, 1_100.0)
    restarted["tracks"]["A"]["tracks"] = []  # type: ignore[index]
    _set_recorded_lifecycle(first, run_id="run-1", active=[4], lost=[], timestamp_ms=1_000.0)
    _set_recorded_lifecycle(restarted, run_id="run-2", active=[], lost=[], timestamp_ms=1_100.0)

    tape = recorded_runtime_tape([first, restarted], camera_roles={"A": "inside"})

    assert len(tape.boundaries) == 1
    assert tape.boundaries[0].kind == "censored"


def test_recorded_runtime_tape_censors_tracks_already_live_after_engine_restart() -> None:
    old = _recording_sample(0, 1_000.0)
    restarted = _recording_sample(1, 1_100.0)
    old_track = old["tracks"]["A"]["tracks"][0]  # type: ignore[index]
    restarted_track = restarted["tracks"]["A"]["tracks"][0]  # type: ignore[index]
    old_track["track_id"] = 4
    restarted_track["track_id"] = 7
    _set_recorded_lifecycle(old, run_id="run-1", active=[4], lost=[], timestamp_ms=1_000.0)
    _set_recorded_lifecycle(restarted, run_id="run-2", active=[7], lost=[], timestamp_ms=1_100.0)

    tape = recorded_runtime_tape([old, restarted], camera_roles={"A": "inside"})

    assert tape.censored_births == frozenset({("A", 4), ("A", 7)})
    assert {(item.local_track_id, item.kind) for item in tape.boundaries} == {
        (4, "censored"),
        (7, "censored"),
    }


def test_recorded_runtime_tape_fails_closed_on_local_id_reuse_across_runs() -> None:
    first = _recording_sample(0, 1_000.0)
    restarted = _recording_sample(1, 1_100.0)
    _set_recorded_lifecycle(first, run_id="run-1", active=[4], lost=[], timestamp_ms=1_000.0)
    _set_recorded_lifecycle(restarted, run_id="run-2", active=[4], lost=[], timestamp_ms=1_100.0)

    try:
        recorded_runtime_tape([first, restarted], camera_roles={"A": "inside"})
    except RuntimeError as exc:
        assert "reused one local Passage track ID across engine runs" in str(exc)
    else:
        raise AssertionError("cross-run local track ID reuse must fail closed")


def test_recorded_runtime_tape_strips_identity_and_censors_track_end() -> None:
    tape = recorded_runtime_tape(
        [_recording_sample(0, 1_000.0), _recording_sample(1, 1_100.0)],
        camera_roles={"A": "inside"},
    )

    assert len(tape.observations) == 2
    assert all(frozenset(row) == RUNTIME_OBSERVATION_KEYS for row in tape.observations)
    assert all("label" not in row and "is_known" not in row for row in tape.observations)
    assert tape.boundaries[0].kind == "censored"
    assert tape.boundaries[0].local_track_id == 4
    assert tape.censored_births == frozenset({("A", 4)})

    windows, counters = lifecycle_windows(
        tape,
        sample_hz=10.0,
        history_seconds=5.0,
        start_observe_seconds=1.0,
        min_sequence_steps=2,
    )
    assert windows == ()
    assert counters["censored_start"] == 1
    assert counters["censored_end"] == 1


def _prediction(
    evidence_id: str,
    *,
    camera_role: str,
    boundary: str,
    timestamp_ms: float,
) -> BoundaryPrediction:
    return BoundaryPrediction(
        stream_id="world",
        evidence_id=evidence_id,
        camera_role=camera_role,
        local_track_id=int(evidence_id[-1]),
        boundary=boundary,  # type: ignore[arg-type]
        evidence_timestamp_ms=timestamp_ms,
        decision_timestamp_ms=timestamp_ms,
    )


def test_runtime_settlement_pairs_only_unique_anonymous_complements() -> None:
    events = settle_boundary_predictions(
        [
            _prediction("source1", camera_role="outside", boundary="end", timestamp_ms=900.0),
            _prediction("dest2", camera_role="inside", boundary="start", timestamp_ms=1_100.0),
        ],
        settle_ms=500.0,
    )

    assert len(events) == 1
    assert events[0].direction == "entry"
    assert events[0].settlement == "paired"
    assert events[0].emitted_at_ms == 1_100.0
    assert events[0].evidence_timestamps_ms == (900.0, 1_100.0)


def test_runtime_settlement_does_not_secretly_pair_ambiguous_crowd() -> None:
    events = settle_boundary_predictions(
        [
            _prediction("source1", camera_role="outside", boundary="end", timestamp_ms=900.0),
            _prediction("source2", camera_role="outside", boundary="end", timestamp_ms=950.0),
            _prediction("dest3", camera_role="inside", boundary="start", timestamp_ms=1_000.0),
            _prediction("dest4", camera_role="inside", boundary="start", timestamp_ms=1_050.0),
        ],
        settle_ms=500.0,
    )

    assert len(events) == 4
    assert all(event.settlement == "ambiguous_single" for event in events)
    assert all(len(event.evidence_ids) == 1 for event in events)


def test_identity_changes_gap_fragment_and_intermittent_pose_do_not_change_passage() -> None:
    first = _recording_sample(0, 1_000.0)
    gap = {
        "sample_index": 1,
        "recorded_at_monotonic_ns": 1_100_000_000,
        "tracks": {"A": {"frame_index": 1, "frame_size": [1920, 1080], "tracks": []}},
    }
    anonymous_fragment = _recording_sample(2, 1_250.0)
    verified_again = _recording_sample(3, 1_350.0)
    for sample in (anonymous_fragment, verified_again):
        track = sample["tracks"]["A"]["tracks"][0]  # type: ignore[index]
        track["track_id"] = 7
    anonymous_track = anonymous_fragment["tracks"]["A"]["tracks"][0]  # type: ignore[index]
    anonymous_track["label"] = "Unknown"
    anonymous_track["is_known"] = False
    anonymous_track["decision_label"] = None
    anonymous_track["appearance_identity"] = None
    anonymous_track["pose_keypoints"] = [[0.0, 0.0, 0.0] for _ in range(17)]

    identity_variant = [first, gap, anonymous_fragment, verified_again]
    redacted_variant = copy.deepcopy(identity_variant)
    for sample in redacted_variant:
        tracks = sample.get("tracks", {}).get("A", {}).get("tracks", [])  # type: ignore[union-attr]
        for track in tracks:
            track["label"] = "different-name"
            track["is_known"] = not bool(track.get("is_known"))
            track["decision_label"] = "different-name"
            track["appearance_identity"] = {"label": "different-name"}

    first_tape = recorded_runtime_tape(identity_variant, camera_roles={"A": "inside"})
    second_tape = recorded_runtime_tape(redacted_variant, camera_roles={"A": "inside"})

    assert first_tape == second_tape
    assert {row["local_track_id"] for row in first_tape.observations} == {4, 7}
    assert any(
        all(float(point[2]) == 0.0 for point in row["pose_keypoints"])
        for row in first_tape.observations
        if row["local_track_id"] == 7
    )
    windows, counters = lifecycle_windows(
        first_tape,
        sample_hz=10.0,
        history_seconds=5.0,
        start_observe_seconds=0.1,
        min_sequence_steps=2,
    )
    assert [window.local_track_id for window in windows] == [7]
    assert counters["censored_start"] == 1
    assert counters["censored_end"] == 2
