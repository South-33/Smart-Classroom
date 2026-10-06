from __future__ import annotations


from pipeline.passage.training.installed_replay import (
    REPLAY_DETECTOR_SHAPE,
    _camera_sample,
    _event_lifecycle_diagnostics,
    _master_seconds_to_role_seconds,
    _role_seconds_to_master_seconds,
    _recording_session_media,
    _source_only_contract,
    _timing_report,
)
from pipeline.production.detection.prepare import prepare_detector_frame_for_shape
from pipeline.passage.training.runtime_tape import lifecycle_windows, recorded_runtime_tape
from pipeline.production.types import PersonTrack

import cv2
import numpy as np
from pathlib import Path


def _truth() -> dict:
    return {
        "source_videos": {
            "inside": {"frames": 1125, "fps": 30.0},
            "outside": {"frames": 1141, "fps": 30.0},
        },
        "events": [
            {"event_id": "exit-1", "direction": "exit", "start_seconds": 2.0, "end_seconds": 2.4},
            {"event_id": "entry-1", "direction": "entry", "start_seconds": 3.0, "end_seconds": 3.4},
        ],
        "hard_negative_intervals": [],
    }


def test_master_time_mapping_matches_normalized_legacy_alignment() -> None:
    truth = _truth()
    assert _master_seconds_to_role_seconds(0.0, role="inside", truth=truth) == 0.0
    assert _master_seconds_to_role_seconds(10.0, role="inside", truth=truth) == 10.0
    mapped = _master_seconds_to_role_seconds(10.0, role="outside", truth=truth)
    master_frame = round(10.0 * 30.0)
    expected_outside_frame = round(master_frame / 1124 * 1140)
    assert mapped == expected_outside_frame / 30.0


def test_shared_frame_index_timebase_keeps_paired_recorder_clock() -> None:
    truth = {
        "timebase": {"mode": "shared_frame_index"},
        "source_videos": {
            "inside": {"frames": 357, "fps": 15.0},
            "outside": {"frames": 357, "fps": 15.0},
        },
    }

    assert _master_seconds_to_role_seconds(12.5, role="inside", truth=truth) == 12.5
    assert _master_seconds_to_role_seconds(12.5, role="outside", truth=truth) == 12.533333333333333
    timing = _timing_report(truth)
    assert timing["cross_camera_timing_usable"] is True
    assert timing["mode"] == "shared_frame_index"


def test_paired_media_time_keeps_reviewed_shared_clock() -> None:
    truth = {
        "timebase": {"mode": "paired_media_time"},
        "source_videos": {
            "inside": {"frames": 153, "fps": 15.0},
            "outside": {"frames": 153, "fps": 15.0},
        },
    }

    assert _master_seconds_to_role_seconds(5.0, role="outside", truth=truth) == 5.0
    assert _role_seconds_to_master_seconds(5.0, role="outside", truth=truth) == 5.0
    timing = _timing_report(truth)
    assert timing["cross_camera_timing_usable"] is True
    assert timing["mode"] == "paired_media_time"


def test_paired_media_time_is_a_usable_shared_clock() -> None:
    truth = {
        "timebase": {"mode": "paired_media_time"},
        "source_videos": {
            "inside": {"frames": 153, "fps": 15.0},
            "outside": {"frames": 153, "fps": 15.0},
        },
    }

    assert _master_seconds_to_role_seconds(4.7, role="outside", truth=truth) == 4.7
    assert _role_seconds_to_master_seconds(4.7, role="outside", truth=truth) == 4.7
    timing = _timing_report(truth)
    assert timing["cross_camera_timing_usable"] is True
    assert timing["mode"] == "paired_media_time"


def test_low_resolution_replay_uses_production_detector_canvas() -> None:
    frame = np.full((270, 480, 3), 17, dtype=np.uint8)

    prepared = prepare_detector_frame_for_shape(frame, REPLAY_DETECTOR_SHAPE)

    assert prepared.shape == (384, 640, 3)
    assert tuple(prepared[11, 320]) == (114, 114, 114)
    assert tuple(prepared[12, 320]) == (17, 17, 17)
    assert tuple(prepared[191, 320]) == (17, 17, 17)


def test_legacy_normalized_timebase_round_trips_within_one_master_frame() -> None:
    truth = {
        "source_videos": {
            "inside": {"frames": 1125, "fps": 30.0},
            "outside": {"frames": 1141, "fps": 30.0},
        },
        "timebase": {"mode": "legacy_normalized_position"},
    }
    master = 22.133333
    outside = _master_seconds_to_role_seconds(master, role="outside", truth=truth)
    recovered = _role_seconds_to_master_seconds(outside, role="outside", truth=truth)

    assert abs(recovered - master) <= (1.0 / 30.0) + 1e-6


def _write_video(path: Path, *, frames: int, fps: float) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    assert writer.isOpened()
    try:
        for index in range(frames):
            frame = np.full((48, 64, 3), index % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_source_only_contract_binds_paired_media_without_inventing_labels(tmp_path: Path) -> None:
    inside = tmp_path / "a.mp4"
    outside = tmp_path / "b.mp4"
    _write_video(inside, frames=12, fps=15.0)
    _write_video(outside, frames=12, fps=15.0)

    contract, sources = _source_only_contract(
        inside_video=inside,
        outside_video=outside,
        session_id="development-session",
    )

    assert contract["source_only_discovery"] is True
    assert contract["events"] == []
    assert contract["hard_negative_intervals"] == []
    assert contract["timebase"]["mode"] == "shared_frame_index"
    assert sources["inside"]["frames"] == sources["outside"]["frames"] == 12


def test_recording_session_media_uses_manifest_as_single_front_door(tmp_path: Path) -> None:
    inside = tmp_path / "camera_a.mp4"
    outside = tmp_path / "camera_b.mp4"
    inside.write_bytes(b"inside")
    outside.write_bytes(b"outside")
    (tmp_path / "manifest.json").write_text(
        '{"session_id":"session-123","videos":{"A":"camera_a.mp4","B":"camera_b.mp4"}}',
        encoding="utf-8",
    )

    resolved_inside, resolved_outside, session_id = _recording_session_media(tmp_path)

    assert resolved_inside == inside.resolve()
    assert resolved_outside == outside.resolve()
    assert session_id == "session-123"


def test_recording_session_media_accepts_pulled_video_pair_without_manifest(
    tmp_path: Path,
) -> None:
    session = tmp_path / "session-456"
    session.mkdir()
    inside = session / "camera_a.mp4"
    outside = session / "camera_b.mp4"
    inside.write_bytes(b"inside")
    outside.write_bytes(b"outside")

    resolved_inside, resolved_outside, session_id = _recording_session_media(session)

    assert resolved_inside == inside.resolve()
    assert resolved_outside == outside.resolve()
    assert session_id == "session-456"


def test_camera_sample_contains_only_anonymous_passage_inputs_and_tracker_state() -> None:
    track = PersonTrack(
        track_id=7,
        bbox=(10, 20, 110, 220),
        confidence=0.9,
        pose_keypoints=tuple((20.0, 30.0, 0.8) for _ in range(17)),
        association_stage="high",
        association_cost=0.1,
        association_margin=0.4,
        association_reciprocal=True,
    )
    sample = _camera_sample(
        slot_id="A",
        camera_role="inside",
        frame_index=3,
        timestamp_ms=100.0,
        frame_size=(1920, 1080),
        tracks=[track],
        tracker_state={"active_track_ids": [7], "lost_track_ids": []},
        run_id="replay-A",
    )

    serialized = str(sample).lower()
    assert "label" not in serialized
    assert "identity" not in serialized
    assert "embedding" not in serialized
    assert sample["A"]["tracker_lifecycle"] == {
        "active_track_ids": [7],
        "lost_track_ids": [],
    }
    assert sample["tracks"]["A"]["tracks"][0]["track_id"] == 7


def test_replay_sampled_retirement_reuses_runtime_tape_semantics() -> None:
    track = PersonTrack(track_id=7, bbox=(10, 20, 110, 220), confidence=0.9)
    rows = []
    for index in range(5):
        active = [7] if index < 2 else []
        lost = [7] if index in (2, 3) else []
        rows.append(
            _camera_sample(
                slot_id="A",
                camera_role="inside",
                frame_index=index,
                timestamp_ms=index * 100.0,
                frame_size=(1920, 1080),
                tracks=[track] if index < 2 else [],
                tracker_state={"active_track_ids": active, "lost_track_ids": lost},
                run_id="replay-A",
            )
        )

    tape = recorded_runtime_tape(rows, camera_roles={"A": "inside"})
    windows, _counters = lifecycle_windows(
        tape,
        sample_hz=10.0,
        history_seconds=5.0,
        start_observe_seconds=1.0,
        min_sequence_steps=2,
    )

    assert [boundary.kind for boundary in tape.boundaries] == ["retired"]
    assert tape.boundaries[0].timestamp_ms == 400.0
    assert [window.boundary for window in windows] == ["end"]
    assert windows[0].evidence_timestamp_ms == 100.0
    assert windows[0].decision_timestamp_ms == 400.0


def test_event_diagnostics_use_truth_only_after_windows_exist() -> None:
    track = PersonTrack(track_id=4, bbox=(10, 20, 110, 220), confidence=0.9)
    rows = []
    for index in range(30):
        rows.append(
            _camera_sample(
                slot_id="A",
                camera_role="inside",
                frame_index=index,
                timestamp_ms=index * 100.0,
                frame_size=(1920, 1080),
                tracks=[track] if index < 22 else [],
                tracker_state={
                    "active_track_ids": [4] if index < 22 else [],
                    "lost_track_ids": [4] if 22 <= index < 25 else [],
                },
                run_id="replay-A",
            )
        )
    tape = recorded_runtime_tape(rows, camera_roles={"A": "inside"})
    windows, _ = lifecycle_windows(
        tape,
        sample_hz=10.0,
        history_seconds=5.0,
        start_observe_seconds=1.0,
        min_sequence_steps=2,
    )
    report = _event_lifecycle_diagnostics(_truth(), {"inside": windows, "outside": ()})

    source = report[0]["endpoints"][0]
    assert source["endpoint"] == "source"
    assert source["boundary"] == "end"
    assert source["nearest"]["local_track_id"] == 4
    assert source["nearest"]["retirement_confirmation_delay_seconds"] == 0.4
