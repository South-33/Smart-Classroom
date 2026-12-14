from pathlib import Path

import pytest

from pipeline.passage.training.runtime_replay import (
    extend_bounded_snapshot_history,
    replay_runtime_tape,
)
from pipeline.passage.training.runtime_tape import CameraSample, RuntimeTape
from pipeline.passage.training.source_binding import (
    artifact_bindings,
    require_stable_artifact_bindings,
)


def test_recorded_replay_batches_by_pair_not_by_camera_counter() -> None:
    from pipeline.passage.training.runtime_tape import recorded_30fps_runtime_tape, recorded_runtime_tape

    def camera(frame, ms, tid):
        return dict(frame_index=frame, captured_at_ns=ms * 1_000_000,
                    tracks=[dict(track_id=tid, bbox=[0, 0, 32, 48], confidence=.9)])

    roles = {"A": "inside", "B": "outside"}
    sizes = {slot: (1920, 1080) for slot in roles}
    rows = [
        dict(sample_index=0, subframe=True, A=camera(17, 1016, 7), B=camera(3346, 1000, 2)),
        dict(sample_index=0, subframe=False, A=camera(18, 1069, 7), B=camera(3347, 1033, 2)),
        dict(sample_index=1, subframe=True, A=None, B=camera(3348, 1066, 5)),
        dict(sample_index=1, subframe=False, A=camera(19, 1102, 7), B=camera(3348, 1066, 5)),
    ]
    dense = recorded_30fps_runtime_tape(iter(rows), camera_roles=roles, frame_sizes=sizes)
    main = recorded_runtime_tape([
        dict(sample_index=i, tracks={s: dict(row[s], frame_size=sizes[s]) for s in roles},
             **{s: row[s] for s in roles})
        for i, row in enumerate(rows[:2])
    ], camera_roles=roles)

    class Recorder:
        settle_ms = 0.

        def __init__(self):
            self.active = {}
            self.batches = []

        def observe_stream(self, slot_id, frame_index, person_tracks, timestamp_ms, **_):
            track, = person_tracks
            self.active[slot_id] = (frame_index, track.track_id, timestamp_ms)

        def advance(self, timestamp_ms):
            self.batches.append((timestamp_ms, self.active))
            self.active = {}

        def snapshot(self):
            return {}

        def flush(self, timestamp_ms):
            pass

    expected = [(1016, {"A": (17, 7, 1016), "B": (3346, 2, 1000)}),
                (1069, {"A": (18, 7, 1069), "B": (3347, 2, 1033)}),
                (1069, {"B": (3348, 5, 1066)}),
                (1102, {"A": (19, 7, 1102)})]
    for tape, batches in ((main, expected[:2]), (dense, expected)):
        recorder = Recorder()
        replay_runtime_tape(recorder, tape)
        assert recorder.batches == batches


def test_runtime_tape_replay_restores_frame_batch_order() -> None:
    class RecordingRuntime:
        settle_ms = 3_000.0

        def __init__(self) -> None:
            self.frames: list[int] = []

        def observe_stream(self, **kwargs) -> None:
            self.frames.append(int(kwargs["frame_index"]))

        def advance(self, timestamp_ms: float) -> None:
            del timestamp_ms

        def snapshot(self) -> dict:
            return {}

    tape = RuntimeTape(
        observations=(),
        camera_samples=(
            CameraSample("camera-a", "inside", 0.0, 0),
            CameraSample("camera-b", "outside", 0.0, 0),
            CameraSample("camera-b", "outside", 70.0, 2),
            CameraSample("camera-a", "inside", 80.0, 1),
        ),
    )
    runtime = RecordingRuntime()

    replay_runtime_tape(runtime, tape)

    assert runtime.frames == [0, 0, 1, 2]


def test_runtime_tape_replay_can_observe_post_advance_snapshots() -> None:
    class RecordingRuntime:
        settle_ms = 3_000.0

        def __init__(self) -> None:
            self.advance_count = 0

        def observe_stream(self, **_kwargs) -> None:
            pass

        def advance(self, timestamp_ms: float) -> None:
            del timestamp_ms
            self.advance_count += 1

        def snapshot(self) -> dict:
            return {"advance_count": self.advance_count}

    tape = RuntimeTape(
        observations=(),
        camera_samples=(
            CameraSample("camera-a", "inside", 0.0, 0),
            CameraSample("camera-b", "outside", 0.0, 0),
            CameraSample("camera-a", "inside", 100.0, 1),
            CameraSample("camera-b", "outside", 110.0, 1),
        ),
    )
    observed: list[tuple[float, int]] = []

    replay_runtime_tape(
        RecordingRuntime(),
        tape,
        on_advance=lambda timestamp_ms, snapshot: observed.append(
            (timestamp_ms, int(snapshot["advance_count"]))
        ),
    )

    assert observed == [(0.0, 1), (110.0, 2), (6_210.0, 3)]


def test_runtime_tape_replay_can_advance_on_fixed_wall_clock() -> None:
    class RecordingRuntime:
        settle_ms = 0.0

        def __init__(self) -> None:
            self.advances: list[float] = []

        def observe_stream(self, **_kwargs) -> None:
            pass

        def advance(self, timestamp_ms: float) -> None:
            self.advances.append(float(timestamp_ms))

        def flush(self, _timestamp_ms: float) -> None:
            pass

        def snapshot(self) -> dict:
            return {"advances": list(self.advances)}

    tape = RuntimeTape(
        observations=(),
        camera_samples=(
            CameraSample("camera-a", "inside", 0.0, 0),
            CameraSample("camera-b", "outside", 0.0, 0),
            CameraSample("camera-a", "inside", 100.0, 1),
            CameraSample("camera-b", "outside", 110.0, 1),
        ),
    )
    runtime = RecordingRuntime()

    replay_runtime_tape(runtime, tape, advance_period_ms=50.0)

    assert runtime.advances == pytest.approx([0.0, 50.0, 100.0])


def test_runtime_tape_replay_prefers_settlement_only_flush() -> None:
    class RecordingRuntime:
        settle_ms = 3_000.0

        def __init__(self) -> None:
            self.advance_count = 0
            self.flush_timestamps: list[float] = []

        def observe_stream(self, **_kwargs) -> None:
            pass

        def advance(self, timestamp_ms: float) -> None:
            del timestamp_ms
            self.advance_count += 1

        def flush(self, timestamp_ms: float) -> None:
            self.flush_timestamps.append(float(timestamp_ms))

        def snapshot(self) -> dict:
            return {
                "advance_count": self.advance_count,
                "flush_timestamps": list(self.flush_timestamps),
            }

    tape = RuntimeTape(
        observations=(),
        camera_samples=(
            CameraSample("camera-a", "inside", 0.0, 0),
            CameraSample("camera-b", "outside", 0.0, 0),
        ),
    )
    runtime = RecordingRuntime()

    snapshot = replay_runtime_tape(runtime, tape)

    assert snapshot["advance_count"] == 1
    assert snapshot["flush_timestamps"] == [6_100.0]


def test_extend_bounded_snapshot_history_recovers_rollover_rows() -> None:
    output = [{"edge_id": 0}]
    previous = [{"edge_id": 1}, {"edge_id": 2}, {"edge_id": 3}]
    current = [{"edge_id": 2}, {"edge_id": 3}, {"edge_id": 4}, {"edge_id": 5}]

    extend_bounded_snapshot_history(output, previous, current)

    assert output == [{"edge_id": 0}, {"edge_id": 4}, {"edge_id": 5}]


def test_runtime_evaluation_artifact_binding_detects_model_change(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model.pt"
    model.write_bytes(b"before")
    bindings = artifact_bindings(
        parent_model=model,
        retirement_start_model=None,
        scene_boundary_model=None,
        scene_cardinality_model=None,
        scene_crossing_model=None,
    )

    model.write_bytes(b"after")

    with pytest.raises(RuntimeError, match="artifact changed"):
        require_stable_artifact_bindings(bindings)
