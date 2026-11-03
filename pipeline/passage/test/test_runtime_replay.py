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
