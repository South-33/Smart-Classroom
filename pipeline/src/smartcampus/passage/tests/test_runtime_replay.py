from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from smartcampus.passage.pilot_runtime import PassagePilotRuntime, load_track_checkpoint
from smartcampus.passage.settlement import BoundaryPrediction
from smartcampus.passage.training.curriculum import CurriculumCounts, build_curriculum
from smartcampus.passage.training.runtime_replay import (
    replay_runtime_tape,
    settled_events_from_snapshot,
)
from smartcampus.passage.training.runtime_tape import CameraSample, RuntimeTape
from smartcampus.passage.training import synthetic_runtime_evaluation
from smartcampus.passage.training.source_binding import (
    artifact_bindings,
    require_stable_artifact_bindings,
)
from smartcampus.passage.training.train import (
    _predict_runtime,
    _settle_predictions_by_stream,
    samples_for_world,
)


def test_runtime_tape_replay_matches_offline_parent_settlement() -> None:
    model_path = Path(
        "pipeline/src/smartcampus/passage/retirement_parent_seed20270421.pt"
    )
    model, _metadata, _sha = load_track_checkpoint(model_path)
    counts = CurriculumCounts(
        ordinary=1,
        crowded=0,
        mirrored_crowded=0,
        reverse_edge_negative=0,
        slow_out_and_back=0,
        archive_failure_per_pattern=0,
        near_jamb_transfer=0,
        inside_edge_entry_transfer=0,
    )
    item = build_curriculum(
        split="runtime-replay-parity",
        counts=counts,
        base_seed=20260930,
    )[0]
    build = samples_for_world(item)
    assert build.tape is not None

    predicted_rows = _predict_runtime(
        model,
        build.runtime_samples,
        device=torch.device("cpu"),
        batch_size=64,
    )
    offline = _settle_predictions_by_stream(
        [
            BoundaryPrediction(
                stream_id=sample.world_id,
                evidence_id=sample.sample_id,
                camera_role=sample.camera_role,
                local_track_id=sample.local_track_id,
                boundary=sample.boundary,
                evidence_timestamp_ms=sample.evidence_timestamp_ms,
                decision_timestamp_ms=sample.decision_timestamp_ms,
            )
            for sample, prediction in predicted_rows
            if prediction == 1
        ],
        settle_ms=3_000.0,
    )

    runtime = PassagePilotRuntime(model_path=model_path, run_id=item.world.world_id)
    snapshot = replay_runtime_tape(runtime, build.tape)
    replayed = settled_events_from_snapshot(snapshot, stream_id=item.world.world_id)

    def signature(events):
        return [
            (
                event.direction,
                tuple(round(value, 3) for value in event.evidence_timestamps_ms),
                event.settlement,
            )
            for event in events
        ]

    assert signature(replayed) == signature(offline)


def test_runtime_evaluator_prepares_each_world_once(monkeypatch) -> None:
    items = [object(), object(), object()]
    calls: list[tuple[object, float]] = []

    class Build:
        tape = object()

    def fake_samples_for_world(item, *, start_observe_seconds):
        calls.append((item, start_observe_seconds))
        return Build()

    monkeypatch.setattr(
        synthetic_runtime_evaluation,
        "samples_for_world",
        fake_samples_for_world,
    )

    prepared = synthetic_runtime_evaluation._prepare_worlds(
        items,
        start_observe_seconds=1.25,
        dataset_workers=1,
    )

    assert [item for item, _build in prepared] == items
    assert calls == [(item, 1.25) for item in items]


def test_runtime_evaluator_rejects_invalid_worker_count() -> None:
    with pytest.raises(ValueError, match="dataset_workers must be positive"):
        synthetic_runtime_evaluation._prepare_worlds(
            [],
            start_observe_seconds=1.0,
            dataset_workers=0,
        )


def test_runtime_evaluator_can_reuse_external_worker_pool(monkeypatch) -> None:
    items = [object(), object()]
    calls = []

    def fake_samples_for_world(item, *, start_observe_seconds):
        calls.append((item, start_observe_seconds))
        return SimpleNamespace(tape=object())

    class FakeExecutor:
        def __init__(self) -> None:
            self.map_calls = []

        def map(self, fn, values, *, chunksize):
            values = list(values)
            self.map_calls.append((values, chunksize))
            return map(fn, values)

        def shutdown(self, **_kwargs):
            raise AssertionError("borrowed executor must not be shut down")

    monkeypatch.setattr(
        synthetic_runtime_evaluation,
        "samples_for_world",
        fake_samples_for_world,
    )
    executor = FakeExecutor()

    prepared = synthetic_runtime_evaluation._prepare_worlds(
        items,
        start_observe_seconds=1.5,
        dataset_workers=2,
        executor=executor,
    )

    assert [item for item, _build in prepared] == items
    assert calls == [(item, 1.5) for item in items]
    assert executor.map_calls == [(items, 1)]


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
