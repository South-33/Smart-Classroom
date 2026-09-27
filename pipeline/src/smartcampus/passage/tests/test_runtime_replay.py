from pathlib import Path

import torch

from smartcampus.passage.pilot_runtime import PassagePilotRuntime, load_track_checkpoint
from smartcampus.passage.settlement import BoundaryPrediction
from smartcampus.passage.training.curriculum import CurriculumCounts, build_curriculum
from smartcampus.passage.training.runtime_replay import (
    replay_runtime_tape,
    settled_events_from_snapshot,
)
from smartcampus.passage.training import synthetic_runtime_evaluation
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
    )

    assert [item for item, _build in prepared] == items
    assert calls == [(item, 1.25) for item in items]
