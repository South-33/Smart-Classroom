from __future__ import annotations

from dataclasses import replace

import torch
from pipeline.passage.training.curriculum import DEFAULT_COUNTS, build_curriculum
from pipeline.passage.training.scene_crossing import (
    _example_for_item_with_handoff_retries,
    _retry_handoff_robustness_item,
)
from pipeline.passage.training.runtime_tape import (
    RuntimeTape,
    TrackBoundary,
    lifecycle_windows,
    predicted_direction,
)


def test_handoff_robustness_observation_retry_recovers_known_7601_failure() -> None:
    zero = replace(
        DEFAULT_COUNTS,
        **{name: 0 for name in DEFAULT_COUNTS.__dataclass_fields__},
    )
    counts = replace(zero, handoff_robustness=8)
    split = "handoff-transition-decoy-fifo-v1-train-broad"
    seed = 2026127601
    items = tuple(
        item
        for item in build_curriculum(split=split, counts=counts, base_seed=seed)
        if item.family == "handoff_robustness"
    )
    failed = items[2]
    assert failed.world.pattern == "inside_reacquisition_negative"
    assert failed.world.seed == 4316856420717659555

    retry_a = _retry_handoff_robustness_item(
        failed, split=split, base_seed=seed, attempt=1
    )
    retry_b = _retry_handoff_robustness_item(
        failed, split=split, base_seed=seed, attempt=1
    )
    assert retry_a == retry_b
    assert retry_a.world.pattern == failed.world.pattern
    assert retry_a.world.world_id == failed.world.world_id
    assert retry_a.world.seed == 8918592559884561634

    example = _example_for_item_with_handoff_retries(
        failed,
        split=split,
        base_seed=seed,
    )
    assert example.family == "handoff_robustness"
    assert example.world_id == failed.world.world_id
from pipeline.passage.training.train import (
    TrackSample,
    _boundary_event,
    _redundant_event_endpoint_indices,
    _label_lifecycle_windows,
)


def _row(
    frame_index: int,
    timestamp_ms: float,
    *,
    camera_role: str = "inside",
) -> dict[str, object]:
    return {
        "slot_id": "A" if camera_role == "inside" else "B",
        "camera_role": camera_role,
        "local_track_id": 7,
        "timestamp_ms": timestamp_ms,
        "frame_index": frame_index,
        "bbox": [500 + frame_index, 200, 700 + frame_index, 900],
        "frame_size": [1920, 1080],
        "detection_confidence": 0.9,
        "association": {"stage": "high", "cost": 0.1, "margin": 0.5, "reciprocal": True},
        "pose_keypoints": [[600.0 + frame_index, 400.0, 0.8] for _ in range(17)],
    }


def _label(frame_index: int, *, actor_ids: tuple[str, ...] = ("actor-7",)) -> dict[str, object]:
    return {
        "slot_id": "A",
        "camera_role": "inside",
        "local_track_id": 7,
        "frame_index": frame_index,
        "actor_id": actor_ids[0] if len(actor_ids) == 1 else None,
        "actor_ids": list(actor_ids),
    }


def _windows(
    rows: list[dict[str, object]],
    *,
    terminal: TrackBoundary,
    history_seconds: float = 1.0,
    start_observe_seconds: float = 0.5,
    min_sequence_steps: int = 3,
):
    return lifecycle_windows(
        RuntimeTape(observations=tuple(rows), boundaries=(terminal,)),  # type: ignore[arg-type]
        sample_hz=10.0,
        history_seconds=history_seconds,
        start_observe_seconds=start_observe_seconds,
        min_sequence_steps=min_sequence_steps,
    )


def test_boundary_event_maps_destination_start_and_source_end() -> None:
    events = [("entry", 1_000.0), ("exit", 5_000.0)]

    assert _boundary_event(
        events,
        camera_role="inside",
        boundary="start",
        boundary_timestamp_ms=1_200.0,
        decision_timestamp_ms=1_500.0,
        max_event_distance_ms=500.0,
    ) == ("entry", 1_000.0)
    assert _boundary_event(
        events,
        camera_role="outside",
        boundary="end",
        boundary_timestamp_ms=800.0,
        decision_timestamp_ms=800.0,
        max_event_distance_ms=500.0,
    ) == ("entry", 1_000.0)


def test_start_boundary_never_uses_future_crossing_truth() -> None:
    assert _boundary_event(
        [("entry", 1_000.0)],
        camera_role="inside",
        boundary="start",
        boundary_timestamp_ms=900.0,
        decision_timestamp_ms=950.0,
        max_event_distance_ms=500.0,
    ) is None


def test_runtime_tape_builds_start_and_actual_retirement_end() -> None:
    rows = [_row(index, index * 100.0) for index in range(80)]
    windows, counters = _windows(
        rows,
        terminal=TrackBoundary(
            slot_id="A",
            camera_role="inside",
            local_track_id=7,
            kind="retired",
            timestamp_ms=8_200.0,
            frame_index=82,
        ),
    )

    assert [window.boundary for window in windows] == ["start", "end"]
    assert all(window.features.shape[0] <= 12 for window in windows)
    assert windows[1].evidence_timestamp_ms == 7_900.0
    assert windows[1].decision_timestamp_ms == 8_200.0
    assert counters["censored_end"] == 0


def test_censored_clip_boundary_does_not_create_end_decision() -> None:
    rows = [_row(index, index * 100.0) for index in range(8)]
    windows, counters = _windows(
        rows,
        terminal=TrackBoundary(
            slot_id="A",
            camera_role="inside",
            local_track_id=7,
            kind="censored",
            timestamp_ms=700.0,
            frame_index=7,
        ),
    )

    assert [window.boundary for window in windows] == ["start"]
    assert counters["censored_end"] == 1


def test_lifecycle_direction_mapping_uses_camera_role_and_boundary_only() -> None:
    assert predicted_direction(camera_role="inside", boundary="start") == "entry"
    assert predicted_direction(camera_role="outside", boundary="start") == "exit"
    assert predicted_direction(camera_role="inside", boundary="end") == "exit"
    assert predicted_direction(camera_role="outside", boundary="end") == "entry"


def _sample(
    *,
    boundary: str,
    camera_role: str,
    timestamp_ms: float,
    label: int,
    event_ms: float | None,
    direction: str | None,
) -> TrackSample:
    return TrackSample(
        world_id="event-unit",
        sample_id=f"event-unit:{camera_role}:7:{boundary}",
        family="unit",
        camera_role=camera_role,
        local_track_id=7,
        actor_id="actor-7",
        boundary=boundary,
        label=label,
        evidence_timestamp_ms=timestamp_ms,
        window_start_ms=0.0,
        decision_timestamp_ms=timestamp_ms,
        decision_frame_index=1,
        crossing_event_ms=event_ms,
        crossing_direction=direction,
        features=torch.zeros((3, 80), dtype=torch.float32),
    )


def test_same_event_endpoint_fragments_exclude_hidden_ownership_from_loss() -> None:
    first = _sample(
        boundary="end",
        camera_role="outside",
        timestamp_ms=900.0,
        label=1,
        event_ms=1_000.0,
        direction="entry",
    )
    first.sample_id = "event-unit:outside:1:end"
    first.local_track_id = 1
    second = _sample(
        boundary="end",
        camera_role="outside",
        timestamp_ms=1_250.0,
        label=1,
        event_ms=1_000.0,
        direction="entry",
    )
    second.sample_id = "event-unit:outside:2:end"
    second.local_track_id = 2
    destination = _sample(
        boundary="start",
        camera_role="inside",
        timestamp_ms=1_100.0,
        label=1,
        event_ms=1_000.0,
        direction="entry",
    )
    destination.sample_id = "event-unit:inside:3:start"
    destination.local_track_id = 3

    redundant = _redundant_event_endpoint_indices([first, second, destination])

    assert redundant == {1}
    assert first.label == 1
    assert first.crossing_event_ms == 1_000.0
    # Hidden actor truth may exclude a redundant fragment from supervision, but
    # must not turn an otherwise valid crossing witness into a negative label.
    assert second.label == 1
    assert second.crossing_event_ms == 1_000.0
    assert second.crossing_direction == "entry"
    # Source and destination are distinct witnesses and both stay positive.
    assert destination.label == 1
    assert destination.crossing_event_ms == 1_000.0


def test_start_decision_requires_observation_horizon_to_elapse() -> None:
    rows = [_row(0, 0.0), _row(1, 1_000.0)]
    windows, counters = _windows(
        rows,
        terminal=TrackBoundary(
            slot_id="A",
            camera_role="inside",
            local_track_id=7,
            kind="censored",
            timestamp_ms=100.0,
            frame_index=1,
        ),
        history_seconds=5.0,
        start_observe_seconds=1.0,
        min_sequence_steps=2,
    )

    assert windows == ()
    assert counters["insufficient_start"] == 1


def test_two_observation_track_can_start_once_horizon_has_elapsed() -> None:
    rows = [_row(0, 0.0), _row(1, 100.0)]
    windows, _counters = _windows(
        rows,
        terminal=TrackBoundary(
            slot_id="A",
            camera_role="inside",
            local_track_id=7,
            kind="censored",
            timestamp_ms=100.0,
            frame_index=1,
        ),
        history_seconds=5.0,
        start_observe_seconds=0.1,
        min_sequence_steps=2,
    )

    assert len(windows) == 1
    assert windows[0].features.shape[0] == 2
    assert windows[0].decision_timestamp_ms == 100.0


def test_identical_start_end_evidence_is_disambiguated_by_causal_boundary_context() -> None:
    rows = [_row(0, 0.0), _row(1, 1_000.0)]
    windows, counters = _windows(
        rows,
        terminal=TrackBoundary(
            slot_id="A",
            camera_role="inside",
            local_track_id=7,
            kind="retired",
            timestamp_ms=1_700.0,
            frame_index=51,
        ),
        history_seconds=5.0,
        start_observe_seconds=1.0,
        min_sequence_steps=2,
    )
    build = _label_lifecycle_windows(
        windows,
        [_label(0), _label(1)],
        world_id="ambiguous-identical",
        family="unit",
        events_by_actor={"actor-7": [("entry", 100.0)]},
        event_association_ms=500.0,
        lifecycle_counters=counters,
    )

    assert len(build.samples) == 2
    assert {sample.boundary for sample in build.samples} == {"start", "end"}
    assert {sample.label for sample in build.samples} == {0, 1}
    assert torch.equal(build.samples[0].features, build.samples[1].features)
    assert build.conflicting_identical_boundaries == 0
    assert build.sequence_omitted_event_keys == set()
    assert build.observable_event_keys == {
        ("ambiguous-identical", "actor-7", "entry", 100.0)
    }


def test_merged_detector_truth_is_diagnostic_only_not_a_training_label() -> None:
    rows = [_row(0, 0.0), _row(1, 100.0)]
    windows, counters = _windows(
        rows,
        terminal=TrackBoundary(
            slot_id="A",
            camera_role="inside",
            local_track_id=7,
            kind="censored",
            timestamp_ms=100.0,
            frame_index=1,
        ),
        start_observe_seconds=0.1,
        min_sequence_steps=2,
    )
    build = _label_lifecycle_windows(
        windows,
        [_label(0, actor_ids=("actor-a", "actor-b")), _label(1, actor_ids=("actor-a", "actor-b"))],
        world_id="merged",
        family="unit",
        events_by_actor={},
        event_association_ms=500.0,
        lifecycle_counters=counters,
    )

    assert build.samples == []
    assert len(build.runtime_samples) == 1
    assert build.runtime_samples[0].sample_id.startswith("merged:")
    assert build.ambiguous_scorer_windows == 1
