from __future__ import annotations

import inspect

import torch

from pipeline.validation.experiments.passage_research.synthetic_track_model import (
    DEFAULT_HISTORY_SECONDS,
    DEFAULT_MIN_SEQUENCE_STEPS,
    DEFAULT_SAMPLE_HZ,
    DEFAULT_START_OBSERVE_SECONDS,
    TrackSample,
    _boundary_event,
    _event_metrics,
    _lifecycle_track_samples,
    _predicted_direction,
    samples_for_world,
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
        "bbox": (500 + frame_index, 200, 700 + frame_index, 900),
        "frame_size": (1920, 1080),
        "detection_confidence": 0.9,
        "pose_keypoints": tuple((600.0 + frame_index, 400.0, 0.8) for _ in range(17)),
    }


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


def test_lifecycle_builder_produces_at_most_two_bounded_samples() -> None:
    rows = [_row(index, index * 100.0) for index in range(80)]
    samples, conflicts = _lifecycle_track_samples(
        rows,  # type: ignore[arg-type]
        world_id="lifecycle-unit",
        family="unit",
        slot_id="A",
        local_track_id=7,
        actor_by_frame={index: "actor-7" for index in range(80)},
        events_by_actor={"actor-7": [("entry", -100.0), ("exit", 8_000.0)]},
        sample_hz=10.0,
        history_seconds=1.0,
        start_observe_seconds=0.5,
        event_association_ms=500.0,
        min_sequence_steps=3,
    )

    assert conflicts == 0
    assert [sample.boundary for sample in samples] == ["start", "end"]
    assert all(sample.features.shape[0] <= 12 for sample in samples)
    assert samples[0].label == 1
    assert samples[0].crossing_direction == "entry"
    assert samples[1].label == 1
    assert samples[1].crossing_direction == "exit"


def test_lifecycle_direction_mapping_uses_camera_role_and_boundary_only() -> None:
    assert _predicted_direction(camera_role="inside", boundary="start") == "entry"
    assert _predicted_direction(camera_role="outside", boundary="start") == "exit"
    assert _predicted_direction(camera_role="inside", boundary="end") == "exit"
    assert _predicted_direction(camera_role="outside", boundary="end") == "entry"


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
        window_start_ms=0.0,
        decision_timestamp_ms=timestamp_ms,
        decision_frame_index=1,
        crossing_event_ms=event_ms,
        crossing_direction=direction,
        features=torch.zeros((3, 80), dtype=torch.float32),
    )


def test_event_metrics_deduplicate_two_correct_boundaries_for_same_truth() -> None:
    rows = [
        (
            _sample(
                boundary="end",
                camera_role="outside",
                timestamp_ms=900.0,
                label=1,
                event_ms=1_000.0,
                direction="entry",
            ),
            1,
        ),
        (
            _sample(
                boundary="start",
                camera_role="inside",
                timestamp_ms=1_200.0,
                label=1,
                event_ms=1_000.0,
                direction="entry",
            ),
            1,
        ),
    ]

    metrics = _event_metrics(rows)

    assert metrics["confusion"] == {"tp": 1, "fp": 0, "fn": 0}
    assert metrics["duplicate_true_boundary_evidence"] == 1
    assert metrics["latency_ms"]["early_predictions"] == 1


def test_event_metrics_count_unlinked_positive_as_false_event() -> None:
    sample = _sample(
        boundary="start",
        camera_role="outside",
        timestamp_ms=500.0,
        label=0,
        event_ms=None,
        direction=None,
    )
    metrics = _event_metrics([(sample, 1)])
    assert metrics["confusion"] == {"tp": 0, "fp": 1, "fn": 0}


def test_uncalibrated_pitch_sensitivity_is_opt_in_by_default() -> None:
    parameter = inspect.signature(samples_for_world).parameters["camera_pitch_sensitivity"]
    assert parameter.default is False


def test_sequence_defaults_are_bounded_lifecycle_baselines() -> None:
    assert DEFAULT_SAMPLE_HZ == 10.0
    assert DEFAULT_HISTORY_SECONDS == 5.0
    assert DEFAULT_START_OBSERVE_SECONDS == 1.0
    assert DEFAULT_MIN_SEQUENCE_STEPS == 2


def test_two_observation_track_is_not_rejected_by_a_duration_gate() -> None:
    rows = [_row(0, 0.0), _row(1, 100.0)]
    samples, _conflicts = _lifecycle_track_samples(
        rows,  # type: ignore[arg-type]
        world_id="short-observable",
        family="unit",
        slot_id="A",
        local_track_id=7,
        actor_by_frame={0: "actor-7", 1: "actor-7"},
        events_by_actor={"actor-7": []},
        sample_hz=10.0,
        history_seconds=5.0,
        start_observe_seconds=1.0,
        event_association_ms=500.0,
        min_sequence_steps=2,
    )

    assert len(samples) == 1
    assert samples[0].features.shape[0] == 2
