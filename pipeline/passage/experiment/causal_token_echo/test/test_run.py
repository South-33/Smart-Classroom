from __future__ import annotations

from dataclasses import replace

from pipeline.passage.experiment.causal_token_echo.run import (
    FEATURES, _remove_routes, birth_features,
)
from pipeline.passage.training.runtime_tape import CameraSample, RuntimeTape, TrackBoundary


def _row(track: int, when: float, *, x: int = 100):
    return {
        "slot_id": "A", "camera_role": "inside",
        "local_track_id": track, "timestamp_ms": when, "frame_index": int(when / 100),
        "bbox": [x, 50, x + 40, 170], "frame_size": [480, 270],
        "detection_confidence": 0.7,
        "association": {"stage": "new" if when == 0 else "high", "cost": 0.1, "margin": 0.3},
        "pose_keypoints": [[x + 20, 90, 0.8]] * 17,
    }


def test_birth_features_ignore_future_and_route_number():
    first = _row(14, 0)
    second = _row(14, 100, x=110)
    born = _row(88, 500, x=110)
    tape = RuntimeTape(observations=(first, second, born))
    result = birth_features(tape)
    assert len(result) == 2
    assert len(result[-1].features) == len(FEATURES)
    assert result[-1].features[0] == 1.0
    assert result[-1].features == birth_features(replace(
        tape,
        observations=(
            _row(4, 0), _row(4, 100, x=110), _row(999, 500, x=110),
        ),
    ))[-1].features
    assert result[-1].features == birth_features(replace(
        tape,
        observations=(*tape.observations, _row(88, 900, x=300)),
    ))[1].features
    assert result == birth_features(replace(tape, observations=tuple(reversed(tape.observations))))


def test_birth_features_do_not_consult_same_tick_or_other_camera():
    stale = _row(3, 0)
    other = {**_row(22, 0), "slot_id": "B", "camera_role": "outside"}
    new = _row(7, 100, x=100)
    # The same-tick other-camera observation is never a candidate.
    only_other = birth_features(RuntimeTape(observations=(other, new)))
    assert only_other[0].features[0] == 0.0
    with_same_camera = birth_features(RuntimeTape(observations=(stale, new)))
    assert with_same_camera[-1].features[0] == 1.0


def test_filter_only_removes_chosen_tracklet_and_its_lifecycle():
    one, two = _row(1, 0), _row(9, 100)
    tape = RuntimeTape(
        observations=(one, two),
        camera_samples=(CameraSample("A", "inside", 0, 0), CameraSample("A", "inside", 100, 1)),
        boundaries=(TrackBoundary("A", "inside", 9, "retired", 200, 2),),
    )
    cleaned = _remove_routes(tape, frozenset({("A", 9)}))
    assert cleaned.observations == (one,)
    assert not cleaned.boundaries
    assert cleaned.camera_samples == tape.camera_samples
    assert _remove_routes(tape, frozenset()) == tape
