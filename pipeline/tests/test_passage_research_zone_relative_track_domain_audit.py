from __future__ import annotations

import numpy as np
import pytest

from smartcampus.passage.features import SceneTrack
from smartcampus.passage.logic import HandoffZone
from pipeline.validation.experiments.passage_research.zone_relative_track_domain_audit import (
    _event_mask,
    _interval_distance,
    zone_relative_features,
)


def _track(*, center_x: float, foot_y: float, box_height: float) -> SceneTrack:
    return SceneTrack(
        key="track",
        center_x=center_x,
        center_y=0.5,
        confidence=0.9,
        area=0.1,
        box_height=box_height,
        foot_y=foot_y,
        velocity_x_per_s=0.0,
        velocity_y_per_s=0.0,
        scale_change_per_s=0.0,
        age_ms=500.0,
        visible=True,
        missing_ms=0.0,
    )


def test_zone_relative_features_map_zone_edges_and_height_gate() -> None:
    zone = HandoffZone(
        0.2,
        0.6,
        minimum_foot_y=0.7,
        maximum_foot_y=0.9,
        minimum_box_height=0.4,
    )

    values = zone_relative_features(
        _track(center_x=0.4, foot_y=0.8, box_height=0.4),
        zone,
    )

    assert values["x_coordinate"] == pytest.approx(0.5)
    assert values["x_interval_distance"] == 0.0
    assert values["foot_coordinate"] == pytest.approx(0.5)
    assert values["foot_interval_distance"] == 0.0
    assert values["height_ratio"] == pytest.approx(1.0)
    assert values["height_margin"] == pytest.approx(0.0)


def test_zone_relative_features_preserve_continuous_outside_distance() -> None:
    zone = HandoffZone(
        0.2,
        0.6,
        minimum_foot_y=0.7,
        maximum_foot_y=0.9,
        minimum_box_height=0.4,
    )

    values = zone_relative_features(
        _track(center_x=0.1, foot_y=1.0, box_height=0.2),
        zone,
    )

    assert values["x_coordinate"] == pytest.approx(-0.25)
    assert values["x_interval_distance"] == pytest.approx(-0.25)
    assert values["foot_coordinate"] == pytest.approx(1.5)
    assert values["foot_interval_distance"] == pytest.approx(0.5)
    assert values["height_ratio"] == pytest.approx(0.5)
    assert values["height_margin"] == pytest.approx(-0.5)


@pytest.mark.parametrize(
    ("coordinate", "expected"),
    [(-0.2, -0.2), (0.0, 0.0), (0.4, 0.0), (1.0, 0.0), (1.3, 0.3)],
)
def test_interval_distance_is_zero_inside_unit_interval(
    coordinate: float,
    expected: float,
) -> None:
    assert _interval_distance(coordinate) == pytest.approx(expected)


def test_event_mask_uses_same_crossing_context_tolerance() -> None:
    timestamps = np.asarray([0.0, 500.0, 1_500.0, 2_500.0, 4_000.0])

    mask = _event_mask(timestamps, [(2_000.0, 2_000.0)], tolerance_ms=1_000.0)

    assert mask.tolist() == [False, False, True, True, False]
