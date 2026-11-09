import numpy as np
import pytest

from pipeline.passage.experiment.p034_rgb_motion.run import (
    _confounded_worlds, image_motion_descriptor,
)
from pipeline.passage.training.observation_aliases import observation_digest
from pipeline.passage.training.scene_crossing import _example_for_item


def test_still_images_have_no_anonymous_motion():
    frames = [np.full((120, 160, 3), 128, dtype=np.uint8) for _ in range(3)]
    result = image_motion_descriptor(frames)
    assert result['mean_flow_tile_energy'] == [0.0] * 9


def test_motion_only_marks_tiles_with_changed_pixels():
    frame0 = np.zeros((120, 160, 3), dtype=np.uint8)
    frame1 = frame0.copy()
    frame2 = frame0.copy()
    frame0[30:100, 30:60] = 255
    frame1[30:100, 40:70] = 255
    frame2[30:100, 50:80] = 255
    result = image_motion_descriptor([frame0, frame1, frame2])
    assert max(result['mean_flow_tile_energy']) > 0
    assert len(result['flow_tile_mean_per_interval']) == 2
    assert len(result['mean_flow_tile_energy']) == 9


def test_frame_shapes_and_count_are_checked():
    with pytest.raises(ValueError):
        image_motion_descriptor([np.zeros((120, 160, 3), dtype=np.uint8)])
    with pytest.raises(ValueError):
        image_motion_descriptor([
            np.zeros((120, 160, 3), dtype=np.uint8),
            np.zeros((100, 160, 3), dtype=np.uint8),
        ])


@pytest.mark.parametrize('inside_scenario', [
    'inside_passby',
    'inside_camera_sweep_retreat_left',
])
def test_independent_inside_motion_preserves_true_crossing_and_model_alias(inside_scenario):
    left, right = _confounded_worlds(seed=2026110935, inside_scenario=inside_scenario)
    true, false = _example_for_item(left), _example_for_item(right)
    assert len(true.truth_events) == 1
    assert true.truth_events[0].direction == 'entry'
    assert len(false.truth_events) == 0
    assert len(left.world.actors) == 3
    assert len(right.world.actors) == 4
    assert observation_digest(true) == observation_digest(false)
