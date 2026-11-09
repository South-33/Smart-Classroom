import numpy as np

from pipeline.passage.experiment.detector_scale.run import (
    credit_events, merge_detector_events, merge_person_proposals,
)


def test_fusion_preserves_original_and_adds_distinct_actor_without_repeating_duplicate():
    original = np.array([[10, 10, 100, 100, 0.72, 0]], dtype=np.float32)
    pose = np.array([
        [11, 11, 101, 101, 0.93, 0],  # same physical box, higher score
        [80, 15, 170, 120, 0.65, 0],  # distinct overlapping actor
    ], dtype=np.float32)
    fused = merge_person_proposals(original, pose)
    assert len(fused) == 2
    np.testing.assert_array_equal(fused[0], original[0])
    np.testing.assert_array_equal(fused[1], pose[1])


def test_fusion_handles_two_empty_detectors_and_one_detector_absent():
    empty = np.empty((0, 6), dtype=np.float32)
    pose = np.array([[0, 0, 100, 100, 0.4, 0]], dtype=np.float32)
    assert merge_person_proposals(empty, empty).shape == (0, 6)
    np.testing.assert_array_equal(merge_person_proposals(empty, pose), pose)


def test_pose_priority_replaces_covered_box_but_preserves_original_only_actor():
    original = np.array([
        [10, 10, 100, 100, 0.23, 0],
        [180, 20, 260, 110, 0.81, 0],
    ], dtype=np.float32)
    pose = np.array([[12, 12, 102, 102, 0.72, 0]], dtype=np.float32)
    fused = merge_person_proposals(original, pose, prefer_pose=True)
    np.testing.assert_array_equal(fused[0], pose[0])
    np.testing.assert_array_equal(fused[1], original[1])


def test_close_truths_are_credited_to_distinct_physical_actors():
    truth = [
        {'actor_id': 'target', 'direction': 'exit', 'timestamp_ms': 2998.0},
        {'actor_id': 'companion', 'direction': 'exit', 'timestamp_ms': 3548.0},
    ]
    result = credit_events([{'direction': 'exit', 'timestamp_ms': 3500.0}], truth)
    assert result['tp'] == 1
    assert result['fp'] == 0
    assert result['fn'] == 1
    assert result['matched_actors'][0]['physical_actor'] == 'companion'
    assert result['missed_actors'] == ['target']


def test_alias_negative_does_not_get_free_true_crossing_credit():
    result = credit_events([{'direction': 'entry', 'timestamp_ms': 3000.0}], [])
    assert (result['tp'], result['fp'], result['fn']) == (0, 1, 0)


def test_wrong_direction_and_out_of_window_emissions_are_false():
    truth = [{'actor_id': 'person', 'direction': 'entry', 'timestamp_ms': 2998.0}]
    events = [
        {'direction': 'exit', 'timestamp_ms': 3000.0},
        {'direction': 'entry', 'timestamp_ms': 3400.0},
    ]
    result = credit_events(events, truth)
    assert (result['tp'], result['fp'], result['fn']) == (0, 2, 1)


def test_union_keeps_original_and_distinct_close_crossings():
    original = [{'direction': 'exit', 'timestamp_ms': 3500.0}]
    pose = [{'direction': 'exit', 'timestamp_ms': 3166.667}]
    assert [x['timestamp_ms'] for x in merge_detector_events(original, pose)] == [3166.667, 3500.0]


def test_union_suppresses_same_direction_near_duplicate_without_losing_original():
    original = [{'direction': 'entry', 'timestamp_ms': 1500.0}]
    pose = [
        {'direction': 'entry', 'timestamp_ms': 1600.0},
        {'direction': 'exit', 'timestamp_ms': 1600.0},
    ]
    assert merge_detector_events(original, pose) == [
        {'direction': 'entry', 'timestamp_ms': 1500.0},
        {'direction': 'exit', 'timestamp_ms': 1600.0},
    ]
