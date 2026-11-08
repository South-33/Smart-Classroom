"""Safety and repeatability of trajectory enrichment; no P065 model training."""

from __future__ import annotations

import pytest

from pipeline.passage.experiment.person_pair_utility import trajectory


def observation(t, x, *, slot='A', track=7, confidence=0.75):
    return {
        'timestamp_ms': float(t), 'slot_id': slot, 'camera_role': 'inside',
        'local_track_id': track, 'bbox': [x, 200, x + 80, 700],
        'frame_size': [1000, 1000], 'detection_confidence': confidence,
        'association': {'stage': None, 'cost': None, 'margin': None},
        'pose_keypoints': None,
    }


def pair():
    return {
        'source_slot_id': 'A', 'source_track_id': 7,
        'destination_slot_id': 'B', 'destination_track_id': 12,
        'src_snapshot_time_ms': 1500.0, 'dst_snapshot_time_ms': 2000.0,
        'first_available_ms': 2000.0,
        **{key: 1.0 for key in trajectory.fit.FEATURE_NAMES},
    }


def test_causal_cutoff_refuses_future_tracker_observations():
    row = pair()
    obs = {
        ('A', 7): [observation(0, 100), observation(1000, 200), observation(1500, 250),
                   observation(2000, 900)],
        ('B', 12): [observation(2000, 700), observation(2600, 650),
                    observation(3000, 10)],
    }
    feature = trajectory.causal_trajectory_features(row, obs)
    cropped = {
        ('A', 7): obs[('A', 7)][:3],
        ('B', 12): obs[('B', 12)][:2],
    }
    assert feature == trajectory.causal_trajectory_features(row, cropped)
    assert feature[trajectory.FEATURE_NAMES.index('source_history_span_ms')] == 1500.0
    assert feature[trajectory.FEATURE_NAMES.index('destination_history_span_ms')] == 600.0
    assert feature[trajectory.FEATURE_NAMES.index('destination_history_dx')] == pytest.approx(-0.05)


def test_continuation_reveals_ghost_short_life_without_using_identity():
    row = pair()
    source = [observation(1500, 200)]
    stable = {('A', 7): source,
              ('B', 12): [observation(2000, 700), observation(2250, 680),
                           observation(2750, 625)]}
    short = {('A', 7): source,
             ('B', 12): [observation(2000, 700)]}
    stable_features = trajectory.causal_trajectory_features(row, stable)
    short_features = trajectory.causal_trajectory_features(row, short)
    span = trajectory.FEATURE_NAMES.index('destination_history_span_ms')
    age = trajectory.FEATURE_NAMES.index('destination_history_time_to_last_observation_ms')
    assert stable_features[span] == 750.0 and short_features[span] == 0.0
    assert stable_features[age] == 0.0 and short_features[age] == 750.0
    assert 'actor_id' not in trajectory.FEATURE_NAMES


def test_one_to_one_selection_allows_distinct_close_crossings_but_not_reuse():
    entries = [
        {'world_id': 'w', 'source_edge_id': 1, 'destination_edge_id': 3},
        {'world_id': 'w', 'source_edge_id': 1, 'destination_edge_id': 4},
        {'world_id': 'w', 'source_edge_id': 2, 'destination_edge_id': 4},
        {'world_id': 'other', 'source_edge_id': 1, 'destination_edge_id': 3},
    ]
    chosen = trajectory._choose_one_to_one(entries, [(0, 0.98), (1, 0.97),
                                                      (2, 0.96), (3, 0.9)])
    assert chosen == [0, 2, 3]


def test_physical_world_training_only_gate_cannot_pass_with_false_positive():
    fold = dict(true_extra_exit_pairs=3, false_positive_pair_selections=0,
                distinct_true_physical_worlds=3, close_double_exit_pairs=1)
    assert trajectory._gate([fold])['pass']
    assert not trajectory._gate([{**fold, 'false_positive_pair_selections': 1}])['pass']
    assert not trajectory._gate([{**fold, 'close_double_exit_pairs': 0}])['pass']


def test_no_future_pose_measurement_and_missing_points_safe():
    row = observation(1500, 400)
    assert trajectory._profile(row)[5] == (0.0, 0.0, 0.0, 0.0)
    row['pose_keypoints'] = [[float(i), 200.0, 0.1] for i in range(17)]
    assert trajectory._profile(row)[5][1:] == (0.0, 0.0, 0.0)
