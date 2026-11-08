"""Physical-person supervision cannot accidentally become a runtime feature."""

from __future__ import annotations

import torch

from pipeline.passage.experiment.person_pair_utility import dual_task, trajectory


def test_person_and_utility_heads_use_only_causal_track_features():
    model = dual_task.TwoHead(len(trajectory.FEATURE_NAMES))
    person, extra = model(torch.zeros(3, len(trajectory.FEATURE_NAMES)))
    assert person.shape == (3,)
    assert extra.shape == (3,)
    assert 'actor_id' not in trajectory.FEATURE_NAMES
    assert 'world_id' not in trajectory.FEATURE_NAMES
    assert 'physical_exit' not in trajectory.FEATURE_NAMES
    assert 'event_utility_positive' not in trajectory.FEATURE_NAMES


def test_joint_probability_requires_both_person_and_useful_event():
    matched = dual_task.joint_probability(torch.tensor([10.0]), torch.tensor([10.0]))
    unrelated = dual_task.joint_probability(torch.tensor([-10.0]), torch.tensor([10.0]))
    existing = dual_task.joint_probability(torch.tensor([10.0]), torch.tensor([-10.0]))
    assert matched.item() > 0.99
    assert unrelated.item() < 0.001
    assert existing.item() < 0.001


def test_approval_rejects_any_false_event_or_competing_duplicate():
    good = {'true_extra_exit_pairs': 3, 'false_event_pairs': 0,
            'true_exit_worlds': 3, 'close_double_exit_pairs': 1,
            'near_duplicate_conflicts': 0}
    assert dual_task._gate([good])['pass']
    assert not dual_task._gate([{**good, 'false_event_pairs': 1}])['pass']
    assert not dual_task._gate([{**good, 'near_duplicate_conflicts': 1}])['pass']
    assert not dual_task._gate([{**good, 'close_double_exit_pairs': 0}])['pass']
    assert not dual_task._gate([{**good, 'true_exit_worlds': 2}])['pass']
