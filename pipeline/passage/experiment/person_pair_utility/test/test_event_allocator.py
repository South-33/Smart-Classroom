"""Event-level correctness, abstention, exact assignment and causal context."""

from __future__ import annotations

import math

import pytest
import torch

from pipeline.passage.experiment.person_pair_utility import event_allocator as allocator


def _row(world, source, destination, time=1000.0, **updates):
    return {
        'world_id': world,
        'source_edge_id': source,
        'destination_edge_id': destination,
        'first_available_ms': time,
        'family': 'echo_local_double_exit_clean',
        'p065_source_consumed': False,
        'p065_destination_consumed': False,
        **updates,
    }


def _credit(row, actor):
    return {
        'world_id': row['world_id'], 'source_edge_id': row['source_edge_id'],
        'destination_edge_id': row['destination_edge_id'],
        'source_actor_id': actor, 'destination_actor_id': actor,
        'matched_truth_actor_id': actor,
    }


def test_two_positive_pairs_for_same_person_are_one_event_bag():
    rows = [_row('s1', 1, 3), _row('s1', 1, 4), _row('s1', 2, 5)]
    groups, labels = allocator.event_groups(rows, [_credit(rows[0], 'A'),
                                                  _credit(rows[1], 'A'),
                                                  _credit(rows[2], 'B')])
    assert groups == {('s1', 'A'): (0, 1), ('s1', 'B'): (2,)}
    assert labels == [True, True, True]
    selection = allocator.score_events(rows, [0, 1, 2], {
        allocator._key(rows[0]): ('s1', 'A'),
        allocator._key(rows[1]): ('s1', 'A'),
        allocator._key(rows[2]): ('s1', 'B'),
    })
    assert selection['matched_unique_person_events'] == 2
    assert selection['false_or_duplicate_selections'] == 1
    assert selection['duplicate_same_person_events'] == 1


def test_exactly_one_loss_penalizes_two_high_scoring_alternatives():
    def loss(probs):
        p = torch.tensor(probs, dtype=torch.float64)
        return float(allocator.exactly_one_event_loss(
            p.log(), torch.log1p(-p), (0, 1),
        ))
    assert loss((0.9, 0.1)) < loss((0.9, 0.9))
    assert loss((0.9, 0.1)) < loss((0.1, 0.1))
    assert math.isfinite(loss((0.99, 0.01)))


def test_exact_bipartite_assignment_beats_greedy_and_can_abstain():
    rows = [_row('s1', 1, 3), _row('s1', 1, 4),
            _row('s1', 2, 3), _row('s1', 2, 4)]
    # Greedy would pick 1->3 (0.92) and 2->4 (0.10), missing
    # the better joint assignment 1->4 (0.90), 2->3 (0.88).
    scores = [(0, 0.92), (1, 0.90), (2, 0.88), (3, 0.10)]
    assert allocator.max_weight_assignment(rows, scores, 0.2) == [1, 2]
    assert allocator.max_weight_assignment(rows, scores, 0.93) == []


def test_graph_uses_only_candidates_already_available_at_query_time():
    rows = [_row('s1', 1, 3, time=1000.0),
            _row('s1', 1, 4, time=2100.0),
            _row('s1', 2, 3, time=800.0),
            _row('unrelated', 1, 3, time=800.0)]
    graph = allocator.PrefixGraph(rows, device=torch.device('cpu'))
    features = torch.tensor([[1., 2.], [3., 4.], [5., 6.], [7., 8.]])
    future_changed = features.clone()
    future_changed[1] *= 100000
    for name in ('src', 'dst', 'scene'):
        before = graph.mean(features, name)
        after = graph.mean(future_changed, name)
        assert torch.equal(before[[0, 2, 3]], after[[0, 2, 3]])


def test_graph_network_has_gradients_and_no_hidden_actor_inputs():
    rows = [_row('s1', 1, 3), _row('s1', 2, 3)]
    graph = allocator.PrefixGraph(rows, device=torch.device('cpu'))
    model = allocator.EventGraph(2)
    p, e = model(torch.tensor([[1., 2.], [3., 4.]]), graph)
    logp, log_not = allocator.joint_log_probability(p, e)
    loss = allocator.exactly_one_event_loss(logp, log_not, (0, 1))
    loss.backward()
    assert all(param.grad is not None and torch.isfinite(param.grad).all()
               for param in model.parameters())
    assert 'actor_id' not in allocator.PROTOCOL['source_features']


def test_must_not_count_same_person_pair_as_two_true_exits():
    row = _row('same-scene', 1, 2)
    with pytest.raises(ValueError):
        allocator.event_groups([row, row], [_credit(row, 'A')])
