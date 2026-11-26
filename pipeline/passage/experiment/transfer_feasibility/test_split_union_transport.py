import numpy as np

from pipeline.passage.experiment.transfer_feasibility.split_union_transport import merge, label_map, target_metrics, decide_targets


def test_conflict_cannot_be_overwritten_by_later_vote():
    a = np.array([0, 1, 2, -1, 1], np.int16)
    b = np.array([1, 1, 1, 2, 0], np.int16)
    assert merge(a, b).tolist() == [1, 1, -1, -1, 1]
    assert merge(b, a).tolist() == [1, 1, -1, -1, 1]
    assert label_map((1, 3), [(1, np.array([[1, 1, 0]], bool)),
                              (2, np.array([[0, 1, 1]], bool))]).tolist() == [[1, -1, 2]]


def test_target_metrics_distinguish_coverage_purity_and_oracle_neighbor():
    truth = np.array([[1, 1, 1, 1, 2, 2]])
    detected = np.array([[1, 1, 1, 0, 1, 1]], bool)
    assigned = np.array([[1, 1, -1, 0, 1, 0]])
    possible = np.array([[1, 1, 1, 0, 0, 0]], bool)
    r = target_metrics(1, truth, detected, assigned, possible, 2)
    assert r['correct'] == 2 and r['wrong'] == 1 and r['conflict'] == 1
    assert r['possible_half'] and not r['half_pure']
    assert r['unsupported'] == 0 and r['visible'] == 4 and r['detected'] == 3


def test_targets_require_recovered_half_visible_and_unrepresented():
    base = dict(role='inside', tick=1, visible=10, canonical=4, all=5, represented=False)
    assert decide_targets([dict(base, actor='a'), dict(base, actor='b', represented=True),
                           dict(base, actor='c', all=4)]) == {('inside', 1, 'a')}
