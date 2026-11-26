import numpy as np

from pipeline.passage.experiment.transfer_feasibility.admission_pixel_capacity import frame_capacity, summarize


def mask(*indices):
    x = np.zeros((1, 6), bool)
    x[0, list(indices)] = True
    return x


def test_mixed_omitted_mask_can_add_unrepresented_actor():
    actors, rows = frame_capacity(np.array([mask(0, 1), mask(1, 2, 3, 4)]),
        np.array([True, False]), {'a': mask(0, 1, 2), 'b': mask(3, 4)}, {'a'})
    assert actors['a'] == dict(visible=3, canonical=2, all=3, represented=True)
    assert actors['b'] == dict(visible=2, canonical=0, all=2, represented=False)
    assert rows[0]['added'] == {'a': 1, 'b': 2}
    rows[0].update(kind='low_credit', adds_unrepresented_actor=True)
    result = summarize(list(actors.values()), rows)
    assert result['slots']['unrepresented_half_coverage_recovered'] == 1
    assert result['groups']['low_credit']['multiple_new_actors'] == 1


def test_contained_row_and_empty_frame():
    actors, rows = frame_capacity(np.array([mask(0, 1, 2), mask(0, 1)]),
        np.array([True, False]), {'a': mask(0, 1)}, {'a'})
    assert rows[0]['contained_by_other'] and rows[0]['new_human_pixels'] == 0
    assert actors['a']['canonical'] == actors['a']['all'] == 2
    actors, rows = frame_capacity(np.empty((0, 1, 6), bool), np.array([], bool), {'a': mask(0)}, set())
    assert not rows and actors['a']['all'] == 0
