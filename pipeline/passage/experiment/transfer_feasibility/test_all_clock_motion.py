from pipeline.passage.experiment.transfer_feasibility.all_clock_motion import (
    capacity, classify, clock_windows, counts,
)


def test_all_clock_includes_first_last_and_negative_windows():
    assert list(clock_windows(65)) == list(range(57))
    assert list(clock_windows(8)) == []


def test_capacity_requires_owned_expected_sign_in_both_visible_roles():
    event = dict(actor_id='a', direction='entry')
    visible = dict(before=[['outside', 0]], after=[['inside', 20]])
    before = dict(owner='a', role='outside', tick=0, root_sign=1, flow=1, mask=-1, box=0)
    after = dict(before, role='inside', tick=20)
    assert capacity([before, after], event, visible) == dict(flow=True, mask=False, box=False)
    assert not capacity([before, dict(after, owner='b')], event, visible)['flow']
    assert not capacity([before, dict(after, role='outside')], event, visible)['flow']
    assert not capacity([before, dict(after, flow=None)], event, visible)['flow']


def test_abstention_neutral_and_uncredited_are_distinct():
    assert [classify(1, p) for p in (1, -1, 0, None)] == [
        'correct', 'opposite', 'neutral_on_motion', 'unknown',
    ]
    assert classify(0, 1) == 'false_motion'
    assert classify(0, 0) == 'correct_neutral'
    row = dict(owner=None, root_sign=None, flow=None, mask=0, box=-1)
    assert counts([row]) == dict(flow={'uncredited_unknown': 1},
                                mask={'uncredited_neutral': 1},
                                box={'uncredited_signed': 1})
