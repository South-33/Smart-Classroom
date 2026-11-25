import math

import numpy as np

from pipeline.passage.experiment.contact_stepping.contact_first import pelvis, schedule, screen_motion


def test_constant_pressure_is_stationary():
    p = np.repeat([[2., -1.]], 121, axis=0)
    assert np.allclose(pelvis(p, 60), p)


def test_alternating_contacts_and_derived_balance():
    start = ((0., 0.), math.pi/2)
    commands = [((0., y), math.pi/2) for y in (.2, .5, .8, .8)]
    data = schedule(start, commands)
    assert [s['leg'] for s in data['landings']] == [0, 1, 0, 1]
    assert all(s['end']-s['start']==22 for s in data['landings'])
    assert data['support'].any(1).all()
    root, result = screen_motion(data, 60)
    assert result['passed'], result
    assert np.allclose(root[[0, -1]], [[0., 0.], [0., .8]])
    assert np.allclose(data['xy'][-1].mean(0), [0., .8])


def test_invalid_long_travel_rejected():
    start = ((0., 0.), math.pi/2)
    data = schedule(start, [((0., 1.3), math.pi/2)]*2)
    _, result = screen_motion(data, 60)
    assert not result['checks']['travel']
    assert not result['passed']
