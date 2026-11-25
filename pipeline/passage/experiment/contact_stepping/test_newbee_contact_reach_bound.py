import numpy as np

from pipeline.passage.experiment.contact_stepping.newbee_contact_reach_bound import audit,propagate


def test_velocity_can_make_individually_possible_intervals_incompatible():
    dt=np.array([.016])
    assert propagate(np.array([0.,.02]),np.array([0.,.02]),dt) is None
    lo,hi=propagate(np.array([0.,.006]),np.array([.004,.012]),dt)
    np.testing.assert_allclose(lo,[0.,.006])
    np.testing.assert_allclose(hi,[.004,.012])


def test_height_bound_rejects_unreachable_floor_contact_even_with_xy_relaxation():
    hip=np.tile([0.,0.,.8],(20,1))
    knee=np.tile([0.,0.,.4],(20,1))
    ankle=np.tile([0.,0.,0.],(20,1))
    support=np.ones(20,dtype=bool)
    dt=np.full(19,.016)
    assert audit(hip,knee,ankle,np.zeros(20),support,dt)["passed"]
    row=audit(hip,knee,ankle,np.full(20,.04),support,dt)
    assert row["floor_reach_speed_feasible"]
    assert not row["passed"] and row["optimistic_contact_fraction"]==0
    row=audit(hip,knee,ankle,np.full(20,-.10),support,dt)
    assert not row["passed"] and row["instantaneous_impossible_ticks"]==20
