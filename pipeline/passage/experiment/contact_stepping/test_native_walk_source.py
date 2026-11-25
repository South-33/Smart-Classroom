import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping import native_walk_source as n


def test_pair_clearance_preserves_clock_and_minimum_between_ticks():
    a=np.array([[0.,0.],[1.,0.]])
    b=np.array([[.5,.2],[.5,.2]])
    r=n.paired_clearance([a,b],[0.,0.],gap=0.)
    assert r["minimum_center_separation_m"]==pytest.approx(.2)
    assert not r["passed"]
    assert not n.paired_clearance([a,b],[0.,0.])["passed"]


def test_contact_does_not_credit_wrong_foot():
    data=dict(labels=["R HEEL","R FOOT LAT","R FOOT MED","L HEEL","L FOOT LAT","L FOOT MED"],
              xyz=np.array([[[.1,.1,.04],[.2,.1,.04],[.1,.2,.04],[1.1,.1,.04],[1.2,.1,.04],[1.1,.2,.04]]]),
              corners=np.array([[[0,0,0],[1,0,0],[1,1,0],[0,1,0]],
                                [[1,0,0],[2,0,0],[2,1,0],[1,1,0]]]),
              force=np.array([[[30,30,30,30],[0,0,0,0]]]))
    supported,plausible=n.contact(data)
    assert supported[0,0].all() and not supported[0,1].any()
    assert plausible.all()
    data["xyz"]=data["xyz"][:,[3,4,5,0,1,2]]
    _,plausible=n.contact(data)
    assert not plausible.any()
