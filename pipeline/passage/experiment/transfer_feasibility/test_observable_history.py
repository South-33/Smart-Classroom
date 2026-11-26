from types import SimpleNamespace

import pytest

from pipeline.passage.experiment.transfer_feasibility.observable_history import (
    reach, reciprocal, conflict, exact_extent,
)


def rows():
    return [dict(index=i,camera_role=r,frame_index=t) for i,(r,t) in enumerate(
        [('inside',0),('inside',0),('inside',1),('inside',1),('inside',3),('outside',0)])]


def test_reach_keeps_null_and_transitive_history():
    rr=rows()
    extent=reach(rr,{(0,2),(2,4)})
    assert extent==([0,0,0,1,0,0],[3,0,3,1,3,0])
    assert conflict(extent,SimpleNamespace(anchors=(0,5),lo_ms=0,hi_ms=125),62.5)
    assert not conflict(extent,SimpleNamespace(anchors=(1,5),lo_ms=0,hi_ms=125),62.5)
    with pytest.raises(ValueError):
        reach(rr,{(0,5)})


def test_mutual_best_does_not_force_ties_or_expensive_links():
    rr=rows()
    costs={(0,2):(62.5,.2),(0,3):(62.5,.2),(1,2):(62.5,.3),
           (1,3):(62.5,.1),(2,4):(125,.85),(3,4):(125,.4)}
    all_,selected=reciprocal(rr,costs,125)
    assert all_==set(costs)-{(2,4)}
    assert selected=={(1,3),(3,4)}
    assert reciprocal(rr,costs,62.5)[1]=={(1,3)}


def test_exact_history_labels_duplicates_but_not_unknowns():
    rr=rows()
    credits=[('a',1.),('a',.9),('a',.8),('b',.6),('a',1.),('a',1.)]
    extent,known=exact_extent(rr,[[0,2,4],[5]],credits)
    assert known==[True,True,True,False,True,True]
    assert extent==([0,0,0,1,0,0],[3,3,3,1,3,0])
