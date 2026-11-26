import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.visible_geometry import (
    tight_box, make_data, gap_routes, link_census,
)


def test_tight_box_is_exclusive_and_nonempty():
    m=np.zeros((6,8),bool);m[2:5,3:7]=True
    assert tight_box(m).tolist()==[3,2,7,5]
    with pytest.raises(ValueError,match='empty'):
        tight_box(np.zeros_like(m))


def test_make_data_preserves_empty_frames():
    data=dict(rows=[{}, {}, {}],masks=np.zeros((1,2),np.uint8))
    r=(np.array([1,2],np.uint8),np.array([0,0,1,1]),.5,('a',.9))
    d,c=make_data(data,[[],[r],[]])
    assert d['offsets'].tolist()==[0,0,1,1]
    assert c==[('a',.9)]


def test_pure_route_distinguishes_wrong_owner_bridge():
    rows=[dict(index=i,camera_role='inside',frame_index=i) for i in range(4)]
    credits=[('a',.9),('b',.9),('a',.9),('a',.9)]
    costs={(0,1):(62.5,.2),(1,2):(62.5,.2),(2,3):(62.5,.2),
           (0,2):(125,.9),(1,3):(125,.9)}
    gap=dict(role='inside',owner='a',break_=dict(ticks=[0,3]))
    assert gap_routes(rows,credits,costs,gap,62.5)['125']==dict(pure_route=False,any_route=True)
    c=link_census(rows,costs,credits,[[0,2,3],[1]])['125']
    assert c['desired']==2 and c['desired_accepted']==1
    assert c['same']==1 and c['different']==2
    assert c['desired_with_wrong_competitor']==0
    costs[0,2]=(125,.2)
    assert gap_routes(rows,credits,costs,gap,62.5)['125']['pure_route']
    assert link_census(rows,costs,credits,[[0,2,3],[1]])['125']['desired_with_wrong_competitor']==1
