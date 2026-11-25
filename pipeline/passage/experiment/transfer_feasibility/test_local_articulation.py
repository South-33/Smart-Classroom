import numpy as np

from pipeline.passage.experiment.transfer_feasibility.local_articulation import (
    compare, measure_pair, segments, visible_points,
)


def test_joint_evidence_excludes_clipped_and_invisible_points():
    points = np.zeros((17,3))
    points[5] = [3,3,.8]
    points[6] = [6,3,.8]
    points[7] = [0,3,.9]  # clipped coordinate
    points[8] = [5,6,.2]  # uncertain
    points[11] = [3,7,.9]  # outside mask
    points[12] = [6,7,.8]
    mask = np.ones((10,10),bool); mask[7,3] = False
    valid = visible_points(points,mask)
    assert np.flatnonzero(valid).tolist()==[5,6,12]
    assert segments(points,valid)=={0,3}


def test_articulation_is_translation_invariant_but_travel_is_not():
    a=np.zeros((17,3)); a[5,:2]=[2,2]; a[6,:2]=[6,2]
    b=a.copy(); b[:,:2]+=10
    c=a.copy(); c[6,:2]=[2,6]
    measured=measure_pair((a,{0}),(b,{0}),1,20.)
    other=measure_pair((a,{0}),(c,{0}),1,20.)
    assert measured[0]['angle']==0.
    assert measured[0]['displacement']>0.
    assert compare(other,measured)=={'angle':'correct','displacement':'wrong'}


def test_different_visible_segments_are_not_comparable():
    assert compare({0:{'angle':0.,'displacement':0.}}, {1:{'angle':0.,'displacement':0.}})=={
        'angle':'unavailable','displacement':'unavailable'}
    assert measure_pair(None,None,1,20.)=={}
