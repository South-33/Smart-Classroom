import numpy as np

from pipeline.passage.experiment.transfer_feasibility.path_continuity import (
    Segment, calibration, covers, fit_anchors, fit_path, interval, split_run,
)


def rectangle(lo,hi):
    return np.array([[lo,-.01],[hi,-.01],[hi,.01],[lo,.01]])


def test_pairwise_witnesses_cannot_use_two_different_middle_anchors():
    a,b,c=rectangle(0.,.01),rectangle(0.,2.),rectangle(1.99,2.)
    target=np.zeros((1,2));weight=np.ones(1);limit=np.array([.6])
    assert fit_anchors([a,b],target,weight,limit)['strict']
    assert fit_anchors([b,c],target,weight,limit)['strict']
    whole=fit_anchors([a,b,c],np.zeros((2,2)),np.ones(2),np.full(2,.6))
    assert whole['reason']=='outer_empty'


def test_path_transforms_motion_shape_and_keeps_unmeasured_gap_flexible():
    v=np.array([1.,0.])
    a=Segment([0,1],rectangle(0.,.01),np.array([.1,0.]),v,v)
    b=Segment([2,3],rectangle(.2,.21),np.array([.1,0.]),v,v)
    rows=[dict(frame_index=i) for i in range(4)]
    result=fit_path([a,b],rows,100.)
    assert result['strict'] and 0.<=result['motion_lower']<=result['motion_cost']<1e-8
    assert split_run([0,1,2,3],{(0,1):v,(1,2):None,(2,3):v})==[[0,1],[2,3]]


def test_complete_covers_and_null_calibration():
    paths=[(0,),(1,),(2,),(0,1),(1,2),(0,1,2)]
    assert set(covers(3,paths))=={((0,),(1,),(2,)),((0,1),(2,)),
                                ((0,),(1,2)),((0,1,2),)}
    result=dict(target=((0,1),(2,)),partitions=[
        dict(paths=((0,),(1,),(2,)),links=0,motion_cost=0.,clock_seconds=0.),
        dict(paths=((0,1),(2,)),links=1,motion_cost=0.,clock_seconds=1.),
        dict(paths=((0,),(1,2)),links=1,motion_cost=1.,clock_seconds=1.),
        dict(paths=((0,1,2),),links=2,motion_cost=3.,clock_seconds=2.)],
        failed_segments=[],target_supported=True,unresolved_paths=0,
        velocity_error_samples=[1.],clock_samples=[1.])
    for p in result['partitions']:p['motion_lower']=p['motion_cost']
    cal=calibration([result])
    assert cal['valid'] and 1.<cal['reward']<4.
    result['partitions'][2]['motion_cost']=0.
    result['partitions'][2]['motion_lower']=0.
    assert not interval(result,cal)['valid']


def test_positive_motion_cost_has_tight_dual_bound():
    a,b=rectangle(0.,.01),rectangle(1.,1.01)
    r=fit_anchors([a,b],np.zeros((1,2)),np.array([4.]),np.array([2.]))
    assert r['strict']
    assert np.isclose(r['motion_lower'],.5*4*.99**2,atol=1e-5)
    assert r['motion_cost']-r['motion_lower']<1e-5
