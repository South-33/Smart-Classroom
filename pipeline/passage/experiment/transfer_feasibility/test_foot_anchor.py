import numpy as np

from pipeline.passage.experiment.transfer_feasibility import foot_anchor as f
from pipeline.passage.training.physical_worlds import Camera


def test_ankle_interval_covers_floor_and_height_range():
    camera=dict(origin=[0.,0.,1.6],forward=[0.,1.,0.],hfov_deg=90.)
    cam=Camera('A','inside',tuple(camera['origin']),tuple(camera['forward']),90.,'test',320,240)
    x,y,_=cam.project((.1,2.,.15))
    result=f.ankle_interval(camera,(240,320),(x-.5,y-.5))
    assert result['lo']<2.<result['hi']
    assert f.ankle_interval(camera,(240,320),(159.5,119.5)) is None


def test_visible_leg_requires_owned_pixels_and_ankle_not_clipped():
    points=np.zeros((17,3))
    points[13]=[10,10,.9]; points[15]=[10,16,.8]
    mask=np.ones((24,24),bool)
    assert f.visible_leg(points,mask,(13,15))
    mask[16,10]=False
    assert not f.visible_leg(points,mask,(13,15))
    points[15]=[10,23,.8]
    assert not f.visible_leg(points,np.ones_like(mask),(13,15))


def test_stationary_requires_consecutive_and_small_motion():
    values=[dict(floor_xy=[x,0.]) for x in (0.,.03,.06,.4,.43,.46)]
    assert f.stationary(values,[0,125,250,375,500,625])==set(range(6))
    assert f.stationary(values[:3],[0,125,375])==set()
    assert f.stationary([values[0],None,values[2]],[0,125,250])==set()


def test_anchor_conflict_and_true_return():
    assert f.classify([dict(lo=1,hi=2),dict(lo=-2,hi=-1)])['conflict']
    inside=dict(lo=.3,hi=1.5,floor_xy=[0.,1.])
    outside=dict(lo=-1.5,hi=-.3,floor_xy=[0.,-1.])
    values=[inside]*3+[None]+[outside]*3+[None]+[inside]*3
    times=list(range(0,125*len(values),125))
    roots=[1.]*3+[0.]+[-1.]*3+[0.]+[1.]*3
    events=[dict(direction='exit',timestamp_ms=375),dict(direction='entry',timestamp_ms=875)]
    result=f.score_actor({('inside',0):values},times,roots,events)['stationary']
    assert result['qualified']
    assert result['transitions']==[dict(direction='exit',before_ms=250,after_ms=500),
                                   dict(direction='entry',before_ms=750,after_ms=1000)]
    assert not f.score_actor({('inside',0):values},times,roots,[])['stationary']['qualified']
