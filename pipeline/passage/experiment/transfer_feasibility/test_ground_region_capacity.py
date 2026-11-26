import numpy as np

from pipeline.passage.experiment.transfer_feasibility.ground_region_capacity import (
    NORMALS, area, feasible, grid, pair_weights, region, settle_regions, support,
)
from pipeline.passage.experiment.transfer_feasibility.relative_ground_motion import basis


def test_ray_support_keeps_known_horizontal_point():
    camera=dict(origin=[0.,0.,1.6],forward=[0.,1.,0.],hfov_deg=90.)
    cal=basis(camera,(240,320))
    mask=np.zeros((240,320),bool);mask[119:121,159:161]=True
    b=support(mask,cal)+.03
    assert np.all(np.array([0.,2.])@NORMALS.T<=b)
    assert area(region(b))>0


def test_translated_regions_intersect_and_report_conflict():
    # A small approximate disk around each observed ground position.
    shift={0:np.zeros(2),1:np.array([0.,.1])}
    b=np.stack([np.array([0.,1.])@NORMALS.T+.05,np.array([0.,1.1])@NORMALS.T+.05])
    p,s=feasible([0,1],shift,b,['inside','inside'])
    assert s==0 and area(p)>0
    assert np.all(grid(p)@NORMALS.T<=b[0]+1e-8)
    b[1]+=np.array([1.,0.])@NORMALS.T
    p,s=feasible([0,1],shift,b,['inside','inside'])
    assert len(p) and .44<s<.46


def test_shared_anchor_trial_retains_valid_crossing():
    rows=[dict(frame_index=t) for t in (0,1,8,9)]
    shift={0:np.zeros(2),1:np.array([0.,.04]),2:np.zeros(2),3:np.array([0.,.04])}
    groups=[[0,1],[2,3]];polys=[np.array([[0.,-.2]]),np.array([[0.,.2]])]
    w=pair_weights(*groups,*polys,shift,rows,62.5)
    assert w.shape==(1,1) and w[0,0]>0
    r=settle_regions(groups,polys,shift,rows,['outside']*2+['inside']*2,
                     [('a',1.)]*4,[dict(actor_id='a',direction='entry',timestamp_ms=300)],62.5)
    assert r['objective']==r['upper']>0
    assert r['actor_interval125']==dict(tp=1,fp=0,fn=0)
