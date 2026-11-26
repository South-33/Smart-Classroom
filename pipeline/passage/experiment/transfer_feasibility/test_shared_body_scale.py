import numpy as np

from pipeline.passage.experiment.transfer_feasibility import (
    ground_region_capacity as region, relative_ground_motion as relative,
    shared_body_scale as scale, surface_height_capacity as height,
)


def test_interval_support_contains_all_point_supports():
    shape=(120,160)
    cal=relative.basis(dict(origin=[.5,.2,1.6],forward=[.1,1.,.03],hfov_deg=100.),shape)
    rng=np.random.default_rng(123)
    pixels=np.arange(np.prod(shape),dtype=np.int32)[::73]
    z=rng.uniform(.0,1.,len(pixels))
    r=np.linspace(.2,.5,len(height.EDGES)-1)
    cap=(region.FLOOR@region.NORMALS.T).max(0)
    row=(pixels,z,shape,cal)
    b=scale.interval_support(scale.ray_data(*row),1.45,1.86,r)
    for h in np.linspace(1.45,1.86,29):
        p=scale.point_support(row,h,r,cap)
        assert np.all(np.minimum(p,cap)<=b+1e-8)


def test_interval_support_near_horizon_and_range_clipping():
    shape=(11,11)
    cal=relative.basis(dict(origin=[0.,0.,1.6],forward=[0.,1.,0.],hfov_deg=90.),shape)
    pixels=np.array([50,60,70,71,72])
    z=np.array([.8,1.,.9,.7,.5])
    r=np.full(len(height.EDGES)-1,.3)
    cap=(region.FLOOR@region.NORMALS.T).max(0)
    row=(pixels,z,shape,cal)
    b=scale.interval_support(scale.ray_data(*row),1.45,1.85,r)
    for h in np.linspace(1.45,1.85,21):
        p=scale.point_support(row,h,r,cap)
        assert np.all(np.minimum(p,cap)<=b+1e-8)


def test_unwitnessed_competitor_retains_lower_bound():
    e=dict(groups=[[0],[1]],rows=[dict(frame_index=0),dict(frame_index=1)],
           dt=100.,side=['outside','outside'],truth=[],credits=[['a'],['b']])
    item=dict(e=e,target=((0,),(1,)))
    p={(0,):dict(strict=True,motion_lower=0.,motion_cost=0.,clock_seconds=0.),
       (1,):dict(strict=True,motion_lower=0.,motion_cost=0.,clock_seconds=0.),
       (0,1):dict(strict=False,reason='unresolved',clock_seconds=.1)}
    result=scale.combine(item,[p],[p],dict(variance=1.,mean_gap=1.,reward=1.))
    assert result['target_witness'] and result['score']['exact_partition']
    assert result['score']['margin']<0


def test_clip_only_after_interpolated_quantile():
    # The 5th percentile interpolates across the floor cap.
    upper=np.array([[0.],[100.]])
    cap=np.array([4.])
    previous=np.quantile(np.minimum(upper,cap),.05,axis=0)
    correct=np.minimum(np.quantile(upper,.05,axis=0),cap)
    assert previous[0]<correct[0]
    assert np.allclose(scale.quantile_upper(upper,np.array([True,True]),cap),correct)


def test_potentially_invalid_pixel_uses_global_upper_not_floor_cap():
    upper=np.array([[0.],[100.],[200.]])
    cap=np.array([4.])
    b=scale.quantile_upper(upper,np.array([True,True,False]),cap)
    assert b[0]>=min(np.quantile(upper[:2],.05),cap[0])
