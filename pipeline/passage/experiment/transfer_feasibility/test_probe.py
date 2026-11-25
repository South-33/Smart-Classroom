import numpy as np
import shapely

from pipeline.passage.experiment.transfer_feasibility.probe import transitions, witnesses


def test_crossing_and_same_side_are_separate_hypotheses():
    floor=shapely.box(-2,-2,2,2)
    rays=[(0.,0.,0.,0.,-1.),(1.,0.,0.,0.,1.)]
    result=witnesses(rays,floor,(-.5,.5))
    assert set(result)=={'entry_once'}
    assert result['entry_once']['peak_speed_mps']<=2
    assert result['entry_once']['min_swept_clearance_m']>=.2
    assert not witnesses(rays,floor,(.5,1.5))


def test_ambiguous_scale_gives_two_verified_witnesses():
    floor=shapely.box(-2,-2,2,2)
    rays=[(0.,0.,.5,0.,-1.),(1.,0.,.5,0.,-1.)]
    result=witnesses(rays,floor,(-.5,.5))
    assert set(result)=={'outside_zero','inside_zero','entry_once','exit_once'}
    assert result['inside_zero']['peak_speed_mps']==0
    assert result['outside_zero']['peak_speed_mps']==0


def test_speed_cap_and_swept_floor_are_enforced():
    floor=shapely.box(-2,-2,2,2)
    rays=[(0.,0.,0.,0.,-1.),(.125,0.,0.,0.,1.)]
    assert not witnesses(rays,floor,(-.5,.5))
    floor=shapely.box(-2,-2,2,2).difference(shapely.box(-.5,-.05,.5,.05))
    assert not witnesses([(0.,0.,0.,0.,-1.),(1.,0.,0.,0.,1.)],floor,(-1.,1.))


def test_clearance_certificate_preserves_exact_segment_checks():
    # Deep interior, long segment across a hole, grazing the hole, and an
    # exterior endpoint. Compare the complete ordered transition arrays.
    floor=shapely.box(-2,-2,2,2).difference(shapely.box(-.3,-.3,.3,.3))
    a=np.array([[-1.,-1.],[-1.,0.],[-1.,.49],[-1.,.5],[-2.5,0.]])
    b=np.array([[-.8,-1.],[1.,0.],[1.,.49],[1.,.5],[1.,1.]])
    i,j,change,speed=transitions(a,b,2.,floor,(-2.,2.))
    expected=[]
    for u,p in enumerate(a):
        for v,q in enumerate(b):
            segment=shapely.LineString([p,q])
            if np.linalg.norm(p-q)<=4.+1e-8 and floor.covers(segment) and segment.distance(floor.boundary)>=.2-1e-8:
                expected.append((u,v,int(q[1]>0)-int(p[1]>0),np.linalg.norm(p-q)/2.))
    assert list(zip(i,j,change,strict=True))==[x[:3] for x in expected]
    np.testing.assert_allclose(speed,[x[3] for x in expected],rtol=0,atol=1e-12)


def test_incomplete_path_can_start_in_band_and_cross_plane_without_completion():
    floor=shapely.box(-2,-2,2,2)
    rays=[(0.,0.,0.,0.,-1.),(1.,0.,0.,0.,1.)]
    nodes=[np.array([[0.,-.3],[0.,-.1]]),np.array([[0.,.3],[0.,.1]])]
    strict=witnesses(rays,floor,(-.5,.5),nodes=nodes)
    result=witnesses(rays,floor,(-.5,.5),nodes=nodes,include_incomplete=True)
    assert strict=={'entry_once':result['entry_once']}
    assert 'outside_or_band' in result and 'inside_or_band' in result
    assert all(p[1]<.2 for p in result['outside_or_band']['points'])
    assert all(p[1]>-.2 for p in result['inside_or_band']['points'])


def test_incomplete_cannot_reach_both_clear_sides():
    floor=shapely.box(-2,-2,2,2)
    rays=[(0.,0.,0.,0.,-1.),(1.,0.,0.,0.,1.)]
    nodes=[np.array([[0.,-.3]]),np.array([[0.,.3]])]
    assert set(witnesses(rays,floor,(-.5,.5),nodes=nodes,include_incomplete=True))=={'entry_once'}
