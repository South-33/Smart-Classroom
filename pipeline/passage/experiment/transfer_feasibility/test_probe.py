import shapely

from pipeline.passage.experiment.transfer_feasibility.probe import witnesses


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
