import pytest

from pipeline.passage.experiment.transfer_feasibility.normal_motion import progress,evaluate


def test_signed_normal_motion_and_short_support():
    obs=[dict(owner='a',role='outside',tick=t,root_clear=True,logit=1.) for t in range(3)]
    roots={'a':[-1.,-.8,-.6]}
    assert progress([0,1,2],obs,roots,True)==pytest.approx(.4)
    assert progress([0,1,2],obs,roots,False)==pytest.approx(-.4)
    assert progress([2],obs,roots,True)==0
    assert progress([0,1,2],obs,{'a':[-1.,-1.,-1.]},True)==0


def test_lateral_arrival_cannot_supply_a_crossing():
    obs=[dict(owner='a',role='outside',tick=t,root_clear=True,logit=1.) for t in (0,2)]
    obs += [dict(owner='a',role='inside',tick=t,root_clear=True,logit=1.) for t in (3,5)]
    obs += [dict(owner='b',role='inside',tick=t,root_clear=True,logit=1.) for t in (2,5)]
    case=dict(groups=[[0,1],[2,3],[4,5]],records=[[[1,0,2],None,0],[[0,3,5],None,0],[[0,2,5],None,0]])
    r=evaluate(case,obs,{'a':[-1.,-.6,-.3,.2,.5,.8],'b':[1.]*6},[dict(direction='entry',timestamp_ms=312.5)])
    assert r['root']['selected']==[(0,1)]
    assert r['root']['score']['tp']==1 and r['root']['score']['fp']==0
