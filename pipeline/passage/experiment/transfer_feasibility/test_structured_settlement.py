import numpy as np

from pipeline.passage.experiment.transfer_feasibility import structured_settlement as s


def test_equal_event_prior_and_owner_independent_design():
    obs=[dict(role='inside',tick=t,logit=1) for t in (0,2,4)]
    obs += [dict(role='outside',tick=t,logit=1) for t in (5,7,9)]
    geom=s.geometry([[10,10,20,30]]*6,[100]*6,(100,100))
    case=s.design([[0,1,2],[3],[4,5]],obs,geom)
    keys=set(case['keys'])
    assert len(keys)>1
    for key in keys:
        assert np.isclose(sum(p for k,p in zip(case['keys'],case['prior']) if k==key),1/len(keys))
    assert () in keys
    truth=[dict(direction='exit',timestamp_ms=562.5)]
    credited=[dict(o,owner='a') for o in obs]
    scores,target=s.annotate(case,truth,credited)
    credited[3]['owner']='b'
    other_scores,other_target=s.annotate(case,truth,credited)
    assert scores!=other_scores
    assert np.array_equal(target,other_target)


def test_structured_fit_prefers_correct_count_not_cover_multiplicity():
    # Two equivalent no-event assignments and one event hypothesis.
    case=dict(features=np.array([[0.],[0.],[1.]]),keys=[(),(),(('inside',5),)],
              prior=np.array([.25,.25,.5]),target=np.array([0.,0.,1.]),family='train-01',
              covers=[(),((0,1),),((0,2),)],nodes=[dict(start=0,end=0)]*3)
    m=s.fit([case])
    assert s.choose(case,m)[0]==2
