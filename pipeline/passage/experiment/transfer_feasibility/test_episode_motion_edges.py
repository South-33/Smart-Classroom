import numpy as np

from pipeline.passage.experiment.transfer_feasibility import episode_motion_edges as e


def test_profile_reveals_lateral_motion_without_owner():
    obs=[dict(tick=t,logit=1) for t in (0,2,4)]
    g=e.geometry([[0,10,10,30],[10,10,20,30],[20,10,30,30]],[100]*3,(100,100))
    endpoint,history=e.profile([0,1,2],obs,g,True)
    assert len(history)>len(endpoint)
    assert np.isclose(history[-5],.05)
    assert np.isclose(history[-4],0)


def test_features_ignore_actor_credit():
    obs=[dict(role='inside',tick=t,logit=1,owner='a') for t in (0,2,4)]
    obs += [dict(role='outside',tick=t,logit=1,owner='a') for t in (5,7,9)]
    g=e.geometry([[10,10,20,30]]*6,[100]*6,(100,100))
    event=[dict(actor_id='a',direction='exit',timestamp_ms=562.5)]
    x=e.prepare([[0,1,2],[3,4,5]],obs,g,event)
    obs[3]['owner']='b'
    y=e.prepare([[0,1,2],[3,4,5]],obs,g,event)
    assert x['labels']==[1] and y['labels']==[0]
    for mode in x['features']:
        assert np.array_equal(x['features'][mode],y['features'][mode])
