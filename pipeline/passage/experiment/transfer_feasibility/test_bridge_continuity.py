import numpy as np

from pipeline.passage.experiment.transfer_feasibility.bridge_continuity import bridge_features, fit, predict
from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import LocalPath, Candidate
from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import bridge_options


def test_bridge_feature_uses_local_observations_only():
    def path(role,ticks,ids,kind):
        return LocalPath(role,kind,tuple(dict(camera_role=role,frame_index=t,bbox=[t,0,t+10,10]) for t in ticks),tuple(ids))
    local=(path('inside',range(3),range(3),'detector'),path('outside',range(4,7),range(7,10),'track'),
           path('inside',range(7),range(7),'track'))
    q=Candidate(0,1,'exit',250,500,(2,7),frozenset())
    b,=bridge_options(local,(q,))[0]
    x=bridge_features(local,q,b)
    assert x.ndim==1 and np.isfinite(x).all()
    for p in local:
        for r in p.rows:r['actor_id']='unused'
    assert np.array_equal(x,bridge_features(local,q,b))


def test_fixed_ridge_discriminates_and_uses_training_stats():
    x=np.array([[-2.,0.],[-1.,0.],[1.,0.],[2.,0.]])
    model=fit(x,np.array([0,0,1,1]))
    assert predict(model,x).tolist()[0]<.5<predict(model,x).tolist()[-1]
    assert predict(model,np.array([[0.,0.]])).item()==.5
