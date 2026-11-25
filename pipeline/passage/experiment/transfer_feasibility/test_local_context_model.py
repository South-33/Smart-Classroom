import numpy as np

from pipeline.passage.experiment.transfer_feasibility.local_context_model import edges, fixed_partition, raw_features
from pipeline.passage.experiment.transfer_feasibility.local_pair_evidence import PairEvidence


def test_context_uses_raw_candidates_and_replays_duplicate_decisions():
    pairs=np.array([[0,1,0],[0,2,1],[0,3,1],[1,2,1],[1,3,1],[2,3,0]])
    x=np.ones((len(pairs),42),np.float32)
    x[:,41]=pairs[:,2]
    scene=PairEvidence(('train-00','positive'),pairs,x,np.array([1,0,1,0,1,0]),
                       np.array([9,8,7,6]),[[0,3],[2]],[[1,0]])
    obs=[dict(role='inside',tick=t) for t in (0,0,1,1)]
    assert edges(fixed_partition(scene,obs,np.array([2.,-1.,-1.,-1.])))=={(0,2)}
    features=raw_features(scene)
    assert features.shape==(6,50)
    assert np.array_equal(features[:,:42],x)
    scene.labels[:]=-1
    scene.selected.clear()
    assert np.array_equal(raw_features(scene),features)
