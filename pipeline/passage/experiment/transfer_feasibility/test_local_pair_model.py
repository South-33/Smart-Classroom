import numpy as np

from pipeline.passage.experiment.transfer_feasibility.local_pair_model import partition


def test_duplicate_complete_link_preserves_distinct_masks_and_capacity():
    obs=[dict(role='inside',tick=t) for t in (0,0,0,1,1)]
    pairs=np.array([[0,1,0],[0,2,0],[1,2,0],[0,3,1],[0,4,1],[2,3,1],[2,4,1]])
    groups,dropped=partition(obs,pairs,np.array([2,1,-1,3,-1,-1,3]),np.array([10,8,7,9,9],dtype=np.uint64))
    assert dropped==[(1,0)]
    assert groups==[[0,3],[2,4]]
