from types import SimpleNamespace

import numpy as np

from pipeline.passage.experiment.transfer_feasibility import duplicate_capacity as d


def test_exact_duplicate_repair_preserves_distinct_owners_and_unknown():
    obs=[dict(role='inside',tick=0,owner=o) for o in ('a','a','b',None,None)]
    assert d.exact_duplicate_kept(obs,[4,8,2,1,1])==[1,2,3,4]


def test_exact_temporal_repair_can_restore_dropped_row():
    scene=SimpleNamespace(pairs=np.array([[0,1,0],[0,2,1],[1,2,1],[1,3,1]]),
                          labels=np.array([0,1,0,1]))
    assert d.exact_temporal(scene,[0,1,2,3])==[[0,2],[1,3]]
