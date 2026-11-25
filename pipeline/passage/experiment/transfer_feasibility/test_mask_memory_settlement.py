from types import SimpleNamespace

from pipeline.passage.experiment.transfer_feasibility.mask_memory_settlement import assign


def test_majority_overlap_and_fixed_directional_capacity():
    scene=SimpleNamespace(retained={0,1,2,3,4,5})
    fixed={(0,2)}; scope={(1,3),(1,4),(3,5)}
    rows=[dict(edge=[1,3],score=.9),dict(edge=[1,4],score=.8),dict(edge=[3,5],score=.5)]
    groups,selected=assign(scene,fixed,scope,rows)
    assert selected=={(1,3)}
    assert groups==[[0,2],[1,3],[4],[5]]
