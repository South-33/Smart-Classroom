import numpy as np

from pipeline.passage.experiment.transfer_feasibility.spatial_continuation import compatibility,assign


def test_physical_compatibility_preserves_gap_and_rejects_conflicting_overlap():
    a=(np.array([0,1]),np.array([[0.,0.],[0.,.1]]))
    b=(np.array([3,4]),np.array([[0.,.3],[0.,.4]]))
    assert compatibility(a,b) is not None
    assert compatibility(a,(np.array([1]),np.array([[.1,.1]]))) is None
    assert compatibility(a,(np.array([1]),np.array([[0.,.1]])))==0.


def test_local_continuation_competes_for_endpoint_capacity():
    records=[[[1,0,1],None,0],[[0,3,4],None,0],[[1,3,4],None,0]]
    assert assign(records,{(0,1):.6,(0,2):.1})==[(0,2)]
