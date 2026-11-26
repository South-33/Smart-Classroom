import numpy as np

from pipeline.passage.experiment.transfer_feasibility.ground_region_capacity import NORMALS
from pipeline.passage.experiment.transfer_feasibility.joined_region_capacity import fit_join


def test_joint_fit_connects_two_observed_fragments_without_a_gap_target():
    points=np.array([[0.,.18],[0.,.06],[0.,-.06],[0.,-.18]])
    bounds=points@NORMALS.T+.03
    rows=[dict(frame_index=i) for i in range(4)]
    lookup={(0,1):{'flow':{'delta':[0.,-.12]}},
            (2,3):{'flow':{'delta':[0.,-.12]}}}
    result=fit_join([0,1],[2,3],bounds,['inside']*2+['outside']*2,
                    rows,100.,lookup,'flow')
    assert result['strict']
    assert result['measured']==2
    assert result['objective']<1e-8
    assert result['join_displacement_m']<=result['join_limit_m']
