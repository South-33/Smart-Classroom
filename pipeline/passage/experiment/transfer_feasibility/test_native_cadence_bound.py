from copy import deepcopy

import pytest

from pipeline.passage.experiment.transfer_feasibility.native_cadence_bound import paired_spec


def test_native_clock_changes_only_sampling():
    a=dict(fps=8,actors=[dict(trajectory=dict(samples=[dict(source_frame=0,position_m=[0,0]),dict(source_frame=1,position_m=[0,1])]))])
    b=deepcopy(a);b['fps']=16;b['actors'][0]['trajectory']['samples']=[dict(source_frame=i,position_m=[0,i/2]) for i in range(3)]
    assert paired_spec(a,b)
    b['actors'][0]['trajectory']['samples'][-1]['position_m']=[0,2]
    with pytest.raises(ValueError,match='even sample'):paired_spec(a,b)
