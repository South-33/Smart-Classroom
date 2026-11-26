import numpy as np

from pipeline.passage.experiment.transfer_feasibility.ground_region_capacity import NORMALS
from pipeline.passage.experiment.transfer_feasibility.region_scaled_motion import depth_interval
from pipeline.passage.experiment.transfer_feasibility.relative_ground_motion import basis


def test_region_scale_uses_depth_interval_not_side_or_exact_root():
    cal=basis(dict(origin=[0.,0.,1.6],forward=[0.,1.,0.],hfov_deg=90.),(240,320))
    b=np.array([0.,2.])@NORMALS.T+.2
    lo,hi=depth_interval(b,cal)
    assert np.allclose([lo,hi],[1.8,2.2])
    assert np.isclose((lo+hi)/2,2.)
    assert depth_interval(np.full(16,-1.),cal) is None
