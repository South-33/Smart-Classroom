import numpy as np

from pipeline.passage.experiment.transfer_feasibility.trimmed_height_geometry import trimmed_upper


def test_order_statistic_ignores_fixed_contamination_budget():
    # 20 out of 100 pixels can be arbitrary. All other pixels permit root 1.
    values=np.r_[np.full(20,-9.),np.ones(80)].reshape(-1,1)
    assert trimmed_upper(values,100)[0]>=1
    # Missing valid hits does not reduce the absolute contamination budget.
    assert trimmed_upper(values[:30],100)[0]>=1
    assert trimmed_upper(values[:20],100) is None


def test_directional_bounds_are_independent_of_pixel_order():
    a=np.arange(60).reshape(30,2)
    assert np.array_equal(trimmed_upper(a,30),trimmed_upper(a[::-1],30))
