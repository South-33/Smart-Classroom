import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.static_depth_probe import static_fit, ordinal


def test_fit_uses_only_training_anchors():
    depth=np.arange(18,dtype=float).reshape(3,6)+1
    anchors=[dict(x=x,y=y,axial_m=2*depth[y,x]+.5+(10 if y==2 else 0),held=y==2) for y in range(3) for x in range(6)]
    fit=static_fit(anchors,depth)
    assert fit['valid'] and fit['slope']==pytest.approx(2.) and fit['offset']==pytest.approx(.5)
    assert fit['held_corrected_median_error_m']==pytest.approx(10.)
    assert not static_fit(anchors[:10],depth)['valid']


def test_ordinal_requires_separation_and_correct_sign():
    a=dict(truth_median_m=.5,predicted_median_m=.8)
    b=dict(truth_median_m=1.,predicted_median_m=.9)
    assert ordinal(a,b)['separated'] and ordinal(a,b)['correct']
    assert not ordinal(a,dict(b,predicted_median_m=.7))['correct']
    assert not ordinal(a,dict(b,truth_median_m=.6))['separated']
