import numpy as np
import pytest

from pipeline.passage.experiment.orphan_negative_relearn.information_probe import auc


def test_auc_uses_one_dimensional_event_scores_only():
    assert auc(np.array([.8, .9, .1]), np.array([True, True, False])) == 1.0
    with pytest.raises(ValueError, match="one score"):
        auc(np.array([[.8], [.9]]), np.array([True, False]))
