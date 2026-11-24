import pytest

from pipeline.passage.experiment.inspection_view.probe import coverage


def test_coverage_rejects_missing_or_clipped_evidence():
    row=dict(tick=0,vertex_count=10,min_z_m=-.01,max_z_m=1.7,min_image_margin=.1)
    assert coverage([row],1)['fully_in_frame']==1
    with pytest.raises(ValueError):
        coverage([row],2)
    with pytest.raises(ValueError):
        coverage([dict(row,min_image_margin=0)],1)
