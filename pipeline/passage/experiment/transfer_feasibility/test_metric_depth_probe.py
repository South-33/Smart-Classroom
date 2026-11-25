import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.metric_depth_probe import score_reference, slice_two


def test_depth_score_uses_axial_reference_and_rejects_wrong_owner():
    reference=dict(focal_y=100.,mask_height=80,points=[dict(x=0,y=0,axial_m=2.,owned_hit=True),dict(x=1,y=0,axial_m=2.,owned_hit=True)])
    score=score_reference(reference,np.array([[2.1,1.9]]))
    assert score['model_median_abs_error_m']==pytest.approx(.1)
    assert score['mask_median_abs_error_m']==0.
    reference['points'][0]['owned_hit']=False
    with pytest.raises(ValueError,match='ownership coverage'):
        score_reference(reference,np.array([[2.1,1.9]]))


def test_slice_preserves_world_indices_and_distance(tmp_path):
    samples=[dict(source_frame=i,world_source_frame=70+i,timestamp_ms=i*125.,position_m=[0.,i,0.],path_distance_m=3.+i) for i in range(4)]
    spec=dict(fps=8.,duration_seconds=.375,actors=[dict(trajectory=dict(samples=samples))])
    result,tick=slice_two(spec,3,tmp_path)
    assert tick==1
    s=result['actors'][0]['trajectory']['samples']
    assert [(v['source_frame'],v['world_source_frame'],v['path_distance_m']) for v in s]==[(0,72,5.),(1,73,6.)]
    assert spec['actors'][0]['trajectory']['samples'][3]['source_frame']==3
