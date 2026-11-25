import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.emergence_alias import same_side,pixel_difference


def test_same_side_preserves_clock_presence_and_exact_visible_suffix():
    samples=[dict(position_m=[2.,y,0.],heading_xy=[0.,1.],path_distance_m=i*.2,
                  source_frame=i,timestamp_ms=i*125,actor_present=True)
             for i,y in enumerate((-.1,.1,.3,.5))]
    spec=dict(actors=[dict(actor_id="first",trajectory=dict(samples=samples))])
    rows=same_side(spec,"first",2)["actors"][0]["trajectory"]["samples"]
    assert all(r["position_m"][1]>0 and r["actor_present"] for r in rows)
    assert rows[2:]==samples[2:]
    assert rows[0]["timestamp_ms"]==0 and samples[0]["position_m"][1]==-.1
    assert rows[0]["path_distance_m"]==samples[2]["path_distance_m"]
    with pytest.raises(ValueError,match="inside"):
        same_side(spec,"first",1)


def test_exact_rgb_requires_all_channels_to_match():
    a=np.zeros((2,3,3),dtype=np.uint8)
    b=a.copy()
    assert pixel_difference(a,b)["changed_pixels"]==0
    b[0,1,2]=1
    assert pixel_difference(a,b)==dict(changed_pixels=1,pixels=6,max_delta=1,sum_abs=1)
