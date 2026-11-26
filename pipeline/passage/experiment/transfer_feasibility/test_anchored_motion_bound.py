import cv2
import numpy as np

from pipeline.passage.experiment.transfer_feasibility.anchored_motion_bound import trajectories,owned_points,support


def test_tracks_through_sequence_without_endpoint_masks():
    rng=np.random.default_rng(8);im=np.zeros((96,96),np.uint8);im[24:64,24:64]=rng.integers(0,256,(40,40),dtype=np.uint8)
    mask=im>0;images=[cv2.warpAffine(im,np.float32([[1,0,t*2],[0,1,0]]),(96,96)) for t in range(5)]
    n,p=trajectories(images,mask)
    assert n>=10 and p.shape[1]>=10
    assert np.allclose(np.median(p[-1]-p[0],axis=0),[8,0],atol=.5)
    truth=[cv2.warpAffine(mask.astype(np.uint8),np.float32([[1,0,t*2],[0,1,0]]),(96,96))>0 for t in range(5)]
    assert owned_points(p,truth)>=10
    truth[2][:]=False
    assert owned_points(p,truth)==0


def test_reversal_support():
    actor=dict(pivot_ms=1000,retreat=True,sign=1)
    rows=[dict(t=2,sign=1,ok=True),dict(t=8,sign=-1,ok=True)]
    assert support(rows,actor,'ok')==dict(expected=True,same_direction=False)
