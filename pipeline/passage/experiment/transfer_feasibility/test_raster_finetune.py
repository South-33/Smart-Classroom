import numpy as np
import pytest

from pipeline.passage.experiment.transfer_feasibility.raster_finetune import samples, frame_scores


def test_matched_image_and_disconnected_targets():
    masks=np.zeros((2,240,320),bool)
    masks[0,10:20,10:20]=True
    masks[0,30:40,10:20]=True
    masks[1,20:22,11:15]=True
    a=samples(np.zeros((240,320,3),np.uint8),masks)
    assert a['polygon']['img'] is a['raster']['img']
    assert a['polygon']['masks'].shape==(1,160,160)
    assert len(a['polygon']['cls'])==1
    assert len(a['raster']['cls'])==2
    assert np.array_equal(a['raster']['masks'].numpy()[:,40:280],masks)
    assert a['raster']['bboxes'][0,3]>a['polygon']['bboxes'][0,3]


def test_distinct_mask_scoring_counts_duplicates_merges_and_empty_false_masks():
    t=np.zeros((2,20,20),bool);t[0,:5,:5]=True;t[1,5:10,:5]=True
    c=frame_scores(t,[t[0],t[0],t[1],t.any(axis=0)])
    assert c['matched']==2 and c['unmatched']==2
    assert c['duplicates']==1 and c['merges']==1 and c['impure']==1
    assert c['multi_small16_matched']==2
    assert frame_scores(t[:0],[t[0]])['empty_fp']==1
    with pytest.raises(ValueError,match='empty predicted'):
        frame_scores(t,[np.zeros_like(t[0])])
