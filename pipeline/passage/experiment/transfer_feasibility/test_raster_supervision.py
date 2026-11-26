import numpy as np

from ultralytics.data.dataset import YOLODataset
from pipeline.passage.experiment.transfer_feasibility.raster_supervision import (
    historical_rasters, raster_sample,
)


def test_raster_preserves_disjoint_components_and_small_instances():
    masks=np.zeros((3,240,320),bool)
    masks[0,10:20,20:30]=True
    masks[0,50:60,20:30]=True
    masks[1,30:32,24:27]=True
    image=np.zeros((240,320,3),np.uint8)
    a=raster_sample(image,masks)
    assert a['img'].shape==(3,640,640)
    assert np.array_equal(a['masks'].numpy()[:,40:280],masks[:2])
    assert np.allclose(a['bboxes'][0],[(20+30)/640,(50+100)/640,10/320,50/320])
    old,ids=historical_rasters(masks)
    assert ids=={0}
    assert not old[1].any() and not old[2].any()
    assert not np.array_equal(old[0],masks[0])


def test_empty_images_and_collated_target_order():
    image=np.zeros((240,320,3),np.uint8)
    masks=np.zeros((1,240,320),bool)
    masks[0,15,30]=True
    a=raster_sample(image,masks)
    b=raster_sample(image,np.zeros_like(masks))
    batch=YOLODataset.collate_fn([b,a])
    assert batch['img'].shape==(2,3,640,640)
    assert batch['masks'].shape==(1,320,320)
    assert batch['batch_idx'].tolist()==[1]
    assert batch['masks'].sum()==1
    assert (batch['bboxes'][:,2:]>0).all()
