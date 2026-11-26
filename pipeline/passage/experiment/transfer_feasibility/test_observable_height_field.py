import numpy as np

from pipeline.passage.experiment.transfer_feasibility import (
    observable_height_field as field, ground_region_capacity as region,
    relative_ground_motion as relative,
)


def test_pixel_sampling_and_supervision_are_separate():
    mask=np.ones((20,30),bool)
    pixels=field.sampled_pixels(mask)
    assert len(pixels)==field.SAMPLES
    assert np.all(np.diff(pixels)>0)
    cal=relative.basis(dict(origin=[0.,0.,1.6],forward=[0.,1.,0.],hfov_deg=90.),mask.shape)
    x=field.features(mask,pixels,np.array([.3,.7]),cal)
    assert x.shape==(len(pixels),12)
    hits=pixels[::2];xyz=np.column_stack((np.zeros((len(hits),2)),np.ones(len(hits))))
    y=field.targets(pixels,hits,xyz)
    assert np.all(y[::2]==1.) and np.isnan(y[1::2]).all()


def test_margin_covers_training_roots_without_shrinking_regions():
    roots=np.array([[.5,.2],[-.1,-.5]])
    raw=roots@region.NORMALS.T-.1
    item=dict(e=dict(exact={str(i):p.tolist() for i,p in enumerate(roots)}))
    margin=field.expansion([item],[raw])
    assert np.all(margin>=0)
    assert np.all(roots@region.NORMALS.T<=raw+margin)
