import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.native_preview import export_geometry, endpoint_hold
from pipeline.passage.experiment.contact_stepping.native_skinning import NativeSkinning


def test_export_keeps_vertices_and_frame_order(tmp_path):
    rig=dict(bind=np.eye(4)[None],points=np.array([[.123456789,1,0],[0,0,0]]),
             indices=np.zeros((2,1),int),weights=np.ones((2,1)))
    skin=NativeSkinning(rig)
    worlds=np.repeat(rig["bind"][None],3,axis=0)
    worlds[:,0,0,3]=[0,.1,-.2]
    path=tmp_path/"posed.npy"
    assert export_geometry(path,worlds,skin)<1e-6
    np.testing.assert_array_equal(np.load(path),np.stack([skin.frame(w) for w in worlds]).astype("f"))
    with pytest.raises(FileExistsError):
        export_geometry(path,worlds,skin)


def test_endpoint_hold_preserves_both_views_and_source_frame():
    source=np.full((504,1280,3),42,dtype=np.uint8)
    hold=endpoint_hold(source,57,30)
    assert np.all(source==42)
    np.testing.assert_array_equal(hold[24:],source[24:])
    np.testing.assert_array_equal(hold[:24,640:],source[:24,640:])
    assert not np.array_equal(hold[:24,:640],source[:24,:640])
