import numpy as np

from pipeline.passage.experiment.transfer_feasibility import silhouette_region as region
from pipeline.passage.training.physical_worlds import Camera


def test_ray_projection_roundtrip():
    payload = dict(origin=[2., .2, 1.6], forward=[-.5, .86, .1], hfov_deg=120.)
    payload['forward'] = (np.asarray(payload['forward']) / np.linalg.norm(payload['forward'])).tolist()
    camera = Camera('A', 'inside', tuple(payload['origin']), tuple(payload['forward']), 120., 'test', 320, 240)
    pixels = np.array([[0,0], [159,119], [319,239], [42,180]])
    for pixel, ray in zip(pixels, region.rays(payload,320,240,pixels),strict=True):
        projected = camera.project(np.asarray(payload['origin'])+2*ray)
        np.testing.assert_allclose(projected[:2],pixel+.5,atol=1e-10)
        np.testing.assert_allclose(projected[2],2.,atol=1e-10)


def test_positive_support_and_empty_mask():
    camera = dict(origin=[0.,0.,1.],forward=[0.,1.,0.],hfov_deg=90.)
    points = np.array([[0.,1.], [2.,1.], [0.,-2.]])
    valid = np.ones((1,3),bool)
    mask = np.zeros((101,101),bool)
    assert np.array_equal(region.positive_region(mask,camera,points,valid),valid)
    mask[50,50]=True
    assert region.positive_region(mask,camera,points,valid).tolist()==[[True,False,False]]


def test_empty_certified_box_prunes_only_its_cell():
    valid = np.ones((2,2),bool)
    boxes = np.array([[0,0,0,3,3], [3,3,3,5,5]])
    mask = np.zeros((5,5),bool)
    mask[4,4]=True
    assert region.negative_region(mask,valid,boxes).tolist()==[[False,True],[True,True]]


def test_temporal_propagation_keeps_only_reachable_cells():
    allowed = np.ones((3,1,21),bool)
    allowed[0,0,1:] = False
    allowed[2,0,4:] = False
    got=region.temporal_regions(allowed,[0.,50.,100.])
    assert got[0,0,0]
    assert not got[1,0,10]
    assert got[2,0,3]


def test_consumed_adapter_smoke():
    pairs = region.load_inputs()
    selected = [(r,c) for r,c in pairs if r['key'][0]=='train-04']
    assert {r['key'][1] for r,c in selected}=={'positive','retreat','counterflow'}
    spec=region.prepare_case(*selected[0])[0]
    geometry=region.build_geometry(spec)
    for row,case in selected:
        result=region.measure(row,case,geometry)
        assert result['key']==row['key']
        assert len(result['actors'])==2
        for actor in result['actors']:
            assert set(actor['arms'])=={'positive','combined','positive_temporal','combined_temporal'}
            assert all(len(v['rows'])==case['masks']['source_frames'] for v in actor['arms'].values())
            assert all(isinstance(v['valid'],bool) for v in actor['arms'].values())
