import numpy as np

from pipeline.passage.experiment.transfer_feasibility import ground_region_capacity as region
from pipeline.passage.experiment.transfer_feasibility.relative_ground_motion import basis
from pipeline.passage.experiment.transfer_feasibility.surface_height_capacity import height_support, EDGES


def test_height_support_distinguishes_vertical_band_and_exact_surface():
    cal=basis(dict(origin=[0.,0.,1.6],forward=[0.,1.,0.],hfov_deg=90.),(240,320))
    o,f,r,u,c,k=cal
    pixels=np.array([180*320+160,181*320+160])
    q=(np.column_stack((pixels%320,pixels//320))+.5-c)/k
    xyz=o+2*(f+q[:,0,None]*r-q[:,1,None]*u)
    radius=np.full(len(EDGES)-1,.2)
    band=height_support(pixels,xyz,(240,320),cal,radius,'band')
    exact=height_support(pixels,xyz,(240,320),cal,radius,'height')
    surface=height_support(pixels,xyz,(240,320),cal,radius,'surface')
    root=np.array([0.,2.])
    for b in (band,exact,surface):assert np.all(root@region.NORMALS.T<=b)
    assert region.area(region.region(band))>region.area(region.region(exact))
    assert np.allclose(exact,surface,atol=.003)
