import numpy as np

from pipeline.passage.experiment.transfer_feasibility.material_motion_shape import (
    surface_pairs, surface_translation,
)
from pipeline.passage.experiment.transfer_feasibility.relative_ground_motion import basis, translation


def test_variable_depth_recovers_rigid_translation():
    cal=basis(dict(origin=[0.,0.,1.6],forward=[0.,1.,.1],hfov_deg=100.),(240,320))
    o,f,r,u,c,k=cal
    xy=np.array([[-.3,-.2],[0.,.2],[.3,.1],[-.2,.4],[.2,-.4]]*3)
    depth=np.linspace(1.5,4.,len(xy))
    p=o+depth[:,None]*(f+xy[:,0,None]*r+xy[:,1,None]*u)
    delta=np.array([.06,.09,0.])
    def project(points):
        q=points-o
        return c+k*np.stack([q@r,-q@u],axis=1)/(q@f)[:,None]
    src,dst=project(p),project(p+delta)
    measured,_=surface_translation(src,dst,depth,cal)
    assert np.allclose(measured,delta[:2],atol=1e-10)
    assert not np.allclose(translation(src,dst,cal,depth.mean())[0],delta[:2],atol=1e-4)
    assert np.allclose(surface_translation(src,dst,np.full(len(src),3.),cal)[0],
                       translation(src,dst,cal,3.)[0])


def test_surface_pairs_reject_pixels_without_visible_hit():
    cal=basis(dict(origin=[0.,0.,1.6],forward=[0.,1.,0.],hfov_deg=90.),(10,10))
    src=np.array([[1.5,1.5],[2.5,1.5],[3.5,1.5],[4.5,1.5]])
    p=np.array([11,13],np.int32)
    xyz=np.array([[0.,2.,1.],[0.,3.,1.]])
    a,b,z=surface_pairs((src,src+1),(p,xyz),(10,10),cal)
    assert np.array_equal(a,src[[0,2]])
    assert np.array_equal(b,a+1)
    assert np.allclose(z,[2.,3.])
