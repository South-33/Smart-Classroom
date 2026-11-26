import numpy as np

from pipeline.passage.experiment.transfer_feasibility.relative_ground_motion import (
    basis, translation, flow_pairs, material_pairs, integrated,
)


def test_projective_translation_recovers_common_depth():
    camera=dict(origin=[0.,0.,1.6],forward=[0.,1.,.1],hfov_deg=100.)
    b=basis(camera,(240,320))
    o,f,r,u,c,k=b
    xy=np.array([[-.3,-.2],[0.,.2],[.3,.1],[-.2,.4],[.2,-.4]]*3)
    scale=3.
    p=o+scale*(f+xy[:,0,None]*r+xy[:,1,None]*u)
    delta=np.array([.06,.09,0.])
    def project(points):
        q=points-o
        return c+k*np.stack([q@r,-q@u],axis=1)/(q@f)[:,None]
    d,condition=translation(project(p),project(p+delta),b,scale)
    assert np.allclose(d,delta[:2],atol=1e-10)
    assert condition>=1.


def test_pairs_require_visible_destination_and_cycle():
    a=np.zeros((10,10),bool);a[3,3:6]=True
    b=np.zeros_like(a);b[3,4:6]=True
    fw=np.zeros((10,10,2),np.float32);fw[:,:,0]=1.
    bw=-fw.copy()
    p,q=flow_pairs(a,b,fw,bw)
    assert len(p)==2 and np.allclose(q-p,[1,0])
    maps=np.array([[33,34,1],[34,35,4],[35,36,1]],np.int32)
    p,q=material_pairs(a,b,maps,a.shape)
    assert len(p)==1 and np.allclose(q-p,[1,0])


def test_integration_counts_missing_link_without_reset():
    e={i:np.array([float(i),0.]) for i in range(3)}
    p=np.array([[5.,0.],[6.,0.],[8.,0.]])
    out,n=integrated([[0,1,2]],e,p,{(0,1):np.array([.5,0.])},'exact')
    assert n==1 and np.allclose(out[2],[2.5,0.])
