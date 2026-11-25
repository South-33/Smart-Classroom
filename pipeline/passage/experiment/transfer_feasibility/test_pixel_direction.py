import numpy as np

from pipeline.passage.experiment.transfer_feasibility import pixel_direction as p
from pipeline.passage.training.physical_worlds import Camera


def test_plane_direction_is_height_invariant():
    c=Camera('A','inside',(0,0,2),(0,1,0),90,'test',320,240)
    for height in (0.,1.):
        xy=np.array([c.project((x,y,height))[:2] for x,y in ((0,2),(.2,2.1))])
        projected,valid=p.plane(c,xy)
        assert valid.all()
        assert np.allclose(p.unit_direction(np.diff(projected,axis=0)),[2/np.sqrt(5),1/np.sqrt(5)])


def test_transport_support_and_uncertain_boundary():
    c=Camera('A','inside',(0,0,2),(0,1,0),90,'test',320,240)
    mask=np.zeros((240,320),bool); mask[180:200,140:160]=True
    target=np.roll(mask,5,axis=1)
    f=np.zeros((240,320,2),np.float32); f[:,:,0]=5
    r=p.pixels(c,mask,target,f,-f)
    assert r['supported']==400
    assert p.contrary(r['direction'],'inside',True)
    assert p.pixels(c,mask,target,f,f)['direction'] is None
    rows=[dict(start=i,end=i+1,direction=r['direction']) for i in range(3)]
    assert p.boundary(rows,'inside',True)
    assert not p.boundary(rows[:2],'inside',True)
