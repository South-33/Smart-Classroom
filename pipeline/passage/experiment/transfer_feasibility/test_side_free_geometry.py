import numpy as np

from pipeline.passage.experiment.transfer_feasibility import (
    ground_region_capacity as region, side_free_geometry as side,
)


def test_geometry_keeps_both_physical_sides():
    b=np.array([[0.,0.]])@region.NORMALS.T+.2
    planes,rhs,polys,_=side.geometry(b)
    assert planes.shape==(1,20,2)
    assert np.all(planes[0]@np.array([0.,.1])<=rhs[0])
    assert np.all(planes[0]@np.array([0.,-.1])<=rhs[0])
    assert polys[0][:,1].min()<0<polys[0][:,1].max()


def test_readout_skips_ambiguous_rows():
    roots=np.array([[0.,-.5],[0.,0.],[0.,.5]])
    e=dict(rows=[dict(frame_index=i) for i in range(3)],dt=100.,
           exact={str(i):p.tolist() for i,p in enumerate(roots)},
           bounds=(roots@region.NORMALS.T+.1).tolist(),groups=[[0,1,2]],
           truth=[],credits=[['a',1.]]*3)
    states=side.states_from_geometry(e)
    assert states==['outside',None,'inside']
    events=side.readout(((0,),),e,states)['events']
    assert len(events)==1 and events[0]['anchors']==[0,2]
