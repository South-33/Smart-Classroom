import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.body_envelope import measure,screen,world_bounds


def test_rotated_envelope_contains_sampled_vertices_and_detects_obstacle():
    samples=[dict(position_m=[0,0,0],heading_xy=[1,0],actor_present=True),dict(position_m=[3,4,0],heading_xy=[0,1],actor_present=True)]
    points=np.array([[[0,-.2,0],[.7,.2,1.7]],[[3.2,4,0],[2.8,4.7,1.7]]])
    e=measure(points,samples); lo,hi,p=world_bounds(e,samples)
    assert np.all(points>=lo[:,None,:]) and np.all(points<=hi[:,None,:])
    hits=screen({'actor':(lo,hi,p)},[dict(id='wall',min_m=[2.75,4.5,0],max_m=[2.9,5,2])])
    assert hits==dict(actor=[],scenery=[(1,'actor','wall')])
    samples[1]['actor_present']=False
    assert not screen({'actor':world_bounds(e,samples)},[dict(id='wall',min_m=[2.75,4.5,0],max_m=[2.9,5,2])])['scenery']


def test_actor_overlap_and_invalid_heading():
    sample=[dict(position_m=[0,0,0],heading_xy=[1,0],actor_present=True)]
    e=dict(min_m=[-.2,-.2,0],max_m=[.2,.2,1.8]); b=world_bounds(e,sample)
    assert screen({'a':b,'b':b},[])['actor']==[(0,'a','b')]
    sample[0]['heading_xy']=[0,0]
    with pytest.raises(ValueError,match='zero heading'): world_bounds(e,sample)
