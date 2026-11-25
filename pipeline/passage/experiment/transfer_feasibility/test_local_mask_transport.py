import numpy as np

from pipeline.passage.experiment.transfer_feasibility.local_mask_transport import (
    clip_edges, membership, rank, silhouette, silhouette_similarity,
    transport_points, transport_similarity,
)


def test_bidirectional_transport_distinguishes_translated_mask_from_competitor():
    a=np.zeros((20,30),bool); a[5:12,4:9]=True
    b=np.zeros_like(a); b[5:12,9:14]=True
    wrong=np.zeros_like(a); wrong[5:12,15:20]=True
    f=np.zeros((20,30,2),np.float32); f[:,:,0]=5
    r=-f
    fw=transport_points(a,f,r)
    assert membership(fw,b)['hit']==1
    assert membership(fw,wrong)['hit']==0
    assert transport_similarity(membership(fw,b),membership(transport_points(b,r,f),a))==1
    assert transport_similarity(membership(fw,wrong),membership(transport_points(wrong,r,f),a))==0
    # Shape alone cannot distinguish these equal translated silhouettes.
    assert silhouette_similarity(silhouette(a),silhouette(b))==1
    assert silhouette_similarity(silhouette(b),silhouette(wrong))==1


def test_disappearing_and_cycle_inconsistent_pixels_do_not_count_as_support():
    a=np.zeros((20,30),bool); a[5:12,-5:]=True
    f=np.zeros((20,30,2),np.float32); f[:,:,0]=5
    assert clip_edges(a)==[False,False,False,True]
    assert membership(transport_points(a,f,-f),a)==dict(hit=0,cycle_support=0,in_bounds=0,conditional_hit=None)
    f[:,:,0]=-5
    support=membership(transport_points(a,f,f),a)
    assert support['in_bounds']==1 and support['cycle_support']==0 and support['hit']==0


def test_rank_requires_strict_improvement():
    assert rank({'transport':0.3},{'transport':0.7},'transport')=='correct'
    assert rank({'transport':0.7},{'transport':0.3},'transport')=='wrong'
    assert rank({'transport':0.0},{'transport':0.0},'transport')=='tie'
