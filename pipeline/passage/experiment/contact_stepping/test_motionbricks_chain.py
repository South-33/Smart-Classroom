import numpy as np
import pytest

from pipeline.passage.experiment.contact_stepping.motionbricks_chain import request, place, join, crossings


def test_placed_common_seam_and_return_truth():
    neutral=np.eye(4)[None,None]
    a=[-.8,0,0];b=[.5,0,0];c=[-.8,.2,180]
    spec=request([.5,0,180],[-.8,0,180],16)
    assert spec["x_m"]==pytest.approx(1.3)
    first=np.concatenate((place(neutral,a),place(neutral,b)))
    second=np.concatenate((place(neutral,b),place(neutral,c)))
    chain,seams=join([first,second])
    assert len(chain)==3 and seams[0]["tick"]==1
    events,settled=crossings(chain[:,0,:3,3])
    assert [e["direction"] for e in events]==["entry","exit"] and settled==[-1,1,-1]
    with pytest.raises(ValueError,match="seam"):
        join([first,first])


def test_plane_chatter_is_not_a_settled_traversal():
    root=np.array([[-.5,1,0],[-.01,1,0],[.01,1,0],[-.5,1,0]])
    events,settled=crossings(root)
    assert len(events)==2 and settled==[-1]
