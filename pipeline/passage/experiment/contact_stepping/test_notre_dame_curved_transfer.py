import numpy as np

from pipeline.passage.experiment.contact_stepping.notre_dame_curved_transfer import transfer


def test_transfer_reuses_frozen_geometry_and_rejects_new_penetration():
    ref=np.array([[-.1,0.,.03],[.05,-.04,.04],[.05,.04,.04],[.1,0.,.03]])
    v=np.array([[-.1,-.1,0.],[.1,-.1,0.],[.1,.1,0.],[-.1,.1,0.]])
    shape=dict(reference=ref.tolist(),vertices=v.tolist())
    corners=np.array([[[1.,-1.,0.],[-1.,-1.,0.],[-1.,1.,0.],[1.,1.,0.]]])
    analog=np.zeros((25,6,5))
    analog[:,2]=-300
    data=dict(corners=corners,analog=analog,plate_channels=np.arange(6)[None],
              origins=np.zeros((1,3)),xyz=np.broadcast_to(ref,(25,4,3)).copy(),
              labels=["RFCC","RFM1","RFM5","RDP1"])
    common=(np.zeros(3),np.array([0.,0.,1.]))
    assert transfer(shape,data,common,-1,"R",[1])["passed"]
    data["xyz"][:,:,2]-=.020
    row=transfer(shape,data,common,-1,"R",[1])
    assert row["cluster"]["passed"] and row["toe"]["passed"]
    assert not row["contact"]["passed"] and not row["passed"]
    np.testing.assert_array_equal(shape["vertices"],v)
