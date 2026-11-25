from pipeline.passage.experiment.transfer_feasibility.edge_geometry_capacity import camera, edge_support


def test_frustum_edge_requires_joint_depth_and_vertical_support():
    c=camera('inside',dict(slot_id='A',origin=[0,0,0],forward=[0,1,0],hfov_deg=90,hfov_source='test'),320,240)
    assert edge_support(c,[(.9,1.1),(.99,1.01),(-.1,.1)])==[False,True]
    assert edge_support(c,[(.9,1.1),(.99,1.01),(2.,3.)])==[False,False]
    assert edge_support(c,[(.9,1.1),(-1.01,-.99),(-.1,.1)])==[False,False]
    assert edge_support(c,[(-1.1,-.9),(.99,1.01),(-.1,.1)])==[True,False]
