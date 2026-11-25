from pipeline.passage.experiment.transfer_feasibility.interval_path_capacity import LocalPath
from pipeline.passage.experiment.transfer_feasibility.reciprocal_instance_witness import simultaneous,supports


def test_simultaneous_evidence_respects_resources_geometry_and_anchors():
    def row(t,x):return dict(frame_index=t,bbox=[x,0,x+10,10])
    a=LocalPath('inside','track',tuple(row(t,0) for t in range(5)),(0,1,2,3,4))
    b=LocalPath('inside','detector',tuple(row(t,20) for t in range(5)),(0,5,6,7,8))
    raw={**dict(zip(a.resources,a.rows)),**dict(zip(b.resources[1:],b.rows[1:]))}
    raw[6]=row(2,1)  # distinct resource, but overlapping box
    anchored,full=simultaneous(a,b,375,125,raw)
    assert anchored==[(1,1,5),(3,3,7)]
    assert full==[(1,1,5),(3,3,7),(4,4,8)]
    assert not supports([dict(anchored=anchored)])
    assert supports([dict(anchored=full)])
    assert simultaneous(a,b,125,375,raw)[0]==[]
