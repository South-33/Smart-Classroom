import numpy as np

from pipeline.passage.experiment.contact_stepping.hold_sole_probe import evaluate, measure


def test_bvh_local_rotation_order_and_child_translation():
    joints = {
        "root": (None, np.zeros(3), ["Zrotation","Xrotation"], slice(0,2)),
        "child": ("root", np.array([0.,1.,0.]), [], slice(2,2)),
    }
    poses = evaluate(joints, np.array([[90.,90.],[90.,0.]]))
    np.testing.assert_allclose(poses["child"][0], [[0,0,1],[-1,0,0]], atol=1e-12)


def test_anchor_defect_gate_measures_only_slow_missing_or_sliding_support():
    root = np.zeros((25,3))
    anchors = np.zeros((25,4,3))
    anchors[:13,:,2] = .03
    anchors[13:,:,2] = -.02
    result = measure(root,anchors)
    assert result["longest_slow_airborne_intervals"] == 12
    assert result["longest_penetration_ticks"] == 12
    assert result["longest_all_shared_sliding_intervals"] == 0
    anchors[:,:,2] = 0
    anchors[:,:,0] = np.arange(25)[:,None]*.003
    assert measure(root,anchors)["longest_slow_shared_sliding_intervals"] == 24
