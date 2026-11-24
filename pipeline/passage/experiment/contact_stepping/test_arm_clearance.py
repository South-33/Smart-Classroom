from pipeline.passage.experiment.contact_stepping.arm_clearance import arm_bone,proximity


def test_proximity_and_bone_scope():
    assert proximity(.70)==1 and proximity(.95)==0
    assert abs(proximity(.825)-.5)<1e-12
    assert all(arm_bone(n) for n in ('clavicle_l','lowerarm_r','thumb_01_l','index_01_r'))
    assert not any(arm_bone(n) for n in ('pelvis','thigh_l','calf_r','foot_l','spine_01','root'))
