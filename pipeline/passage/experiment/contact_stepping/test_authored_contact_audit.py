import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_contact_audit import leg_landmarks, measure, xyz_rotation


def test_xyz_rotation_and_leg_fk():
    np.testing.assert_allclose(xyz_rotation([0,0,90]) @ [1,0,0],[0,1,0],atol=1e-12)
    bones = {'l'+k:{'axis':['0','0','0','XYZ'],'direction':['1','0','0'],'length':['1']} for k in ('hipjoint','femur','tibia','foot','toes')}
    bones['lfemur']['dof'] = ['rz']
    np.testing.assert_allclose(leg_landmarks(bones,{'root':[1,2,3,0,0,0],'lfemur':[90]},'l'),[[2,4,3],[2,5,3],[2,6,3]],atol=1e-12)


def test_landmark_path_not_net_displacement():
    assert measure(np.array([[0,0,0],[1,0,.1],[0,0,0]]))=={'path_m':2.,'net_m':0.,'z_span_m':.1}
