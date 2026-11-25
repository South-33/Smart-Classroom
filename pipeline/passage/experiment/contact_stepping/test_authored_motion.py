import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_motion import crossings, placements
from pipeline.passage.training.classroom_scene import reference_classroom


def test_crossings_interpolate_direction_time_and_x():
    assert crossings(np.array([[1., .5],[2., -.5],[3., .5]]), 10)==[
        {'time_s':.05,'x_m':1.5,'direction':'exit'},
        {'time_s':.15,'x_m':2.5,'direction':'entry'},
    ]


def test_matched_placements_preserve_rigid_motion():
    scene, _ = reference_classroom()
    root = np.array([[0.,0.,0.],[.3,0.,.8],[.6,0.,0.]])
    arms = placements(root,scene,2)
    assert [len(a['events']) for a in arms]==[2,2,0]
    assert all(a['offset_m'][0]==arms[0]['offset_m'][0] for a in arms)
    assert np.isclose(arms[0]['offset_m'][1]-arms[1]['offset_m'][1],.2)
    assert np.isclose(arms[0]['offset_m'][1]-arms[2]['offset_m'][1],-.35)
