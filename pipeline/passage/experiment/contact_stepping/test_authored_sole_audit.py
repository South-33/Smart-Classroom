import numpy as np

from pipeline.passage.experiment.contact_stepping.authored_sole_audit import contact_metrics, summarize


def test_material_contact_distinguishes_roll_slide_and_hover():
    points = np.zeros((8, 2, 3))
    points[:, 1, 0] = np.arange(8)*.01
    # One persistent fixed material point; other point rolls out of contact.
    points[4:, 1, 2] = .04
    assert summarize(points)['longest_all_shared_sliding_intervals'] == 0
    assert dict(frames=[10,17],**summarize(points))['frame_count'] == 8
    points[:, :, 0] += np.arange(8)[:, None]*.01
    assert summarize(points)['longest_all_shared_sliding_intervals'] == 7
    points[:, :, 2] += .04
    assert summarize(points)['longest_no_contact_ticks'] == 8
    assert contact_metrics(points)['min_shared_speed_m_s'] == [None]*7


def test_contact_switch_does_not_invent_slip():
    points = np.array([[[0.,0.,0.],[1.,0.,.04]],[[0.,0.,.04],[1.,0.,0.]]])
    assert contact_metrics(points)['min_shared_speed_m_s'] == [None]
