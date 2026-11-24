import pytest

from pipeline.passage.experiment.gait_transition.probe import foot_summary


def test_foot_summary_measures_world_displacement():
    rows = [dict(tick=t, feet={name:dict(head=[t*.1,0,.05]) for name in ('foot_l','foot_r')})
            for t in range(3)]
    assert foot_summary(rows,range(3))['foot_l']['head_xy_span_m']==pytest.approx(.2)
    with pytest.raises(ValueError):
        foot_summary(rows[1:],range(2))
