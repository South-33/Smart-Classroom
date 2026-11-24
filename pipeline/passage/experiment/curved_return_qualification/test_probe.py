import math

import pytest

from pipeline.passage.experiment.curved_return_qualification.probe import (
    ARMS, RADIUS, curved_path, heading_step,
)


@pytest.mark.parametrize('sign,home', [(1, -1.27), (-1, 2.4)])
def test_curved_controls_preserve_approach_and_departure_and_change_only_excursion(sign, home):
    paths = [curved_path(center_x=2.3,side=-1,sign=sign,home=home,
                         begin=4000,end=6500,peak=peak) for peak in ARMS.values()]
    for path,peak in zip(paths,ARMS.values(),strict=True):
        assert path[:3] == paths[0][:3]
        assert path[-3:] == paths[0][-3:]
        assert max(sign*y for _,_,y in path) == pytest.approx(peak)
        assert max(x for _,x,_ in path)-min(x for _,x,_ in path) == pytest.approx(2*RADIUS)
        assert sum((a[2] <= 0 < b[2]) or (b[2] <= 0 < a[2]) for a,b in zip(path,path[1:])) == (0 if peak < 0 else 2)
        assert all(b[0]>a[0] for a,b in zip(path,path[1:]))
        assert max(math.hypot(b[1]-a[1],b[2]-a[2])*1000/(b[0]-a[0]) for a,b in zip(path,path[1:])) <= 1.5


def test_heading_step_uses_shortest_rotation():
    samples = [{'heading_xy':[math.cos(math.radians(a)),math.sin(math.radians(a))]} for a in (179,-179,-170)]
    assert heading_step(samples) == pytest.approx(9.)
