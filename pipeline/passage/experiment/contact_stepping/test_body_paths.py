import math

import pytest

from pipeline.passage.experiment.contact_stepping.body_paths import paths


def test_matched_paths_keep_fixed_actor_and_bounded_motion():
    controls=[paths(p) for p in (-.10,.25,.45)]
    assert all(a==controls[0][0] for a,_ in controls)
    assert len({tuple(b[0]) for _,b in controls})==1
    assert len({tuple(b[-1]) for _,b in controls})==1
    for (_,b),peak in zip(controls,(-.10,.25,.45),strict=True):
        assert max(y for _,_,y in b)==pytest.approx(peak)
    for a,b in controls:
        for path in (a,b):
            assert path[0][0]==0 and path[-1][0]==11000
            assert all(y[0]>x[0] for x,y in zip(path,path[1:]))
            assert max(math.dist(x[1:],y[1:])*1000/(y[0]-x[0]) for x,y in zip(path,path[1:]))<=1.1+1e-9
