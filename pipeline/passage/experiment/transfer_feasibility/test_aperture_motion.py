import numpy as np

from pipeline.passage.experiment.transfer_feasibility.aperture_motion import aperture,foreground,trend,summarize


def test_aperture_marks_competing_foreground():
    a=np.zeros((40,40),bool);a[10:20,10:20]=True
    region=aperture(a);b=np.zeros_like(a);b[10:20,20:25]=True
    m,amb=foreground([a,b],region,100)
    assert amb and m.sum()==150
    assert not foreground([a],region,100)[1]


def test_independent_trend_and_retreat():
    assert np.isclose(trend([(t,.01*t) for t in (0,2,4,6,8)]),.08)
    assert trend([(0,0),(8,1)]) is None
    a=dict(pivot_ms=1000,sign=1,retreat=True)
    assert summarize([dict(tick=8,flow=1),dict(tick=16,flow=-1)],a,'flow')['expected']
    assert not summarize([dict(tick=8,flow=1),dict(tick=16,flow=-1)],a,'flow')['same_direction']
