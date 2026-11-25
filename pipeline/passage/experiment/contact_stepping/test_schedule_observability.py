import math

import pytest

from pipeline.passage.experiment.contact_stepping import schedule_observability as s


def fixture():
    samples=[dict(source_frame=i,timestamp_ms=i*125,position_m=[0,0,0],
                  heading_xy=[math.cos(i*math.pi/4),math.sin(i*math.pi/4)]) for i in range(9)]
    rows=[dict(l=dict(stance=i not in (1,5,6)),r=dict(stance=i!=3)) for i in range(9)]
    return samples,rows


def test_native_swing_coverage_and_heading_wrap():
    a,b=fixture()
    r=s.audit(a,b,8)
    assert r["feet"]["l"]["swing_intervals"]==[[1,1],[5,6]]
    assert r["feet"]["l"]["missed_at_stride_phases"]==[2,0,1,2]
    assert r["feet"]["r"]["single_tick_swings"]==1
    assert r["heading_range_deg"]==pytest.approx(360)
    assert r["review_ticks"]==list(range(9))


def test_invalid_schedule_and_clock_fail_closed():
    a,b=fixture()
    with pytest.raises(ValueError,match="incomplete"):
        s.audit(a,b[:-1],8)
    a[4]["timestamp_ms"]+=10
    with pytest.raises(ValueError,match="nonuniform"):
        s.audit(a,b,8)


def test_stationary_without_swings_does_not_imply_qualified():
    a,b=fixture()
    for row in a:row["heading_xy"]=[1,0]
    for row in b:
        row["l"]["stance"]=row["r"]["stance"]=True
    r=s.audit(a,b,8)
    assert r["review_ticks"]==[0,8]
    assert r["feet"]["l"]["swing_intervals"]==[]
    assert "qualification" in r["limits"]
