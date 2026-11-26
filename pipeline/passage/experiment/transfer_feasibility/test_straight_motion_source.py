from collections import Counter
from pathlib import Path

import pytest

from pipeline.passage.experiment.transfer_feasibility.straight_motion_source import build,clear,line
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor


def test_matched_source_geometry_and_no_crossing_negatives():
    rows=build(Path('unused'),set())
    assert Counter(r['key'][1] for r in rows)=={'positive':4,'mixed':4,'negative':4}
    assert len({r['layout_sha256'] for r in rows})==4
    assert sum(len(r['events']) for r in rows)==12
    for pos,mix,neg in zip(rows[::3],rows[1::3],rows[2::3],strict=True):
        assert pos['spec']['actors'][0]==mix['spec']['actors'][0]
        assert mix['spec']['actors'][1]==neg['spec']['actors'][1]
        assert pos['layout_sha256']==mix['layout_sha256']==neg['layout_sha256']
        assert not neg['events']
        for row in (pos,mix,neg):
            assert row['clearance']['wall_m']>=.2 and row['clearance']['pair_m']>=.4
            assert all(.65<=v<=1.2 for v in row['clearance']['speed_m_s'])
    with pytest.raises(ValueError,match='layout or truth'):
        build(Path('unused'),{rows[0]['layout_sha256']})


def test_swept_collision_is_rejected_even_with_clear_endpoints():
    scene,_=reference_classroom();floor=walkable_floor(scene)
    a=line('a',1.6,(-2.,1.),(2.,1.));b=line('b',1.6,(2.,1.),(-2.,1.))
    with pytest.raises(ValueError,match='swept actor clearance'):
        clear((a,b),floor)
