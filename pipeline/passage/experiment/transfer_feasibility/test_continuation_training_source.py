from pathlib import Path

import pytest

from pipeline.passage.experiment.transfer_feasibility.continuation_training_source import (
    build, clearance, actor, qualification, visibility,
)
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor


def test_new_layouts_clearance_and_native_clocks():
    rows=build(Path('unused'),set())
    assert len(rows)==12
    assert len({r['layout_sha256'] for r in rows})==4
    assert sum(len(r['events']) for r in rows)==16
    for i in range(0,12,3):
        pos,cf,neg=rows[i:i+3]
        assert pos['layout_sha256']==cf['layout_sha256']==neg['layout_sha256']
        assert {e['direction'] for e in cf['events']}=={'entry','exit'}
        assert pos['spec']['duration_seconds']==cf['spec']['duration_seconds']==4
        assert neg['spec']['duration_seconds']==8
        assert not neg['events']
        assert all(r['spec']['fps']==16 and len(r['spec']['actors'])==3 for r in (pos,cf,neg))
        assert all(r['clearance']['pair_m']>=.4 and r['clearance']['wall_m']>=.2 for r in (pos,cf,neg))
    with pytest.raises(ValueError,match='layout/truth'):
        build(Path('unused'),{rows[0]['layout_sha256']})


def test_swept_collision_rejected():
    scene,_=reference_classroom()
    a=actor('a',1.6,(-2.,1.),(2.,1.),4)
    b=actor('b',1.6,(2.,1.),(-2.,1.),4)
    with pytest.raises(ValueError,match='actor gap'):
        clearance((a,b),walkable_floor(scene),4)


def test_native_visibility_occupancy_and_unreachable_gate():
    spec=dict(fps=16,duration_seconds=1,actors=[dict(actor_id='a'),dict(actor_id='b')],
              cameras={'inside':{},'outside':{}})
    boxes=[dict(actor_index=a,role='inside',source_frame=t,visible_pixels=1)
           for a in (0,1) for t in range(17)]
    v=visibility(spec,boxes,[])
    assert v['clock_ticks']==17 and v['continuous_single'] and v['continuous_any']
    assert v['simultaneous_ticks']['inside']==17
    assert v['role_score']==dict(tp=0,fp=0,fn=0)
    v=visibility(spec,[b for b in boxes if b['source_frame']!=7],[])
    assert not v['continuous_single'] and not v['continuous_any']
    planned=[dict(key=[str(i),arm]) for i in range(4) for arm in ('positive','counterflow','negative')]
    case=dict(key=['0','negative'],events=[],visibility=v)
    summary,gates=qualification([case],planned)
    assert gates['occupancy'] is False
    assert gates['positive_crossing_capacity'] is None
    assert summary['negative']['planned_scenes']==4
    assert summary['negative']['scenes']==1
