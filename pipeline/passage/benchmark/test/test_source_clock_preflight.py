import json
from pathlib import Path

import pytest

from pipeline.passage.benchmark.source_clock_preflight import clock_budget, inspect
from pipeline.passage.training.source_binding import sha256_file


def test_tail_uses_actual_native_tick_and_not_nominal_duration():
    assert clock_budget([{'timestamp_ms': 1000}], 16, 4)['eligible']
    row = clock_budget([{'timestamp_ms': 1001}], 16, 4)
    assert not row['eligible'] and row['minimum_additional_ticks'] == 1
    assert row['minimum_required_frames'] == 66
    assert not clock_budget([{'timestamp_ms': 1001}], 16, 4.001)['eligible']
    assert clock_budget([], 16, 4)['minimum_tail_ms'] is None


@pytest.mark.parametrize('t', [-1, 4001, float('nan'), True])
def test_reject_invalid_truth_clock(t):
    with pytest.raises(ValueError):
        clock_budget([{'timestamp_ms': t}], 16, 4)


def test_matched_extension_does_not_hide_negative_or_change_source(tmp_path: Path):
    spec = tmp_path/'spec.json'
    spec.write_text(json.dumps(dict(fps=16, duration_seconds=4, actors=[dict(trajectory=dict(samples=[dict(source_frame=i,timestamp_ms=i*62.5) for i in range(65)]))])), encoding='utf8')
    rows = [dict(group='a',arm=arm,events=events,spec_path=spec.name,spec_sha256=sha256_file(spec))
            for arm,events in [('positive',[dict(timestamp_ms=1150)]),('negative',[])]]
    index=tmp_path/'index.json'
    index.write_text(json.dumps(dict(rows=rows)),encoding='utf8')
    digest=sha256_file(index)
    result=inspect(index,expected_sha256=digest,root=tmp_path)
    assert not result['complete_clock'] and result['short_scenes']==1
    assert result['minimum_additional_ticks']==3 and result['matched_family_additional_ticks']==6
    assert result['rows'][1]['eligible'] and result['rows'][1]['matched_family_additional_ticks']==3
    assert sha256_file(index)==digest and sha256_file(spec)==rows[0]['spec_sha256']
    spec.write_text('{}',encoding='utf8')
    with pytest.raises(ValueError,match='spec digest differs'):
        inspect(index,expected_sha256=digest,root=tmp_path)


def test_reject_short_authored_trajectory(tmp_path: Path):
    spec=tmp_path/'spec.json'
    spec.write_text(json.dumps(dict(fps=16,duration_seconds=4,actors=[dict(trajectory=dict(samples=[]))])),encoding='utf8')
    index=tmp_path/'index.json'
    index.write_text(json.dumps(dict(rows=[dict(key=['a','negative'],events=[],spec_path=spec.name,spec_sha256=sha256_file(spec))])),encoding='utf8')
    with pytest.raises(ValueError,match='trajectory clock differs'):
        inspect(index,expected_sha256=sha256_file(index),root=tmp_path)
