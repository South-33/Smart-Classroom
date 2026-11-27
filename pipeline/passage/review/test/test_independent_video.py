import json
from pathlib import Path
import subprocess

import pytest

from pipeline.passage.review import independent_video as review
from pipeline.passage.training.source_binding import sha256_file


def trace(video, *, tool='view_file', status='SUCCESS'):
    return '\n'.join(json.dumps(row) for row in [
        {'event':'step_update','step_update':{'state':'DONE','step_type':'tool','tool_name':tool,
            'tool_info':{'parameters':{'AbsolutePath':str(video)}}}},
        {'event':'result','result':{'status':status,'structured_output':{'reviewed_all':True}}},
    ])


def test_trace_rejects_wrong_path_and_forbidden_tools(tmp_path):
    video=tmp_path/'review.mp4'
    assert review.trace_review(trace(video),video)[0]=={'reviewed_all':True}
    with pytest.raises(ValueError,match='different file'):
        review.trace_review(trace(tmp_path/'other'/'review.mp4'),video)
    with pytest.raises(ValueError,match='forbidden'):
        review.trace_review(trace(video,tool='run_command'),video)
    with pytest.raises(ValueError,match='successful'):
        review.trace_review(trace(video,status='ERROR'),video)


def test_current_read_file_trace_requires_exact_path_and_completed_call(tmp_path):
    video=tmp_path/'review.mp4'
    rows=[dict(event='step_update',step_update=dict(state=state,step_type='tool',tool_name='read_file',step_index=1,
        tool_info=dict(parameters=dict(Path=str(video))))) for state in ('ACTIVE','DONE')]
    rows.append(dict(event='result',result=dict(status='SUCCESS',structured_output=dict(reviewed_all=True))))
    raw=lambda events: '\n'.join(json.dumps(e) for e in events)
    assert review.trace_review(raw(rows),video)[1]['video_view_calls']==1
    with pytest.raises(ValueError,match='completed video read missing'):
        review.trace_review(raw([rows[0],rows[-1]]),video)
    with pytest.raises(ValueError,match='different file'):
        review.trace_review(raw(rows),tmp_path/'other'/'review.mp4')
    bad=dict(event='step_update',step_update=dict(state='ACTIVE',step_type='tool',tool_name='run_command'))
    with pytest.raises(ValueError,match='forbidden'):
        review.trace_review(raw([bad,*rows]),video)


def test_batch_binds_inputs_and_reuses_verified_receipt(tmp_path,monkeypatch):
    source=tmp_path/'source.mp4'; source.write_bytes(b'video')
    schema=tmp_path/'schema.json'; schema.write_text('{}',encoding='utf-8')
    evidence=tmp_path/'source-result.json'; evidence.write_text('{}',encoding='utf-8')
    def binding(p): return {'path':str(p),'sha256':sha256_file(p)}
    manifest=tmp_path/'manifest.json'; manifest.write_text(json.dumps(dict(prompt='Watch @review.mp4',model='test',effort='medium',
        schema=binding(schema),cases=[dict(id='clip-1',video=binding(source),evidence=[binding(evidence)])])),encoding='utf-8')
    calls=[]
    def fake(command,**kwargs):
        workspace=Path(kwargs['cwd']); calls.append(command)
        assert {p.name for p in workspace.iterdir()}=={'review.mp4','schema.json'}
        assert (workspace/'review.mp4').read_bytes()==source.read_bytes()
        assert '--output-format' in command and 'stream-json' in command
        kwargs['stdout'].write(trace(workspace/'review.mp4').encode())
        return subprocess.CompletedProcess(command,0)
    monkeypatch.setattr(review,'_agy',lambda:'agy'); monkeypatch.setattr(review.subprocess,'run',fake)
    output=tmp_path/'out'
    result=review.batch(manifest,output); assert result['new_reviews']==1
    assert review.batch(manifest,output)['new_reviews']==0 and len(calls)==1
    assert review.batch(manifest,output,verify_only=True)['cases'][0]['review']==result['cases'][0]['review']
    evidence.write_text('changed',encoding='utf-8')
    with pytest.raises(ValueError,match='bound input changed'):
        review.batch(manifest,output)
    evidence.write_text('{}',encoding='utf-8')
    (output/'clip-1/events.ndjson').write_text('changed',encoding='utf-8')
    with pytest.raises(ValueError,match='cached review output changed'):
        review.batch(manifest,output)
    assert len(calls)==1


def test_oversized_video_rejected_before_review_folder_created(tmp_path):
    source = tmp_path / 'source.mp4'
    with source.open('wb') as f:
        f.truncate(100_000_001)
    case = dict(id='clip', video=dict(path=str(source), sha256=sha256_file(source)))
    with pytest.raises(ValueError, match='exceeds 100 MB'):
        review.run_case(tmp_path, case, {}, '', None)
    assert not (tmp_path / 'clip').exists()
