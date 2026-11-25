import json
import subprocess

import pytest

from pipeline.passage.review import independent_video as review
from pipeline.passage.review.independent_video_status import status
from pipeline.passage.training.source_binding import sha256_file


def test_partial_status_preserves_verdicts_without_launching_reviews(tmp_path, monkeypatch):
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'video')
    schema = tmp_path / 'schema.json'
    schema.write_text('{}', encoding='utf-8')
    binding = lambda path: dict(path=str(path), sha256=sha256_file(path))
    cases = [dict(id=name, video=binding(source)) for name in ('first', 'damaged', 'partial', 'waiting')]
    manifest_path = tmp_path / 'manifest.json'
    manifest_path.write_text(json.dumps(dict(prompt='Watch @review.mp4', model='test', effort='medium',
                                             schema=binding(schema), cases=cases)), encoding='utf-8')
    verdict = dict(reviewed_all=True, start_stop_transition='implausible')
    calls = []

    def fake(command, **kwargs):
        calls.append(command)
        video = kwargs['cwd'] / 'review.mp4'
        events = [dict(event='step_update', step_update=dict(state='DONE', step_type='tool',
                   tool_name='read_file', tool_info=dict(parameters=dict(Path=str(video))))),
                  dict(event='result', result=dict(status='SUCCESS', structured_output=verdict))]
        kwargs['stdout'].write('\n'.join(json.dumps(event) for event in events).encode())
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(review, '_agy', lambda: 'agy')
    monkeypatch.setattr(review.subprocess, 'run', fake)
    output = tmp_path / 'out'
    output.mkdir()
    manifest, digest, schema_path = review._inputs(manifest_path)
    for case in cases[:2]:
        review.run_case(output, case, manifest, digest, schema_path)
    (output / 'damaged' / 'events.ndjson').write_text('changed', encoding='utf-8')
    (output / 'partial').mkdir()
    before = {path: sha256_file(path) for path in output.rglob('*') if path.is_file()}
    report = status(manifest_path, output)
    assert [row['state'] for row in report['cases']] == ['verified', 'unverified', 'incomplete', 'not_started']
    assert report['cases'][0]['review'] == verdict
    assert 'cached review output changed' in report['cases'][1]['error']
    assert report['verified_count'] == 1 and not report['all_verified'] and report['new_reviews'] == 0
    assert len(calls) == 2
    assert before == {path: sha256_file(path) for path in output.rglob('*') if path.is_file()}
    assert not (output / 'waiting').exists()
    source.write_bytes(b'changed')
    with pytest.raises(ValueError, match='bound input changed'):
        status(manifest_path, output)
