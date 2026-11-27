"""Bound, resumable native-video reviews with an auditable tool trace.

The coordinator manifest is not copied to the review workspace. This is an
evidence-integrity check, not a security boundary or crossing-truth gate.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from pipeline.passage.review.evaluate import _agy, _parse_events
from pipeline.passage.training.source_binding import sha256_file


def _bound(binding):
    path = Path(binding['path']).resolve()
    if sha256_file(path) != binding['sha256']:
        raise ValueError(f'bound input changed: {path}')
    return path


def _write(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2)
        f.write('\n')


def _inputs(manifest_path):
    digest = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_bytes())
    if not manifest['prompt'].strip() or not manifest['model'].strip() or not manifest['effort'].strip():
        raise ValueError('missing review configuration')
    schema = _bound(manifest['schema'])
    cases = manifest['cases']
    ids = [case['id'] for case in cases]
    if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', i) for i in ids):
        raise ValueError('invalid or duplicate review case ID')
    for case in cases:
        _bound(case['video'])
        for binding in case.get('evidence', []):
            _bound(binding)
    return manifest, digest, schema


def trace_review(raw, expected_video):
    events, result = _parse_events(raw)
    if not result or result.get('status') != 'SUCCESS' or not isinstance(result.get('structured_output'), dict):
        raise ValueError('no successful structured review')
    expected = Path(expected_video).resolve()
    completed = []
    for event in events:
        step = event.get('step_update') or {}
        if event.get('event') != 'step_update' or step.get('step_type') != 'tool':
            continue
        info = step.get('tool_info') or {}
        name = step.get('tool_name') or info.get('name')
        key = {'view_file':'AbsolutePath','read_file':'Path'}.get(name)
        if key is None:
            raise ValueError('forbidden tool used')
        viewed = (info.get('parameters') or {}).get(key)
        if not viewed or not Path(viewed).is_absolute() or Path(viewed).resolve() != expected:
            raise ValueError('reviewer opened a different file')
        if step.get('state') == 'DONE':
            completed.append(dict(name=name,step_index=step.get('step_index'),path=str(expected)))
    if not completed:
        raise ValueError('completed video read missing')
    trajectory = dict(tool_calls=completed,video_view_calls=len(completed),forbidden_tool_calls=[])
    return result['structured_output'], trajectory


def verify_case(folder, case, manifest_digest, schema_digest):
    receipt = json.loads((folder/'receipt.json').read_bytes())
    expected = dict(manifest_sha256=manifest_digest, video_sha256=case['video']['sha256'], schema_sha256=schema_digest)
    if any(receipt.get(k) != v for k,v in expected.items()):
        raise ValueError('cached review bindings differ')
    invocation = folder/'invocation.json'
    if sha256_file(invocation) != receipt['invocation_sha256'] or json.loads(invocation.read_bytes()) != dict(**expected,workspace_video=receipt['workspace_video']):
        raise ValueError('cached invocation differs')
    raw = folder/'events.ndjson'
    if sha256_file(raw) != receipt['events_sha256'] or sha256_file(folder/'stderr.log') != receipt['stderr_sha256']:
        raise ValueError('cached review output changed')
    review, trajectory = trace_review(raw.read_text(encoding='utf-8-sig'),receipt['workspace_video'])
    if review != receipt['review'] or trajectory != receipt['trajectory']:
        raise ValueError('cached review differs from trace')
    return receipt


def run_case(output, case, manifest, digest, schema):
    folder = output/case['id']
    if folder.exists():
        return verify_case(folder,case,digest,manifest['schema']['sha256']), True
    source = _bound(case['video'])
    # The native video reader rejects files over its 100 MB limit.
    if source.stat().st_size > 100_000_000:
        raise ValueError('review video exceeds 100 MB; prepare smaller source-bound clips')
    folder.mkdir()
    with tempfile.TemporaryDirectory(prefix='passage-independent-video-') as temp:
        workspace = Path(temp); video = workspace/'review.mp4'; local_schema = workspace/'schema.json'
        shutil.copyfile(source,video); shutil.copyfile(schema,local_schema)
        if sha256_file(video)!=case['video']['sha256'] or sha256_file(local_schema)!=manifest['schema']['sha256']:
            raise ValueError('review workspace copy differs')
        _write(folder/'invocation.json',dict(manifest_sha256=digest,video_sha256=case['video']['sha256'],
            schema_sha256=manifest['schema']['sha256'],workspace_video=str(video)))
        command=[_agy(),'-p',manifest['prompt'],'--model',manifest['model'],'--effort',manifest['effort'],
                 '--json-schema','schema.json','--output-format','stream-json','--disable-slash-commands','--print-timeout','7m']
        started=time.perf_counter()
        with (folder/'events.ndjson').open('xb') as out,(folder/'stderr.log').open('xb') as err:
            completed=subprocess.run(command,cwd=workspace,stdout=out,stderr=err,timeout=450,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),check=True)
        if completed.returncode or sha256_file(video)!=case['video']['sha256'] or sha256_file(local_schema)!=manifest['schema']['sha256']:
            raise ValueError('review workspace changed')
        review,trajectory=trace_review((folder/'events.ndjson').read_text(encoding='utf-8-sig'),video)
        receipt=dict(manifest_sha256=digest,video_sha256=case['video']['sha256'],schema_sha256=manifest['schema']['sha256'],
            workspace_video=str(video),events_sha256=sha256_file(folder/'events.ndjson'),stderr_sha256=sha256_file(folder/'stderr.log'),
            invocation_sha256=sha256_file(folder/'invocation.json'),
            model=manifest['model'],effort=manifest['effort'],wall_seconds=time.perf_counter()-started,review=review,trajectory=trajectory)
    _bound(case['video']); _bound(manifest['schema'])
    for binding in case.get('evidence',[]): _bound(binding)
    _write(folder/'receipt.json',receipt)
    return receipt,False


def batch(manifest_path, output, *, verify_only=False):
    manifest,digest,schema=_inputs(manifest_path); output=output.resolve()
    if not verify_only: output.mkdir(parents=True,exist_ok=True)
    def one(case):
        if verify_only:
            receipt=verify_case(output/case['id'],case,digest,manifest['schema']['sha256']); cached=True
        else:
            receipt,cached=run_case(output,case,manifest,digest,schema)
        return dict(id=case['id'],cached=cached,receipt_sha256=sha256_file(output/case['id']/'receipt.json'),
                    native_video_calls=receipt['trajectory']['video_view_calls'],review=receipt['review'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(one,manifest['cases']))
    if _inputs(manifest_path)[1]!=digest: raise ValueError('manifest changed during review')
    return dict(manifest_sha256=digest,cases=rows,new_reviews=sum(not r['cached'] for r in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['run','verify']); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); print(json.dumps(batch(args.manifest,args.output,verify_only=args.action=='verify'),indent=2))


if __name__=='__main__': main()
