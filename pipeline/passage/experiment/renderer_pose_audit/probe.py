"""Compare actual Blender pose/mesh state in two frozen synthetic sources."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, publish, read_bound
from pipeline.passage.training.rendered_observation import discover_blender
from pipeline.passage.training.source_binding import sha256_file

OUT = Path(__file__).parent/'output'
FREEZE = P/'benchmark/receipts/renderer-pose-audit-v1-freeze-20261125.json'
RESULT = OUT/'v1.json'


def differences(a, b):
    if (a['frame'],a['actor']) != (b['frame'],b['actor']):
        raise ValueError('pose samples differ')
    out = {}
    for field in ('bones','meshes'):
        if a[field].keys()!=b[field].keys() or not a[field]:
            raise ValueError(f'{field} membership differs')
        for name in a[field]:
            x,y = np.asarray(a[field][name]),np.asarray(b[field][name])
            if x.shape!=y.shape or not x.size or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f'invalid {field}/{name}')
            delta = np.abs(x-y)
            out.setdefault(field,{})[name] = dict(max_abs=float(delta.max()),rms=float(np.sqrt(np.mean(delta**2))))
    return dict(frame=a['frame'],modes=[a['mode'],b['mode']],
                requested_phases=[a['requested_phase'],b['requested_phase']],
                actual_strip_times=[a['actual_strip_times'],b['actual_strip_times']],
                max_bone_matrix_difference=max(r['max_abs'] for r in out['bones'].values()),
                max_root_relative_vertex_difference_m=max(r['max_abs'] for r in out['meshes'].values()),
                root_difference_m=float(np.linalg.norm(np.asarray(a['root'])-b['root'])),details=out)


def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    freeze=json.loads(FREEZE.read_bytes())
    binding=freeze['bindings']
    if sha256_file(Path(__file__))!=binding['helper_sha256']:
        raise ValueError('helper drift')
    for name,digest in binding['files'].items():
        if sha256_file(Path(name))!=digest:
            raise ValueError(f'input drift: {name}')
    draft=read_bound(Path(freeze['draft_receipt_path']),binding['draft_receipt_sha256'])
    specs={k:Path(draft[k+'_spec_path']) for k in ('source','negative')}
    for k,spec in specs.items():
        read_bound(spec,draft[k+'_spec_sha256'])
    blender=discover_blender()
    OUT.mkdir(parents=True,exist_ok=True)
    worker=Path(__file__).with_name('worker.py')
    renderer=P/'training/rendered_observation_blender.py'
    runs={}
    raw_hashes={}
    for name,key in [('positive','source'),('positive_repeat','source'),('negative','negative')]:
        raw=OUT/(name+'.json')
        if raw.exists():
            raise FileExistsError(raw)
        print(f'evaluate {name}',flush=True)
        with (OUT/(name+'.log')).open('wb') as log:
            subprocess.run([str(blender),'--background','--factory-startup','--python-exit-code','1',
                            '--python',str(worker),'--','--renderer',str(renderer),'--spec',str(specs[key]),
                            '--result',str(raw)],stdout=log,stderr=subprocess.STDOUT,check=True)
        payload=json.loads(raw.read_bytes())
        rows={(r['frame'],r['mode']):r for r in payload['rows']}
        if len(rows)!=4 or set(rows)!={(t,m) for t in (49,88) for m in ('nla','direct')}:
            raise ValueError('incomplete pose diagnostic')
        runs[name]=rows
        raw_hashes[name]=sha256_file(raw)
    comparisons={}
    for label,left,right,modes in [('repeat_nla','positive','positive_repeat',('nla','nla')),
            ('matched_nla','positive','negative',('nla','nla')),
            ('matched_direct','positive','negative',('direct','direct')),
            ('positive_nla_vs_direct','positive','positive',('nla','direct')),
            ('negative_nla_vs_direct','negative','negative',('nla','direct'))]:
        comparisons[label]=[differences(runs[left][t,modes[0]],runs[right][t,modes[1]]) for t in (49,88)]
    summary={k:[{n:v for n,v in r.items() if n!='details'} for r in rows] for k,rows in comparisons.items()}
    metadata={k:[{n:v for n,v in r.items() if n not in ('meshes','bones')} for r in rows.values()] for k,rows in runs.items()}
    publish(RESULT,dict(bindings=binding,raw_hashes=raw_hashes,decision='inspect_evaluated_pose_differences',
                        summary=summary,comparisons=comparisons,metadata=metadata))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
