"""Replace visible bearing with exact root bearing on identical supported ticks."""
import json
import math
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.bearing_history.probe import evaluate, ROLES
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE=P/'benchmark/receipts/bearing-root-audit-v2-freeze-20261125.json'
RESULT=P/'experiment/bearing_history/output/root-audit-v2.json'


def replace(scene,histories,spec):
    actors={a['actor_id']:a for a in spec['actors']}
    result=[]; differences=[]
    for ((role,_,_),actor,_),hist in zip(scene['records'],histories,strict=True):
        camera=spec['cameras'][ROLES[role]]
        origin=np.asarray(camera['origin'][:2]); rows=[]
        samples=actors[actor]['trajectory']['samples']
        for t,ox,oy,dx,dy,clip in hist['predicted']:
            tick=round(t/.125); sample=samples[tick]
            if sample['source_frame']!=tick or sample['timestamp_ms']!=t*1000 or not sample['actor_present']:
                raise ValueError('source tick differs')
            if not np.array_equal(origin,[ox,oy]): raise ValueError('camera origin differs')
            d=np.asarray(sample['position_m'][:2])-origin
            d/=np.linalg.norm(d)
            differences.append(dict(clipped=clip,angle_deg=math.degrees(math.acos(float(np.clip(d@[dx,dy],-1.,1.))))))
            rows.append([t,ox,oy,*d,clip])
        result.append({'predicted':rows})
    return result,differences


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in f['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    role=load('role_result'); plan=load('plan'); v1=load('bearing_v1'); v2=load('bearing_v2')
    cases={tuple(s['binding']['key']):s for s in v1['cases']+v2['cases']}
    rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}
    if set(cases)!=set(rows) or len(cases)!=104: raise ValueError('case membership differs')
    results=[]; angles=[]
    for s in role['scenes']:
        key=(s['group'],s['arm']); row=rows[key]; c=cases[key]
        spec=read_bound(Path(row['spec_path']),row['spec_sha256'])
        exact,differences=replace(s,c['history'],spec); angles.extend(differences)
        result=evaluate(s,exact,v2['doorway'],row['events'])['predicted_all']
        obs=c['results']['predicted_all']
        if key in {tuple(x['binding']['key']) for x in v1['cases']}:
            observed=evaluate(s,c['history'],v2['doorway'],row['events'])['predicted_all']
            if [list(edge) for edge in observed['selected']]!=obs['selected']: raise ValueError('v1 assignment drift')
        else: observed=obs
        results.append(dict(key=key,root=result,observed=observed,baseline=s['score']['assignment']))
    summary={name:{k:sum(s[name][k] for s in results) for k in ('correct','wrong','missing','oracle_available','tp','fp','fn')} for name in ('root','observed')}
    angle_summary={}
    for clip in (False,True):
        vals=[a['angle_deg'] for a in angles if a['clipped']==clip]
        angle_summary[str(clip)]=dict(count=len(vals),median_deg=float(np.median(vals)),p90_deg=float(np.quantile(vals,.9)))
    publish(RESULT,dict(summary=summary,angle_summary=angle_summary,cases=results,bindings=f['bindings']))
    print(json.dumps(dict(summary=summary,angle_summary=angle_summary),indent=2),flush=True)


if __name__=='__main__': main()
