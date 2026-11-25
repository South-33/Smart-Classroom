"""Privileged local physical approach and departure ablation."""
import json
from pathlib import Path

import lap
import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.transfer_feasibility import count_bound, ordered_overlap, probe
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE=P/'benchmark/receipts/transfer-normal-motion-v1-freeze-20261125.json'
RESULT=P/'experiment/transfer_feasibility/output/normal-motion-v1.json'


def progress(group,obs,roots,source):
    """Observed-tick signed root progress, not unobserved continuation."""
    r=obs[group[-1 if source else 0]]; t=r['tick']; sign=1 if r['role']=='inside' else -1
    window=round(probe.WINDOW/.125)
    inside=[obs[i] for i in group if abs(obs[i]['tick']-t)<=window]
    if r['owner'] is None or any(v['owner']!=r['owner'] for v in inside): return None
    y=roots[r['owner']]; a,b=inside[0]['tick'],inside[-1]['tick']
    return float(sign*(y[a]-y[b])*(1 if source else -1))


def evaluate(case,obs,roots,events):
    groups=case['groups']; records=case['records']; candidates=ordered_overlap.edges(records)
    motion=[dict(approach=progress(g,obs,roots,True),departure=progress(g,obs,roots,False)) for g in groups]
    oracle={(i,j) for i,j in candidates if obs[groups[i][-1]]['owner'] is not None and obs[groups[i][-1]]['owner']==obs[groups[j][0]]['owner']}
    result={}; n=len(records); penalty=(n+1)*25
    for mode in ('root','mlp'):
        def clear(k): return obs[k]['root_clear'] if mode=='root' else obs[k]['logit']>=0
        def supported(v): return v is not None and v>=probe.RADIUS-probe.EPS
        eligible=[(i,j) for i,j in candidates if clear(groups[i][0]) and clear(groups[j][-1]) and supported(motion[i]['approach']) and supported(motion[j]['departure'])]
        if n:
            cost=np.full((n,2*n),2*penalty,dtype=np.float64); cost[:,n:]=penalty
            for i,j in eligible: cost[i,j]=abs(records[j][0][1]-records[i][0][2])
            _,right,_=lap.lapjv(cost,extend_cost=True)
            selected=sorted((i,int(j)) for i,j in enumerate(right) if (i,int(j)) in eligible)
        else: selected=[]
        result[mode]=dict(eligible=eligible,selected=selected,score=count_bound.score(records,selected,oracle,events))
    return dict(motion=motion,**result)


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in f['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    old=load('continuity_result'); raw=load('anonymous_result'); plan=load('plan'); prior=load('overlap_result')
    by={tuple(c['binding']['key']):c for c in raw['cases']}; rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}; controls={tuple(c['key']):c for c in prior['cases']}
    if len(old['cases'])!=104 or set(rows)!=set(by) or set(rows)!=set(controls): raise ValueError('scope differs')
    cases=[]
    for c in old['cases']:
        key=tuple(c['key']); obs=by[key]['observations']; row=rows[key]; spec=read_bound(Path(row['spec_path']),row['spec_sha256'])
        roots={a['actor_id']:[s['position_m'][1] for s in a['trajectory']['samples']] for a in spec['actors']}
        arms={}
        for arm in ('local','full'):
            r=evaluate(c[arm],obs,roots,row['events']); control=controls[key][arm]
            for mode in ('root','mlp'):
                if not {tuple(e) for e in r[mode]['eligible']}<={tuple(e) for e in control[mode]['eligible']}: raise ValueError('graph differs')
            arms[arm]=r
        cases.append(dict(key=key,**arms))
    summary={}
    for arm in ('local','full'):
        summary[arm]={}
        for mode in ('root','mlp'):
            scores=[c[arm][mode]['score'] for c in cases]
            summary[arm][mode]={k:sum(s[k] for s in scores) for k in ('tp','fp','fn','correct_links','wrong_links','count_exact')}
            summary[arm][mode]['exact_scenes']=sum(s['fp']==s['fn']==0 for s in scores)
            summary[arm][mode]['standalone_negative_fp']=sum(s['fp'] for c,s in zip(cases,scores,strict=True) if c['key'][1]=='negative')
    passed=all(summary['full'][m]['tp']>=157 and summary['full'][m]['fp']==0 and summary['full'][m]['fn']<=3 for m in ('root','mlp'))
    publish(RESULT,dict(summary=summary,cases=cases,decision='gate_passed' if passed else 'gate_failed',bindings=f['bindings']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
