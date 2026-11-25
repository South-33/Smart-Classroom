"""Diagnostic: ordered visibility lifetimes can overlap during a transfer."""
import json
from pathlib import Path

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.transfer_feasibility import count_bound
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE=P/'benchmark/receipts/transfer-ordered-overlap-v1-freeze-20261125.json'
RESULT=P/'experiment/transfer_feasibility/output/ordered-overlap-v1.json'


def edges(records):
    return [(i,j) for i,(a,_,_) in enumerate(records) for j,(b,_,_) in enumerate(records)
            if a[0]!=b[0] and a[1]<b[1] and a[2]<b[2] and abs(b[1]-a[2])<=24]


def evaluate(case,obs,events):
    records=case['records']; groups=case['groups']; candidates=edges(records)
    oracle={(i,j) for i,j in candidates if obs[groups[i][-1]]['owner'] is not None
            and obs[groups[i][-1]]['owner']==obs[groups[j][0]]['owner']}
    # Preserve cardinality-first then minimum absolute boundary separation.
    # The common assignment helper computes gap from these synthetic records;
    # use a separate cost matrix here, since signed overlap is not a cost.
    import lap
    import numpy as np
    n=len(records); penalty=(n+1)*25
    result={}
    for mode in ('root','mlp'):
        def clear(k): return obs[k]['root_clear'] if mode=='root' else obs[k]['logit']>=0
        eligible=[(i,j) for i,j in candidates if clear(groups[i][0]) and clear(groups[j][-1])]
        if n:
            cost=np.full((n,2*n),2*penalty,dtype=np.float64); cost[:,n:]=penalty
            for i,j in eligible: cost[i,j]=abs(records[j][0][1]-records[i][0][2])
            _,right,_=lap.lapjv(cost,extend_cost=True)
            selected=sorted((i,int(j)) for i,j in enumerate(right) if (i,int(j)) in eligible)
        else: selected=[]
        result[mode]=dict(eligible=eligible,selected=selected,score=count_bound.score(records,selected,oracle,events))
    return result


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in f['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    old=load('continuity_result'); raw=load('anonymous_result'); plan=load('plan')
    by={tuple(c['binding']['key']):c for c in raw['cases']}; rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}
    if len(old['cases'])!=104 or set(rows)!=set(by): raise ValueError('scope differs')
    cases=[]
    for c in old['cases']:
        key=tuple(c['key']); obs=by[key]['observations']; events=rows[key]['events']
        cases.append(dict(key=key,**{arm:evaluate(c[arm],obs,events) for arm in ('local','full')}))
    summary={}
    for arm in ('local','full'):
        summary[arm]={}
        for mode in ('root','mlp'):
            scores=[c[arm][mode]['score'] for c in cases]
            summary[arm][mode]={k:sum(s[k] for s in scores) for k in ('tp','fp','fn','correct_links','wrong_links','count_exact')}
            summary[arm][mode]['exact_scenes']=sum(s['fp']==s['fn']==0 for s in scores)
    publish(RESULT,dict(summary=summary,cases=cases,bindings=f['bindings']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
