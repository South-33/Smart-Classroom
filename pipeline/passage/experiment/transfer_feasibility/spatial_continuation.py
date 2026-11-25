"""Privileged spatial compatibility and competing local continuation."""
import json
from pathlib import Path

import lap
import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.transfer_feasibility import count_bound, ordered_overlap, probe
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE=P/'benchmark/receipts/transfer-spatial-continuation-v1-freeze-20261125.json'
RESULT=P/'experiment/transfer_feasibility/output/spatial-continuation-v1.json'


def positions(group,obs,roots,source):
    end=obs[group[-1 if source else 0]]['tick']; window=round(probe.WINDOW/.125)
    rows=[obs[i] for i in group if abs(obs[i]['tick']-end)<=window]
    if any(r['owner'] is None for r in rows): return None
    return np.asarray([r['tick'] for r in rows]),np.asarray([roots[r['owner']][r['tick']] for r in rows])


def compatibility(source,dest):
    if source is None or dest is None: return None
    t,a=source; u,b=dest
    dt=abs(t[:,None]-u[None,:])*.125
    distance=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=-1)
    if np.any(distance>probe.SPEED*dt+probe.EPS): return None
    # For disjoint observations the nearest pair is the gap boundary. For
    # overlapping observations, use the nearest-time pair (zero when coincident).
    return float(distance[dt==dt.min()].min())


def assign(records,costs):
    n=len(records)
    if not n: return []
    penalty=(n+1)*(1+max(costs.values(),default=0.))
    cost=np.full((n,2*n),2*penalty); cost[:,n:]=penalty
    for (i,j),v in costs.items(): cost[i,j]=v
    _,right,_=lap.lapjv(cost,extend_cost=True)
    return sorted((i,int(j)) for i,j in enumerate(right) if (i,int(j)) in costs)


def evaluate(case,obs,roots,events):
    groups=case['groups']; records=case['records']; opposite=ordered_overlap.edges(records)
    same=[(i,j) for i,(a,_,_) in enumerate(records) for j,(b,_,_) in enumerate(records)
          if a[0]==b[0] and 0<b[1]-a[2]<=24]
    before=[positions(g,obs,roots,True) for g in groups]; after=[positions(g,obs,roots,False) for g in groups]
    distance={edge:d for edge in opposite+same if (d:=compatibility(before[edge[0]],after[edge[1]])) is not None}
    oracle={(i,j) for i,j in opposite if obs[groups[i][-1]]['owner'] is not None and obs[groups[i][-1]]['owner']==obs[groups[j][0]]['owner']}
    result={}
    for clear_mode in ('root','mlp'):
        def clear(k): return obs[k]['root_clear'] if clear_mode=='root' else obs[k]['logit']>=0
        cross={e:distance[e] for e in opposite if e in distance and clear(groups[e[0]][0]) and clear(groups[e[1]][-1])}
        for mode in ('cross_gap','cross_distance','joint'):
            costs={e:abs(records[e[1]][0][1]-records[e[0]][0][2]) for e in cross} if mode=='cross_gap' else dict(cross)
            if mode=='joint': costs.update({e:distance[e] for e in same if e in distance})
            selected=assign(records,costs); transfers=[e for e in selected if e in cross]
            result[clear_mode+'_'+mode]=dict(eligible=sorted(costs),selected=selected,transfers=transfers,score=count_bound.score(records,transfers,oracle,events))
    return dict(distances=[dict(edge=e,distance=d) for e,d in sorted(distance.items())],**result)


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
        key=tuple(c['key']); obs=by[key]['observations']; row=rows[key]; spec=read_bound(Path(row['spec_path']),row['spec_sha256'])
        roots={a['actor_id']:[s['position_m'][:2] for s in a['trajectory']['samples']] for a in spec['actors']}
        cases.append(dict(key=key,**{arm:evaluate(c[arm],obs,roots,row['events']) for arm in ('local','full')}))
    summary={}
    for arm in ('local','full'):
        summary[arm]={}
        for mode in ('root','mlp'):
            for method in ('cross_gap','cross_distance','joint'):
                name=mode+'_'+method; scores=[c[arm][name]['score'] for c in cases]
                summary[arm][name]={k:sum(s[k] for s in scores) for k in ('tp','fp','fn','correct_links','wrong_links','count_exact')}
                summary[arm][name]['standalone_negative_fp']=sum(s['fp'] for c,s in zip(cases,scores,strict=True) if c['key'][1]=='negative')
    s=summary['local']['root_joint']; passed=s['tp']>=157 and s['fp']==0 and s['fn']<=3
    publish(RESULT,dict(summary=summary,cases=cases,decision='gate_passed' if passed else 'gate_failed',bindings=f['bindings']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
