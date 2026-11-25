"""Held-family transfer discrimination from anonymous local trajectory geometry.

Privileged exact-retained grouping isolates the transfer mechanism. Credit
labels supervise synthetic training only, not edge features or settlement.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.transfer_feasibility import (
    chain_clearance, count_bound, local_pair_evidence, mask_memory_abstention,
    mask_memory_scope, ordered_overlap, presence_settlement_audit,
)
from pipeline.passage.training.source_binding import sha256_file


def geometry(boxes, area, shape):
    h,w=shape
    b=np.asarray(boxes,dtype=np.float64)/np.array([w,h,w,h])
    size=np.maximum(b[:,2:]-b[:,:2],1e-6)
    return np.column_stack(((b[:,:2]+b[:,2:])/2,np.log(size),
                            np.asarray(area)/(h*w),
                            b[:,0]<=1/w,b[:,2]>=1-1/w,
                            b[:,1]<=1/h,b[:,3]>=1-1/h))


def profile(group, observed, geom, source):
    """Chronological third averages, plus local boundary motion; no credit."""
    ticks=np.array([observed[i]['tick'] for i in group])
    x=geom[group]
    duration=int(ticks[-1]-ticks[0])
    if duration<0 or np.any(np.diff(ticks)<=0):
        raise ValueError('unordered local episode')
    boundary=x[-1 if source else 0]
    # Each empty bin is explicitly marked; no interpolation of absent masks.
    bins=np.minimum(2,3*(ticks-ticks[0])//max(1,duration+1))
    history=[]
    for k in range(3):
        v=x[bins==k]
        history.extend([float(len(v)>0),*(v.mean(axis=0) if len(v) else np.zeros(x.shape[1]))])
    nearby=np.flatnonzero(abs(ticks-ticks[-1 if source else 0])<=12)
    a,b=nearby[0],nearby[-1]
    motion=(x[b,:5]-x[a,:5])/max(1,int(ticks[b]-ticks[a]))
    base=np.r_[duration/24,len(group)/(duration+1),boundary,
               observed[group[0]]['logit']>=0,observed[group[-1]]['logit']>=0]
    return base,np.r_[base,history,motion]


def prepare(groups, obs, geom, events):
    observed=[{k:o[k] for k in ('role','tick','logit')} for o in obs]
    ids,records=presence_settlement_audit.episode_graph(groups,observed)
    nodes=[dict(role=observed[g[0]]['role'],start=observed[g[0]]['tick'],end=observed[g[-1]]['tick'],
                start_clear=observed[g[0]]['logit']>=0,end_clear=observed[g[-1]]['logit']>=0) for g in ids]
    cross=sorted(ordered_overlap.edges(records))
    old_cross,costs=presence_settlement_audit.time_graph(ids,records,observed)
    same=set(costs)-old_cross
    before=[profile(g,observed,geom,True) for g in ids]
    after=[profile(g,observed,geom,False) for g in ids]
    features={k:[] for k in ('endpoint','history')}
    labels=[]; oracle=set()
    for i,j in cross:
        gap=nodes[j]['start']-nodes[i]['end']
        role=nodes[j]['role']
        common=np.array([gap/24, float(role=='inside')])
        for k,mode in enumerate(features):
            features[mode].append(np.r_[common,before[i][k],after[j][k]])
        a,b=obs[ids[i][-1]]['owner'],obs[ids[j][0]]['owner']
        same_owner=a is not None and a==b
        if same_owner: oracle.add((i,j))
        direction='entry' if role=='inside' else 'exit'
        t=125*(nodes[i]['end']+nodes[j]['start'])/2
        labels.append(int(same_owner and any(e['actor_id']==a and e['direction']==direction
                                           and abs(e['timestamp_ms']-t)<=500 for e in events)))
    return dict(ids=ids,records=records,nodes=nodes,cross=cross,same=same,
                features=features,labels=labels,oracle=oracle,events=events)


def settle(case, eligible):
    cross=set(case['cross'])
    valid,maximal,chosen=chain_clearance.choose(case['nodes'],case['same']|set(eligible))
    def score(c):
        return count_bound.score(case['records'],sorted(set(c)&cross),case['oracle'],case['events'])
    return dict(score=score(chosen),selected=chosen,cardinality=len(chosen),
                valid_covers=len(valid),maximal_covers=len(maximal),
                oracle_best_tp=max(score(c)['tp'] for c in maximal))


def load_geometry(acq, obs, scene, producer):
    raw=local_pair_evidence.bound_bytes(Path(acq['observation_path']),acq['observation_sha256'])
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        binding=json.loads(str(z['binding'].item()))
        expected=dict(source_sha256=acq['source']['source_sha256'],model_sha256=acq['model_sha256'],
                      producer_sha256=producer)
        if any(binding.get(k)!=v for k,v in expected.items()):
            raise ValueError('mask cache provenance differs')
        offsets=z['offsets']; boxes=z['boxes']; shape=z['shape']
    n=len(boxes)
    if n!=len(obs) or n!=len(scene.area) or n!=acq['mask_rows'] or len(offsets)!=acq['frames']+1 or offsets[-1]!=n:
        raise ValueError('observation extent differs')
    frames=acq['frames']//2
    for f in range(acq['frames']):
        role='inside' if f<frames else 'outside'
        for i in range(offsets[f],offsets[f+1]):
            if obs[i]['role']!=role or obs[i]['tick']!=f%frames:
                raise ValueError('observation order differs')
    return geometry(boxes,scene.area,shape)


def run(freeze):
    f=json.loads(freeze.read_bytes()); files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper binding differs')
    for path,digest in files.items():
        if sha256_file(Path(path))!=digest:
            raise ValueError('bound input differs: '+path)
    def load(k): return chain_clearance.read(f[k],files[f[k]])
    old=load('previous')
    prior={tuple(c['key']):c['retained_exact'] for c in old['cases']}
    obs={tuple(c['binding']['key']):c['observations'] for c in load('anonymous')['cases']}
    plan={(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    acquisition={(r['group'],r['arm']):r for r in load('acquisition')['rows'] if r['split']=='train'}
    producer=load('source_receipt')['bindings']['dependencies']['pipeline/passage/benchmark/mask_observations.py']
    cases={}
    for scene in local_pair_evidence.load_evidence(Path(f['pair_receipt'])):
        key=scene.key
        groups=mask_memory_scope.scoped_exact(scene,set(),mask_memory_scope.temporal_edges(scene))
        c=prepare(groups,obs[key],load_geometry(acquisition[key],obs[key],scene,producer),plan[key]['events'])
        c['fold']=int(key[0].rsplit('-',1)[1])%4
        c['baseline']=settle(c,c['cross'])
        if key in prior:
            expected=prior[key]
            if c['ids']!=expected['ids'] or c['nodes']!=expected['groups'] or json.loads(json.dumps(c['baseline']))!={
                k:v for k,v in expected['arms']['time'].items() if k!='truth_possible_max'}:
                raise ValueError('prior graph or score differs')
        cases[key]=c
    if len(cases)!=104 or set(cases)!=set(obs) or set(cases)!=set(plan) or set(cases)!=set(acquisition) or len(prior)!=78:
        raise ValueError('scope differs')
    rows=[]; models={}
    for fold in range(4):
        train=[(k,c) for k,c in cases.items() if c['fold']!=fold]
        test=[(k,c) for k,c in cases.items() if c['fold']==fold]
        y=np.array([v for _,c in train for v in c['labels']])
        fam=np.array([k[0] for k,c in train for _ in c['labels']])
        models[str(fold)]={}
        for mode in ('endpoint','history'):
            x=np.array([v for _,c in train for v in c['features'][mode]])
            models[str(fold)][mode]=mask_memory_abstention.fit(x,y,fam)
        for key,c in test:
            row=dict(key=key,fold=fold,baseline=c['baseline'],edges=c['cross'],labels=c['labels'])
            for mode in ('endpoint','history'):
                x=np.array(c['features'][mode])
                logits=mask_memory_abstention.predict(models[str(fold)][mode],x) if len(x) else np.array([])
                eligible=[e for e,v in zip(c['cross'],logits,strict=True) if v>=0]
                row[mode]=dict(**settle(c,eligible),logits=logits.tolist(),eligible=eligible)
            rows.append(row)
    summary={}
    for scope in ('all','deciding'):
        summary[scope]={}
        for part in ('all','negative','counterflow','retreat','positive'):
            rs=[r for r in rows if (scope=='all' or r['fold']!=0) and (part=='all' or r['key'][1]==part)]
            summary[scope][part]=dict(scenes=len(rs),**{mode:{k:sum(r[mode]['score'][k] for r in rs)
                  for k in ('tp','fp','fn','correct_links','wrong_links')} for mode in ('baseline','endpoint','history')})
    s=summary['deciding']; new=s['all']['history']; base=s['all']['baseline']
    passed=(new['tp']>=107 and new['fp']<=4 and new['fn']<=13
            and s['negative']['history']['fp']==0 and s['counterflow']['history']['tp']>=s['counterflow']['baseline']['tp']
            and s['counterflow']['history']['fp']<=s['counterflow']['baseline']['fp']
            and new['tp']>=s['all']['endpoint']['tp'] and new['fp']<=s['all']['endpoint']['fp'])
    if (base['tp'],base['fp'],base['fn'])!=(107,10,13):
        raise ValueError('deciding baseline differs')
    payload=dict(freeze_sha256=sha256_file(freeze),bindings=f['bindings'],summary=summary,
                 decision='history_gate_passed' if passed else 'history_gate_failed',models=models,cases=rows)
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)
