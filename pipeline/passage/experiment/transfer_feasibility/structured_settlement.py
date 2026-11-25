"""Learn a complete anonymous event hypothesis, not individual owner links.

All chain-valid covers are available. Equal prior mass for each distinct
event tuple avoids rewarding arbitrary same-role fragmentation permutations.
The linear listwise objective supervises minimum settled event error only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path

import numpy as np
import torch

from pipeline.passage.experiment.transfer_feasibility import (
    chain_clearance as cc, count_bound, joint_count_hypotheses as joint,
    local_pair_evidence as pe, ordered_overlap, presence_settlement_audit as ps,
)
from pipeline.passage.training.source_binding import sha256_file


def geometry(boxes, area, shape):
    h,w=shape
    b=np.asarray(boxes,dtype=np.float64)/np.array([w,h,w,h])
    return np.column_stack(((b[:,:2]+b[:,2:])/2,np.log(np.maximum(b[:,2:]-b[:,:2],1e-6)),
                            np.asarray(area)/(h*w),b[:,0]<=1/w,b[:,2]>=1-1/w,
                            b[:,1]<=1/h,b[:,3]>=1-1/h))


def profile(group, obs, geom, source):
    ticks=np.array([obs[i]['tick'] for i in group])
    x=geom[group]; duration=int(ticks[-1]-ticks[0])
    if np.any(np.diff(ticks)<=0):
        raise ValueError('unordered episode')
    bins=np.minimum(2,3*(ticks-ticks[0])//(duration+1))
    history=[]
    for k in range(3):
        v=x[bins==k]
        history.extend([float(len(v)>0),*(v.mean(axis=0) if len(v) else np.zeros(x.shape[1]))])
    endpoint=-1 if source else 0
    near=np.flatnonzero(abs(ticks-ticks[endpoint])<=12)
    a,b=near[0],near[-1]
    motion=(x[b,:5]-x[a,:5])/max(1,int(ticks[b]-ticks[a]))
    return np.r_[1.,duration/24,len(group)/(duration+1),x[endpoint],
                 obs[group[0]]['logit']>=0,obs[group[-1]]['logit']>=0,history,motion]


def load_geometry(acq, obs, scene, producer):
    raw=pe.bound_bytes(Path(acq['observation_path']),acq['observation_sha256'])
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


def event_key(cover, nodes):
    # Integer sum of boundary ticks represents the exact midpoint.
    return tuple(sorted((nodes[j]['role'],nodes[i]['end']+nodes[j]['start'])
                        for i,j in cover if nodes[i]['role']!=nodes[j]['role']))


def design(groups, obs, geom):
    ids,records=ps.episode_graph(groups,obs)
    nodes=[dict(role=obs[g[0]]['role'],start=obs[g[0]]['tick'],end=obs[g[-1]]['tick'],
                start_clear=obs[g[0]]['logit']>=0,end_clear=obs[g[-1]]['logit']>=0) for g in ids]
    cross=set(ordered_overlap.edges(records)); old,costs=ps.time_graph(ids,records,obs)
    same=set(costs)-old
    valid,maximal,baseline=cc.choose(nodes,cross|same)
    before=[profile(g,obs,geom,True) for g in ids]
    after=[profile(g,obs,geom,False) for g in ids]
    # Distinct role/direction blocks. Same-role continuity gets its own
    # observable displacement, never an owner or appearance feature.
    width=2*len(before[0])+6 if before else 104
    features={}
    for i,j in sorted(cross|same):
        a,b=nodes[i],nodes[j]
        role=2*int(a['role']=='outside')+int(b['role']=='outside')
        gap=(b['start']-a['end'])/24
        diff=geom[ids[j][0],:5]-geom[ids[i][-1],:5] if (i,j) in same else np.zeros(5)
        vector=np.r_[gap,before[i],after[j],diff]
        x=np.zeros(4*width)
        x[role*width:(role+1)*width]=vector
        features[i,j]=x
    # Fix empty-graph dimension from the feature definition.
    if not before:
        width=2*(3+9+2+3*10+5)+6
    x=np.array([sum((features[e] for e in c),np.zeros(4*width)) for c in valid])
    keys=[event_key(c,nodes) for c in valid]
    multiplicity=Counter(keys)
    prior=np.array([1/multiplicity[k] for k in keys])
    prior/=prior.sum()
    return dict(ids=ids,records=records,nodes=nodes,cross=cross,covers=valid,
                maximal=maximal,baseline=baseline,features=x,keys=keys,prior=prior)


def annotate(case, events, obs):
    ids=case['ids']; cross=case['cross']
    oracle={(i,j) for i,j in cross if obs[ids[i][-1]]['owner'] is not None
            and obs[ids[i][-1]]['owner']==obs[ids[j][0]]['owner']}
    scores=[count_bound.score(case['records'],sorted(set(c)&cross),oracle,events)
            for c in case['covers']]
    error=np.array([s['fp']+s['fn'] for s in scores])
    target=case['prior']*(error==error.min())
    target/=target.sum()
    return scores,target


def fit(cases):
    # Equal family mass, equal scene mass inside family. Statistics over
    # hypotheses use the same multiplicity-corrected base measure.
    families=Counter(c['family'] for c in cases)
    weights=np.array([1/(len(families)*families[c['family']]) for c in cases])
    mean=sum(w*(c['prior']@c['features']) for w,c in zip(weights,cases,strict=True))
    scale=np.sqrt(sum(w*(c['prior']@((c['features']-mean)**2)) for w,c in zip(weights,cases,strict=True))).clip(1e-6)
    data=[(torch.from_numpy((c['features']-mean)/scale),torch.from_numpy(np.log(c['prior'])),
           torch.from_numpy(c['target'])) for c in cases]
    coef=torch.zeros(len(mean),dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([coef],max_iter=150,tolerance_grad=1e-9,tolerance_change=1e-12,line_search_fn='strong_wolfe')
    def objective():
        opt.zero_grad()
        loss=.05*(coef@coef)
        for w,(x,p,t) in zip(weights,data,strict=True):
            logits=x@coef+p
            loss=loss+w*(torch.logsumexp(logits,0)-t@logits)
        loss.backward()
        return loss
    opt.step(objective)
    loss=float(objective().detach()); grad=float(coef.grad.abs().max())
    if not np.isfinite(loss) or grad>1e-5:
        raise ValueError(f'fit did not converge: {loss}, {grad}')
    return dict(mean=mean.tolist(),scale=scale.tolist(),coef=coef.detach().numpy().tolist(),loss=loss,max_gradient=grad)


def choose(case, model):
    logits=(case['features']-model['mean'])/model['scale']@np.asarray(model['coef'])
    mass=np.exp(logits-logits.max())*case['prior']
    totals=Counter()
    for k,m in zip(case['keys'],mass,strict=True):
        totals[k]+=m
    key=min(totals,key=lambda k:(-totals[k],len(k),k))
    candidates=[i for i,k in enumerate(case['keys']) if k==key]
    i=min(candidates,key=lambda i:(-logits[i],joint.gap(case['covers'][i],case['nodes']),case['covers'][i]))
    return i,float(totals[key]/sum(totals.values()))


def summarize(rows):
    result={}
    for scope in ('all','deciding'):
        result[scope]={}
        for part in ('all','negative','counterflow','retreat','positive'):
            rs=[r for r in rows if (scope=='all' or r['fold']!=0) and (part=='all' or r['key'][1]==part)]
            result[scope][part]=dict(scenes=len(rs),**{mode:{k:sum(r[mode][k] for r in rs)
                for k in ('tp','fp','fn','correct_links','wrong_links','count_exact')} for mode in ('baseline','structured')})
    return result


def run(freeze):
    torch.set_num_threads(1)
    f=json.loads(freeze.read_bytes()); files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper binding differs')
    for path,digest in files.items():
        if sha256_file(Path(path))!=digest:
            raise ValueError('bound input differs: '+path)
    def load(k):return cc.read(f[k],files[f[k]])
    prior={tuple(c['key']):c['learned'] for c in load('capacity')['cases']}
    obs={tuple(c['binding']['key']):c['observations'] for c in load('anonymous')['cases']}
    plan={(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    acq={(r['group'],r['arm']):r for r in load('acquisition')['rows'] if r['split']=='train'}
    producer=load('source_receipt')['bindings']['dependencies']['pipeline/passage/benchmark/mask_observations.py']
    cases={}
    for scene in pe.load_evidence(Path(f['pair_receipt'])):
        key=scene.key; o=obs[key]
        observed=[{k:r[k] for k in ('role','tick','logit')} for r in o]
        c=design(scene.groups,observed,load_geometry(acq[key],o,scene,producer))
        scores,target=annotate(c,plan[key]['events'],o)
        base=c['covers'].index(c['baseline'])
        prev=prior[key]
        if scores[base]!=prev['chosen'] or len(scores)!=prev['valid_covers'] or len(c['baseline'])!=prev['maximum_cardinality'] or max(s['tp'] for s in scores if not s['fp'])!=prev['all_zero_fp_tp']:
            raise ValueError('prior capacity replay differs')
        c.update(scores=scores,target=target,base=base,family=key[0],fold=int(key[0].rsplit('-',1)[1])%4)
        cases[key]=c
    if len(cases)!=104 or not set(cases)==set(prior)==set(obs)==set(plan)==set(acq):
        raise ValueError('training scope differs')
    rows=[]; models={}
    for fold in range(4):
        model=fit([c for c in cases.values() if c['fold']!=fold]); models[str(fold)]=model
        for key,c in cases.items():
            if c['fold']!=fold:continue
            i,mass=choose(c,model)
            rows.append(dict(key=key,fold=fold,baseline=c['scores'][c['base']],structured=c['scores'][i],
                             baseline_cover=c['baseline'],selected_cover=c['covers'][i],event_key=c['keys'][i],
                             selected_mass=mass,valid_covers=len(c['covers']),distinct_event_hypotheses=len(set(c['keys'])),
                             selected_cardinality=len(c['covers'][i]),maximum_cardinality=len(c['baseline']),
                             best_event_error=min(s['fp']+s['fn'] for s in c['scores'])))
    summary=summarize(rows); s=summary['deciding']; b=s['all']['baseline']; a=s['all']['structured']
    if (b['tp'],b['fp'],b['fn'])!=(105,18,15):
        raise ValueError('deciding baseline differs')
    passed=(a['tp']>=110 and a['fp']<=8 and s['negative']['structured']['fp']==0
            and s['counterflow']['structured']['tp']>=s['counterflow']['baseline']['tp']
            and s['counterflow']['structured']['fp']<=s['counterflow']['baseline']['fp'])
    out=Path(f['result_path']);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(dict(freeze_sha256=sha256_file(freeze),bindings=f['bindings'],
            decision='structured_gate_passed' if passed else 'structured_gate_failed',summary=summary,models=models,cases=rows),
            indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)
