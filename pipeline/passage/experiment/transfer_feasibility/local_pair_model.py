"""Held-family duplicate and short continuity decisions using mask geometry."""
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from pipeline.passage.benchmark import mask_state_rows, verified_mask_scene
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.transfer_feasibility import anonymous_capacity, spatial_continuation
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE=P/'benchmark/receipts/transfer-local-pairs-v1-freeze-20261125.json'
OUT=P/'experiment/transfer_feasibility/output/local-pairs-v1'
RESULT=OUT/'result.json'
BITS=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1)


def pair_rows(data,obs):
    """All same-camera pairs within two ticks, without audit credit."""
    frames=defaultdict(list)
    for o in obs: frames[o['role'],o['source_frame']].append(o['index'])
    features=np.stack([o['features'].numpy() for o in obs]); boxes=data['boxes']; masks=data['masks']
    area=BITS[masks].sum(1); pairs=[]; values=[]
    for (role,t),ids in sorted(frames.items()):
        for gap in range(3):
            for i in ids:
                for j in frames.get((role,t+gap),[]):
                    if gap==0 and j<=i: continue
                    a,b=boxes[i],boxes[j]; scale=max(1.,a[3]-a[1],b[3]-b[1]); center=((b[:2]+b[2:])-(a[:2]+a[2:]))/(2*scale)
                    inter=float(BITS[np.bitwise_and(masks[i],masks[j])].sum()); ai,aj=float(area[i]),float(area[j])
                    values.append(np.r_[features[i],features[j],center,np.log(max(1.,aj)/max(1.,ai)),inter/max(1.,ai+aj-inter),inter/max(1.,min(ai,aj)),gap])
                    pairs.append((i,j,gap))
    return np.asarray(pairs,dtype=np.int32).reshape(-1,3),np.asarray(values,dtype=np.float32).reshape(-1,42)


def fit(x,y):
    x=torch.from_numpy(x); y=torch.from_numpy(y.astype(np.float32)); mean=x.mean(0); std=x.std(0).clamp_min(.02); x=(x-mean)/std
    pos=int(y.sum()); neg=len(y)-pos
    if not pos or not neg: raise ValueError('missing pair class')
    weights=torch.where(y>0,len(y)/(2*pos),len(y)/(2*neg)); torch.manual_seed(17)
    model=nn.Sequential(nn.Linear(x.shape[1],32),nn.GELU(),nn.Linear(32,32),nn.GELU(),nn.Linear(32,1)); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    for _ in range(40):
        for idx in torch.randperm(len(y)).split(512):
            loss=(nn.functional.binary_cross_entropy_with_logits(model(x[idx]).squeeze(-1),y[idx],reduction='none')*weights[idx]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval(),mean,std


def partition(obs,pairs,logits,area):
    """Complete-link same-frame collapse; finite one-to-one temporal matching."""
    scores={(int(i),int(j)):float(v) for (i,j,_),v in zip(pairs,logits,strict=True)}
    frames=defaultdict(list)
    for i,o in enumerate(obs): frames[o['role'],o['tick']].append(i)
    kept=[]; duplicates=[]
    for ids in frames.values():
        clusters=[]
        for i in sorted(ids,key=lambda i:(-area[i],i)):
            for g in clusters:
                if all(scores.get(tuple(sorted((i,j))),-1)>=0 for j in g):
                    g.append(i); break
            else: clusters.append([i])
        for g in clusters:
            kept.append(g[0]); duplicates.extend((i,g[0]) for i in g[1:])
    kept.sort(); remap={i:j for j,i in enumerate(kept)}
    costs={(remap[int(i)],remap[int(j)]):1/(1+float(v)) for (i,j,gap),v in zip(pairs,logits,strict=True) if gap>0 and v>=0 and i in remap and j in remap}
    selected=spatial_continuation.assign([None]*len(kept),costs)
    next_node=dict(selected); incoming={j for i,j in selected}; groups=[]
    for i in range(len(kept)):
        if i in incoming: continue
        chain=[i]
        while chain[-1] in next_node: chain.append(next_node[chain[-1]])
        groups.append([kept[k] for k in chain])
    if sorted(i for g in groups for i in g)!=kept: raise ValueError('partition coverage')
    return groups,duplicates


def score_groups(groups,obs,roots,events):
    kept=sorted(i for g in groups for i in g); remap={i:j for j,i in enumerate(kept)}
    rows=[dict(role=obs[i]['role'],source_frame=obs[i]['tick']) for i in kept]
    ids,records,_=anonymous_capacity.graph(rows,[[remap[i] for i in g] for g in groups]); ids=[[kept[i] for i in g] for g in ids]
    return dict(groups=ids,mixed=sum(len({obs[i]['owner'] for i in g if obs[i]['owner'] is not None})>1 for g in ids),results=spatial_continuation.evaluate(dict(groups=ids,records=records),obs,roots,events))


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes()); digest=h(FREEZE)
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,want in f['bindings']['files'].items():
        if h(Path(path))!=want: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    plan=load('plan'); acquired=load('acquisition'); source=load('source_receipt'); temporal=load('temporal_result'); anonymous=load('anonymous_result'); prior=load('spatial_result')
    rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}; acq={(r['group'],r['arm']):r for r in acquired['rows'] if r['split']=='train'}; old={tuple(c['binding']['key']):c for c in anonymous['cases']}; controls={tuple(c['key']):c for c in prior['cases']}
    if len(rows)!=104 or set(rows)!=set(old) or set(rows)!=set(controls) or set(rows)!=set(acq): raise ValueError('scope differs')
    cv2.setNumThreads(1); torch.set_num_threads(2); OUT.mkdir(parents=True,exist_ok=True); paths=verified_mask_scene.audit_paths(); producer=source['bindings']['dependencies']['pipeline/passage/benchmark/mask_observations.py']; scenes=[]
    for n,(key,row) in enumerate(rows.items(),1):
        a=acq[key]; spec=read_bound(Path(row['spec_path']),row['spec_sha256']); obs=old[key]['observations']; q=OUT/('-'.join(key)+'.npz')
        binding=dict(freeze=digest,observation=a['observation_sha256'],audit=temporal['audit_cache_sha256']['/'.join(key)])
        if q.exists():
            with np.load(q,allow_pickle=False) as z:
                if json.loads(str(z['binding'].item()))!=binding: raise ValueError('pair cache drift')
                pairs,x,y,area=z['pairs'],z['x'],z['y'],z['area']
        else:
            data=verified_mask_scene.observations(Path(spec['output_dir']),a['source']['source_sha256'],Path(a['observation_path']),a['observation_sha256'],a['model_sha256'],producer); observations=mask_state_rows.observation_rows(data); pairs,x=pair_rows(data,observations); area=BITS[data['masks']].sum(1)
            credit=verified_mask_scene.frozen_credit(paths[binding['audit']],binding['audit'],data,a['observation_sha256'])['credits']; owners=[name if name is not None and share>=.5 else None for name,share in credit]
            if [(r['index'],r['role'],r['tick'],r['owner']) for r in obs]!=[(o['index'],o['role'],o['source_frame'],owner) for o,owner in zip(observations,owners,strict=True)]: raise ValueError('row parity')
            y=np.asarray([(-1 if owners[i] is None or owners[j] is None else int(owners[i]==owners[j])) for i,j,_ in pairs],np.int8)
            temp=q.with_suffix('.tmp')
            with temp.open('wb') as out: np.savez_compressed(out,pairs=pairs,x=x,y=y,area=area,binding=json.dumps(binding,sort_keys=True))
            temp.replace(q)
        scenes.append(dict(key=key,fold=int(key[0].rsplit('-',1)[1])%4,pairs=pairs,x=x,y=y,area=area,roots={a['actor_id']:[s['position_m'][:2] for s in a['trajectory']['samples']] for a in spec['actors']}))
        if n%8==0: print('features',n,flush=True)
    cases=[]; fits=[]
    for fold in range(4):
        train=[s for s in scenes if s['fold']!=fold]; held=[s for s in scenes if s['fold']==fold]; assert len(held)==26 and not {s['key'][0] for s in train}&{s['key'][0] for s in held}
        models=[]
        for duplicate in (True,False):
            xs=[]; ys=[]
            for s in train:
                m=((s['pairs'][:,2]==0)==duplicate)&(s['y']>=0); xs.append(s['x'][m]); ys.append(s['y'][m])
            x,y=np.concatenate(xs),np.concatenate(ys); models.append(fit(x,y)); fits.append(dict(fold=fold,duplicate=duplicate,positive=int(y.sum()),negative=int(len(y)-y.sum())))
        for s in held:
            key=s['key']; obs=old[key]['observations']; logits=np.empty(len(s['pairs']),np.float32); pair_stats={}
            for duplicate,(model,mean,std) in zip((True,False),models,strict=True):
                m=(s['pairs'][:,2]==0)==duplicate
                with torch.no_grad(): logits[m]=model((torch.from_numpy(s['x'][m])-mean)/std).squeeze(-1).numpy()
                y=s['y'][m]; p=logits[m]>=0; pair_stats[str(duplicate)]=dict(tp=int(sum(p&(y==1))),fp=int(sum(p&(y==0))),fn=int(sum(~p&(y==1))),tn=int(sum(~p&(y==0))),unknown=int(sum(y<0)))
            groups,dropped=partition(obs,s['pairs'],logits,s['area']); events=rows[key]['events']; roots=s['roots']
            result=score_groups(groups,obs,roots,events); baseline=score_groups(old[key]['runtime']['groups'],obs,roots,events)
            cases.append(dict(key=key,fold=fold,pair_stats=pair_stats,duplicates=dropped,duplicate_wrong=sum(obs[i]['owner'] is None or obs[i]['owner']!=obs[j]['owner'] for i,j in dropped),candidate=result,baseline=baseline,privileged=controls[key]['local']['root_joint']['score']))
        print('fold',fold,'done',flush=True)
    summary={}
    for scope in ('focus','counterflow','all'):
        cs=[c for c in cases if scope=='all' or (c['key'][1]=='counterflow')==(scope=='counterflow')]; summary[scope]={}
        for arm in ('baseline','candidate'):
            for mode in ('root_joint','mlp_joint'):
                summary[scope][arm+'_'+mode]={k:sum(c[arm]['results'][mode]['score'][k] for c in cs) for k in ('tp','fp','fn')}
            summary[scope][arm+'_groups']=sum(len(c[arm]['groups']) for c in cs); summary[scope][arm+'_mixed']=sum(c[arm]['mixed'] for c in cs)
        summary[scope]['privileged']={k:sum(c['privileged'][k] for c in cs) for k in ('tp','fp','fn')}
        summary[scope]['duplicates']=sum(len(c['duplicates']) for c in cs); summary[scope]['duplicate_wrong']=sum(c['duplicate_wrong'] for c in cs)
        summary[scope]['pairs']={m:{k:sum(c['pair_stats'][m][k] for c in cs) for k in ('tp','fp','fn','tn','unknown')} for m in ('True','False')}
    s=summary['focus']['candidate_root_joint']; passed=s['tp']>=94 and s['fp']==0 and s['fn']<=2
    publish(RESULT,dict(summary=summary,cases=cases,fits=fits,bindings=f['bindings'],decision='gate_passed' if passed else 'gate_failed')); print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
