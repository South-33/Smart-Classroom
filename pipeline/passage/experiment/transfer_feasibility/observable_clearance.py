"""Held-family clearance classification, with ideal local run partitions."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.temporal_transfer_state.probe import build_scene
from pipeline.passage.experiment.transfer_feasibility import count_bound, probe
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE=P/'benchmark/receipts/transfer-observable-clearance-v1-freeze-20261125.json'
OUT=P/'experiment/transfer_feasibility/output/observable-clearance-v1'
RESULT=OUT/'result.json'
MODES=('linear','mlp')


def samples(x,y):
    """Only observed mask features and role enter the classifier."""
    actor,tick,role=np.nonzero(x[...,0])
    features=np.column_stack((x[actor,tick,role,1:],role)).astype(np.float32)
    signed=np.where(role==0,1.,-1.)*y[actor,tick]
    target=signed>=probe.RADIUS-probe.EPS
    return features,target,(actor,tick,role),signed


def fit(scenes,mode):
    pairs=[samples(s['x'],s['y']) for s in scenes]
    x=torch.from_numpy(np.concatenate([p[0] for p in pairs]))
    y=torch.from_numpy(np.concatenate([p[1] for p in pairs]).astype(np.float32))
    mean,std=x.mean(0),x.std(0).clamp_min(.02)
    x=(x-mean)/std
    positive=int(y.sum()); negative=len(y)-positive
    if not positive or not negative: raise ValueError('missing training class')
    weights=torch.where(y>0,len(y)/(2*positive),len(y)/(2*negative))
    torch.manual_seed(17)
    model=nn.Linear(x.shape[1],1) if mode=='linear' else nn.Sequential(
        nn.Linear(x.shape[1],32),nn.GELU(),nn.Linear(32,32),nn.GELU(),nn.Linear(32,1))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    for _ in range(40):
        for idx in torch.randperm(len(y)).split(512):
            logit=model(x[idx]).squeeze(-1)
            loss=(nn.functional.binary_cross_entropy_with_logits(logit,y[idx],reduction='none')*weights[idx]).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    return model.eval(),mean,std,dict(positive=positive,negative=negative)


def endpoints(scene,records,history,candidates):
    """Map frozen candidate endpoints to the same credited observations."""
    endpoints={}
    for i,k in sorted({(i,0) for i,j in candidates}|{(j,-1) for i,j in candidates}):
        (role,_,_),actor,_=records[i]; ray=history[i]['predicted'][k]; tick=round(ray[0]/.125)
        a=scene['actors'].index(actor); row=scene['x'][a,tick,role]
        if not row[0] or bool(row[-4:-1].any())!=ray[-1]:
            raise ValueError('endpoint support or clipping differs from bearing history')
        endpoints[i,k]=(a,tick,role)
    return endpoints


def evaluate(scene,role,history,anchor,models):
    x,y=scene['x'],scene['y']; records=role['records']; candidates=role['candidates']
    oracle={tuple(e) for e in role['oracle']}; ends=endpoints(scene,records,history,candidates)
    prior={(r['record'],r['end']):r for r in anchor['endpoints']}
    if set(prior)!=set(ends): raise ValueError('endpoint coverage differs')
    features,target,indices,signed=samples(x,y)
    scores={}; diagnostics={}; predictions={}
    for mode,(model,mean,std) in models.items():
        with torch.no_grad():
            logits=model((torch.from_numpy(features)-mean)/std).squeeze(-1).numpy()
        logits_grid=np.full(x.shape[:3],np.nan,np.float32); logits_grid[indices]=logits
        predictions[mode]=logits_grid
        decision=logits>=0; clipped=x[indices][:,-4:-1].any(1)
        groups={'all':np.ones(len(target),bool),'top_side_clipped':clipped,
                'band':abs(signed)<probe.RADIUS,'opposite_clear':signed<=-probe.RADIUS,
                'expected_clear':target}
        diagnostics[mode]={k:dict(n=int(m.sum()),positive=int((target&m).sum()),
            false_clear=int((m&decision&~target).sum()),missed_clear=int((m&~decision&target).sum())) for k,m in groups.items()}
    rows=[]
    for (i,k),idx in ends.items():
        a,t,r=idx; expected=(1 if r==0 else -1)*y[a,t]>=probe.RADIUS-probe.EPS
        old=prior[i,k]
        if abs(float(y[a,t])-old['root_y_m'])>1e-6 or bool(expected)!=((1 if r==0 else -1)*old['root_y_m']>=probe.RADIUS-probe.EPS):
            raise ValueError('endpoint physical truth differs')
        rows.append(dict(record=i,end=k,role=r,tick=t,expected=bool(expected),clipped=old['clipped'],
                         logits={mode:float(predictions[mode][idx]) for mode in models}))
    by_end={(r['record'],r['end']):r for r in rows}
    for mode in ('role','unclipped','root',*models):
        def clear(r):
            if mode=='role': return True
            if mode=='unclipped': return not r['clipped']
            if mode=='root': return r['expected']
            return r['logits'][mode]>=0
        eligible=[(i,j) for i,j in candidates if clear(by_end[i,0]) and clear(by_end[j,-1])]
        selected=count_bound.assignment(records,eligible)
        scores[mode]=dict(eligible=eligible,selected=selected,score=count_bound.score(records,selected,oracle,scene['events']))
    return dict(key=[scene['group'],scene['arm']],fold=scene['fold'],endpoints=rows,diagnostics=diagnostics,results=scores)


def load_scene(row,acquired,bindings,expected_cache,freeze_digest):
    path=OUT/(row['group']+'-'+row['arm']+'.npz')
    binding=dict(freeze_sha256=freeze_digest,group=row['group'],arm=row['arm'],audit_cache_sha256=expected_cache)
    if path.exists():
        with np.load(path,allow_pickle=False) as f:
            if json.loads(str(f['binding'].item()))!=binding: raise ValueError('feature checkpoint drift')
            x,y=f['x'],f['y']; actors=f['actors'].tolist()
        return dict(group=row['group'],arm=row['arm'],actors=actors,x=x,y=y,events=row['events'],fold=int(row['group'].rsplit('-',1)[1])%4)
    s=build_scene(row,acquired,bindings)
    if s['cache_sha256']!=expected_cache: raise ValueError('actor credit differs from earlier audit')
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f,x=s['x'],y=s['y'],actors=s['actors'],binding=json.dumps(binding,sort_keys=True))
    temp.replace(path)
    return s


def summarize(cases):
    summary={}
    for mode in ('role','unclipped','root',*MODES):
        scores=[c['results'][mode]['score'] for c in cases]
        summary[mode]={k:sum(s[k] for s in scores) for k in ('tp','fp','fn','correct_links','wrong_links','count_exact')}
        summary[mode]['standalone_negative_fp']=sum(s['fp'] for c,s in zip(cases,scores,strict=True) if c['key'][1]=='negative')
        summary[mode]['exact_scenes']=sum(s['fp']==s['fn']==0 for s in scores)
    return summary


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in f['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    plan=load('plan'); acquired=load('acquisition'); source=load('source_receipt'); old=load('temporal_result'); role=load('role_result'); audit=load('anchor_audit'); v1=load('bearing_v1'); v2=load('bearing_v2'); control=load('clearance_result')
    rows=[r for r in plan['rows'] if r['split']=='train']; assert len(rows)==104 and sum(len(r['events']) for r in rows)==160
    by_scene={(r['group'],r['arm']):r for r in acquired['rows'] if r['split']=='train'}
    roles={(s['group'],s['arm']):s for s in role['scenes']}; anchors={tuple(c['key']):c for c in audit['scenes']}; controls={tuple(c['key']):c for c in control['cases']}
    histories={tuple(c['binding']['key']):c['history'] for c in v1['cases']+v2['cases']}
    keys={(r['group'],r['arm']) for r in rows}
    if not all(set(v)==keys for v in (by_scene,roles,anchors,histories,controls)): raise ValueError('scope differs')
    torch.set_num_threads(2); cv2.setNumThreads(1); OUT.mkdir(parents=True,exist_ok=True)
    scenes=[]; freeze_digest=h(FREEZE)
    for n,row in enumerate(rows,1):
        key=(row['group'],row['arm']); a=by_scene[key]
        s=load_scene(row,a,source['bindings'],old['audit_cache_sha256']['/'.join(key)],freeze_digest)
        scenes.append(s)
        if n%8==0: print('features',n,'/104',flush=True)
    cases=[]; fits=[]
    for fold in range(4):
        train=[s for s in scenes if s['fold']!=fold]; held=[s for s in scenes if s['fold']==fold]
        if len(held)!=26 or {s['group'] for s in train}&{s['group'] for s in held}: raise ValueError('family split differs')
        models={}
        for mode in MODES:
            model,mean,std,census=fit(train,mode); models[mode]=(model,mean,std)
            fits.append(dict(fold=fold,mode=mode,**census))
        for s in held:
            key=(s['group'],s['arm']); result=evaluate(s,roles[key],histories[key],anchors[key],models)
            for mode,previous in (('role','baseline'),('unclipped','unclipped'),('root','root')):
                expected=controls[key][previous]
                if mode!='role': expected=expected['score']
                if result['results'][mode]['score']!=expected: raise ValueError('control score differs')
            cases.append(result)
        print('held fold',fold,summarize([c for c in cases if c['fold']==fold]),flush=True)
    summary=summarize(cases); primary=summary['mlp']; passed=primary['tp']>=157 and primary['fp']==0 and primary['fn']<=3 and primary['exact_scenes']>=101 and primary['standalone_negative_fp']==0
    publish(RESULT,dict(summary=summary,cases=cases,fits=fits,decision='gate_passed' if passed else 'gate_failed',bindings=f['bindings']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
