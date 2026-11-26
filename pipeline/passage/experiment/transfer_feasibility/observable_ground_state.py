"""Synthetic mask-to-ground measurement with fixed joint motion settlement.

Features are anonymous masks, camera parameters and short geometric paths.
Credit supplies training targets and separate privileged evaluation controls.
No source trajectory enters feature extraction or anonymous prediction.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import joint_episode_association as joint
from pipeline.passage.experiment.transfer_feasibility import joint_state_dynamics as dynamics
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import owner_groups
from pipeline.passage.experiment.transfer_feasibility.native_continuation_graph import chains
from pipeline.passage.experiment.transfer_feasibility.short_mask_graph import packed_costs
from pipeline.passage.experiment.transfer_feasibility.spatial_continuation import assign
from pipeline.passage.experiment.transfer_feasibility.raster_finetune import split
from pipeline.passage.training.source_binding import sha256_file


SEED=261126
MODES=('single','temporal')
EPOCHS=60


def describe(data,rows,cameras):
    """Full-image occupancy, local silhouette, box and camera coordinates."""
    h,w=map(int,data['shape']);out=[]
    for r in rows:
        i=r['index'];mask=unpack(data['masks'][i],(h,w))
        y,x=np.nonzero(mask)
        if not len(x):raise ValueError('empty detector mask')
        a,b,c,d=int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)
        full=cv2.resize(mask.astype(np.float32),(16,12),interpolation=cv2.INTER_AREA).ravel()
        local=cv2.resize(mask[b:d,a:c].astype(np.float32),(8,8),interpolation=cv2.INTER_AREA).ravel()
        box=np.asarray(data['boxes'][i],np.float32)/[w,h,w,h]
        q=np.r_[np.quantile(x,[.1,.25,.5,.75,.9])/w,np.quantile(y,[.1,.25,.5,.75,.9])/h]
        camera=cameras[r['camera_role']]
        geometry=np.r_[box,[a/w,b/h,c/w,d/h],q,x.mean()/w,y.mean()/h,
                      x.std()/w,y.std()/h,len(x)/(w*h),len(x)/((c-a)*(d-b)),
                      float(data['confidence'][i]),float(r['camera_role']=='inside'),
                      camera['origin'],camera['forward'],camera['hfov_deg']/180.]
        out.append(np.r_[geometry,full,local])
    return np.asarray(out,np.float32)


def temporal_features(single,rows,groups):
    # At most four native observations in each direction. Explicit missing
    # context; no privileged re-linking or interpolation through a gap.
    width=single.shape[1];out=np.zeros((len(single),width+4*(width+1)),np.float32)
    out[:,:width]=single
    for g in groups:
        for k,i in enumerate(g):
            for slot,offset in enumerate((-4,-1,1,4)):
                j=k+offset
                if not 0<=j<len(g):continue
                t=g[j];gap=rows[t]['frame_index']-rows[i]['frame_index']
                if abs(gap)>8:continue
                start=width+slot*(width+1)
                out[i,start:start+width]=single[t]
                out[i,start+width]=gap/8
    return out


def extract(data,rows,cameras,dt):
    single=describe(data,rows,cameras)
    costs=packed_costs(data,rows,dt,125)
    links=assign(rows,{e:c for e,(_,c) in costs.items() if c<.85})
    groups=chains(range(len(rows)),links)
    return {'single':single,'temporal':temporal_features(single,rows,groups)},groups


def targets(data,rows,credits,actors):
    canonical={i for g in owner_groups(rows,credits,data) for i in g}
    pos,_=joint.state_measurements(rows,credits,actors,canonical)
    y=np.zeros((len(rows),2),np.float64);admit=np.zeros(len(rows),bool)
    for i,p in pos.items():
        y[i]=p;admit[i]=True
    return y,admit


class Model(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,128),
                               nn.SiLU(),nn.Linear(128,3))

    def forward(self,x):
        return self.net(x)


def fit(x,y,admit,seed=SEED):
    torch.manual_seed(seed)
    mean=x.mean(0);std=np.maximum(x.std(0),.05)
    a=torch.from_numpy((x-mean)/std);b=torch.from_numpy(y.astype(np.float32));c=torch.from_numpy(admit)
    model=Model(x.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    generator=torch.Generator().manual_seed(seed)
    losses=[]
    for _ in range(EPOCHS):
        total=0.
        for ids in torch.randperm(len(a),generator=generator).split(128):
            out=model(a[ids]);valid=c[ids]
            regression=nn.functional.smooth_l1_loss(out[valid,:2],b[ids][valid],beta=.1) if valid.any() else out.sum()*0
            classification=nn.functional.binary_cross_entropy_with_logits(out[:,2],valid.float())
            loss=regression+classification*.25
            opt.zero_grad();loss.backward();opt.step();total+=float(loss.detach())*len(ids)
        losses.append(total/len(a))
    model.eval()
    return model,mean,std,losses


def infer(fitted,x):
    model,mean,std,_=fitted
    with torch.no_grad():
        out=model(torch.from_numpy((x-mean)/std)).numpy()
    return out[:,:2].astype(np.float64),out[:,2]>=0


def exact_admission(rows,y,admit):
    """Previous privileged duplicate-view control, independent of estimates."""
    seen=set();ids=[]
    for i in np.flatnonzero(admit).tolist():
        k=(rows[i]['frame_index'],*map(float,y[i]))
        if k in seen:continue
        seen.add(k);ids.append(i)
    return ids


def settle(ids,rows,p,side,credits,truth,dt):
    fragments,links=dynamics.short_partition(ids,rows,p,side,dt)
    result=dynamics.settle(fragments,rows,p,side,credits,truth,dt,True)
    result['fragments']=len(fragments)
    result['short_wrong']=sum(v.owner(credits[i])!=v.owner(credits[j]) or
                              v.owner(credits[i]) is None for i,j in links)
    return result


def measurement(pred,y,admit,selected):
    delta=pred[admit]-y[admit]
    if not len(delta):raise ValueError('no credited measurement')
    e=np.linalg.norm(delta,axis=1)
    return dict(credited=int(admit.sum()),median_m=float(np.median(e)),p90_m=float(np.quantile(e,.9)),
                side_errors=int(np.count_nonzero((pred[admit,1]>0)!=(y[admit,1]>0))),
                admission_tp=int(np.count_nonzero(admit&selected)),
                admission_fp=int(np.count_nonzero(~admit&selected)),
                admission_fn=int(np.count_nonzero(admit&~selected)))


def evaluate(item,models,prior=None):
    rows=item['rows'];credits=item['credits'];truth=item['truth'];dt=item['dt']
    y=item['y'];admit=item['admit'];ids=exact_admission(rows,y,admit)
    # Preserve exact state for the privileged control.
    p,s=joint.state_measurements(rows,credits,item['actors'],ids)
    arms={'exact':settle(ids,rows,p,s,credits,truth,dt)}
    if prior is not None:
        old=prior['arms']['state_motion']
        for k in ('midpoint500','actor_interval125','events','link_counts'):
            if arms['exact'][k]!=old[k]:raise ValueError('prior exact-state parity differs: '+k)
    metrics={}
    for mode in MODES:
        pred,selected=infer(models[mode],item['features'][mode])
        metrics[mode]=measurement(pred,y,admit,selected)
        pos={i:pred[i] for i in range(len(rows))}
        side=['inside' if q[1]>0 else 'outside' for q in pred]
        for label,keep,pp,ss in [('estimated',ids,pos,side),
                                ('exact_side',ids,pos,s),
                                ('exact_position',ids,p,side),
                                ('anonymous',np.flatnonzero(selected).tolist(),pos,side)]:
            arms[mode+'_'+label]=settle(keep,rows,pp,ss,credits,truth,dt)
    return dict(key=item['key'],frames=item['frames'],truth=len(truth),rows=len(rows),
                admitted=len(ids),metrics=metrics,arms=arms)


def summarize(cases):
    summary={}
    for scope in ('all','dense','straight','dense_negative','dense_counterflow'):
        a=[c for c in cases if scope=='all' or
           (scope=='dense' and c['key'][0].startswith('continuation')) or
           (scope=='straight' and c['key'][0].startswith('straight')) or
           (scope.startswith('dense_') and c['key'][0].startswith('continuation') and c['key'][1]==scope[6:])]
        arms={}
        for name in cases[0]['arms']:
            vals=[c['arms'][name] for c in a]
            arms[name]={k:{m:sum(x[k][m] for x in vals) for m in ('tp','fp','fn')}
                        for k in ('midpoint500','actor_interval125')}
            arms[name].update(fragments=sum(x['fragments'] for x in vals),
                              short_wrong=sum(x['short_wrong'] for x in vals),
                              wrong_crossings=sum(x['wrong_owner_crossings'] for x in vals))
        summary[scope]=arms
    return summary


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=val for k,val in cohort.data_bindings().items()):raise ValueError('cohort differs')
    train,held=split(cohort)
    prior={tuple(c['key']):c['variants']['credited_original'] for c in json.loads(Path(f['dynamics_raw']).read_bytes())['cases']}
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    torch.set_num_threads(2);cv2.setNumThreads(1)
    def load(scene):
        data=cohort.observations(scene);rows=v.observation_index(data,scene.source.fps)
        spec=json.loads(Path(specs[scene.key]).read_bytes());dt=1000/scene.source.fps
        features,groups=extract(data,rows,spec['cameras'],dt)
        credit=cohort.audit(scene,data)['credits'];y,admit=targets(data,rows,credit,spec['actors'])
        return dict(key=scene.key,rows=rows,frames=len(data['rows']),features=features,groups=groups,
                    credits=credit,actors=spec['actors'],y=y,admit=admit,truth=cohort.truth(scene),dt=dt)
    training=[load(s) for s in train]
    if sum(x['frames'] for x in training)!=3940:raise ValueError('training frame extent differs')
    y=np.concatenate([x['y'] for x in training]);admit=np.concatenate([x['admit'] for x in training])
    models={};model_files={};output=Path(f['result_path']).parent
    for mode in MODES:
        models[mode]=fit(np.concatenate([x['features'][mode] for x in training]),y,admit)
        model,mean,std,loss=models[mode]
        q=output/(mode+'.pt')
        torch.save(dict(model=model.state_dict(),mean=mean,std=std,loss=loss),q)
        model_files[q.as_posix()]=sha256_file(q)
        print(mode,'train rows',len(y),'credited',int(admit.sum()),'loss',loss[0],loss[-1],flush=True)
    cases=[]
    for scene in held:
        item=load(scene);c=evaluate(item,models,prior.get(scene.key));cases.append(c)
        print(scene.key,c['metrics'],{k:a['actor_interval125'] for k,a in c['arms'].items()},flush=True)
    if sum(c['frames'] for c in cases)!=1816:raise ValueError('held frame extent differs')
    summary=summarize(cases);gates={}
    exact=summary['dense']['exact']['actor_interval125']
    if exact!=dict(tp=8,fp=0,fn=0):raise ValueError('held dense exact control differs')
    for mode in MODES:
        for label in ('estimated','anonymous'):
            name=mode+'_'+label;r=summary['dense'][name];a=r['actor_interval125'];b=r['midpoint500']
            gates[name]=dict(all_dense_truth=a['tp']==8 and b['tp']==8,extra=a['fp']<=1 and b['fp']<=1,
                negative_zero=summary['dense_negative'][name]['actor_interval125']['fp']==0,
                counterflow=summary['dense_counterflow'][name]['actor_interval125']==dict(tp=4,fp=0,fn=0),
                straight_retention=summary['straight'][name]['midpoint500']['tp']>=summary['straight']['exact']['midpoint500']['tp']-1,
                straight_extra=summary['straight'][name]['midpoint500']['fp']<=1)
    passing=[k for k,g in gates.items() if all(g.values())]
    decision='observable_ground_state_qualified' if any(k.endswith('_anonymous') for k in passing) else (
        'privileged_admission_required' if passing else 'observable_ground_state_reject')
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,
        gate=gates,passing=passing,decision=decision,cases=cases,model_files=model_files,
        train_rows=len(y),train_credited=int(admit.sum()),train_keys=[s.key for s in train],
        held_keys=[s.key for s in held]))
    print(json.dumps(dict(gate=gates,passing=passing,decision=decision),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
