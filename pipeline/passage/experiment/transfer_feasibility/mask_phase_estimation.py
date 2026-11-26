"""Held-family signed motion from anonymous local instance-mask windows.

Geometry proposes links; exact synthetic ownership labels them only after
feature extraction. This is not a trajectory assignment or event decoder.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.benchmark.track_audit_snapshot import iou
from pipeline.passage.experiment.transfer_feasibility.edge_geometry_capacity import camera
from pipeline.passage.experiment.transfer_feasibility.mask_cohort import MaskCohort
from pipeline.passage.experiment.transfer_feasibility.physical_phase_bound import phases
from pipeline.passage.experiment.transfer_feasibility.pixel_direction import plane
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.source_binding import sha256_file


def local_pairs(frames, boxes):
    """All four-tick endpoint pairs with an intermediate geometric link.

    Existing local envelope: 1–3 ticks and box IoU >= .25. A direct four-tick
    jump is not enough. Retain possible intermediate paths for audit only.
    """
    ticks=defaultdict(list)
    for i,(role,t) in enumerate(frames):ticks[role,t].append(i)
    forward=defaultdict(list)
    for (role,t),ids in ticks.items():
        for u in range(t+1,t+4):
            for i in ids:
                for j in ticks.get((role,u),()):
                    if iou(boxes[i],boxes[j])>=.25:forward[i].append(j)
    for i,(role,t) in enumerate(frames):
        paths=defaultdict(list)
        pending=[(i,)]
        while pending:
            p=pending.pop()
            for j in forward[p[-1]]:
                end=frames[j][1]
                if end==t+4:paths[j].append(p+(j,))
                elif end<t+4:pending.append(p+(j,))
        for j,options in sorted(paths.items()):yield i,j,options


def ray_summary(cam, points):
    p,valid=plane(cam,np.asarray(points,dtype=float))
    p=p[valid]
    if not len(p):return np.zeros(7)
    return np.r_[np.quantile(p[:,0],[.1,.5,.9]),np.quantile(p[:,1],[.1,.5,.9]),valid.mean()]


def observation_features(cam, box, mask, confidence):
    h,w=mask.shape;x1,y1,x2,y2=box
    coords=np.array([[x,y] for x in (x1,(x1+x2)/2,x2) for y in (y1,(y1+y2)/2,y2)])
    base=np.r_[x1/w,y1/h,x2/w,y2/h,(x2-x1)/w,(y2-y1)/h,confidence,
               ray_summary(cam,coords),np.asarray(cam.forward),np.asarray(cam.right),np.asarray(cam.up)]
    yy,xx=np.nonzero(mask)
    if not len(xx):raise ValueError('empty mask')
    # Quantile rays summarize multiple visible body regions. They are not
    # claimed to be constant-height anatomical correspondences.
    pixels=np.column_stack((xx,yy));q=np.quantile(pixels,[.1,.25,.5,.75,.9],axis=0)
    shape=np.r_[q[:,0]/w,q[:,1]/h,len(xx)/(w*h),xx.mean()/w,yy.mean()/h,
                [mask[0].any(),mask[-1].any(),mask[:,0].any(),mask[:,-1].any()],ray_summary(cam,pixels)]
    return base,shape


def pair_features(a,b):
    return np.r_[a,b,b-a]


def fit(x,y):
    """Fixed balanced unit-ridge four-class classifier, train folds only."""
    mean=x.mean(0);scale=x.std(0).clip(.05,None)
    a=np.column_stack((np.ones(len(x)),(x-mean)/scale)); counts=np.bincount(y,minlength=4)
    if not counts.all():raise ValueError('missing training class')
    weights=len(y)/(4*counts[y]); penalty=np.eye(a.shape[1]);penalty[0,0]=0
    coef=np.linalg.solve(a.T@(weights[:,None]*a)+penalty,a.T@(weights[:,None]*np.eye(4)[y]))
    return mean,scale,coef


def predict(model,x):
    mean,scale,coef=model
    return np.argmax(np.column_stack((np.ones(len(x)),(x-mean)/scale))@coef,axis=1)


def describe(predictions,actor):
    """Actor-phase audit only; pivot and owner never enter the estimator."""
    pivot=actor['pivot_ms'];sign=actor['sign'];after=-sign if actor['retreat'] else sign
    first={v for t,v in predictions if pivot-1500<=125*t and 125*(t+4)<=pivot and v}
    second={v for t,v in predictions if pivot<=125*t and 125*(t+4)<=pivot+1500 and v}
    return dict(expected=sign in first and after in second,
                ambiguous=bool(first and second and (first!={sign} or second!={after})),same_direction=bool(first&second))


def collect(cohort,s,prior):
    data=cohort.read(s);spec=cohort.spec(s);h,w=map(int,data['shape'])
    cameras={r:camera(r,v,w,h) for r,v in spec['cameras'].items()}
    frames=[(r['role'],r['source_frame']) for f,r in enumerate(data['rows']) for _ in range(int(data['offsets'][f]),int(data['offsets'][f+1]))]
    boxes=data['boxes'];features=[observation_features(cameras[role],box,unpack(m,(h,w)),conf)
                for (role,_),box,m,conf in zip(frames,boxes,data['masks'],data['confidence'],strict=True)]
    pairs=list(local_pairs(frames,boxes))
    x=np.array([pair_features(features[i][0],features[j][0]) for i,j,_ in pairs]);extra=np.array([pair_features(features[i][1],features[j][1]) for i,j,_ in pairs])
    # Only now open historical actor credit and root motion targets.
    credit=cohort.audit(s,data);owners=[a if v>=.8 else None for a,v in credit['credits']]
    roots={a['actor_id']:[v['position_m'][1] for v in a['trajectory']['samples']] for a in spec['actors']}
    ticks=defaultdict(lambda:defaultdict(set))
    for (role,t),a in zip(frames,owners,strict=True):
        if a is not None:ticks[a][role].add(t)
    labels=[];meta=[]
    for i,j,paths in pairs:
        a,b=owners[i],owners[j];role,t=frames[i];label=-1
        if a is not None and b is not None:
            if a!=b:label=3
            elif any(all(owners[k]==a for k in p) for p in paths):
                dy=roots[a][t+4]-roots[a][t];label=2 if dy>=.1 else (0 if dy<=-.1 else 1)
        labels.append(label);meta.append((i,j,a,role,t,label))
    actors=[]
    for a in prior['actors']:
        name=a['actor'];availability=phases(ticks[name],roots[name],a['pivot_ms'],a['sign'],a['retreat'])
        known=[(t,label-1) for _,_,owner,_,t,label in meta if owner==name and 0<=label<=2]
        actors.append(dict(actor=name,retreat=a['retreat'],sign=a['sign'],pivot_ms=a['pivot_ms'],
                           raw=a['arms']['raw']['expected'],mask=availability,oracle=describe(known,a)))
    conflict=[]
    for t in prior['ticks']:
        tick,role=t['tick'],t['role']
        windows={a['actor']:any(owner==a['actor'] and r==role and start<=tick<=start+4 and label==a['sign']+1
                                  for _,_,owner,r,start,label in meta) for a in actors}
        ids={a['actor']:[i for i,(r,u) in enumerate(frames) if r==role and u==tick and owners[i]==a['actor']] for a in actors}
        separate=any(iou(boxes[i],boxes[j])<.25 for i in ids[actors[0]['actor']] for j in ids[actors[1]['actor']])
        conflict.append(dict(role=role,tick=tick,old=t['old'],raw_phase=t['supported'],mask_phase=separate and all(windows.values())))
    return dict(key=s.key,fold=s.fold,close=prior['close'],actors=actors,conflict=conflict,x=x,mask_x=np.column_stack((x,extra)),labels=np.array(labels),meta=meta)


def summarize(cases):
    summary={}
    for scope in ('crossing','close','retreat','positive','counterflow'):
        actors=[a for c in cases for a in c['actors'] if (scope=='retreat' and a['retreat']) or (not a['retreat'] and (scope=='crossing' or (scope=='close' and c['close']) or scope==c['key'][1]))]
        summary[scope]=dict(actors=len(actors),union=sum(a['raw'] or a['mask']['expected'] for a in actors),
          **{arm:{k:sum(a[arm][k] for a in actors) for k in ('expected','ambiguous','same_direction')} for arm in ('mask','oracle','box_fit','mask_fit') if all(arm in a for a in actors)})
    return summary


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('bound file differs: '+p)
    prior={tuple(c['key']):c for c in bound_json(f['prior_phase'],f['bindings']['files'][f['prior_phase']])['cases']}
    cohort=MaskCohort(f);cases=[]
    for s in cohort.scenes:
        cases.append(collect(cohort,s,prior[s.key]))
        if len(cases)%8==0:print('collected',len(cases),flush=True)
    if len(cases)!=104 or sum(len(c['actors']) for c in cases)!=208:raise ValueError('cohort extent differs')
    summary=summarize(cases);print('availability',json.dumps(summary),flush=True)
    availability=dict(union=summary['crossing']['union']>=149,mask=summary['crossing']['mask']['expected']>=140,
                      close=summary['close']['mask']['expected']>=36,retreat=summary['retreat']['mask']['expected']>=43,
                      local_oracle=summary['crossing']['oracle']['expected']>=130 and summary['close']['oracle']['expected']>=32)
    confusion={arm:np.zeros((4,4),dtype=int) for arm in ('box_fit','mask_fit')}
    if all(availability.values()):
        for fold in range(4):
            train=[c for c in cases if c['fold']!=fold]
            for arm,field in [('box_fit','x'),('mask_fit','mask_x')]:
                model=fit(np.concatenate([c[field][c['labels']>=0] for c in train]),np.concatenate([c['labels'][c['labels']>=0] for c in train]))
                for c in cases:
                    if c['fold']!=fold:continue
                    z=predict(model,c[field]);c[arm+'_predictions']=z.tolist()
                    for y,p in zip(c['labels'],z,strict=True):
                        if y>=0:confusion[arm][y,p]+=1
                    for a in c['actors']:
                        # Evaluate actual signed predictions on known same-owner
                        # candidate windows; no claim that association is solved.
                        a[arm]=describe([(m[4],int(p)-1) for m,p in zip(c['meta'],z,strict=True) if m[2]==a['actor'] and 0<=m[5]<=2 and p!=3],a)
        summary=summarize(cases)
    accuracy={arm:float(np.mean(np.diag(m)[:3]/m.sum(1)[:3])) for arm,m in confusion.items()} if all(availability.values()) else {}
    gate={}
    if accuracy:
        gate=dict(sign_accuracy=accuracy['mask_fit']>=.85,mask_gain=accuracy['mask_fit']>=accuracy['box_fit']+.02,
                  crossing=summary['crossing']['mask_fit']['expected']>=130,close=summary['close']['mask_fit']['expected']>=32,
                  retreat=summary['retreat']['mask_fit']['expected']>=40 and summary['retreat']['mask_fit']['same_direction']<=3)
    ticks=[t for c in cases for t in c['conflict']]
    if len(ticks)!=45 or sum(t['raw_phase'] for t in ticks)!=31:raise ValueError('conflict parity differs')
    summary['conflict']=dict(ticks=45,mask=sum(t['mask_phase'] for t in ticks),union=sum(t['mask_phase'] or t['raw_phase'] for t in ticks),
                             recovered=sum(t['mask_phase'] and not t['old'] for t in ticks))
    summary['pair_labels']={str(k):sum(int((c['labels']==k).sum()) for c in cases) for k in (-1,0,1,2,3)}
    for c in cases:
        for k in ('x','mask_x','labels'):c.pop(k)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,availability=availability,gate=gate,
                confusion={k:v.tolist() for k,v in confusion.items()},accuracy=accuracy,cases=cases,
                decision='mask_phase_estimation_pass' if gate and all(gate.values()) else 'mask_phase_estimation_reject')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('summary','availability','gate','confusion','accuracy','decision')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
