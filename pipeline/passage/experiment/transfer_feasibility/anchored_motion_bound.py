"""Single-instance point trajectories with no destination instance matching.

This preflight uses privileged time windows for measurement, never to select
points or infer their motion. Synthetic visible ownership audits the tracks.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.transfer_feasibility.edge_geometry_capacity import camera
from pipeline.passage.experiment.transfer_feasibility.mask_cohort import MaskCohort
from pipeline.passage.experiment.transfer_feasibility.pixel_direction import plane
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.source_binding import sha256_file


def trajectories(images, mask):
    """Four consecutive LK steps, each checked by a reverse step."""
    points=cv2.goodFeaturesToTrack(images[0],128,.01,3,mask=mask.astype(np.uint8)*255,blockSize=5)
    if points is None:return 0,np.empty((5,0,2))
    n=len(points); history=points.reshape(-1,2)[None,:,:]
    for a,b in zip(images,images[1:]):
        if not len(points):return n,np.empty((5,0,2))
        kw=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.03))
        q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,points,None,**kw)
        if q is None:return n,np.empty((5,0,2))
        finite=np.isfinite(q).all(axis=(1,2));q[~finite]=0
        back,reverse,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**kw)
        if back is None:return n,np.empty((5,0,2))
        x,y=q[:,0,:].T;h,w=b.shape
        keep=finite&ok.ravel().astype(bool)&reverse.ravel().astype(bool)&(np.linalg.norm(back-points,axis=(1,2))<=1.5)&(x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)
        points=q[keep];history=np.concatenate((history[:,keep],points.reshape(1,-1,2)),axis=0)
    return n,history


def direction(cam, history, reverse):
    if history.shape[1]<10:return 0,0,None
    a,va=plane(cam,history[0]);b,vb=plane(cam,history[-1]);valid=va&vb
    if valid.sum()<10:return 0,int(valid.sum()),None
    dy=float(np.median((b-a)[valid,1]))*(-1 if reverse else 1)
    return (1 if dy>.025 else -1 if dy<-.025 else 0),int(valid.sum()),dy


def owned_points(history,masks):
    """Audit same visible owner at every step, not just endpoints."""
    good=np.ones(history.shape[1],dtype=bool)
    for points,mask in zip(history,masks,strict=True):
        x,y=np.rint(points).astype(int).T;h,w=mask.shape
        inside=(x>=0)&(x<w)&(y>=0)&(y<h)
        good &= inside & mask[y.clip(0,h-1),x.clip(0,w-1)]
    return int(good.sum())


def phase_windows(a):
    p=a['pivot_ms'];return {t for t in range(85) if (p-1500<=125*t and 125*(t+4)<=p) or (p<=125*t and 125*(t+4)<=p+1500)}


def support(rows,a,kind):
    p=a['pivot_ms'];sign=a['sign'];after=-sign if a['retreat'] else sign
    before={r['sign'] for r in rows if r[kind] and p-1500<=125*r['t'] and 125*(r['t']+4)<=p}
    following={r['sign'] for r in rows if r[kind] and p<=125*r['t'] and 125*(r['t']+4)<=p+1500}
    return dict(expected=sign in before and after in following,same_direction=bool((before&following)-{0}))


def inspect(cohort,s,prior):
    data=cohort.read(s);spec=cohort.spec(s);folder=Path(spec['output_dir']);h,w=map(int,data['shape'])
    cams={r:camera(r,v,w,h) for r,v in spec['cameras'].items()}
    by={(r['role'],r['source_frame']):i for i,r in enumerate(data['rows'])};gray={};predicted=[]
    windows=set().union(*(phase_windows(a) for a in prior['actors']))
    def image(role,t):
        k=role,t
        if k not in gray:
            im=cv2.imread(str(folder/data['rows'][by[k]]['path']),cv2.IMREAD_GRAYSCALE)
            if im is None or im.shape!=(h,w):raise ValueError('source image differs')
            gray[k]=im
        return gray[k]
    # The windows are privileged diagnostic scope, but every anchor in them
    # is processed anonymously before any credit or visible ownership read.
    for role in cams:
        for t in sorted(windows):
            for rev in (False,True):
                times=list(range(t,t+5));times=times[::-1] if rev else times
                fr=by[role,times[0]];ims=[image(role,u) for u in times]
                for i in range(int(data['offsets'][fr]),int(data['offsets'][fr+1])):
                    n,history=trajectories(ims,unpack(data['masks'][i],(h,w)))
                    sign,count,dy=direction(cams[role],history,rev)
                    predicted.append((i,role,t,rev,n,history,sign,count,dy))
    credit=cohort.audit(s,data);manifest=json.loads((folder/'render-manifest.json').read_bytes())
    truth_paths={(r['actor_id'],r['role'],r['source_frame']):folder/r['path'] for r in manifest['actor_masks']};truth_masks={}
    def truth_mask(a,role,t):
        k=a,role,t
        if k not in truth_masks:
            path=truth_paths.get(k);m=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE) if path else None
            if m is None or m.shape!=(h,w):raise ValueError('truth mask differs')
            truth_masks[k]=m>0
        return truth_masks[k]
    roots={a['actor_id']:[v['position_m'][1] for v in a['trajectory']['samples']] for a in spec['actors']}
    actors=[];unknown=0
    for a in prior['actors']:
        name=a['actor'];rows=[]
        for i,role,t,rev,n,history,estimated,count,dy in predicted:
            owner,share=credit['credits'][i]
            if owner!=name or share<.8 or t not in phase_windows(a):continue
            times=list(range(t,t+5));times=times[::-1] if rev else times
            kept=history.shape[1];owned=owned_points(history,[truth_mask(name,role,u) for u in times]) if kept else 0
            delta=roots[name][t+4]-roots[name][t];sign=1 if delta>=.1 else -1 if delta<=-.1 else 0
            usable=kept>=10 and kept>=.2*n
            faithful=usable and owned>=10 and owned>=.5*kept
            rows.append(dict(index=i,role=role,t=t,reverse=rev,points=n,retained=kept,owned=owned,sign=sign,estimate=estimated,
                             valid_rays=count,dy=dy,faithful=faithful,measured=usable and count>=10))
        # Estimated signs are never replaced with oracle signs in measured arm.
        measured=[dict(r,sign=r['estimate']) for r in rows]
        actors.append(dict(actor=name,retreat=a['retreat'],pivot_ms=a['pivot_ms'],sign=a['sign'],faithful=support(rows,a,'faithful'),
                           measured=support(measured,a,'measured'),rows=rows))
    unknown=sum(credit['credits'][i][0] is None or credit['credits'][i][1]<.8 for i,*_ in predicted)
    return dict(key=list(s.key),actors=actors,anonymous_windows=len(predicted),unknown_anchors=unknown)


def run(path):
    cv2.setNumThreads(1)
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return bound_json(f[k],f['bindings']['files'][f[k]])
    prior={tuple(c['key']):c for c in load('prior_phase')['cases']}
    focus={(tuple(c['key']),c['actor']) for c in load('prior_loss')['crossing_cases'] if c['category']=='local_link_missing'}
    if len(focus)!=13:raise ValueError('focus differs')
    groups={k[0] for k,_ in focus};cohort=MaskCohort(f);cases=[]
    for s in cohort.scenes:
        if s.key[0] not in groups and s.key[1]!='negative':continue
        c=inspect(cohort,s,prior[s.key]);cases.append(c);print(s.key,[(a['actor'],a['faithful']['expected'],a['measured']['expected']) for a in c['actors']],flush=True)
    actors=[(tuple(c['key']),a) for c in cases for a in c['actors']]
    if len(cases)!=29 or len(actors)!=58:raise ValueError('scope differs')
    summary={}
    for scope,rows in [('focus',[a for k,a in actors if (k,a['actor']) in focus]),('crossing',[a for _,a in actors if not a['retreat']]),('retreat',[a for _,a in actors if a['retreat']])]:
        summary[scope]=dict(actors=len(rows),**{arm:{k:sum(a[arm][k] for a in rows) for k in ('expected','same_direction')} for arm in ('faithful','measured')})
    gate=dict(faithful=summary['focus']['faithful']['expected']>=8,measured=summary['focus']['measured']['expected']>=7,
              retreat=summary['retreat']['measured']['expected']>=17 and summary['retreat']['measured']['same_direction']<=1)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,cases=cases,
                decision='anchored_motion_bound_pass' if all(gate.values()) else 'anchored_motion_bound_reject')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
