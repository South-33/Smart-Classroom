"""Measure attainable visible-instance masks in the frozen shared prototype basis.

Truth is used only after the stock detector forward and observation parity.
The coefficient search is an empirical feasibility witness, not an upper bound.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from ultralytics.utils import ops

from pipeline.passage.benchmark import mask_observations as obs
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility.detector_inspection import inspect_scene, assert_observation_parity
from pipeline.passage.experiment.transfer_feasibility.native_mask_cohort import NativeMaskCohort
from pipeline.passage.experiment.transfer_feasibility.raster_finetune import truth_frames, visible_masks
from pipeline.passage.training.source_binding import sha256_file


def box(mask):
    y,x=np.nonzero(mask)
    return np.array([x.min(),y.min(),x.max()+1,y.max()+1],np.int32)


def quality(truth,masks):
    masks=np.asarray(masks,dtype=bool).reshape(-1,*truth.shape)
    hit=np.count_nonzero(masks&truth,axis=(1,2))
    area=masks.sum(axis=(1,2))
    iou=hit/(truth.sum()+area-hit)
    purity=hit/np.maximum(area,1)
    return iou,purity


def best(truth,masks):
    iou,purity=quality(truth,masks)
    if not len(iou):return dict(iou=0.,purity=0.,match=False,index=None)
    good=(iou>=.5)&(purity>=.8)
    i=int(np.lexsort((purity,iou,good))[-1])
    return dict(iou=float(iou[i]),purity=float(purity[i]),match=bool(good[i]),index=i)


def xyxy(candidates):
    center=candidates[:,:2];half=candidates[:,2:4]/2
    return np.concatenate((center-half,center+half),axis=1)


def candidate_scope(candidates,truth,b):
    """Exact pixel-cover necessary condition plus fixed geometry/score controls.

    Native pixels sample even coordinates in the 2x rectangular network input.
    """
    h,w=truth.shape
    raw=xyxy(candidates)/2
    bounds=np.ceil(raw).astype(np.int64)
    bounds[:,::2]=bounds[:,::2].clip(0,w);bounds[:,1::2]=bounds[:,1::2].clip(0,h)
    x1,y1,x2,y2=bounds.T
    integral=np.pad(truth.astype(np.int32),((1,0),(1,0))).cumsum(0).cumsum(1)
    hits=integral[y2,x2]-integral[y1,x2]-integral[y2,x1]+integral[y1,x1]
    covers=hits>=.5*truth.sum()
    lo=np.maximum(raw[:,:2],b[:2]);hi=np.minimum(raw[:,2:],b[2:])
    inter=np.maximum(hi-lo,0).prod(axis=1)
    area=np.maximum(raw[:,2:]-raw[:,:2],0).prod(axis=1)
    iou=inter/np.maximum(1e-8,area+np.prod(b[2:]-b[:2])-inter)
    eligible=np.flatnonzero(covers)
    # Stable ranking of all 6300 boxes, not only NMS output or top-k.
    geom=np.argsort(-iou,kind='stable')[:8]
    scored=eligible[np.argsort(-candidates[eligible,4],kind='stable')[:8]]
    ids=np.unique(np.concatenate((geom,scored)))
    return ids,dict(box_iou=float(iou.max()),covering_boxes=int(covers.sum()),
                    covering_score=float(candidates[eligible,4].max()) if len(eligible) else 0.)


def decode(proto,coeff,boxes,input_hw):
    if not len(coeff):return np.empty((0,input_hw[0]//2,input_hw[1]//2),bool)
    with torch.inference_mode():
        masks=ops.process_mask(proto,torch.as_tensor(coeff,device=proto.device,dtype=torch.float32),
                               torch.as_tensor(boxes,device=proto.device,dtype=torch.float32),input_hw,upsample=True)
        # Exact nearest-neighbor 2x sampling used by the frozen observation producer.
        return masks[:,::2,::2].cpu().numpy().astype(bool)


def crop_features(prototypes,b):
    """Sample the bilinear prototype field at the native output pixel centers.

    This reproduces align_corners=False upsampling then even-pixel sampling.
    Final witnesses are always checked with the stock decoder.
    """
    x1,y1,x2,y2=map(int,b)
    _,h,w=prototypes.shape
    x=(2*np.arange(x1,x2)+.5)/4-.5
    y=(2*np.arange(y1,y2)+.5)/4-.5
    lx=np.floor(x).astype(int);ly=np.floor(y).astype(int)
    ax=x-lx;ay=y-ly
    a=prototypes[:,ly.clip(0,h-1)[:,None],lx.clip(0,w-1)[None,:]]
    c=prototypes[:,ly.clip(0,h-1)[:,None],(lx+1).clip(0,w-1)[None,:]]
    d=prototypes[:,(ly+1).clip(0,h-1)[:,None],lx.clip(0,w-1)[None,:]]
    e=prototypes[:,(ly+1).clip(0,h-1)[:,None],(lx+1).clip(0,w-1)[None,:]]
    out=(a*(1-ax)+c*ax)*(1-ay[:,None])+(d*(1-ax)+e*ax)*ay[:,None]
    return out.reshape(len(prototypes),-1).T


def fit_coefficients(x,y,negative_weight,max_steps=40):
    """Convex regularized logistic solve with monotone damped Newton steps.

    No intercept or extra spatial features: only existing prototype coefficients.
    Equal total foreground/background weight, then a fixed 4x background contrast.
    """
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=bool).reshape(-1)
    if not len(y) or not y.any() or len(x)!=len(y):raise ValueError('invalid fit target')
    scale=np.maximum(np.sqrt(np.mean(x*x,axis=0)),1e-4);x=x/scale
    signs=np.where(y,1.,-1.)
    weights=np.where(y,1./y.sum(),negative_weight/max(1,(~y).sum()))
    weights/=weights.sum()
    reg=1e-6
    w=np.zeros(x.shape[1],np.float64)
    def loss(w):
        return float(weights@np.logaddexp(0,-signs*(x@w))+.5*reg*(w@w))
    initial=loss(w);value=initial;status='budget';steps=0
    for _ in range(max_steps):
        z=signs*(x@w)
        p=np.exp(-np.logaddexp(0,z))
        g=x.T@(-weights*signs*p)+reg*w
        if np.max(np.abs(g))<1e-6:
            status='converged';break
        h=(x.T*(weights*p*(1-p)))@x
        h.flat[::len(w)+1]+=reg
        direction=np.linalg.solve(h,g)
        slope=float(g@direction)
        for i in range(16):
            alpha=2.**-i
            proposed=w-alpha*direction;v=loss(proposed)
            if v<=value-1e-4*alpha*slope:
                w=proposed;value=v;steps+=1;break
        else:
            status='line_search';break
    g=x.T@(-weights*signs*np.exp(-np.logaddexp(0,signs*(x@w))))+reg*w
    return (w/scale).astype(np.float32),dict(steps=steps,status=status,initial_loss=initial,
                                              loss=value,gradient_max=float(np.max(np.abs(g))))


def inspect_target(frame,proto,truth,normal):
    baseline=best(truth,normal)
    b=box(truth);exact=b*2
    selected=frame.selected[:,6:]
    # Existing coefficients with privileged exact crop are a cheap feasibility witness.
    chosen=best(truth,decode(proto,selected,np.repeat(exact[None],len(selected),axis=0),frame.input_hw))
    raw_actual=None;raw_exact=None;geometry=None;fits=[]
    if not baseline['match'] or not chosen['match']:
        ids,geometry=candidate_scope(frame.candidates,truth,b)
        coeff=frame.candidates[ids,5:]
        raw_actual=best(truth,decode(proto,coeff,xyxy(frame.candidates[ids]),frame.input_hw))
        raw_exact=best(truth,decode(proto,coeff,np.repeat(exact[None],len(ids),axis=0),frame.input_hw))
        for record in (raw_actual,raw_exact):
            j=record['index']
            if j is not None:
                record['candidate_id']=int(ids[j]);record['confidence']=float(frame.candidates[ids[j],4])
    witness=chosen['match'] or (raw_exact is not None and raw_exact['match'])
    if not witness:
        x=crop_features(frame.prototypes,b)
        x1,y1,x2,y2=b
        y=truth[y1:y2,x1:x2].reshape(-1)
        for weight in (1.,4.):
            coeff,solver=fit_coefficients(x,y,weight)
            score=best(truth,decode(proto,coeff[None],exact[None],frame.input_hw))
            fits.append(dict(weight=weight,solver=solver,score=score))
            if score['match']:break
    return dict(baseline=baseline,selected_exact=chosen,raw_actual=raw_actual,raw_exact=raw_exact,
                geometry=geometry,fits=fits,exact_witness=bool(witness or any(r['score']['match'] for r in fits)))


def tally(stats,record):
    base=record['baseline']['match'];chosen=record['selected_exact']['match']
    raw_actual=record['raw_actual'] or {};raw_exact=record['raw_exact'] or {}
    witness=record['exact_witness'];fitted=any(r['score']['match'] for r in record['fits'])
    stats.update(visible=1,baseline=int(base),selected_exact=int(chosen),exact_witness=int(witness),
                 missed=int(not base),missed_exact=int(not base and witness),
                 missed_selected_exact=int(not base and chosen),
                 missed_raw_actual=int(not base and raw_actual.get('match',False)),
                 missed_raw_exact=int(not base and raw_exact.get('match',False)),
                 missed_fit=int(not base and fitted),fit_targets=int(bool(record['fits'])),
                 fit_success=int(fitted),unresolved=int(not witness),
                 missed_covering=int(not base and record['geometry']['covering_boxes']>0),
                 missed_box_iou50=int(not base and record['geometry']['box_iou']>=.5))


def inspect(cohort,s,f,digest,output):
    checkpoint=output/'scenes'/s.key[0]/(s.key[1]+'.json')
    data=cohort.observations(s)
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_bytes())
        if saved['freeze_sha256']!=digest or saved['source_sha256']!=s.source.source_sha256:
            raise ValueError('checkpoint binding differs')
        return saved['case']
    rows,by=truth_frames(s)
    if rows!=data['rows']:raise ValueError('source row parity differs')
    stats={};details=[];frames=0;visible_frames=0
    start=time.perf_counter()
    for frame in inspect_scene(s.source.folder,rows,s.source.source_sha256,Path(f['model']),cohort.model_sha256):
        assert_observation_parity(frame,data);frames+=1
        if frame.input_hw!=(480,640) or frame.original_hw!=(240,320) or frame.prototypes.shape!=(32,120,160) or frame.candidates.shape!=(6300,37):
            raise ValueError('inspection geometry differs')
        # Synthetic truth only after stock inference and parity.
        truth=visible_masks(s,frame.row,by)
        if not len(truth):continue
        visible_frames+=1
        proto=torch.as_tensor(frame.prototypes,device='cuda')
        normal=[obs.unpack(m,frame.original_hw) for m in frame.masks]
        for i,m in enumerate(truth):
            a=int(m.sum());components=int(cv2.connectedComponents(m.astype(np.uint8),connectivity=8)[0]-1)
            r=inspect_target(frame,proto,m,normal)
            groups=['all','tiny' if a<16 else 'small16' if a<400 else 'large',
                    'multi' if len(truth)>=2 else 'single',
                    'disconnected' if components>1 else 'connected']
            if len(truth)>=2 and 16<=a<400:groups.append('multi_small16')
            if len(truth)>=2 and a>=16:groups.append('multi_16plus')
            for g in groups:tally(stats.setdefault(g,Counter()),r)
            if not r['baseline']['match'] or not r['exact_witness'] or r['fits']:
                details.append(dict(frame=frame.index,truth_index=i,area=a,components=components,visible_actors=len(truth),**r))
    case=dict(key=s.key,frames=frames,visible_frames=visible_frames,seconds=time.perf_counter()-start,
              stats={k:dict(v) for k,v in stats.items()},details=details)
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    publish(checkpoint,dict(freeze_sha256=digest,source_sha256=s.source.source_sha256,case=case))
    return case


def summarize(cases):
    out={}
    for scope in ('all','dense','dense_negative'):
        selected=[c for c in cases if scope=='all' or (c['key'][0].startswith('continuation-') and
                  (scope=='dense' or c['key'][1]=='negative'))]
        stats={}
        for c in selected:
            for k,v in c['stats'].items():stats.setdefault(k,Counter()).update(v)
        out[scope]=dict(scenes=len(selected),frames=sum(c['frames'] for c in selected),
                        stats={k:dict(v) for k,v in stats.items()})
    return out


def gate(s):
    a=s['all']['stats'];m=a['multi_small16'];n=s['dense_negative']['stats']['multi_small16']
    return dict(scope=s['all']['scenes']==30 and s['all']['frames']==5756 and a['all']['visible']==5764,
                baseline_parity=a['all']['baseline']==5555,
                small_miss_capacity=m['missed']>0 and 4*m['missed_exact']>=3*m['missed'],
                small_total_capacity=10*m['exact_witness']>=9*m['visible'],
                negative_capacity=n['missed']>0 and 10*n['missed_exact']>=7*n['missed'],
                large_capacity=100*a['large']['exact_witness']>=99*a['large']['baseline'])


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=v for k,v in cohort.data_bindings().items()):raise ValueError('cohort bindings differ')
    cv2.setNumThreads(1);torch.set_num_threads(2)
    output=Path(f['result_path']).parent;cases=[]
    for s in cohort.scenes:
        c=inspect(cohort,s,f,digest,output);cases.append(c)
        print(s.key,c['stats']['all'],round(c['seconds'],2),flush=True)
    summary=summarize(cases);g=gate(summary)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=g,cases=cases,
                decision='prototype_capacity_supports_assignment' if all(g.values()) else 'prototype_capacity_insufficient_witness')
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(raw)
    print(json.dumps(dict(summary=summary,gate=g,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)

