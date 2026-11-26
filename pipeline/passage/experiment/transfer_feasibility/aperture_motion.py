"""Independent local flow votes in a fixed instance-anchored aperture.

No persistent points, endpoint instance matching or cross-camera identity.
Competing local foreground makes the observation unknown, not no motion.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.benchmark.verified_mask_scene import frozen_credit
from pipeline.passage.experiment.transfer_feasibility import motion_source
from pipeline.passage.experiment.transfer_feasibility.edge_geometry_capacity import camera
from pipeline.passage.experiment.transfer_feasibility.pixel_direction import plane
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.source_binding import sha256_file


def aperture(mask):
    y,x=np.nonzero(mask);h,w=mask.shape
    if not len(x):raise ValueError('empty anchor')
    dx=max(4,(int(x.max())-int(x.min())+1)//2);dy=max(4,(int(y.max())-int(y.min())+1)//2)
    a=np.zeros_like(mask);a[max(0,y.min()-dy):min(h,y.max()+dy+1),max(0,x.min()-dx):min(w,x.max()+dx+1)]=True
    return a


def foreground(masks,region,area):
    local=[m&region for m in masks]; substantial=sum(int(m.sum())>=.2*area for m in local)
    union=np.logical_or.reduce(local) if local else np.zeros_like(region)
    return union,substantial>1


def signed(v):
    return 1 if v>.025 else -1 if v<-.025 else 0


def trend(values):
    """Median half-second displacement from independent distribution samples."""
    if len(values)<5 or values[-1][0]-values[0][0]<4:return None
    slopes=[8*(b-a)/(u-t) for i,(t,a) in enumerate(values) for u,b in values[i+1:] if u-t>=2]
    return float(np.median(slopes)) if slopes else None


def flow_vote(cam,flow,back,source,dest):
    y,x=np.nonzero(source);xy=np.column_stack((x,y)).astype(np.float32);uv=flow[y,x];end=xy+uv
    if not len(x):return None,0
    h,w=source.shape;qx,qy=np.rint(end).astype(int).T
    inside=(qx>=0)&(qx<w)&(qy>=0)&(qy<h);qx=qx.clip(0,w-1);qy=qy.clip(0,h-1)
    reverse=np.concatenate([cv2.remap(back,end[i:i+16000,0][None,:],end[i:i+16000,1][None,:],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[0] for i in range(0,len(end),16000)])
    a,va=plane(cam,xy);b,vb=plane(cam,end)
    keep=inside&dest[qy,qx]&va&vb&(np.linalg.norm(reverse+uv,axis=1)<=1.5)
    n=int(keep.sum())
    if n<10 or n<.2*len(x):return None,n
    return float(np.median((b-a)[keep,1])),n


def windows(a):
    p=a['pivot_ms'];return [t for t in range(169) if (p-1500<=62.5*t and 62.5*(t+8)<=p) or (p<=62.5*t and 62.5*(t+8)<=p+1500)]


def summarize(rows,a,arm):
    p=a['pivot_ms'];sign=a['sign'];after=-sign if a['retreat'] else sign
    before={r[arm] for r in rows if r[arm] is not None and p-1500<=62.5*r['tick'] and 62.5*(r['tick']+8)<=p}
    following={r[arm] for r in rows if r[arm] is not None and p<=62.5*r['tick'] and 62.5*(r['tick']+8)<=p+1500}
    return dict(expected=sign in before and after in following,same_direction=bool((before&following)-{0}),before=sorted(before),after=sorted(following))


def measure(cam,region,anchor_area,masks,boxes,flows,backs):
    fg=[];amb=[];mask_values=[];box_values=[]
    for t,(mm,bb) in enumerate(zip(masks,boxes,strict=True)):
        m,ambiguous=foreground(mm,region,anchor_area);fg.append(m);amb.append(ambiguous)
        if ambiguous:continue
        box,_=foreground(bb,region,anchor_area)
        for a,values in ((m,mask_values),(box,box_values)):
            y,x=np.nonzero(a)
            if len(x)<max(10,.2*anchor_area):continue
            p,valid=plane(cam,np.column_stack((x,y)))
            if valid.sum()>=10:values.append((t,float(np.median(p[valid,1]))))
    votes=[];counts=[]
    for t in range(8):
        if amb[t] or amb[t+1]:continue
        v,n=flow_vote(cam,flows[t],backs[t],fg[t],fg[t+1]);counts.append(n)
        if v is not None:votes.append((t,v))
    d=8*float(np.median([v for _,v in votes])) if len(votes)>=4 and votes[-1][0]-votes[0][0]>=3 else None
    m=trend(mask_values);b=trend(box_values)
    return dict(flow=None if d is None else signed(d),mask=None if m is None else signed(m),box=None if b is None else signed(b),
                flow_dy=d,mask_dy=m,box_dy=b,votes=votes,counts=counts,ambiguous_ticks=sum(amb),mask_samples=len(mask_values),box_samples=len(box_values)),fg,amb


def inspect(source,row,f,prior):
    data=motion_source.read(source,row,f['model_sha256'],f['producer_sha256']);spec=bound_json(row['spec_path'],row['spec_sha256']);h,w=map(int,data['shape'])
    cams={r:camera(r,v,w,h) for r,v in spec['cameras'].items()};manifest=json.loads((source.folder/'render-manifest.json').read_bytes())
    frame={(r['role'],r['source_frame']):i for i,r in enumerate(data['rows'])};mm={};bb={};gray={};flow={};back={};anonymous=[]
    def prepare(role,t):
        k=role,t
        if k not in mm:
            j=frame[k];m=[];b=[]
            for i in range(int(data['offsets'][j]),int(data['offsets'][j+1])):
                mask=unpack(data['masks'][i],(h,w));m.append(mask);y,x=np.nonzero(mask);rect=np.zeros_like(mask)
                if len(x):rect[y.min():y.max()+1,x.min():x.max()+1]=True
                b.append(rect)
            mm[k]=m;bb[k]=b;image=cv2.imread(str(source.folder/data['rows'][j]['path']),cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape!=(h,w):raise ValueError('image differs')
            gray[k]=image
        return k
    for role,cam in cams.items():
        for t in sorted(set().union(*(windows(a) for a in prior['actors']))):
            keys=[prepare(role,u) for u in range(t,t+9)]
            for k,l in zip(keys,keys[1:]):
                if k not in flow:
                    kw=dict(pyr_scale=.5,levels=3,winsize=15,iterations=3,poly_n=5,poly_sigma=1.2,flags=0)
                    flow[k]=cv2.calcOpticalFlowFarneback(gray[k],gray[l],None,**kw);back[k]=cv2.calcOpticalFlowFarneback(gray[l],gray[k],None,**kw)
            for k in (keys[0],keys[-1]):
                for j,anchor in enumerate(mm[k]):
                    if not anchor.any():continue
                    index=int(data['offsets'][frame[k]])+j;region=aperture(anchor);area=int(anchor.sum())
                    result,fg,amb=measure(cam,region,area,[mm[x] for x in keys],[bb[x] for x in keys],[flow[x] for x in keys[:-1]],[back[x] for x in keys[:-1]])
                    anonymous.append(dict(index=index,role=role,tick=t,anchor_tick=k[1],**result,foreground=fg,ambiguity=amb))
    # Credit and visible actor masks are opened only after all anonymous measurements.
    credit=frozen_credit(Path(row['audit_path']),row['audit_sha256'],data,row['observation_sha256']);paths={(r['role'],r['source_frame'],r['actor_id']):r['path'] for r in manifest['actor_masks']};truth={};actors=[]
    def owned(role,t,name):
        k=role,t,name
        if k not in truth:
            m=cv2.imread(str(source.folder/paths[k]),cv2.IMREAD_GRAYSCALE)
            if m is None or m.shape!=(h,w):raise ValueError('truth mask differs')
            truth[k]=m>0
        return truth[k]
    roots={a['actor_id']:[v['position_m'][1] for v in a['trajectory']['samples']] for a in spec['actors']}
    for a in prior['actors']:
        name=a['actor'];rows=[]
        for x in anonymous:
            owner,share=credit['credits'][x['index']];t=x['tick']
            if owner!=name or share<.8 or t not in windows(a):continue
            fractions=[float((m&owned(x['role'],t+i,name)).sum()/m.sum()) if m.any() else None for i,m in enumerate(x['foreground'])]
            v=roots[name][t+8]-roots[name][t];sign=1 if v>=.1 else -1 if v<=-.1 else 0
            pure=sum(p is not None and p>=.8 and not x['ambiguity'][i] for i,p in enumerate(fractions))>=5
            rows.append({**{k:v for k,v in x.items() if k not in ('foreground','ambiguity')},'owner_fraction':fractions,'root_sign':sign,'oracle':sign if pure else None})
        actors.append(dict(actor=name,retreat=a['retreat'],arms={arm:summarize(rows,a,arm) for arm in ('flow','mask','box','oracle')},rows=rows))
    return dict(key=row['key'],actors=actors,anonymous_windows=len(anonymous))


def run(path):
    cv2.setNumThreads(1);f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    r=bound_json(f['source_receipt'],f['bindings']['files'][f['source_receipt']]);rows=r['corrected_sources'];sources=motion_source.require_motion_sources(rows)
    prior={tuple(c['key']):c for c in bound_json(f['prior_phase'],f['bindings']['files'][f['prior_phase']])['cases']};cases=[]
    for row in rows:
        k=tuple(row['key']);c=inspect(sources[k],row,f,prior[k]);cases.append(c);print(k,[(a['actor'],a['arms']) for a in c['actors']],flush=True)
    actors=[a for c in cases for a in c['actors']];focus=[a for a in actors if a['actor']=='first'];retreat=[a for a in actors if a['retreat']]
    if len(cases)!=6 or len(focus)!=6 or len(retreat)!=2:raise ValueError('scope differs')
    summary={scope:{arm:dict(expected=sum(a['arms'][arm]['expected'] for a in aa),same_direction=sum(a['arms'][arm]['same_direction'] for a in aa)) for arm in ('flow','mask','box','oracle')} for scope,aa in [('focus',focus),('retreat',retreat),('other_crossing',[a for a in actors if a['actor']!='first' and not a['retreat']])]}
    gate=dict(focus=summary['focus']['flow']['expected']>=4,retreat=summary['retreat']['flow']['expected']==2 and summary['retreat']['flow']['same_direction']==0,
              gain=summary['focus']['flow']['expected']>=summary['focus']['box']['expected']+1)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,cases=cases,decision='aperture_motion_pass' if all(gate.values()) else 'aperture_motion_reject')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
