"""All-clock independent aperture motion discrimination on corrected sources.

The aperture, flow and distribution measurements are unchanged from 4073f0ce.
Synthetic ownership, root motion and crossing pivots are used only in the audit.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark import mask_audit_evidence
from pipeline.passage.benchmark.mask_observations import observe, pack, unpack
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

ARMS = ('flow', 'mask', 'box')


def clock_windows(frame_count):
    return range(max(0, frame_count - 8))


def anonymous_windows(folder, data, cameras):
    h,w=map(int,data['shape'])
    frame={(r['role'],r['source_frame']):i for i,r in enumerate(data['rows'])}
    result=[]
    for role,cam in cameras.items():
        ticks=sorted(t for r,t in frame if r==role)
        if ticks!=list(range(65)):
            raise ValueError('source clock differs')
        masks=[];boxes=[];gray=[]
        for t in ticks:
            j=frame[role,t];mm=[];bb=[]
            for i in range(int(data['offsets'][j]),int(data['offsets'][j+1])):
                mask=unpack(data['masks'][i],(h,w));mm.append(mask)
                y,x=np.nonzero(mask);rect=np.zeros_like(mask)
                if len(x):rect[y.min():y.max()+1,x.min():x.max()+1]=True
                bb.append(rect)
            masks.append(mm);boxes.append(bb)
            image=cv2.imread(str(folder/data['rows'][j]['path']),cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape!=(h,w):raise ValueError('image differs')
            gray.append(image)
        kw=dict(pyr_scale=.5,levels=3,winsize=15,iterations=3,poly_n=5,poly_sigma=1.2,flags=0)
        flow=[cv2.calcOpticalFlowFarneback(a,b,None,**kw) for a,b in zip(gray,gray[1:])]
        back=[cv2.calcOpticalFlowFarneback(b,a,None,**kw) for a,b in zip(gray,gray[1:])]
        for t in clock_windows(len(ticks)):
            for anchor_tick in (t,t+8):
                j=frame[role,anchor_tick]
                for i,anchor in enumerate(masks[anchor_tick]):
                    if not anchor.any():continue
                    values,fg,amb=measure(cam,aperture(anchor),int(anchor.sum()),
                                          masks[t:t+9],boxes[t:t+9],flow[t:t+8],back[t:t+8])
                    result.append(dict(index=int(data['offsets'][j])+i,role=role,tick=t,
                                       anchor_tick=anchor_tick,**values,
                                       foreground=[pack(m) for m in fg],ambiguity=amb))
    return result


def classify(sign, prediction):
    if prediction is None:return 'unknown'
    if prediction==sign:return 'correct_neutral' if sign==0 else 'correct'
    if sign==0:return 'false_motion'
    if prediction==0:return 'neutral_on_motion'
    return 'opposite'


def capacity(rows, event, visible):
    # Physical sign is obtained from audited root motion, not direction names.
    candidates=[r for r in rows if r['owner']==event['actor_id'] and r['root_sign']!=0]
    phases=[{tuple(x) for x in visible[p]} for p in ('before','after')]
    return {arm:all(any((r['role'],r['tick']) in phase and r[arm]==r['root_sign']
                         for r in candidates) for phase in phases) for arm in ARMS}


def inspect(source,row,f,visibility):
    model=Path(f['model']);model_sha=f['bindings']['files'][f['model']]
    _,_,obs=observe(source.folder,model,source.source_sha256,model_sha)
    row={**row,'observation_path':obs.resolve().relative_to(Path.cwd()).as_posix(),
         'observation_sha256':sha256_file(obs)}
    data=motion_source.read(source,row,model_sha,f['producer_sha256'])
    spec=bound_json(row['spec_path'],row['spec_sha256']);h,w=map(int,data['shape'])
    cameras={r:camera(r,v,w,h) for r,v in spec['cameras'].items()}
    anonymous=anonymous_windows(source.folder,data,cameras)
    # No ownership, root labels or event selection in the anonymous pass.
    _,_,audit=mask_audit_evidence.evidence(source.folder,source.source_sha256,obs,
                                          row['observation_sha256'],model_sha)
    row.update(audit_path=audit.resolve().relative_to(Path.cwd()).as_posix(),audit_sha256=sha256_file(audit))
    credit=frozen_credit(audit,row['audit_sha256'],data,row['observation_sha256'])
    manifest=json.loads((source.folder/'render-manifest.json').read_bytes())
    paths={(r['role'],r['source_frame'],r['actor_id']):r['path'] for r in manifest['actor_masks']}
    roots={a['actor_id']:[v['position_m'][1] for v in a['trajectory']['samples']] for a in spec['actors']}
    truth={};rows=[]
    for a in anonymous:
        owner,share=credit['credits'][a['index']]
        fg=a.pop('foreground');amb=a.pop('ambiguity')
        a.update(owner=owner if share>=.8 else None,owner_share=share,root_sign=None,pure=False)
        if a['owner'] is not None:
            t=a['tick'];delta=roots[owner][t+8]-roots[owner][t]
            fractions=[]
            for i,packed in enumerate(fg):
                k=(a['role'],t+i,owner)
                if k not in truth:
                    m=cv2.imread(str(source.folder/paths[k]),cv2.IMREAD_GRAYSCALE)
                    if m is None or m.shape!=(h,w):raise ValueError('truth mask differs')
                    truth[k]=m>0
                m=unpack(packed,(h,w))
                fractions.append(float((m&truth[k]).sum()/m.sum()) if m.any() else None)
            a.update(root_sign=1 if delta>=.1 else -1 if delta<=-.1 else 0,
                     pure=sum(p is not None and p>=.8 and not amb[i] for i,p in enumerate(fractions))>=5,
                     owner_fraction=fractions)
        rows.append(a)
    crossings=[]
    for e in row['events']:
        v=next(v for v in visibility['crossings'] if v['actor']==e['actor_id'])
        crossings.append(dict(actor=e['actor_id'],visible=v['bilateral'],capacity=capacity(rows,e,v)))
    return dict(key=row['key'],bindings={k:row[k] for k in ('source_sha256','observation_path','observation_sha256','audit_path','audit_sha256')},
                clock_windows=114,anchored_windows=len({(r['role'],r['tick']) for r in rows}),
                crossings=crossings,rows=rows)


def counts(rows):
    return {arm:dict(Counter(classify(r['root_sign'],r[arm]) if r['owner'] is not None
                                 else 'uncredited_unknown' if r[arm] is None else
                                 'uncredited_neutral' if r[arm]==0 else 'uncredited_signed'
                                 for r in rows)) for arm in ARMS}


def summarize(cases):
    all_rows=[r for c in cases for r in c['rows']]
    by_scope={name:counts(rows) for name,rows in (
        ('all',all_rows),('pure',[r for r in all_rows if r['pure']]),
        ('negative',[r for c in cases if c['key'][1]=='negative' for r in c['rows']]),
        ('mixed',[r for c in cases if c['key'][1]=='mixed' for r in c['rows']]))}
    by_scene=[dict(key=c['key'],counts=counts(c['rows'])) for c in cases]
    caps={scope:{arm:sum(e['capacity'][arm] for c in cases if scope=='all' or c['key'][1]=='positive'
                           for e in c['crossings']) for arm in ARMS} for scope in ('all','close')}
    ceiling={scope:sum(e['visible'] for c in cases if scope=='all' or c['key'][1]=='positive'
                       for e in c['crossings']) for scope in ('all','close')}
    if ceiling!={'all':10,'close':7}:raise ValueError('visibility ceiling differs')
    def n(arm,kind,scope='all'):
        return by_scope[scope][arm].get(kind,0)
    gate=dict(capacity=all(caps[s]['flow']>=max(floor,caps[s]['mask'],caps[s]['box'])
                           for s,floor in (('all',8),('close',6))),
              opposite=all(n('flow','opposite')*2<=n(a,'opposite') for a in ('mask','box'))
                       and min(n(a,'opposite') for a in ('mask','box'))>0,
              correct=5*n('flow','correct')>=4*max(n('mask','correct'),n('box','correct')),
              neutral_control=n('flow','false_motion','negative')<=min(n(a,'false_motion','negative') for a in ('mask','box')))
    return dict(capacity=caps,visibility_ceiling=ceiling,counts=by_scope,by_scene=by_scene),gate


def run(path):
    cv2.setNumThreads(1)
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return bound_json(f[k],f['bindings']['files'][f[k]])
    receipt=load('source_receipt');rows=receipt['sources']
    sources=motion_source.require_motion_sources(rows)
    if len(rows)!=12 or any(s.fps!=16 for s in sources.values()):raise ValueError('source scope differs')
    visibility={tuple(c['key']):c for c in load('visibility')['cases']}
    cases=[]
    for row in rows:
        key=tuple(row['key']);checkpoint=Path(f['result_path']).parent/('-'.join(key)+'.json')
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest or tuple(saved['case']['key'])!=key:raise ValueError('checkpoint differs')
            case=saved['case']
            for kind in ('observation','audit'):
                if sha256_file(Path(case['bindings'][kind+'_path']))!=case['bindings'][kind+'_sha256']:
                    raise ValueError('checkpoint observation differs')
        else:
            case=inspect(sources[key],row,f,visibility[key])
            tmp=checkpoint.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(freeze_sha256=digest,case=case),allow_nan=False),encoding='utf-8')
            tmp.replace(checkpoint)
        cases.append(case)
        print(key,len(case['rows']),flush=True)
    summary,gate=summarize(cases)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,cases=cases,
                decision='all_clock_motion_pass' if all(gate.values()) else 'all_clock_motion_reject')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:
        h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)

