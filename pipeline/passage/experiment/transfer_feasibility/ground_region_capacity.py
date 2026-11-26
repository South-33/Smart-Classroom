"""Calibrated silhouette-ray ground regions on verified synthetic masks.

Outer half-plane bounds retain clipping/height ambiguity rather than
projecting one presumed foot or head. Training calibrates one envelope
expansion; held exact ownership, side and runs are diagnostic controls.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import observable_ground_state as ground
from pipeline.passage.experiment.transfer_feasibility import joint_episode_association as joint
from pipeline.passage.experiment.transfer_feasibility import relative_ground_motion as relative
from pipeline.passage.experiment.transfer_feasibility import state_evidence as tape
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.training.source_binding import sha256_file


NORMALS=np.stack([np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)],axis=1)
FLOOR=np.array([[-4.,-1.8],[4.,-1.8],[4.,8.],[-4.,8.]])
HEIGHT=2.
RANGE=16.
PIXEL_QUANTILE=.05


def support(mask,cal):
    """Support upper bound for each direction across visible ray segments.

    Each sampled pixel may originate anywhere from floor to HEIGHT; take
    the 5th percentile of ray maxima for robustness to mask contamination.
    The learned expansion accounts for horizontal body extent and errors.
    This is an approximate outer region, not an exact mesh inverse.
    """
    y,x=np.nonzero(mask)
    if not len(x):raise ValueError('empty mask')
    origin,f,r,u,center,focal=cal
    q=(np.column_stack([x,y])+.5-center)/focal
    rays=f+q[:,0,None]*r-q[:,1,None]*u
    dz=rays[:,2]
    safe=np.where(np.abs(dz)>1e-12,dz,1.)
    z0=-origin[2]/safe;z1=(HEIGHT-origin[2])/safe
    low=np.maximum(0,np.minimum(z0,z1));high=np.minimum(RANGE,np.maximum(z0,z1))
    flat=np.abs(dz)<=1e-12
    low[flat]=0;high[flat]=RANGE if 0<=origin[2]<=HEIGHT else -1
    valid=high>=low
    if not valid.any():raise ValueError('no body-height ray support')
    a=origin[:2]+low[valid,None]*rays[valid,:2]
    b=origin[:2]+high[valid,None]*rays[valid,:2]
    return np.quantile(np.maximum(a@NORMALS.T,b@NORMALS.T),PIXEL_QUANTILE,axis=0)


def bounds(data,rows,cameras):
    shape=tuple(data['shape'])
    cal={r:relative.basis(c,shape) for r,c in cameras.items()}
    return np.stack([support(unpack(data['masks'][r['index']],shape),cal[r['camera_role']]) for r in rows])


def clip(poly,n,b):
    """Closed half-plane intersection for a convex polygon."""
    if not len(poly):return poly
    out=[]
    for a,c in zip(poly,np.roll(poly,-1,axis=0),strict=True):
        x=float(a@n-b);y=float(c@n-b)
        if x<=1e-9:out.append(a)
        if (x>1e-9)!=(y>1e-9):
            out.append(a+(c-a)*x/(x-y))
    return np.asarray(out,np.float64).reshape(-1,2)


def region(b,initial=FLOOR):
    poly=initial
    for n,h in zip(NORMALS,b,strict=True):
        poly=clip(poly,n,h)
    return poly


def area(poly):
    if len(poly)<3:return 0.
    return abs(float(np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1))))/2


def center(poly):
    if not len(poly):raise ValueError('empty feasible region')
    # Vertex mean is inside any convex polygon (not area centroid).
    return poly.mean(axis=0)


def run_region(g,shift,b,side,slack=0.):
    """Intersect all translated row constraints and all floor/side bounds."""
    shifted=np.stack([shift[i] for i in g])
    upper=np.min(b[g]-shifted@NORMALS.T,axis=0)+slack
    poly=region(upper)
    for i in g:
        p=shift[i]
        for n,h in (([1.,0.],4.),([-1.,0.],4.),([0.,1.],8.),([0.,-1.],1.8)):
            n=np.asarray(n);poly=clip(poly,n,h-p@n)
        if side is not None:
            n=np.array([0.,-1. if side[i]=='inside' else 1.])
            poly=clip(poly,n,-p@n)
    return poly


def feasible(g,shift,b,side):
    poly=run_region(g,shift,b,side)
    if len(poly):return poly,0.
    # Explicit minimum uniform extra expansion when measurement conflicts.
    # Never change side/floor constraints, never use truth to select slack.
    lo=0.;hi=32.
    if not len(run_region(g,shift,b,side,hi)):return np.empty((0,2)),None
    for _ in range(24):
        mid=(lo+hi)/2
        if len(run_region(g,shift,b,side,mid)):hi=mid
        else:lo=mid
    return run_region(g,shift,b,side,hi+1e-6),hi


def shifts(groups,exact,pred,prior,mode):
    if mode=='exact_relative':
        measured={(i,j):exact[j]-exact[i] for g in groups for i,j in zip(g,g[1:])}
    else:
        measured={tuple(x['edge']):np.asarray(x['values'][mode]['delta'])
                  for x in prior['pairs'] if x['values'][mode] is not None}
    p,missing=relative.integrated(groups,exact,pred,measured,'point')
    return {i:p[i]-p[g[0]] for g in groups for i in g},missing


def grid(poly,step=.2):
    """Finite deterministic anchor hypotheses; no held-data adjustment."""
    lo=poly.min(0);hi=poly.max(0)
    xs=np.arange(np.ceil(lo[0]/step),np.floor(hi[0]/step)+1)*step
    ys=np.arange(np.ceil(lo[1]/step),np.floor(hi[1]/step)+1)*step
    p=np.array([(x,y) for x in xs for y in ys],np.float64).reshape(-1,2)
    if len(p):
        d=np.roll(poly,-1,axis=0)-poly
        z=p[:,None,:]-poly
        cross=d[:,0]*z[:,:,1]-d[:,1]*z[:,:,0]
        p=p[(cross>=-1e-8).all(1)|(cross<=1e-8).all(1)]
    return np.unique(np.concatenate((poly,center(poly)[None,:],p)),axis=0)


def pair_weights(g,h,pg,ph,shift,rows,dt):
    """Score every anchor pair with the fixed motion-join objective."""
    gap=(rows[h[0]]['frame_index']-rows[g[-1]]['frame_index'])*dt
    if not 0<gap<joint.HORIZON_MS:return None
    delta=ph[None,:,:]-pg[:,None,:]
    ok=np.ones(delta.shape[:2],bool)
    a=[i for i in g if (rows[g[-1]]['frame_index']-rows[i]['frame_index'])*dt<=joint.SUPPORT_MS]
    b=[i for i in h if (rows[i]['frame_index']-rows[h[0]]['frame_index'])*dt<=joint.SUPPORT_MS]
    for i in a:
        for j in b:
            limit=joint.SPEED*(rows[j]['frame_index']-rows[i]['frame_index'])*dt/1000+1e-8
            ok&=np.linalg.norm(delta+shift[j]-shift[i],axis=2)<=limit
        if not ok.any():return None
    end=delta+shift[h[0]]-shift[g[-1]]
    dist=np.linalg.norm(end,axis=2)
    from pipeline.passage.experiment.transfer_feasibility.joint_state_dynamics import velocity
    vel=[q for q in (velocity(g,rows,shift,dt,True),velocity(h,rows,shift,dt,False)) if q is not None]
    residual=sum(np.linalg.norm(end-q*gap/1000,axis=2) for q in vel)/len(vel) if vel else 0.
    weight=np.rint(joint.HORIZON_MS-gap-1000*dist/joint.SPEED)-np.rint(1000*residual/joint.SPEED)
    return np.where(ok,np.maximum(weight,0),0).astype(np.int32)


def settle_regions(groups,polys,shift,rows,side,credits,truth,dt):
    """Finite shared-anchor path-cover trial.

    Pair maxima give an upper bound. Alternating anchor assignment and
    matching gives a feasible lower bound, never an exact MAP claim.
    Start at the optimistic matching witness, then optimize each shared
    anchor against incident chosen links; re-match with fixed anchors.
    """
    choices=[grid(p) for p in polys]
    weights={};upper={}
    for i,g in enumerate(groups):
        for j,h in enumerate(groups):
            w=pair_weights(g,h,choices[i],choices[j],shift,rows,dt)
            if w is not None and w.max()>0:
                weights[i,j]=w;upper[i,j]=dict(weight=int(w.max()))
    optimistic,_,bound=joint.select(len(groups),upper)
    idx=[int(np.argmin(np.linalg.norm(p-center(poly),axis=1))) for p,poly in zip(choices,polys,strict=True)]
    # Seed from each optimistic edge, recording any conflicting choices.
    proposed={}
    for i,j in optimistic:
        a,b=np.unravel_index(weights[i,j].argmax(),weights[i,j].shape)
        proposed.setdefault(i,set()).add(int(a));proposed.setdefault(j,set()).add(int(b))
    for i,c in proposed.items():idx[i]=min(c)
    conflicts=sum(len(c)>1 for c in proposed.values())
    def matching():
        alternatives={e:dict(weight=int(w[idx[e[0]],idx[e[1]]])) for e,w in weights.items()
                      if w[idx[e[0]],idx[e[1]]]>0}
        return joint.select(len(groups),alternatives)
    best=None
    # Start with the optimistic link structure; then use feasible matchings.
    links=optimistic
    for _ in range(5):
        for i,p in enumerate(choices):
            total=np.zeros(len(p),np.int64)
            for a,b in links:
                if a==i:total+=weights[a,b][:,idx[b]]
                if b==i:total+=weights[a,b][idx[a],:]
            if total.max()>total[idx[i]]:idx[i]=int(total.argmax())
        links,partition,value=matching()
        if best is None or value>best[0]:best=(value,list(idx),links,partition)
    value,idx,links,partition=best
    if value>bound:raise ValueError('regional objective exceeds relaxation')
    events=joint.transitions([[k for i in g for k in groups[i]] for g in partition],rows,side,dt)
    return dict(**joint.score(events,truth,credits),objective=value,upper=bound,
                selected_links=links,optimistic_links=optimistic,optimistic_anchor_conflicts=conflicts,
                candidates=len(weights),anchor_choices=sum(map(len,choices)),
                wrong_joins=sum(credits[groups[i][-1]][0]!=credits[groups[j][0]][0] for i,j in links))


def evaluate(obs,aud,b,prior):
    rows,pred,_,dt=tape.observation(obs)
    ids,exact,side,credits,truth,_,_=tape.supervision(obs,aud)
    groups=relative.runs(ids,rows,credits,side,dt)
    exact_control=ground.settle(ids,rows,exact,side,credits,truth,dt)
    if json.loads(json.dumps(exact_control))!=prior['arms']['exact']:raise ValueError('exact replay differs')
    row_cover=0;side_definite=side_correct=0;areas=[]
    for i in ids:
        p=region(b[i]);row_cover+=int(np.all(exact[i]@NORMALS.T<=b[i]+1e-8))
        areas.append(area(p))
        if len(p) and (p[:,1].min()>0 or p[:,1].max()<0):
            side_definite+=1;side_correct+=int((p[:,1].min()>0)==(side[i]=='inside'))
    arms={}
    for mode in ('exact_relative','flow_estimated_depth'):
        shift,missing=shifts(groups,exact,pred,prior,mode)
        polys=[];slacks=[];coverage=[];region_areas=[];pos={};possible=True
        for g in groups:
            p,s=feasible(g,shift,b,side);slacks.append(s)
            if s is None:possible=False;continue
            polys.append(p);region_areas.append(area(p))
            anchor=exact[g[0]]
            coverage.append(bool(all(np.all((anchor+shift[i])@NORMALS.T<=b[i]+1e-8) for i in g)))
            for i in g:pos[i]=center(p)+shift[i]
        a=dict(runs=len(groups),strict=sum(s==0 for s in slacks),infeasible=sum(s is None for s in slacks),
               true_anchor_covered=sum(coverage),slacks=slacks,areas=region_areas,missing_motion=missing)
        if possible:
            a['center']=ground.settle(ids,rows,pos,side,credits,truth,dt)
            a['joint']=settle_regions(groups,polys,shift,rows,side,credits,truth,dt)
        arms[mode]=a
    # Fixed-run objective control, exact point hypotheses.
    shift={i:exact[i]-exact[g[0]] for g in groups for i in g}
    exact_run=settle_regions(groups,[exact[g[0]][None,:] for g in groups],shift,rows,side,credits,truth,dt)
    return dict(rows=len(rows),admitted=len(ids),row_cover=row_cover,side_definite=side_definite,
                side_correct=side_correct,row_areas=areas,exact_run=exact_run,arms=arms)


def run(path):
    f=json.loads(path.read_bytes())
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=h for k,h in cohort.data_bindings().items()):raise ValueError('cohort differs')
    train,held=ground.split(cohort);scenes=[s for s in held if s.key[0].startswith('continuation')]
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    prior={tuple(c['key']):c for c in json.loads(Path(f['relative_raw']).read_bytes())['cases']}
    cv2.setNumThreads(1);residuals=[];train_cases=[]
    for s in train:
        data=cohort.observations(s);rows=v.observation_index(data,s.source.fps)
        spec=json.loads(Path(specs[s.key]).read_bytes())
        b=bounds(data,rows,spec['cameras'])
        credits=cohort.audit(s,data)['credits'];y,admit=ground.targets(data,rows,credits,spec['actors'])
        rr=np.max(y[admit]@NORMALS.T-b[admit],axis=1)
        residuals.extend(rr.tolist());train_cases.append(dict(key=s.key,rows=len(rr),maximum=float(rr.max())))
    expansion=max(0.,max(residuals))
    print('training envelope',expansion,'canonical',len(residuals),flush=True)
    if len(residuals)!=3804:raise ValueError('train extent differs')
    cases=[]
    for s in scenes:
        data=cohort.observations(s);rows=v.observation_index(data,s.source.fps)
        spec=json.loads(Path(specs[s.key]).read_bytes());b=bounds(data,rows,spec['cameras'])+expansion
        names=f['tapes']['/'.join(s.key)]
        obs,aud=[tape.read(Path(p),f['bindings']['files'][p]) for p in names]
        if obs['rows']!=rows or obs['binding']['observation_binding']!=data['binding']:
            raise ValueError('tape observation differs')
        c=dict(key=s.key,**evaluate(obs,aud,b,prior[s.key]));cases.append(c)
        print(s.key,'cover',c['row_cover'],c['admitted'],
              {m:{a:x[a]['actor_interval125'] for a in ('center','joint') if a in x} for m,x in c['arms'].items()},flush=True)
    summary=dict(rows=sum(c['admitted'] for c in cases),row_cover=sum(c['row_cover'] for c in cases),
                 side_definite=sum(c['side_definite'] for c in cases),side_correct=sum(c['side_correct'] for c in cases),
                 row_area_median=float(np.median([a for c in cases for a in c['row_areas']])))
    def scores(xs):
        return {k:{m:sum(x[k][m] for x in xs) for m in ('tp','fp','fn')} for k in ('actor_interval125','midpoint500')}
    summary['exact_run']=scores([c['exact_run'] for c in cases])
    gates={}
    for mode in ('exact_relative','flow_estimated_depth'):
        xs=[c['arms'][mode] for c in cases]
        a={k:sum(x[k] for x in xs) for k in ('runs','strict','infeasible','true_anchor_covered','missing_motion')}
        a['median_region_area']=float(np.median([p for x in xs for p in x['areas']]))
        for label in ('center','joint'):
            scored=[x[label] for x in xs if label in x]
            if len(scored)==len(cases):
                a[label]=scores(scored)
                neg=sum(c['arms'][mode][label]['actor_interval125']['fp'] for c in cases if c['key'][1]=='negative')
                cf=scores([c['arms'][mode][label] for c in cases if c['key'][1]=='counterflow'])
                q=a[label]
                gates[mode+'_'+label]=dict(truth=q['actor_interval125']['tp']==q['midpoint500']['tp']==8,
                    excess=q['actor_interval125']['fp']<=1 and q['midpoint500']['fp']<=1,
                    negative=neg==0,counterflow=cf['actor_interval125']==dict(tp=4,fp=0,fn=0),
                    strict=a['strict']==a['runs'])
        summary[mode]=a
    passing=[k for k,g in gates.items() if all(g.values())]
    publish(Path(f['result_path']),dict(freeze_sha256=sha256_file(path),bindings=f['bindings'],
        expansion=expansion,training=train_cases,summary=summary,gate=gates,passing=passing,cases=cases,
        decision='ground_region_diagnostic_complete'))
    print(json.dumps(dict(summary=summary,gate=gates,passing=passing),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
