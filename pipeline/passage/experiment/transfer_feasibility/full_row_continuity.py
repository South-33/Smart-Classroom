"""Fit complete candidate paths without freezing measured segment shape.

All row variables are shared by the within-run displacement and gap velocity
objectives. Fit noise scales on the opposite training layout, never the
evaluation layout. Outer reachability and feasible/dual costs distinguish
physical exclusion, numerical uncertainty and competing partitions.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    coherent_region_motion as coherent, ground_region_capacity as region,
    joint_episode_association as joint, path_continuity as pc,
    velocity_support_capacity as velocity,
)
from pipeline.passage.training.source_binding import sha256_file


MODES=('exact','flow_region_depth','material_surface_depth')
MAX_ITER=24000
FLOOR_VARIANCE=1e-6


def row_geometry(b,side):
    normals=np.vstack((region.NORMALS,[[1.,0.],[-1.,0.],[0.,1.],[0.,-1.],[0.,1.]]))
    planes=np.broadcast_to(normals,(len(b),21,2)).copy()
    planes[:,-1,1]=np.where(np.asarray(side)=='inside',-1,1)
    rhs=np.column_stack((b,np.broadcast_to([4.,4.,8.,1.8,0.],(len(b),5))))
    def polygons(limits):
        out=[]
        for nn,hh in zip(planes,limits,strict=True):
            p=region.FLOOR
            for n,h in zip(nn,hh,strict=True):p=region.clip(p,n,h)
            out.append(p)
        return out
    return planes,rhs,polygons(rhs),polygons(rhs-coherent.MARGIN)


def projection(polys):
    """Pack polygon edges once, including repeated zero-length padding."""
    n=max(map(len,polys))
    a=np.stack([np.pad(p,((0,n-len(p)),(0,0)),mode='edge') for p in polys])
    d=np.roll(a,-1,axis=1)-a
    return a,d,np.maximum(np.sum(d*d,axis=2),1e-30)


def project(x,packed,planes,rhs):
    outside=np.flatnonzero(np.any(np.einsum('nki,ni->nk',planes,x)>rhs+1e-10,axis=1))
    out=x.copy()
    if len(outside):
        a,d,s=[p[outside] for p in packed]
        t=np.clip(np.sum((x[outside,None,:]-a)*d,axis=2)/s,0.,1.)
        q=a+t[:,:,None]*d
        out[outside]=q[np.arange(len(q)),np.argmin(np.sum((q-x[outside,None,:])**2,axis=2),axis=1)]
    return out


def fit(geometry,target,weights,limits):
    planes,rhs,polys,inner=geometry
    n=len(polys)
    if any(not len(p) for p in polys):return dict(strict=False,reason='empty_row')
    # Outer polygon propagation contains every speed-limited trajectory.
    reachable=polys[0]
    for i,p in enumerate(polys[1:]):
        support=(reachable@region.NORMALS.T).max(0)+limits[i]+1e-9
        reachable=region.region(support,initial=p)
        if not len(reachable):return dict(strict=False,reason='outer_empty',at=i+1)
    if any(not len(p) for p in inner):return dict(strict=False,reason='unresolved',detail='empty_margin')
    if n==1:return dict(strict=True,motion_cost=0.,motion_lower=0.,iterations=0)
    # D p is the vector of consecutive displacements. The inverse is fixed
    # for this length; explicit differences avoid dense D matrix products.
    D=np.diff(np.eye(n),axis=0)
    inv=np.linalg.inv(np.eye(n)+D.T@D)
    packed=projection(inner);rr=rhs-coherent.MARGIN
    p=np.stack([region.center(q) for q in inner]);a=p.copy()
    z=np.diff(p,axis=0);u=np.zeros_like(p);w=np.zeros_like(z)
    scale=max(1.,float(np.median(weights[weights>0]))) if np.any(weights>0) else 1.
    weight=weights/scale
    cap=np.maximum(0.,limits-coherent.MARGIN)
    def transpose(q):
        return np.vstack((-q[:1],q[:-1]-q[1:],q[-1:]))
    for it in range(1,MAX_ITER+1):
        p=inv@(a-u+transpose(z-w))
        old_a=a;old_z=z
        a=project(p+u,packed,planes,rr)
        dp=np.diff(p,axis=0);q=dp+w
        z=(q+weight[:,None]*target)/(1+weight[:,None])
        z*=np.minimum(1.,cap/np.maximum(np.linalg.norm(z,axis=1),1e-30))[:,None]
        u+=p-a;w+=dp-z
        primal=float(max(np.abs(p-a).max(),np.abs(dp-z).max()))
        dual=float(np.abs(a-old_a+transpose(z-old_z)).max())
        if max(primal,dual)<=coherent.TOL:break
    delta=np.diff(a,axis=0)
    violation=float(max(np.max(np.einsum('nki,ni->nk',planes,a)-rhs),
                        np.max(np.linalg.norm(delta,axis=1)-limits)))
    stats=dict(iterations=it,primal=primal,dual=dual,violation=violation)
    if max(primal,dual)>coherent.TOL or violation>1e-8:
        return dict(strict=False,reason='unresolved',**stats)
    upper=float(.5*np.sum(weights[:,None]*(delta-target)**2))
    lower=pc.motion_lower_bound(polys,D,target,weights,limits,w*scale)
    if lower>upper+1e-7:raise ValueError('dual exceeds feasible objective')
    return dict(strict=True,motion_cost=upper,motion_lower=min(upper,lower),**stats)


def prepare(e,pairs,mode):
    rows=e['rows'];dt=e['dt'];groups=e['groups'];side=e['side']
    exact={int(i):np.asarray(p) for i,p in e['exact'].items()}
    lookup={tuple(x['edge']):(np.asarray(x['exact']) if mode=='exact' else
            np.asarray(x['values'][mode]['delta']) if x['values'][mode] is not None else None)
            for x in pairs}
    def seconds(i,j):return (rows[j]['frame_index']-rows[i]['frame_index'])*dt/1000
    def endpoint(g,i,end):return velocity.masked_velocity(g,lookup,rows,dt,i,end,True)
    within={};gaps={};obs_errors=[];gap_errors=[];clock=[]
    for g in groups:
        for i,j in zip(g,g[1:]):
            t=seconds(i,j);d=lookup[i,j]
            if d is not None:
                within[i,j]=(d,t,'observed')
                obs_errors.append(float(np.sum(((exact[j]-exact[i]-d)/t)**2)/2))
            else:
                vs=[v for v in (endpoint(g,i,True),endpoint(g,j,False)) if v is not None]
                v=np.mean(vs,axis=0) if vs else None
                within[i,j]=(v*t if v is not None else None,t,'gap')
                if v is not None:gap_errors.append(float(np.sum(((exact[j]-exact[i])/t-v)**2)/2))
    ends=[endpoint(g,g[-1],True) for g in groups]
    starts=[endpoint(g,g[0],False) for g in groups]
    for i,g in enumerate(groups):
        for j,h in enumerate(groups):
            t=seconds(g[-1],h[0])
            if not 0<t<joint.HORIZON_MS/1000:continue
            vs=[v for v in (ends[i],starts[j]) if v is not None]
            v=np.mean(vs,axis=0) if vs else None
            gaps[i,j]=(v*t if v is not None else None,t,'gap')
    true=pc.true_paths(groups,rows,e['credits'],dt)
    for p in true:
        for i,j in zip(p,p[1:]):
            d,t,_=gaps[i,j];clock.append(t)
            if d is not None:
                gap_errors.append(float(np.sum(((exact[groups[j][0]]-exact[groups[i][-1]]-d)/t)**2)/2))
    ids=sorted(exact);compact={i:k for k,i in enumerate(ids)}
    geometry=row_geometry(np.asarray(e['bounds'])[ids],[side[i] for i in ids])
    return dict(e=e,within=within,gaps=gaps,true=true,compact=compact,geometry=geometry,
                errors=dict(observed=obs_errors,gap=gap_errors),clock=clock)


def scales(items):
    result={}
    for mode in ('observed','gap'):
        x=[x for a in items for x in a['errors'][mode]]
        if not x:raise ValueError('missing calibration support')
        result[mode]=max(FLOOR_VARIANCE,float(np.mean(x)))
        result[mode+'_samples']=len(x)
    result['mean_gap']=float(np.mean([t for a in items for t in a['clock']]))
    return result


def evaluate(item,cal):
    e=item['e'];groups=e['groups'];rows=e['rows'];dt=e['dt']
    feasible={};paths=[];unresolved=0
    for path in pc.path_candidates(groups,rows,dt):
        seq=[];edges=[];clock=0.
        for index,k in enumerate(path):
            g=groups[k]
            if seq:
                d,t,kind=item['gaps'][path[index-1],k]
                edges.append((d,t,kind));clock+=t
            edges.extend(item['within'][i,j] for i,j in zip(g,g[1:]))
            seq.extend(g)
        ix=[item['compact'][i] for i in seq]
        planes,rhs,polys,inner=item['geometry']
        geometry=(planes[ix],rhs[ix],[polys[i] for i in ix],[inner[i] for i in ix])
        target=np.asarray([d if d is not None else [0.,0.] for d,_,_ in edges]).reshape(-1,2)
        weights=np.asarray([1/(cal[kind]*t*t) if d is not None else 0. for d,t,kind in edges])
        limits=np.asarray([joint.SPEED*t for _,t,_ in edges])
        r=fit(geometry,target,weights,limits)
        r['clock_seconds']=clock
        paths.append(dict(path=path,**r))
        if r['strict']:feasible[path]=r
        elif r['reason']=='unresolved':unresolved+=1
    partitions=[dict(paths=p,links=len(groups)-len(p),
        motion_cost=sum(feasible[q]['motion_cost'] for q in p),
        motion_lower=sum(feasible[q]['motion_lower'] for q in p),
        clock_seconds=sum(feasible[q]['clock_seconds'] for q in p))
        for p in pc.covers(len(groups),feasible)]
    return dict(key=e['key'],target=item['true'],target_supported=all(p in feasible for p in item['true']),
                failed_segments=[],unresolved_paths=unresolved,paths=paths,partitions=partitions)


def calibrate(cases,scale):
    cal=dict(variance=1.,mean_gap=scale['mean_gap'])
    if any(not c['target_supported'] or c['unresolved_paths'] for c in cases):
        return dict(valid=False,reason='unresolved_or_missing_training_capacity',**cal)
    bounds=[pc.interval(c,cal) for c in cases]
    if not all(b['valid'] for b in bounds):
        return dict(valid=False,reason='training_partition_overlap',intervals=bounds,**cal)
    lower=max(b['lower'] for b in bounds)
    uppers=[b['upper'] for b in bounds if b['upper'] is not None]
    upper=min(uppers) if uppers else None
    if upper is not None and upper<=lower:
        return dict(valid=False,reason='training_null_overlap',intervals=bounds,**cal)
    return dict(valid=True,intervals=bounds,lower=lower,upper=upper,
                reward=lower+1 if upper is None else (lower+upper)/2,**cal)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    acq=json.loads(Path(f['evidence_raw']).read_bytes())
    prior=json.loads(Path(f['material_raw']).read_bytes())
    evidence=[];measurements={}
    for c in acq['cases']:
        p=c['evidence_path']
        if files[p]!=c['evidence_sha256']:raise ValueError('evidence differs')
        e=json.loads(Path(p).read_bytes())
        if e['key']!=c['key'] or e['layout_sha256']!=c['layout_sha256']:raise ValueError('source differs')
        evidence.append(e)
    for c in prior['scene_receipts']:
        p=c['path']
        if files[p]!=c['sha256']:raise ValueError('material checkpoint differs')
        measurements[tuple(c['key'])]=json.loads(Path(p).read_bytes())['pairs']
    layouts=sorted({e['key'][0] for e in evidence})
    if layouts!=['continuation-00','continuation-02'] or len(evidence)!=6:
        raise ValueError('training scope differs')
    out=Path(f['result_path']).parent;summary={}
    for mode in MODES:
        items=[prepare(e,measurements[tuple(e['key'])],mode) for e in evidence]
        folds=[]
        for layout in layouts:
            train=[a for a in items if a['e']['key'][0]==layout]
            scale=scales(train);cases=[]
            def solve(a):
                key=a['e']['key'];checkpoint=out/(mode+'-'+layout+'-'+'-'.join(key)+'.json')
                if checkpoint.exists():
                    saved=json.loads(checkpoint.read_bytes())
                    if saved['freeze_sha256']!=digest or saved['scale']!=scale:raise ValueError('checkpoint differs')
                    c=velocity.canonicalize(saved['case'])
                else:
                    c=evaluate(a,scale);publish(checkpoint,dict(freeze_sha256=digest,scale=scale,case=c))
                print(mode,layout,key,'target',c['target_supported'],'unresolved',c['unresolved_paths'],
                      'paths',len(c['paths']),flush=True)
                return c
            for a in train:cases.append(solve(a))
            cal=calibrate(cases,scale);evaluated=[];testing=[]
            if cal['valid']:
                for a in items:
                    if a['e']['key'][0]==layout:continue
                    c=solve(a);testing.append(c)
                    evaluated.append(dict(key=a['e']['key'],**pc.settle(c,cal,a['e'])))
            folds.append(dict(calibration_layout=layout,scale=scale,calibration=cal,
                              training=cases,testing=testing,evaluated=evaluated))
        scored=[x for fold in folds for x in fold['evaluated'] if x['scored']]
        counts={k:{n:sum(x[k][n] for x in scored) for n in ('tp','fp','fn')}
                for k in ('actor_interval125','midpoint500')}
        gate=(len(scored)==6 and all(x['exact_partition'] and (x['margin'] is None or x['margin']>pc.COST_TOL)
              for x in scored) and all(x==dict(tp=8,fp=0,fn=0) for x in counts.values()))
        summary[mode]=dict(gate=gate,scored=len(scored),scores=counts,
            exact_partitions=sum(x['exact_partition'] for x in scored),folds=folds)
        print(mode,'gate',gate,'scored',len(scored),'scores',counts,flush=True)
    passing=[m for m,s in summary.items() if s['gate']]
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        summary=summary,passing=passing,decision='full_row_continuity_qualified'
        if 'flow_region_depth' in passing else 'full_row_continuity_reject'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
