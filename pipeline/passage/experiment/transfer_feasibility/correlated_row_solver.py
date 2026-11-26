"""Numerical retry of the frozen correlated motion objective.

Eliminate the quadratic loss in the trajectory update. A feasible trajectory
and conservative dual bound suffice for certified whole-cover comparison;
record residuals, but do not discard a feasible witness solely for them.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    coherent_region_motion as coherent, correlated_row_motion as model,
    full_row_continuity as full, ground_region_capacity as region,
    joint_episode_association as joint, path_continuity as pc,
    velocity_support_capacity as velocity,
)
from pipeline.passage.training.source_binding import sha256_file


MAX_ITER=24000
BOUND_GAP=.001
CHECK=100


def fit(geometry,target,weights,limits,design,bias_variance,*,bound_gap=BOUND_GAP):
    if not np.isfinite(bound_gap) or bound_gap<=0:
        raise ValueError('expected positive finite cost-bound tolerance')
    planes,rhs,polys,inner=geometry;n=len(polys)
    if any(not len(p) for p in polys):return dict(strict=False,reason='empty_row')
    reachable=polys[0]
    for i,p in enumerate(polys[1:]):
        support=(reachable@region.NORMALS.T).max(0)+limits[i]+1e-9
        reachable=region.region(support,initial=p)
        if not len(reachable):return dict(strict=False,reason='outer_empty',at=i+1)
    if any(not len(p) for p in inner):return dict(strict=False,reason='unresolved',detail='empty_margin')
    if n==1:return dict(strict=True,motion_cost=0.,motion_lower=0.,iterations=0,bound_gap=0.)
    loss=model.MotionLoss(target,weights,design,bias_variance)
    W=weights[:,None]*design
    H=(np.diag(weights)-W@loss.inverse@W.T)/loss.scale
    H=(H+H.T)/2
    D=np.diff(np.eye(n),axis=0)
    quadratic=D.T@H@D;forcing=D.T@(H@target)
    penalty=np.eye(n)+D.T@D
    rho=1.
    inv=np.linalg.inv(quadratic+rho*penalty)
    packed=full.projection(inner);rr=rhs-coherent.MARGIN
    p=np.stack([region.center(q) for q in inner]);a=p.copy()
    z=np.diff(p,axis=0);u=np.zeros_like(p);w=np.zeros_like(z)
    cap=np.maximum(0.,limits-coherent.MARGIN)
    def transpose(x):return np.vstack((-x[:1],x[:-1]-x[1:],x[-1:]))
    best_upper=None;best_lower=0.;best_violation=None;upper_iteration=None;changes=0
    for it in range(1,MAX_ITER+1):
        p=inv@(forcing+rho*(a-u+transpose(z-w)))
        old_a=a;old_z=z
        a=full.project(p+u,packed,planes,rr)
        dp=np.diff(p,axis=0);x=dp+w
        z=x*np.minimum(1.,cap/np.maximum(np.linalg.norm(x,axis=1),1e-30))[:,None]
        u+=p-a;w+=dp-z
        primal=float(max(np.abs(p-a).max(),np.abs(dp-z).max()))
        dual=float(rho*np.abs(a-old_a+transpose(z-old_z)).max())
        if it%CHECK and it!=1:continue
        delta=np.diff(a,axis=0)
        violation=float(max(np.max(np.einsum('nki,ni->nk',planes,a)-rhs),
                            np.max(np.linalg.norm(delta,axis=1)-limits)))
        if violation<=1e-8:
            upper,_=loss.value_gradient(delta)
            if best_upper is None or upper<best_upper:
                best_upper=upper;best_violation=violation;upper_iteration=it
        qvalue,gradient=loss.value_gradient(dp)
        speed=w*rho*loss.scale
        row_linear=transpose(gradient+speed)
        lower=max(0.,float(qvalue-np.sum(gradient*dp)
                  +sum(float(np.min(poly@r)) for poly,r in zip(polys,row_linear,strict=True))
                  -np.sum(limits*np.linalg.norm(speed,axis=1))))
        best_lower=max(best_lower,lower)
        if best_upper is not None:
            if best_lower>best_upper+1e-7:raise ValueError('dual exceeds feasible cost')
            if best_upper-best_lower<=bound_gap:break
        # Residual balancing changes only the numerical augmented penalty.
        new=rho
        if primal>10*dual:new=min(1e4,2*rho)
        elif dual>10*primal:new=max(1e-6,rho/2)
        if new!=rho:
            u*=rho/new;w*=rho/new;rho=new;changes+=1
            inv=np.linalg.inv(quadratic+rho*penalty)
    stats=dict(iterations=it,primal=primal,dual=dual,rho=rho,penalty_changes=changes)
    if best_upper is None:return dict(strict=False,reason='unresolved',violation=violation,**stats)
    return dict(strict=True,motion_cost=best_upper,motion_lower=min(best_upper,best_lower),
        bound_gap=max(0.,best_upper-best_lower),violation=best_violation,
        feasible_iteration=upper_iteration,**stats)


def path_motion_inputs(item,cal,coupled,path):
    """Compile the unchanged motion objective independently of row geometry."""
    groups=item['e']['groups'];seq=[];edges=[];clock=0.
    run_index={k:i for i,k in enumerate(path)}
    for index,k in enumerate(path):
        g=groups[k]
        if seq:
            edge=path[index-1],k;d,t,kind=item['gaps'][edge]
            edges.append((d,t,kind,item['gap_support'][edge] if coupled else ()));clock+=t
        for i,j in zip(g,g[1:]):
            d,t,kind=item['within'][i,j]
            edges.append((d,t,kind,(k,) if kind=='observed' or coupled else ()))
        seq.extend(g)
    target=np.asarray([d if d is not None else [0.,0.] for d,_,_,_ in edges]).reshape(-1,2)
    weights=np.asarray([1/(cal[kind]*t*t) if d is not None else 0. for d,t,kind,_ in edges])
    limits=np.asarray([joint.SPEED*t for _,t,_,_ in edges])
    design=np.zeros((len(edges),len(path)))
    for i,(d,t,_,support) in enumerate(edges):
        if d is not None and support:
            for k in support:design[i,run_index[k]]=t/len(support)
    return seq,target,weights,limits,design,clock


def evaluate(item,cal,coupled,*,bound_gap=BOUND_GAP):
    e=item['e'];groups=e['groups'];rows=e['rows'];dt=e['dt']
    feasible={};paths=[];unresolved=0
    for path in pc.path_candidates(groups,rows,dt):
        seq,target,weights,limits,design,clock=path_motion_inputs(item,cal,coupled,path)
        ix=[item['compact'][i] for i in seq]
        planes,rhs,polys,inner=item['geometry']
        geometry=(planes[ix],rhs[ix],[polys[i] for i in ix],[inner[i] for i in ix])
        r=fit(geometry,target,weights,limits,design,cal['bias'],bound_gap=bound_gap)
        r['clock_seconds']=clock;paths.append(dict(path=path,**r))
        if r['strict']:feasible[path]=r
        elif r['reason']=='unresolved':unresolved+=1
    partitions=[dict(paths=p,links=len(groups)-len(p),
        motion_cost=sum(feasible[q]['motion_cost'] for q in p),
        motion_lower=sum(feasible[q]['motion_lower'] for q in p),
        clock_seconds=sum(feasible[q]['clock_seconds'] for q in p))
        for p in pc.covers(len(groups),feasible)]
    return dict(key=e['key'],target=item['true'],target_supported=all(p in feasible for p in item['true']),
                failed_segments=[],unresolved_paths=unresolved,paths=paths,partitions=partitions)


def settle_certified(item,scale,cal,coupled,*,first_gap=.05):
    """Cheaper fixed-calibration settlement, with the original fine fallback.

    Accept a coarse solve only when the same conservative cover margin used
    by the scientific gate certifies its winner against all alternatives.
    Do not use this to fit a new reward or variance: coarse cost bounds can
    change the calibration interval. No truth-derived score selects a pass.
    """
    if not np.isfinite(first_gap) or first_gap<BOUND_GAP:
        raise ValueError('first gap must be at least the fine bound tolerance')
    result=evaluate(item,scale,coupled,bound_gap=first_gap)
    score=pc.settle(result,cal,item['e'])
    certified=(score['scored'] and (score['margin'] is None or score['margin']>pc.COST_TOL))
    first=dict(bound_gap=first_gap,unresolved=result['unresolved_paths'],
               iterations=sum(p.get('iterations',0) for p in result['paths']),
               scored=score['scored'],margin=score.get('margin'),certified=certified)
    if certified:
        return result,score,dict(first=first,refined=False)
    result=evaluate(item,scale,coupled)
    score=pc.settle(result,cal,item['e'])
    return result,score,dict(first=first,refined=True)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    acq=json.loads(Path(f['evidence_raw']).read_bytes());prior=json.loads(Path(f['material_raw']).read_bytes())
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
    if layouts!=['continuation-00','continuation-02'] or len(evidence)!=6:raise ValueError('training scope differs')
    out=Path(f['result_path']).parent;summary={}
    for mode,coupled in model.ARMS:
        name=mode+('_coupled' if coupled else '_observed_only')
        items=[model.prepare(e,measurements[tuple(e['key'])],mode) for e in evidence]
        folds=[]
        for layout in layouts:
            train=[a for a in items if a['e']['key'][0]==layout]
            scale=model.scales(train,coupled);cases=[]
            def solve(a):
                key=a['e']['key'];checkpoint=out/(name+'-'+layout+'-'+'-'.join(key)+'.json')
                if checkpoint.exists():
                    saved=json.loads(checkpoint.read_bytes())
                    if saved['freeze_sha256']!=digest or saved['scale']!=scale:raise ValueError('checkpoint differs')
                    c=velocity.canonicalize(saved['case'])
                else:
                    c=evaluate(a,scale,coupled);publish(checkpoint,dict(freeze_sha256=digest,scale=scale,case=c))
                print(name,layout,key,'target',c['target_supported'],'unresolved',c['unresolved_paths'],
                      'max_bound_gap',max((p.get('bound_gap',0.) for p in c['paths']),default=0.),flush=True)
                return c
            for a in train:cases.append(solve(a))
            cal=full.calibrate(cases,scale);evaluated=[];testing=[]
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
        summary[name]=dict(gate=gate,scored=len(scored),scores=counts,
            exact_partitions=sum(x['exact_partition'] for x in scored),folds=folds)
        print(name,'gate',gate,'scored',len(scored),'scores',counts,flush=True)
    passing=[m for m,s in summary.items() if s['gate']]
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        summary=summary,passing=passing,decision='correlated_row_motion_qualified'
        if any(m.startswith('flow_region_depth') for m in passing) else 'correlated_row_motion_reject'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
