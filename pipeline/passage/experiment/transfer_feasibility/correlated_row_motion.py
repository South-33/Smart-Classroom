"""Train-only random-effect motion error in full-row trajectory inference.

A run's repeated displacement errors share a latent velocity bias. The
same bias can affect gap velocity predictions derived from that run.
Keep physical constraints and complete-cover/null settlement unchanged.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    coherent_region_motion as coherent, full_row_continuity as full,
    ground_region_capacity as region, joint_episode_association as joint,
    path_continuity as pc, velocity_support_capacity as velocity,
)
from pipeline.passage.training.source_binding import sha256_file


ARMS=(('flow_region_depth',False),('flow_region_depth',True),('material_surface_depth',True))
TOL=1e-7
MAX_ITER=48000


class MotionLoss:
    """Quadratic random-effect loss, with the nuisance bias eliminated."""
    def __init__(self,target,weights,design,bias_variance):
        self.target=target;self.weights=weights;self.design=design
        self.scale=max(1.,float(np.median(weights[weights>0]))) if np.any(weights>0) else 1.
        self.precision=1./bias_variance
        w=weights/self.scale
        self.effective=w/(1+w)
        n=design.shape[1]
        self.prox_inverse=np.linalg.inv(design.T@(self.effective[:,None]*design)
                                         +np.eye(n)*self.precision/self.scale)
        self.inverse=np.linalg.inv(design.T@(weights[:,None]*design)+np.eye(n)*self.precision)

    def prox(self,v):
        b=self.prox_inverse@(self.design.T@(self.effective[:,None]*(self.target-v)))
        return v+self.effective[:,None]*(self.target-self.design@b-v)

    def value_gradient(self,q):
        b=self.inverse@(self.design.T@(self.weights[:,None]*(self.target-q)))
        residual=q-self.target+self.design@b
        return (.5*float(np.sum(self.weights[:,None]*residual**2)+self.precision*np.sum(b*b)),
                self.weights[:,None]*residual)


def fit(geometry,target,weights,limits,design,bias_variance):
    planes,rhs,polys,inner=geometry;n=len(polys)
    if any(not len(p) for p in polys):return dict(strict=False,reason='empty_row')
    reachable=polys[0]
    for i,p in enumerate(polys[1:]):
        support=(reachable@region.NORMALS.T).max(0)+limits[i]+1e-9
        reachable=region.region(support,initial=p)
        if not len(reachable):return dict(strict=False,reason='outer_empty',at=i+1)
    if any(not len(p) for p in inner):return dict(strict=False,reason='unresolved',detail='empty_margin')
    if n==1:return dict(strict=True,motion_cost=0.,motion_lower=0.,iterations=0)
    loss=MotionLoss(target,weights,design,bias_variance)
    D=np.diff(np.eye(n),axis=0)
    inv=np.linalg.inv(np.eye(n)+2*D.T@D)
    packed=full.projection(inner);rr=rhs-coherent.MARGIN
    p=np.stack([region.center(q) for q in inner]);a=p.copy()
    z=np.diff(p,axis=0);q=z.copy();u=np.zeros_like(p);w=np.zeros_like(z);v=np.zeros_like(q)
    cap=np.maximum(0.,limits-coherent.MARGIN)
    def transpose(x):return np.vstack((-x[:1],x[:-1]-x[1:],x[-1:]))
    # Three splits: row region, speed disk and correlated motion objective.
    for it in range(1,MAX_ITER+1):
        p=inv@(a-u+transpose(z-w+q-v))
        old_a=a;old_z=z;old_q=q
        a=full.project(p+u,packed,planes,rr)
        dp=np.diff(p,axis=0);x=dp+w
        z=x*np.minimum(1.,cap/np.maximum(np.linalg.norm(x,axis=1),1e-30))[:,None]
        q=loss.prox(dp+v)
        u+=p-a;w+=dp-z;v+=dp-q
        primal=float(max(np.abs(p-a).max(),np.abs(dp-z).max(),np.abs(dp-q).max()))
        dual=float(np.abs(a-old_a+transpose(z-old_z+q-old_q)).max())
        if max(primal,dual)<=TOL:break
    delta=np.diff(a,axis=0)
    violation=float(max(np.max(np.einsum('nki,ni->nk',planes,a)-rhs),
                        np.max(np.linalg.norm(delta,axis=1)-limits)))
    stats=dict(iterations=it,primal=primal,dual=dual,violation=violation)
    if max(primal,dual)>TOL or violation>1e-8:
        return dict(strict=False,reason='unresolved',**stats)
    upper,_=loss.value_gradient(delta)
    qvalue,gradient=loss.value_gradient(q)
    speed=w*loss.scale
    # Convex tangent of the eliminated loss and exact speed disk support
    # bound the objective on the original (not margin-shrunken) polygons.
    row_linear=transpose(gradient+speed)
    lower=max(0.,float(qvalue-np.sum(gradient*q)
              +sum(float(np.min(poly@r)) for poly,r in zip(polys,row_linear,strict=True))
              -np.sum(limits*np.linalg.norm(speed,axis=1))))
    if lower>upper+1e-7:raise ValueError('dual exceeds feasible cost')
    return dict(strict=True,motion_cost=upper,motion_lower=min(upper,lower),**stats)


def prepare(e,pairs,mode):
    a=full.prepare(e,pairs,mode)
    rows=e['rows'];dt=e['dt'];groups=e['groups']
    exact={int(i):np.asarray(p) for i,p in e['exact'].items()}
    lookup={tuple(x['edge']):np.asarray(x['values'][mode]['delta'])
            if x['values'][mode] is not None else None for x in pairs}
    def endpoint(g,end):return velocity.masked_velocity(g,lookup,rows,dt,g[-1 if end else 0],end,True)
    start=[endpoint(g,False) is not None for g in groups]
    end=[endpoint(g,True) is not None for g in groups]
    gap_support={ij:tuple(k for k,supported in ((ij[0],end[ij[0]]),(ij[1],start[ij[1]])) if supported)
                 for ij in a['gaps']}
    errors=[];means=[]
    for k,g in enumerate(groups):
        deltas=[]
        for i,j in zip(g,g[1:]):
            d,t,kind=a['within'][i,j]
            if kind=='observed':deltas.append((d-(exact[j]-exact[i]))/t)
        x=np.asarray(deltas).reshape(-1,2)
        errors.append(x);means.append(x.mean(0) if len(x) else np.zeros(2))
    gap_errors=[]
    for k,g in enumerate(groups):
        for i,j in zip(g,g[1:]):
            d,t,kind=a['within'][i,j]
            if kind=='gap' and d is not None:
                gap_errors.append(((d-exact[j]+exact[i])/t,means[k]))
    for path in a['true']:
        for i,j in zip(path,path[1:]):
            d,t,_=a['gaps'][i,j]
            if d is not None:
                support=gap_support[i,j]
                if not support:raise ValueError('missing gap velocity support')
                gap_errors.append(((d-exact[groups[j][0]]+exact[groups[i][-1]])/t,
                                   np.mean([means[k] for k in support],axis=0)))
    a.update(gap_support=gap_support,run_errors=errors,run_means=means,gap_errors=gap_errors)
    return a


def scales(items,coupled):
    errors=[x for a in items for x in a['run_errors'] if len(x)]
    n=sum(len(x) for x in errors);runs=len(errors)
    if n<=runs:raise ValueError('insufficient within-run variance support')
    noise=max(full.FLOOR_VARIANCE,float(sum(np.sum((x-x.mean(0))**2) for x in errors)/(2*(n-runs))))
    # Method of moments: subtract sampling variance of the run mean.
    bias=max(full.FLOOR_VARIANCE,float(np.mean([np.mean(x.mean(0)**2)-noise/len(x) for x in errors])))
    gap=[e-b if coupled else e for a in items for e,b in a['gap_errors']]
    if not gap:raise ValueError('missing gap evidence')
    return dict(observed=noise,bias=bias,gap=max(full.FLOOR_VARIANCE,float(np.mean(np.asarray(gap)**2))),
                observed_samples=n,bias_runs=runs,gap_samples=len(gap),
                mean_gap=float(np.mean([t for a in items for t in a['clock']])))


def evaluate(item,cal,coupled):
    e=item['e'];groups=e['groups'];rows=e['rows'];dt=e['dt']
    feasible={};paths=[];unresolved=0
    for path in pc.path_candidates(groups,rows,dt):
        seq=[];edges=[];clock=0.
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
        ix=[item['compact'][i] for i in seq]
        planes,rhs,polys,inner=item['geometry']
        geometry=(planes[ix],rhs[ix],[polys[i] for i in ix],[inner[i] for i in ix])
        target=np.asarray([d if d is not None else [0.,0.] for d,_,_,_ in edges]).reshape(-1,2)
        weights=np.asarray([1/(cal[kind]*t*t) if d is not None else 0. for d,t,kind,_ in edges])
        limits=np.asarray([joint.SPEED*t for _,t,_,_ in edges])
        design=np.zeros((len(edges),len(path)))
        for i,(d,t,_,support) in enumerate(edges):
            if d is not None and support:
                for k in support:design[i,run_index[k]]=t/len(support)
        r=fit(geometry,target,weights,limits,design,cal['bias'])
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
    for mode,coupled in ARMS:
        name=mode+('_coupled' if coupled else '_observed_only')
        items=[prepare(e,measurements[tuple(e['key'])],mode) for e in evidence]
        folds=[]
        for layout in layouts:
            train=[a for a in items if a['e']['key'][0]==layout]
            scale=scales(train,coupled);cases=[]
            def solve(a):
                key=a['e']['key'];checkpoint=out/(name+'-'+layout+'-'+'-'.join(key)+'.json')
                if checkpoint.exists():
                    saved=json.loads(checkpoint.read_bytes())
                    if saved['freeze_sha256']!=digest or saved['scale']!=scale:raise ValueError('checkpoint differs')
                    c=velocity.canonicalize(saved['case'])
                else:
                    c=evaluate(a,scale,coupled);publish(checkpoint,dict(freeze_sha256=digest,scale=scale,case=c))
                print(name,layout,key,'target',c['target_supported'],'unresolved',c['unresolved_paths'],flush=True)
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
