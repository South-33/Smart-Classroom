"""Fit one physically feasible trajectory per privileged observed run.

Convex relative-displacement least squares with polygon and speed constraints.
No truth in the fit, no filled-in flow at missing links. Keep absolute
translation uncertainty for the existing joint settlement.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import ground_region_capacity as region
from pipeline.passage.experiment.transfer_feasibility import joint_episode_association as joint
from pipeline.passage.experiment.transfer_feasibility import relative_ground_motion as relative
from pipeline.passage.experiment.transfer_feasibility import surface_height_capacity as height
from pipeline.passage.experiment.transfer_feasibility import state_evidence as tape
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.training.source_binding import sha256_file


MODES=('flow_estimated_depth','flow_depth','material_depth')
TOL=1e-6
MAX_ITER=6000
MARGIN=1e-5


def project_rows(x,polys,planes,limits):
    """Euclidean projection onto each convex polygon, batched over rows."""
    outside=np.any(np.einsum('nki,ni->nk',planes,x)>limits+1e-10,axis=1)
    out=x.copy()
    for i in np.flatnonzero(outside):
        a=polys[i];d=np.roll(a,-1,axis=0)-a
        t=np.clip(np.sum((x[i]-a)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-30),0,1)
        q=a+t[:,None]*d
        out[i]=q[np.argmin(np.sum((q-x[i])**2,axis=1))]
    return out


def fit(bounds,sides,delta,observed,limits,max_iterations=MAX_ITER):
    """ADMM for min .5 sum observed ||D p - delta||².

    Split polygon projection and displacement disk projection. Fixed rho=1;
    no data-selected weighting. Missing links have only the speed constraint.
    Margins are numerical, not physical tolerance enlargement.
    """
    n=len(bounds)
    planes=np.broadcast_to(np.vstack((region.NORMALS,[[1,0],[-1,0],[0,1],[0,-1],[0,1]])),(n,21,2)).copy()
    planes[:,-1,1]=np.where(np.asarray(sides)=='inside',-1,1)
    rhs=np.column_stack((bounds,np.broadcast_to([4,4,8,1.8,0],(n,5))))-MARGIN
    polys=[]
    for a,b in zip(planes,rhs,strict=True):
        poly=region.FLOOR
        for k,l in zip(a,b,strict=True):poly=region.clip(poly,k,l)
        if not len(poly):return None,dict(reason='empty_row')
        polys.append(poly)
    p=np.stack([region.center(q) for q in polys]);a=p.copy()
    if n==1:return p,dict(iterations=0,primal=0.,dual=0.,objective=0.)
    D=np.diff(np.eye(n),axis=0)
    inv=np.linalg.inv(np.eye(n)+D.T@D)
    z=D@p;u=np.zeros_like(p);w=np.zeros_like(z)
    cap=np.maximum(0,limits-MARGIN)
    for it in range(1,max_iterations+1):
        p=inv@(a-u+D.T@(z-w))
        old_a=a;old_z=z
        a=project_rows(p+u,polys,planes,rhs)
        q=D@p+w
        z=(q+observed[:,None]*delta)/(1+observed[:,None])
        z*=np.minimum(1,cap/np.maximum(np.linalg.norm(z,axis=1),1e-30))[:,None]
        u+=p-a;w+=D@p-z
        primal=max(float(np.max(np.abs(p-a))),float(np.max(np.abs(D@p-z))))
        dual=float(np.max(np.abs(a-old_a+D.T@(z-old_z))))
        if max(primal,dual)<=TOL:break
    violation=max(float(np.max(np.einsum('nki,ni->nk',planes,p)-rhs)),
                  float(np.max(np.linalg.norm(D@p,axis=1)-cap)))
    result=dict(iterations=it,primal=primal,dual=dual,violation=violation,
                objective=float(.5*np.sum(observed[:,None]*(D@p-delta)**2)))
    if max(primal,dual)>TOL or violation>2*TOL:return None,result
    return p,result


def evaluate(obs,aud,b,prior,max_iterations=MAX_ITER):
    rows,_,_,dt=tape.observation(obs)
    ids,exact,side,credits,truth,_,_=tape.supervision(obs,aud)
    groups=relative.runs(ids,rows,credits,side,dt)
    lookup={tuple(x['edge']):x['values'] for x in prior['pairs']}
    arms={}
    for mode in MODES:
        fits=[];shift={};polys=[];errors=[];raw_errors=[];count=0
        for g in groups:
            edges=list(zip(g,g[1:]))
            measured=[lookup[e][mode] for e in edges]
            known=np.array([x is not None for x in measured],bool)
            delta=np.array([x['delta'] if x is not None else [0.,0.] for x in measured]).reshape(-1,2)
            limits=np.array([joint.SPEED*(rows[j]['frame_index']-rows[i]['frame_index'])*dt/1000 for i,j in edges])
            p,stats=fit(b[g],[side[i] for i in g],delta,known,limits,max_iterations)
            fits.append(dict(rows=g,measured=int(known.sum()),**stats))
            if p is None:continue
            count+=1
            for i,q in zip(g,p-p[0],strict=True):shift[i]=q
            poly=region.run_region(g,shift,b,side)
            if not len(poly):raise ValueError('fit lacks strict translation region')
            polys.append(poly)
            d=np.array([exact[j]-exact[i] for i,j in edges]).reshape(-1,2)
            errors.extend(np.linalg.norm(np.diff(p,axis=0)-d,axis=1).tolist())
            raw_errors.extend(np.linalg.norm(delta[known]-d[known],axis=1).tolist())
            if np.any(np.linalg.norm(np.diff(p,axis=0),axis=1)>limits+1e-8):
                raise ValueError('physical speed violated')
        a=dict(runs=len(groups),strict=count,fits=fits,measured=sum(x['measured'] for x in fits),
               errors_m=errors,raw_errors_m=raw_errors)
        if count==len(groups):
            a['joint']=region.settle_regions(groups,polys,shift,rows,side,credits,truth,dt)
            a['positions']={str(i):shift[i].tolist() for i in ids}
        arms[mode]=a
    return arms


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    co=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=h for k,h in co.data_bindings().items()):raise ValueError('cohort differs')
    previous=json.loads(Path(f['height_raw']).read_bytes());radius=np.asarray(previous['radius'])
    prior={tuple(c['key']):c for c in previous['cases']}
    motion={tuple(c['key']):c for c in json.loads(Path(f['relative_raw']).read_bytes())['cases']}
    material={tuple(c['key']):c for c in json.loads(Path(f['material_raw']).read_bytes())['cases']}
    expansion=json.loads(Path(f['region_raw']).read_bytes())['expansion']
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    max_iterations=f.get('max_iterations',MAX_ITER)
    retry={}
    if 'retry_raw' in f:
        retry={tuple(c['key']):c['arms'] for c in json.loads(Path(f['retry_raw']).read_bytes())['cases']}
    cv2.setNumThreads(1);cases=[]
    for s in co.scenes:
        if s.key not in prior:continue
        data=co.observations(s);credit=co.audit(s,data);variants,_=v.variants(s,data,credit)
        spec=json.loads(Path(specs[s.key]).read_bytes());rows=v.observation_index(data,s.source.fps)
        obs,aud=[tape.read(Path(p),f['bindings']['files'][p]) for p in f['tapes']['/'.join(s.key)]]
        if obs['rows']!=rows or obs['binding']['observation_binding']!=data['binding']:raise ValueError('tape differs')
        ids,_,_,credits,_,_,_=tape.supervision(obs,aud)
        worker=Path(next(p for p in prior[s.key]['worker_files'] if p.endswith('/result.json'))).parent
        meta=json.loads((worker/'result.json').read_bytes())
        old=Path(next(p for p in material[s.key]['worker_files'] if p.endswith('/result.json')))
        hits=height.read_hits(worker,meta,*variants['visible_exact'],json.loads(old.read_bytes()))
        shape=tuple(data['shape']);cal={r:relative.basis(c,shape) for r,c in spec['cameras'].items()}
        b=region.bounds(data,rows,spec['cameras'])+expansion
        for i in ids:
            r=rows[i];role=r['camera_role'];p,z=hits[role,r['frame_index'],credits[i][0]]
            mask=unpack(data['masks'][i],shape).ravel();keep=mask[p]
            if keep.sum()<10 or keep.sum()<.2*mask.sum():raise ValueError('height support differs')
            b[i]=height.height_support(p[keep],z[keep],shape,cal[role],radius,'height')
        base=region.evaluate(obs,aud,b,motion[s.key])
        if json.loads(json.dumps(base))!=prior[s.key]['arms']['height']:raise ValueError('height replay differs')
        a=evaluate(obs,aud,b,motion[s.key],max_iterations)
        if retry:
            serialized=json.loads(json.dumps(a))
            for mode,old in retry[s.key].items():
                current=serialized[mode]
                if 'joint' in old and current!=old:
                    raise ValueError('completed trajectory replay differs: '+mode)
                if len(old['fits'])!=len(current['fits']):
                    raise ValueError('run count differs')
                for before,after in zip(old['fits'],current['fits'],strict=True):
                    if before.get('iterations',0)<MAX_ITER and before!=after:
                        raise ValueError('converged fit replay differs')
        cases.append(dict(key=s.key,arms=a))
        print(s.key,{m:(x['strict'],x['runs'],x.get('joint',{}).get('actor_interval125')) for m,x in a.items()},flush=True)
    if len(cases)!=2:raise ValueError('scope differs')
    summary={};gates={}
    for mode in MODES:
        xs=[c['arms'][mode] for c in cases]
        errors=[e for x in xs for e in x['errors_m']];raw=[e for x in xs for e in x['raw_errors_m']]
        a={k:sum(x[k] for x in xs) for k in ('runs','strict','measured')}
        a.update(median_error_m=float(np.median(errors)) if errors else None,
                 raw_median_error_m=float(np.median(raw)) if raw else None,
                 p90_error_m=float(np.quantile(errors,.9)) if errors else None,
                 max_iterations=max(x['iterations'] for c in xs for x in c['fits'] if 'iterations' in x))
        gates[mode]=dict(strict=a['strict']==a['runs'],truth=False)
        if all('joint' in x for x in xs):
            for k in ('actor_interval125','midpoint500'):
                a[k]={n:sum(x['joint'][k][n] for x in xs) for n in ('tp','fp','fn')}
            gates[mode]['truth']=a['actor_interval125']==a['midpoint500']==dict(tp=4,fp=0,fn=0)
        summary[mode]=a
    passing=[k for k,g in gates.items() if all(g.values())]
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gates,
        passing=passing,cases=cases,decision='coherent_region_motion_diagnostic_complete'))
    print(json.dumps(dict(summary=summary,passing=passing),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
