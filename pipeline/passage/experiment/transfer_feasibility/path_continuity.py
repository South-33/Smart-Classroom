"""Training-family separability of complete, jointly translated physical paths.

Split only at unmeasured within-run links. A connected measured segment has
one relative shape and a convex translation region. Fit every chronological
candidate path with shared anchors; enumerate disjoint path covers including
nulls. Calibrate clock, velocity error and null reward on the other layout.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    coherent_region_motion as coherent, ground_region_capacity as region,
    joint_episode_association as joint, joint_state_dynamics as dynamics,
)
from pipeline.passage.training.source_binding import sha256_file


MODES=('exact','flow_region_depth','flow_depth')
COST_TOL=1e-6
VARIANCE_FLOOR=1e-6


@dataclass
class Segment:
    rows: list
    polygon: np.ndarray
    end_shift: np.ndarray
    start_velocity: np.ndarray | None
    end_velocity: np.ndarray | None


def split_run(g,lookup):
    result=[[g[0]]]
    for i,j in zip(g,g[1:]):
        if lookup[i,j] is None:result.append([j])
        else:result[-1].append(j)
    return result


def segment(g,b,side,rows,dt,lookup,mode):
    d=np.asarray([lookup[i,j] for i,j in zip(g,g[1:])],np.float64).reshape(-1,2)
    observed=np.vstack((np.zeros((1,2)),np.cumsum(d,axis=0)))
    limits=np.asarray([joint.SPEED*(rows[j]['frame_index']-rows[i]['frame_index'])*dt/1000
                       for i,j in zip(g,g[1:])])
    if mode=='exact':
        p=observed;stats=dict(iterations=0,objective=0.)
    else:
        p,stats=coherent.fit(b[g],[side[i] for i in g],d,np.ones(len(d),bool),limits,24000)
    if p is None:return None,stats
    if np.any(np.linalg.norm(np.diff(p,axis=0),axis=1)>limits+1e-8):
        return None,dict(reason='shape_speed',**stats)
    shift={i:q for i,q in zip(g,p-p[0],strict=True)}
    poly=region.run_region(g,shift,b,side)
    if not len(poly):return None,dict(reason='empty_translation',**stats)
    raw={i:q for i,q in zip(g,observed,strict=True)}
    return Segment(g,poly,shift[g[-1]],dynamics.velocity(g,rows,raw,dt,False),
                   dynamics.velocity(g,rows,raw,dt,True)),stats


def gap(a,b,rows,dt):
    seconds=(rows[b.rows[0]]['frame_index']-rows[a.rows[-1]]['frame_index'])*dt/1000
    if seconds<=0:raise ValueError('nonchronological path')
    vel=[v for v in (a.end_velocity,b.start_velocity) if v is not None]
    return seconds,np.mean(vel,axis=0) if vel else None


def motion_lower_bound(polys,D,target,weights,limits,multiplier):
    """Lagrangian bound for z=D a, with the original physical speed disks."""
    value=sum(float(np.min(p@q)) for p,q in zip(polys,D.T@multiplier,strict=True))
    for d,weight,limit,lam in zip(target,weights,limits,multiplier,strict=True):
        if weight==0:
            value-=limit*np.linalg.norm(lam)
            continue
        z=d+lam/weight
        z*=min(1.,limit/max(np.linalg.norm(z),1e-30))
        value+=.5*weight*np.sum((z-d)**2)-lam@z
    return max(0.,float(value))


def fit_anchors(polys,target,weights,limits):
    """Convex weighted relative least squares with shared translation anchors.

    The forward reachable polygon is an outer approximation to the speed
    disks, so an empty intersection certifies exclusion without iterations.
    Nonconvergence is reported separately, not treated as infeasibility.
    """
    n=len(polys)
    if n==1:return dict(strict=True,motion_cost=0.,motion_lower=0.,iterations=0)
    normals=region.NORMALS
    reachable=polys[0]
    for i,poly in enumerate(polys[1:]):
        support=(reachable@normals.T).max(0)+limits[i]
        reachable=region.region(support,initial=poly)
        if not len(reachable):return dict(strict=False,reason='outer_empty',at=i+1)
    planes=np.broadcast_to(normals,(n,len(normals),2))
    rhs=np.stack([(p@normals.T).max(0) for p in polys])
    p=np.stack([region.center(q) for q in polys]);a=p.copy()
    D=np.diff(np.eye(n),axis=0);inv=np.linalg.inv(np.eye(n)+D.T@D)
    z=D@p;u=np.zeros_like(p);w=np.zeros_like(z)
    # Uniform numerical rescaling preserves the minimizing path.
    scale=max(1.,float(weights.max()))
    weight=weights/scale
    cap=np.maximum(0,limits-coherent.MARGIN)
    for it in range(1,24001):
        p=inv@(a-u+D.T@(z-w));old_a=a;old_z=z
        a=coherent.project_rows(p+u,polys,planes,rhs)
        q=D@p+w;z=(q+weight[:,None]*target)/(1+weight[:,None])
        z*=np.minimum(1,cap/np.maximum(np.linalg.norm(z,axis=1),1e-30))[:,None]
        u+=p-a;w+=D@p-z
        primal=float(max(np.abs(p-a).max(),np.abs(D@p-z).max()))
        dual=float(np.abs(a-old_a+D.T@(z-old_z)).max())
        if max(primal,dual)<=coherent.TOL:break
    violation=float(max(np.max(np.einsum('nki,ni->nk',planes,a)-rhs),
                        np.max(np.linalg.norm(D@a,axis=1)-limits)))
    stats=dict(iterations=it,primal=primal,dual=dual,violation=violation)
    if max(primal,dual)>coherent.TOL or violation>1e-8:
        return dict(strict=False,reason='unresolved',**stats)
    upper=float(.5*np.sum(weights[:,None]*(D@a-target)**2))
    lower=motion_lower_bound(polys,D,target,weights,limits,w*scale)
    if lower>upper+1e-8:raise ValueError('dual lower bound exceeds feasible cost')
    return dict(strict=True,motion_cost=upper,motion_lower=min(lower,upper),**stats)


def fit_path(parts,rows,dt):
    """Transform anchor differences into actual inter-segment displacement."""
    polys=[];offset=np.zeros(2)
    for s in parts:
        polys.append(s.polygon-offset);offset=offset+s.end_shift
    gaps=[gap(a,b,rows,dt) for a,b in zip(parts,parts[1:])]
    target=np.asarray([v*t if v is not None else [0.,0.] for t,v in gaps]).reshape(-1,2)
    weight=np.asarray([1/t**2 if v is not None else 0. for t,v in gaps])
    limits=np.asarray([joint.SPEED*t for t,_ in gaps])
    return dict(**fit_anchors(polys,target,weight,limits),
                gaps=len(gaps),supported=sum(v is not None for _,v in gaps))


def true_paths(groups,rows,credits,dt):
    by=defaultdict(list)
    for i,g in enumerate(groups):by[credits[g[0]][0]].append(i)
    result=[]
    for values in by.values():
        values.sort(key=lambda i:rows[groups[i][0]]['frame_index'])
        current=[]
        for i in values:
            if current:
                elapsed=(rows[groups[i][0]]['frame_index']-rows[groups[current[-1]][-1]]['frame_index'])*dt
                if elapsed<=0:raise ValueError('overlapping true fragments')
                if elapsed>=joint.HORIZON_MS:result.append(tuple(current));current=[]
            current.append(i)
        result.append(tuple(current))
    return tuple(sorted(result))


def path_candidates(groups,rows,dt):
    after={i:[j for j,h in enumerate(groups)
              if 0<(rows[h[0]]['frame_index']-rows[g[-1]]['frame_index'])*dt<joint.HORIZON_MS]
           for i,g in enumerate(groups)}
    def extend(path):
        yield path
        for j in after[path[-1]]:yield from extend(path+(j,))
    for i in range(len(groups)):yield from extend((i,))


def covers(n,paths):
    """Enumerate every disjoint cover; the first unused run removes duplicates."""
    by=defaultdict(list)
    for path in paths:
        mask=sum(1<<i for i in path)
        if mask.bit_count()!=len(path):raise ValueError('repeated run')
        for i in path:by[i].append((path,mask))
    def extend(left):
        if not left:yield ();return
        i=(left&-left).bit_length()-1
        for path,mask in by[i]:
            if mask&left==mask:
                for tail in extend(left^mask):yield tuple(sorted((path,)+tail))
    yield from extend((1<<n)-1)


def scene(e,mode):
    rows=e['rows'];dt=e['dt'];groups=e['groups'];b=np.asarray(e['bounds']);side=e['side']
    lookup={tuple(x['edge']):(np.asarray(x['exact']) if mode=='exact' else
            np.asarray(x[mode]['delta']) if x[mode] is not None else None) for x in e['pairs']}
    parts=[];failures=[];segment_stats=[]
    for g in groups:
        group=[]
        for h in split_run(g,lookup):
            s,stats=segment(h,b,side,rows,dt,lookup,mode)
            segment_stats.append(dict(rows=h,**stats))
            if s is None:failures.append(h)
            else:group.append(s)
        parts.append(group)
    result=dict(key=e['key'],segments=len(segment_stats),segment_stats=segment_stats,
                failed_segments=failures)
    if failures:return result
    exact={int(i):np.asarray(p) for i,p in e['exact'].items()}
    target=true_paths(groups,rows,e['credits'],dt)
    errors=[];clocks=[]
    for p in target:
        ss=[s for i in p for s in parts[i]]
        for a,c in zip(ss,ss[1:]):
            t,v=gap(a,c,rows,dt)
            if v is not None:errors.append(float(np.sum(((exact[c.rows[0]]-exact[a.rows[-1]])/t-v)**2)/2))
        for i,j in zip(p,p[1:]):
            clocks.append((rows[groups[j][0]]['frame_index']-rows[groups[i][-1]]['frame_index'])*dt/1000)
    path_results={};unresolved=0
    for p in path_candidates(groups,rows,dt):
        ss=[s for i in p for s in parts[i]]
        r=fit_path(ss,rows,dt)
        r['clock_seconds']=sum((rows[groups[j][0]]['frame_index']-rows[groups[i][-1]]['frame_index'])*dt/1000
                               for i,j in zip(p,p[1:]))
        path_results[p]=r
        if not r['strict'] and r['reason']=='unresolved':unresolved+=1
    feasible={p:r for p,r in path_results.items() if r['strict']}
    partitions=[]
    for p in covers(len(groups),feasible):
        partitions.append(dict(paths=p,links=len(groups)-len(p),
            motion_cost=sum(feasible[q]['motion_cost'] for q in p),
            motion_lower=sum(feasible[q]['motion_lower'] for q in p),
            clock_seconds=sum(feasible[q]['clock_seconds'] for q in p)))
    result.update(target=target,target_supported=all(p in feasible for p in target),
        velocity_error_samples=errors,clock_samples=clocks,
        paths=[dict(path=p,**r) for p,r in path_results.items()],
        unresolved_paths=unresolved,partitions=partitions)
    return result


def cost(p,cal,lower=False):
    return p['motion_lower' if lower else 'motion_cost']/cal['variance']+p['clock_seconds']/cal['mean_gap']


def interval(result,cal):
    """Exact owner cover must beat all alternative cardinalities and nulls."""
    target=next((p for p in result['partitions'] if p['paths']==result['target']),None)
    if target is None:return dict(valid=False,reason='target_unavailable')
    lower=0.;upper=None;same=None
    base=cost(target,cal);k=target['links']
    for p in result['partitions']:
        if p is target:continue
        d=cost(p,cal,lower=True)-base;links=p['links']-k
        if links==0:same=d if same is None else min(same,d)
        elif links<0:lower=max(lower,(-d+COST_TOL)/(-links))
        else:
            bound=(d-COST_TOL)/links;upper=bound if upper is None else min(upper,bound)
    valid=(same is None or same>COST_TOL) and (upper is None or upper>lower)
    return dict(valid=valid,lower=lower,upper=upper,same_count_margin=same,
                target_cost=base,target_links=k)


def calibration(results):
    if any(r['failed_segments'] or not r['target_supported'] or r['unresolved_paths'] for r in results):
        return dict(valid=False,reason='unresolved_or_missing_training_capacity')
    errors=[x for r in results for x in r['velocity_error_samples']]
    clocks=[x for r in results for x in r['clock_samples']]
    if not errors or not clocks:return dict(valid=False,reason='insufficient_true_gap_support')
    cal=dict(variance=max(VARIANCE_FLOOR,float(np.mean(errors))),mean_gap=float(np.mean(clocks)),
             velocity_samples=len(errors),clock_samples=len(clocks))
    bounds=[interval(r,cal) for r in results]
    if not all(b['valid'] for b in bounds):
        return dict(valid=False,reason='training_partition_overlap',**cal,intervals=bounds)
    lower=max(b['lower'] for b in bounds);uppers=[b['upper'] for b in bounds if b['upper'] is not None]
    upper=min(uppers) if uppers else None
    if upper is not None and upper<=lower:
        return dict(valid=False,reason='training_null_overlap',**cal,intervals=bounds)
    reward=lower+1 if upper is None else (lower+upper)/2
    return dict(valid=True,**cal,intervals=bounds,reward=reward,lower=lower,upper=upper)


def settle(result,cal,e):
    if result['failed_segments'] or result['unresolved_paths'] or not result['partitions']:
        return dict(scored=False,reason='unresolved_or_missing_capacity')
    ranked=sorted((cost(p,cal)-cal['reward']*p['links'],p['paths']) for p in result['partitions'])
    value,paths=ranked[0]
    other=[cost(p,cal,lower=True)-cal['reward']*p['links'] for p in result['partitions'] if p['paths']!=paths]
    margin=min(other)-value if other else None
    groups=[[i for k in p for i in e['groups'][k]] for p in paths]
    events=joint.transitions(groups,e['rows'],e['side'],e['dt'])
    return dict(scored=True,paths=paths,exact_partition=paths==result['target'],
                margin=margin,objective=value,**joint.score(events,e['truth'],e['credits']))


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    acquired=json.loads(Path(f['evidence_raw']).read_bytes())
    if not acquired['gate']:raise ValueError('evidence gate failed')
    evidence=[]
    for c in acquired['cases']:
        p=c['evidence_path']
        if files[p]!=c['evidence_sha256']:raise ValueError('evidence binding differs')
        e=json.loads(Path(p).read_bytes())
        if e['key']!=c['key'] or e['layout_sha256']!=c['layout_sha256']:
            raise ValueError('evidence source differs')
        evidence.append(e)
    layouts=sorted({e['key'][0] for e in evidence})
    if layouts!=['continuation-00','continuation-02'] or len(evidence)!=6:
        raise ValueError('training layout extent differs')
    output=Path(f['result_path']).parent;arms={};summary={}
    for mode in MODES:
        cases=[]
        for e in evidence:
            checkpoint=output/('-'.join(e['key'])+'-'+mode+'.json')
            if checkpoint.exists():
                saved=json.loads(checkpoint.read_bytes())
                if saved['freeze_sha256']!=digest:raise ValueError('checkpoint differs')
                r=saved['result']
                # JSON tuples need canonical reconstruction for exact cover comparison.
                if 'target' in r:
                    r['target']=tuple(tuple(p) for p in r['target'])
                    for p in r['partitions']:p['paths']=tuple(tuple(q) for q in p['paths'])
            else:
                r=scene(e,mode);publish(checkpoint,dict(freeze_sha256=digest,result=r))
            cases.append(r)
            print(mode,e['key'],'segments',r['segments'],'failed',len(r['failed_segments']),
                  'target',r.get('target_supported'),'unresolved',r.get('unresolved_paths'),flush=True)
        folds=[]
        for layout in layouts:
            fitted=calibration([r for r in cases if r['key'][0]==layout])
            evaluated=[]
            if fitted['valid']:
                for r,e in zip(cases,evidence,strict=True):
                    if r['key'][0]!=layout:
                        evaluated.append(dict(key=e['key'],**settle(r,fitted,e)))
            folds.append(dict(calibration_layout=layout,calibration=fitted,evaluated=evaluated))
        scored=[x for fold in folds for x in fold['evaluated'] if x['scored']]
        counts={k:{n:sum(x[k][n] for x in scored) for n in ('tp','fp','fn')}
                for k in ('actor_interval125','midpoint500')}
        gate=(len(scored)==6 and all(x['exact_partition'] and (x['margin'] is None or x['margin']>COST_TOL)
              for x in scored) and all(x==dict(tp=8,fp=0,fn=0) for x in counts.values()))
        summary[mode]=dict(gate=gate,scored=len(scored),scores=counts,
            target_supported=sum(r.get('target_supported',False) for r in cases),
            failed_segments=sum(len(r['failed_segments']) for r in cases),
            unresolved_paths=sum(r.get('unresolved_paths',0) for r in cases),
            feasible_paths=sum(sum(p['strict'] for p in r.get('paths',[])) for r in cases),
            partitions=sum(len(r.get('partitions',[])) for r in cases),
            calibrations=[f['calibration'] for f in folds])
        arms[mode]=dict(cases=cases,folds=folds)
        print(mode,summary[mode],flush=True)
    passing=[m for m,s in summary.items() if s['gate']]
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        summary=summary,arms=arms,passing=passing,
        decision='path_continuity_training_qualified' if 'flow_region_depth' in passing else
                 'path_continuity_training_reject'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
