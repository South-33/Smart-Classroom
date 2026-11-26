"""Separate measured segment shape from endpoint velocity and its support.

All arms use the same region-flow missing-link partition. Whole-run velocity
fits share a slope but not an intercept across observed components; missing
links supply neither a displacement nor a synthetic observation.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    joint_episode_association as joint, joint_state_dynamics as dynamics,
    path_continuity as pc,
)
from pipeline.passage.training.source_binding import sha256_file


ARMS=('local','exact_local_velocity','exact_shape_local_velocity',
      'exact_run_velocity','masked_run_velocity','legal_run_velocity',
      'legal_exact_run_velocity')


def masked_velocity(g,lookup,rows,dt,anchor,at_end,legal_only):
    """Least-squares common velocity, with an independent origin per component.

    Use the original one-sided endpoint support clock. Missing or rejected
    displacement links split components rather than erasing adjacent support.
    """
    tick=rows[anchor]['frame_index']
    window=[i for i in g if 0<=(tick-rows[i]['frame_index'] if at_end else
                    rows[i]['frame_index']-tick)*dt<=joint.SUPPORT_MS]
    if len(window)<2:return None
    times=[0.];points=[np.zeros(2)];numerator=np.zeros(2);denominator=0.
    def accumulate():
        t=np.asarray(times);t-=t.mean()
        return t@np.asarray(points),float(t@t)
    for i,j in zip(window,window[1:]):
        seconds=(rows[j]['frame_index']-rows[i]['frame_index'])*dt/1000
        d=lookup[i,j]
        if d is None or (legal_only and np.linalg.norm(d)>joint.SPEED*seconds+1e-8):
            num,den=accumulate();numerator+=num;denominator+=den
            times=[0.];points=[np.zeros(2)]
        else:
            times.append(times[-1]+seconds);points.append(points[-1]+d)
    num,den=accumulate();numerator+=num;denominator+=den
    return numerator/denominator if denominator>0 else None


def prepare(e):
    rows=e['rows'];dt=e['dt'];b=np.asarray(e['bounds']);side=e['side']
    exact={int(i):np.asarray(p) for i,p in e['exact'].items()}
    flow={tuple(x['edge']):(np.asarray(x['flow_region_depth']['delta'])
           if x['flow_region_depth'] is not None else None) for x in e['pairs']}
    exact_delta={tuple(x['edge']):np.asarray(x['exact']) for x in e['pairs']}
    # Preserve both measurement admission and the original physical bound.
    legal_exact={edge:(exact_delta[edge] if d is not None and np.linalg.norm(d)<=
        joint.SPEED*(rows[edge[1]]['frame_index']-rows[edge[0]]['frame_index'])*dt/1000+1e-8
        else None) for edge,d in flow.items()}
    parts={m:[] for m in ARMS};stats={m:[] for m in ARMS};failures={m:[] for m in ARMS}
    for g in e['groups']:
        by={m:[] for m in ARMS}
        for h in pc.split_run(g,flow):
            measured,ms=pc.segment(h,b,side,rows,dt,flow,'flow_region_depth')
            privileged,ps=pc.segment(h,b,side,rows,dt,exact_delta,'exact')
            for m in ARMS:
                shape,info=(privileged,ps) if m=='exact_shape_local_velocity' else (measured,ms)
                stats[m].append(dict(rows=h,**info))
                if shape is None or (m=='exact_shape_local_velocity' and measured is None):
                    failures[m].append(h);continue
                if m=='local':s=shape
                elif m=='exact_shape_local_velocity':
                    s=replace(shape,start_velocity=measured.start_velocity,end_velocity=measured.end_velocity)
                elif m=='exact_local_velocity':
                    s=replace(shape,start_velocity=dynamics.velocity(h,rows,exact,dt,False),
                        end_velocity=dynamics.velocity(h,rows,exact,dt,True))
                else:
                    lookup={'exact_run_velocity':exact_delta,'masked_run_velocity':flow,
                            'legal_run_velocity':flow,'legal_exact_run_velocity':legal_exact}[m]
                    legal=m=='legal_run_velocity'
                    s=replace(shape,start_velocity=masked_velocity(g,lookup,rows,dt,h[0],False,legal),
                        end_velocity=masked_velocity(g,lookup,rows,dt,h[-1],True,legal))
                by[m].append(s)
        for m in ARMS:parts[m].append(by[m])
    over_speed=sum(d is not None and np.linalg.norm(d)>joint.SPEED*
        (rows[j]['frame_index']-rows[i]['frame_index'])*dt/1000+1e-8 for (i,j),d in flow.items())
    return parts,stats,failures,int(over_speed)


def evaluate(e,parts,stats,failures):
    rows=e['rows'];dt=e['dt'];groups=e['groups'];exact={int(i):np.asarray(p) for i,p in e['exact'].items()}
    result=dict(key=e['key'],segments=len(stats),segment_stats=stats,failed_segments=failures)
    if failures:return result
    target=pc.true_paths(groups,rows,e['credits'],dt)
    errors=[];clocks=[]
    for p in target:
        ss=[s for i in p for s in parts[i]]
        for a,c in zip(ss,ss[1:]):
            t,v=pc.gap(a,c,rows,dt)
            if v is not None:errors.append(float(np.sum(((exact[c.rows[0]]-exact[a.rows[-1]])/t-v)**2)/2))
        for i,j in zip(p,p[1:]):
            clocks.append((rows[groups[j][0]]['frame_index']-rows[groups[i][-1]]['frame_index'])*dt/1000)
    path_results={};unresolved=0
    for p in pc.path_candidates(groups,rows,dt):
        r=pc.fit_path([s for i in p for s in parts[i]],rows,dt)
        r['clock_seconds']=sum((rows[groups[j][0]]['frame_index']-rows[groups[i][-1]]['frame_index'])*dt/1000
                               for i,j in zip(p,p[1:]))
        path_results[p]=r
        if not r['strict'] and r['reason']=='unresolved':unresolved+=1
    feasible={p:r for p,r in path_results.items() if r['strict']}
    partitions=[dict(paths=p,links=len(groups)-len(p),
        motion_cost=sum(feasible[q]['motion_cost'] for q in p),
        motion_lower=sum(feasible[q]['motion_lower'] for q in p),
        clock_seconds=sum(feasible[q]['clock_seconds'] for q in p))
        for p in pc.covers(len(groups),feasible)]
    result.update(target=target,target_supported=all(p in feasible for p in target),
        velocity_error_samples=errors,clock_samples=clocks,
        paths=[dict(path=p,**r) for p,r in path_results.items()],
        unresolved_paths=unresolved,partitions=partitions)
    return result


def canonicalize(r):
    if 'target' in r:
        r['target']=tuple(tuple(p) for p in r['target'])
        for p in r['partitions']:p['paths']=tuple(tuple(q) for q in p['paths'])
    return r


def summarize(cases,evidence):
    folds=[]
    for layout in sorted({e['key'][0] for e in evidence}):
        cal=pc.calibration([r for r in cases if r['key'][0]==layout])
        evaluated=[]
        if cal['valid']:
            for r,e in zip(cases,evidence,strict=True):
                if r['key'][0]!=layout:evaluated.append(dict(key=e['key'],**pc.settle(r,cal,e)))
        folds.append(dict(calibration_layout=layout,calibration=cal,evaluated=evaluated))
    scored=[x for fold in folds for x in fold['evaluated'] if x['scored']]
    counts={k:{n:sum(x[k][n] for x in scored) for n in ('tp','fp','fn')}
            for k in ('actor_interval125','midpoint500')}
    gate=(len(scored)==6 and all(x['exact_partition'] and (x['margin'] is None or x['margin']>pc.COST_TOL)
          for x in scored) and all(x==dict(tp=8,fp=0,fn=0) for x in counts.values()))
    return dict(gate=gate,scored=len(scored),scores=counts,
        target_supported=sum(r.get('target_supported',False) for r in cases),
        failed_segments=sum(len(r['failed_segments']) for r in cases),
        unresolved_paths=sum(r.get('unresolved_paths',0) for r in cases),
        exact_partitions=sum(x['exact_partition'] for x in scored),folds=folds)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    acquired=json.loads(Path(f['evidence_raw']).read_bytes())
    prior=json.loads(Path(f['prior_raw']).read_bytes())
    baseline={tuple(c['key']):c for c in prior['arms']['flow_region_depth']['cases']}
    if not acquired['gate']:raise ValueError('evidence gate failed')
    evidence=[]
    for c in acquired['cases']:
        p=c['evidence_path']
        if files[p]!=c['evidence_sha256']:raise ValueError('evidence binding differs')
        e=json.loads(Path(p).read_bytes())
        if e['key']!=c['key'] or e['layout_sha256']!=c['layout_sha256']:raise ValueError('evidence source differs')
        evidence.append(e)
    if {e['key'][0] for e in evidence}!={'continuation-00','continuation-02'} or len(evidence)!=6:
        raise ValueError('training layout extent differs')
    out=Path(f['result_path']).parent;arms={m:[] for m in ARMS};speed={}
    for e in evidence:
        key=tuple(e['key']);checkpoint=out/('-'.join(key)+'.json')
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_bytes())
            if saved['freeze_sha256']!=digest:raise ValueError('checkpoint differs')
            results=saved['results'];over=saved['over_speed']
        else:
            parts,stats,failures,over=prepare(e)
            results={m:evaluate(e,parts[m],stats[m],failures[m]) for m in ARMS}
            publish(checkpoint,dict(freeze_sha256=digest,results=results,over_speed=over))
        if json.loads(json.dumps(results['local']))!=baseline[key]:raise ValueError('local control replay differs')
        speed['/'.join(key)]=over
        for m in ARMS:arms[m].append(canonicalize(results[m]))
        print(key,'over_speed',over,{m:(r.get('target_supported'),r.get('unresolved_paths'))
            for m,r in results.items()},flush=True)
    summary={m:summarize(c,evidence) for m,c in arms.items()}
    if summary['local']['folds']!=prior['arms']['flow_region_depth']['folds']:
        # Normalize JSON tuple representation before comparing.
        if json.loads(json.dumps(summary['local']['folds']))!=prior['arms']['flow_region_depth']['folds']:
            raise ValueError('local settlement replay differs')
    passing=[m for m,x in summary.items() if x['gate']]
    for m,s in summary.items():
        print(m,'gate',s['gate'],'scored',s['scored'],'exact',s['exact_partitions'],
              'scores',s['scores'],flush=True)
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        summary=summary,over_speed=speed,arms=arms,passing=passing,
        decision='velocity_support_training_qualified' if 'legal_run_velocity' in passing or
            'masked_run_velocity' in passing else 'velocity_support_training_reject'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
