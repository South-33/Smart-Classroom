"""Separate physical-state fragment support from soft motion consistency.

Exact observed root positions and side are privileged measurements. Neither
unobserved trajectory samples nor actor IDs enter path construction or scores.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import joint_episode_association as joint
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.training.source_binding import sha256_file


ARMS=('material_ground','material_motion','state_ground','state_motion','exact_owner')


def short_partition(ids,rows,positions,states,dt):
    """Cross-view same-side state fragments; never bridge the existing 125ms clock."""
    ids=sorted(ids,key=lambda i:(rows[i]['frame_index'],i))
    by_tick=defaultdict(list)
    for k,i in enumerate(ids):by_tick[rows[i]['frame_index']].append(k)
    alternatives={}
    for k,i in enumerate(ids):
        t=rows[i]['frame_index']
        for u in (t+1,t+2):
            gap=(u-t)*dt
            if gap>125:continue
            for l in by_tick[u]:
                j=ids[l]
                if states[i]!=states[j]:continue
                distance=float(np.linalg.norm(positions[j]-positions[i]))
                if distance>joint.SPEED*gap/1000+1e-8:continue
                # The previous ground objective, applied only to short links.
                weight=round(joint.HORIZON_MS-gap-distance*1000/joint.SPEED)
                if weight>0:alternatives[k,l]=dict(weight=weight)
    links,groups,_=joint.select(len(ids),alternatives)
    return [tuple(ids[k] for k in g) for g in groups],[(ids[k],ids[l]) for k,l in links]


def velocity(g,rows,pos,dt,at_end):
    """Observed endpoint-window least-squares velocity, or explicit no support."""
    anchor=rows[g[-1] if at_end else g[0]]['frame_index']
    ids=[i for i in g if abs(rows[i]['frame_index']-anchor)*dt<=joint.SUPPORT_MS]
    t=np.asarray([(rows[i]['frame_index']-anchor)*dt/1000 for i in ids])
    if len(t)<2:return None
    t-=t.mean()
    p=np.stack([pos[i] for i in ids])
    return t@p/(t@t)


def motion_joins(fragments,rows,pos,states,dt):
    """Soft travel-time equivalent of observed velocity prediction residual.

    Average available forward/backward residuals. Missing velocity supplies
    no penalty, and reversal is not vetoed. A nonpositive join can choose null.
    """
    base=joint.joins(fragments,rows,pos,states,dt,'ground')
    start=[velocity(g,rows,pos,dt,False) for g in fragments]
    end=[velocity(g,rows,pos,dt,True) for g in fragments]
    result={};details=[]
    for (i,j),e in base.items():
        delta=pos[fragments[j][0]]-pos[fragments[i][-1]]
        seconds=e['gap_ms']/1000
        errors=[float(np.linalg.norm(delta-q*seconds)) for q in (end[i],start[j]) if q is not None]
        residual=float(np.mean(errors)) if errors else 0.
        penalty=round(1000*residual/joint.SPEED)
        weight=e['weight']-penalty
        d=dict(source=i,destination=j,**e,motion_weight=weight,
               velocity_support=len(errors),residual_m=residual,penalty=penalty)
        details.append(d)
        if weight>0:result[i,j]=dict(e,weight=weight)
    return result,details


def settle(fragments,rows,pos,states,credits,truth,dt,motion):
    if motion:
        alternatives,details=motion_joins(fragments,rows,pos,states,dt)
    else:
        alternatives=joint.joins(fragments,rows,pos,states,dt,'ground');details=[]
    links,partition,weight=joint.select(len(fragments),alternatives)
    groups=[[i for f in g for i in fragments[f]] for g in partition]
    events=joint.transitions(groups,rows,states,dt)
    counts=Counter()
    for i,j in links:
        a,b=fragments[i][-1],fragments[j][0]
        counts['same' if credits[a][0]==credits[b][0] else 'different']+=1
    support=Counter()
    for d in details:support[str(d['velocity_support'])]+=1
    return dict(**joint.score(events,truth,credits),selected_links=links,objective=weight,
                link_counts=dict(counts),candidates=len(alternatives),paths=len(groups),
                velocity_support=dict(support),motion_details=details)


def audit(data,credits,actors,truth,selected,prior,dt):
    rows=v.observation_index(data,1000/dt)
    material,pos,states,census=joint.admitted_fragments(rows,credits,data,actors,selected,dt)
    ids=[i for g in material for i in g]
    state,short_links=short_partition(ids,rows,pos,states,dt)
    if sorted(i for g in state for i in g)!=sorted(ids):raise ValueError('state resource extent differs')
    arms={}
    for name,fragments in [('material',material),('state',state)]:
        for motion in (False,True):
            key=name+('_motion' if motion else '_ground')
            arms[key]=settle(fragments,rows,pos,states,credits,truth,dt,motion)
    baseline=arms['material_ground']
    for k in ('midpoint500','actor_interval125','wrong_owner_crossings','objective','link_counts','paths','events'):
        if baseline[k]!=prior['arms']['ground'][k]:raise ValueError('ground control differs: '+k)
    by=defaultdict(list)
    for i in ids:by[credits[i][0]].append(i)
    exact=[sorted(g,key=lambda i:rows[i]['frame_index']) for g in by.values()]
    arms['exact_owner']=joint.score(joint.transitions(exact,rows,states,dt),truth,credits)
    if arms['exact_owner']!=prior['arms']['exact_owner']:raise ValueError('exact support differs')
    return dict(census=census,state_fragments=len(state),
                state_mixed_fragments=sum(len({credits[i][0] for i in g})>1 for g in state),
                state_wrong_short_links=sum(credits[i][0]!=credits[j][0] for i,j in short_links),
                material_fragments=material,state_resources=state,arms=arms)


def summarize(cases):
    summary={}
    for variant in joint.VARIANTS:
        summary[variant]={}
        for arm in ARMS:
            result={}
            for scope in ('all','negative','positive','counterflow'):
                xs=[c['variants'][variant]['arms'][arm] for c in cases if scope=='all' or c['key'][1]==scope]
                r={k:{m:sum(x[k][m] for x in xs) for m in ('tp','fp','fn')}
                   for k in ('midpoint500','actor_interval125')}
                r['wrong_owner_crossings']=sum(x['wrong_owner_crossings'] for x in xs)
                if arm!='exact_owner':
                    for k in ('link_counts','velocity_support'):
                        n=Counter()
                        for x in xs:n.update(x[k])
                        r[k]=dict(n)
                result[scope]=r
            summary[variant][arm]=result
    return summary


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=val for k,val in cohort.data_bindings().items()):
        raise ValueError('cohort differs')
    by={tuple(c['key']):c for c in json.loads(Path(f['material_raw']).read_bytes())['cases']}
    prior={tuple(c['key']):c for c in json.loads(Path(f['association_raw']).read_bytes())['cases']}
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    scenes=[s for s in cohort.scenes if s.key[0].startswith('continuation-')]
    if len(scenes)!=12 or set(by)!=set(prior) or set(by)!={s.key for s in scenes}:raise ValueError('scope differs')
    cases=[]
    for s in scenes:
        data=cohort.observations(s);credit=cohort.audit(s,data);variants,_=v.variants(s,data,credit)
        actors=json.loads(Path(specs[s.key]).read_bytes())['actors'];values={}
        for a,b in [('credited_original','original'),('visible_exact','visible_exact')]:
            d,cr=variants[b];base=by[s.key]['arms'][b]['material']
            values[a]=audit(d,cr,actors,cohort.truth(s),base['selected_edges'],prior[s.key]['variants'][a],1000/s.source.fps)
        c=dict(key=s.key,frames=len(data['rows']),variants=values);cases.append(c)
        print(s.key,{a:{m:x['actor_interval125'] for m,x in arm['arms'].items()} for a,arm in values.items()},flush=True)
    if sum(c['frames'] for c in cases)!=2072:raise ValueError('clock extent differs')
    summary=summarize(cases);gates={}
    for variant in joint.VARIANTS:
        for arm in ARMS[:-1]:
            r=summary[variant][arm];k=r['all']['actor_interval125'];q=r['all']['midpoint500']
            gates[variant+'_'+arm]=dict(truth=k['tp']==16,midpoint=q['tp']==16,extra=k['fp']<=1 and q['fp']<=1,
                negative=r['negative']['actor_interval125']['fp']==0,
                counterflow=r['counterflow']['actor_interval125']==dict(tp=8,fp=0,fn=0))
    passing=[k for k,g in gates.items() if all(g.values())]
    decision=('joint_state_motion_capacity_qualified' if any(k.startswith('credited_original_') for k in passing)
              else 'exact_visibility_required' if passing else 'joint_state_motion_reject')
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gates,
        passing=passing,decision=decision,cases=cases))
    print(json.dumps(dict(gate=gates,passing=passing,decision=decision),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
