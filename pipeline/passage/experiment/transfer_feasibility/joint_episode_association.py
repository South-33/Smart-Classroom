"""Privileged state measurement bound for joint anonymous episode association.

Keep the existing material-selected local paths; split on physical side,
then compete same-side, crossing, and null joins in one weighted path cover.
Synthetic credit admits rows and supplies the privileged measurements only.
No owner or event label enters the join construction or weighted assignment.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import networkx as nx
import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.joint_diverse_curriculum.compact_control import match
from pipeline.passage.experiment.transfer_feasibility import visible_geometry as v
from pipeline.passage.experiment.transfer_feasibility.native_continuation_graph import chains
from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import owner_groups
from pipeline.passage.experiment.transfer_feasibility.physical_episode_capacity import local_episodes
from pipeline.passage.experiment.transfer_feasibility.observed_transition_intervals import compare
from pipeline.passage.training.source_binding import sha256_file


MODES=('clock','longitudinal','ground')
VARIANTS=('credited_original','visible_exact')
HORIZON_MS=4000.
SUPPORT_MS=1500.
SPEED=2.


def state_measurements(rows,credits,actors,kept):
    """Only observed rows; no hidden sample, future path or actor geometry."""
    samples={a['actor_id']:a['trajectory']['samples'] for a in actors}
    positions={}
    states=[None]*len(rows)
    for i in kept:
        a=v.owner(credits[i])
        s=samples[a][rows[i]['frame_index']]
        if not s['actor_present']:raise ValueError('absent observed actor')
        p=np.asarray(s['position_m'][:2],np.float64)
        positions[i]=p
        states[i]='inside' if p[1]>0 else 'outside'
    return positions,states


def admitted_fragments(rows,credits,data,actors,selected,dt):
    # A privileged admission control: unknown and same-camera duplicate rows
    # are not usable for exact side measurements. Do not invent bridges over
    # removed unknown rows. Collapse coincident cross-view root observations
    # by identical measured coordinates, not by an actor join decision.
    canonical={i for g in owner_groups(rows,credits,data) for i in g}
    pos,states=state_measurements(rows,credits,actors,canonical)
    seen={};duplicates=[]
    for i in sorted(canonical):
        key=(rows[i]['frame_index'],*pos[i])
        if key in seen:
            j=seen[key]
            if rows[i]['camera_role']==rows[j]['camera_role']:
                raise ValueError('coincident same-camera root ambiguity')
            if credits[i][0]!=credits[j][0]:
                raise ValueError('distinct roots coincide at measurement precision')
            duplicates.append(i)
        else:seen[key]=i
    kept=canonical-set(duplicates)
    edges=[tuple(e) for e in selected if all(i in kept for i in e)]
    groups=chains(kept,edges)
    # LocalPath construction expects a complete index space, so keep the
    # original resource IDs while splitting only the admitted subpartition.
    compact=sorted(kept);new={i:j for j,i in enumerate(compact)}
    rr=[dict(rows[i],index=j) for j,i in enumerate(compact)]
    ss=[states[i] for i in compact]
    local=local_episodes([[new[i] for i in g] for g in groups],ss,rr)
    fragments=[tuple(compact[i] for i in p.resources) for p in local]
    if sorted(i for g in fragments for i in g)!=compact:raise ValueError('fragment coverage differs')
    # Audit (not construction): original material paths may be mixed.
    mixed=sum(len({credits[i][0] for i in g})>1 for g in fragments)
    return fragments,pos,states,dict(rows=len(rows),admitted=len(kept),
        excluded=len(rows)-len(canonical),duplicate_views=len(duplicates),mixed_fragments=mixed,
        fragments=len(fragments))


def joins(fragments,rows,positions,states,dt,mode):
    """Finite chronological alternatives, including same-side continuations.

    Root-coordinate arms additionally require the existing 2 m/s bound
    across all sampled pairs in the two 1.5 s endpoint windows. A positive
    link earns the common four-second budget minus elapsed and travel time.
    """
    if mode not in MODES:raise ValueError('unknown measurement')
    tick=lambda i:rows[i]['frame_index']
    windows=[]
    for g in fragments:
        if not g or [tick(i) for i in g]!=sorted({tick(i) for i in g}):
            raise ValueError('invalid fragment clock')
        if len({states[i] for i in g})!=1:raise ValueError('mixed physical side')
        windows.append(([i for i in g if (tick(i)-tick(g[0]))*dt<=SUPPORT_MS],
                        [i for i in g if (tick(g[-1])-tick(i))*dt<=SUPPORT_MS]))
    result={}
    for i,g in enumerate(fragments):
        for j,h in enumerate(fragments):
            gap=(tick(h[0])-tick(g[-1]))*dt
            if not 0<gap<HORIZON_MS:continue
            distance=0.
            if mode!='clock':
                a,b=windows[i][1],windows[j][0]
                p=np.stack([positions[k] for k in a]);q=np.stack([positions[k] for k in b])
                delta=p[:,None,:]-q[None,:,:]
                d=np.abs(delta[:,:,1]) if mode=='longitudinal' else np.linalg.norm(delta,axis=2)
                elapsed=(np.asarray([tick(k) for k in b])[None,:]-
                         np.asarray([tick(k) for k in a])[:,None])*dt/1000
                if np.any(d>SPEED*elapsed+1e-8):continue
                distance=float(d[-1,0])
            benefit=round(HORIZON_MS-gap-1000*distance/SPEED)
            if benefit>0:result[i,j]=dict(weight=benefit,gap_ms=gap,distance_m=distance,
                crossing=states[g[-1]]!=states[h[0]])
    return result


def select(n,alternatives):
    """Exact weighted directed path cover: distinct in/out slots, null zero.

    Unlike independent event-set settlement, a one-sample intermediate state
    can have both an incoming and outgoing link. Chronological edges prevent
    cycles. This is necessary to represent a genuine observed rapid return.
    """
    graph=nx.Graph()
    for (i,j),e in alternatives.items():
        if not (0<=i<n and 0<=j<n and i!=j and e['weight']>0):
            raise ValueError('invalid positive join')
        graph.add_edge(('out',i),('in',j),weight=e['weight'])
    links=[]
    for a,b in nx.max_weight_matching(graph):
        if a[0]=='in':a,b=b,a
        links.append((a[1],b[1]))
    links=sorted(links)
    partition=chains(range(n),links)
    return links,partition,sum(alternatives[e]['weight'] for e in links)


def transitions(groups,rows,states,dt):
    result=[]
    for g in groups:
        for i,j in zip(g,g[1:]):
            lo=rows[i]['frame_index']*dt;hi=rows[j]['frame_index']*dt
            if hi<=lo:raise ValueError('nonchronological path')
            if states[i]==states[j]:continue
            result.append(dict(direction='entry' if states[j]=='inside' else 'exit',
                lo_ms=lo,hi_ms=hi,timestamp_ms=(lo+hi)/2,anchors=[i,j]))
    return sorted(result,key=lambda e:(e['timestamp_ms'],e['direction'],e['anchors']))


def score(events,truth,credits):
    # Anonymous settled midpoint matching, plus a stricter actor-local
    # interval audit to reveal wrong pairing hidden by the anonymous count.
    n=len(events);tp=sum(match([e['timestamp_ms'] for e in truth if e['direction']==d],
        [e['timestamp_ms'] for e in events if e['direction']==d],-500,500) for d in ('entry','exit'))
    owned=defaultdict(list);wrong=0
    for e in events:
        a,b=[v.owner(credits[i]) for i in e['anchors']]
        if a is None or a!=b:wrong+=1
        else:owned[a].append(e)
    actor_tp=sum(compare([e for e in truth if e['actor_id']==a],ee,125)['tp'] for a,ee in owned.items())
    return dict(midpoint500=dict(tp=tp,fp=n-tp,fn=len(truth)-tp),
                actor_interval125=dict(tp=actor_tp,fp=n-actor_tp,fn=len(truth)-actor_tp),
                wrong_owner_crossings=wrong,events=events)


def audit(data,credits,actors,truth,selected,dt):
    rows=v.observation_index(data,1000/dt)
    fragments,pos,states,census=admitted_fragments(rows,credits,data,actors,selected,dt)
    arms={}
    for mode in MODES:
        alternatives=joins(fragments,rows,pos,states,dt,mode)
        links,partition,weight=select(len(fragments),alternatives)
        groups=[[i for f in g for i in fragments[f]] for g in partition]
        events=transitions(groups,rows,states,dt)
        # Actor IDs only enter scoring, after selection.
        owner_counts=Counter()
        for i,j in links:
            a,b=fragments[i][-1],fragments[j][0]
            owner_counts['same' if credits[a][0]==credits[b][0] else 'different']+=1
        available=Counter()
        for i,j in alternatives:
            a,b=fragments[i][-1],fragments[j][0]
            available['same' if credits[a][0]==credits[b][0] else 'different']+=1
        arms[mode]=dict(**score(events,truth,credits),selected_links=links,
            link_counts=dict(owner_counts),candidate_counts=dict(available),objective=weight,
            crossing_links=sum(alternatives[e]['crossing'] for e in links),paths=len(groups))
    # Exact-owner ordered observation sequence: support ceiling on same rows,
    # independent of fragment geometry and without using crossing truth.
    by=defaultdict(list)
    for i in (i for g in fragments for i in g):by[credits[i][0]].append(i)
    groups=[sorted(g,key=lambda i:rows[i]['frame_index']) for g in by.values()]
    arms['exact_owner']=score(transitions(groups,rows,states,dt),truth,credits)
    return dict(census=census,arms=arms,fragments=fragments)


def summarize(cases):
    result={}
    for variant in VARIANTS:
        result[variant]={}
        for mode in (*MODES,'exact_owner'):
            result[variant][mode]={}
            for scope in ('all','negative','positive','counterflow'):
                a=[c['variants'][variant]['arms'][mode] for c in cases if scope=='all' or c['key'][1]==scope]
                r={k:{m:sum(x[k][m] for x in a) for m in ('tp','fp','fn')}
                   for k in ('midpoint500','actor_interval125')}
                r['wrong_owner_crossings']=sum(x['wrong_owner_crossings'] for x in a)
                if mode!='exact_owner':
                    for k in ('link_counts','candidate_counts'):
                        n=Counter()
                        for x in a:n.update(x[k])
                        r[k]=dict(n)
                result[variant][mode][scope]=r
    return result


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    cohort=v.NativeMaskCohort(Path(f['cohort']),f['bindings']['files'][f['cohort']])
    if any(f['bindings']['files'].get(k)!=val for k,val in cohort.data_bindings().items()):raise ValueError('cohort differs')
    prior=json.loads(Path(f['material_raw']).read_bytes())
    by={tuple(c['key']):c for c in prior['cases']}
    specs={tuple(c['key']):c['spec_path'] for c in json.loads(Path(f['cohort']).read_bytes())['rows']}
    scenes=[s for s in cohort.scenes if s.key[0].startswith('continuation-')]
    if len(scenes)!=12 or set(by)!={s.key for s in scenes}:raise ValueError('scope differs')
    cases=[]
    for s in scenes:
        data=cohort.observations(s);credit=cohort.audit(s,data)
        variants,_=v.variants(s,data,credit)
        actors=json.loads(Path(specs[s.key]).read_bytes())['actors']
        values={}
        for a,b in [('credited_original','original'),('visible_exact','visible_exact')]:
            d,cr=variants[b]
            base=by[s.key]['arms'][b]['material']
            values[a]=audit(d,cr,actors,cohort.truth(s),base['selected_edges'],1000/s.source.fps)
        c=dict(key=s.key,frames=len(data['rows']),variants=values);cases.append(c)
        print(s.key,{a:{m:x['actor_interval125'] for m,x in arm['arms'].items()} for a,arm in values.items()},flush=True)
    if sum(c['frames'] for c in cases)!=2072:raise ValueError('clock extent differs')
    summary=summarize(cases);gates={}
    for a in VARIANTS:
        for m in MODES:
            r=summary[a][m];k=r['all']['actor_interval125'];q=r['all']['midpoint500']
            gates[a+'_'+m]=dict(truth=k['tp']==16,midpoint=q['tp']==16,
                extra=k['fp']<=1 and q['fp']<=1,negative=r['negative']['actor_interval125']['fp']==0,
                counterflow=r['counterflow']['actor_interval125']==dict(tp=8,fp=0,fn=0))
    passed=[k for k,g in gates.items() if all(g.values())]
    decision='joint_episode_measurement_qualified' if any(k.startswith('credited_original_') for k in passed) else (
        'exact_visibility_required' if passed else 'joint_episode_measurement_reject')
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gates,
        passing=passed,decision=decision,cases=cases))
    print(json.dumps(dict(gate=gates,passing=passed,decision=decision),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
