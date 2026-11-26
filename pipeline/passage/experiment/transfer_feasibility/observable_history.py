"""Audit observable full-interval continuation evidence on native mask clocks.

All reachability is built on anonymous rows before credit is opened. Filtering
proposals is a diagnostic counterfactual, never a runtime event veto.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.benchmark.verified_mask_scene import frozen_credit
from pipeline.passage.experiment.transfer_feasibility import motion_source, motion_groups
from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import (
    observation_index, owner_groups, local_paths, native_candidates, continuation_options, audit_paths,
)
from pipeline.passage.experiment.transfer_feasibility.native_continuation_graph import temporal_graph, oracle_rows
from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import ConflictRecurrence
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.source_binding import sha256_file


ARMS=('causal','all_125','reciprocal_125','all_300','reciprocal_300')


def reach(rows, edges):
    """Exact earliest/latest reachable clock ticks, allowing a null link at every row."""
    lo=[r['frame_index'] for r in rows];hi=lo.copy()
    outgoing=defaultdict(list)
    for i,j in edges:
        if i>=j or rows[i]['camera_role']!=rows[j]['camera_role'] or lo[i]>=lo[j]:
            raise ValueError('invalid forward edge')
        outgoing[i].append(j)
    for i in range(len(rows)):
        for j in outgoing[i]:lo[j]=min(lo[j],lo[i])
    for i in reversed(range(len(rows))):
        for j in outgoing[i]:hi[i]=max(hi[i],hi[j])
    return lo,hi


def reciprocal(rows, costs, horizon):
    """Mutual strict best at a particular pair of frame clocks, no forced match.

    A cost of .85 or greater is the existing motion-group null threshold.
    Ties are intentionally ambiguous, not resolved by row order.
    """
    available={(i,j):c for (i,j),(gap,c) in costs.items() if gap<=horizon and c<.85}
    forward=defaultdict(list);backward=defaultdict(list)
    for (i,j),c in available.items():
        forward[i,rows[j]['frame_index']].append((c,j))
        backward[j,rows[i]['frame_index']].append((c,i))
    def unique_best(options,idx):
        ranked=sorted(options)
        return ranked[0][1]==idx and (len(ranked)==1 or ranked[0][0]<ranked[1][0])
    selected={(i,j) for i,j in available
              if unique_best(forward[i,rows[j]['frame_index']],j)
              and unique_best(backward[j,rows[i]['frame_index']],i)}
    return set(available),selected


def anonymous(data,rows,dt):
    groups=motion_groups.motion_groups(data)
    if sorted(i for g in groups for i in g)!=list(range(len(rows))):
        raise ValueError('anonymous partition differs')
    graph=temporal_graph(rows,dt)
    # The fixed single-observation version of existing causal association cost.
    masks=[[unpack(m,tuple(data['shape']))] for m in data['masks']]
    boxes=[[b] for b in data['boxes']]
    times=[r['frame_index']*dt for r in rows]
    costs={(i,j):(gap,motion_groups.cost([(i,0)],j,0,boxes,masks,times))
           for (i,j),gap in graph.items() if gap<=300}
    edges={'causal':{(i,j) for g in groups for i,j in zip(g,g[1:])}}
    for h in (125,300):
        a,b=reciprocal(rows,costs,h)
        edges['all_'+str(h)]=a;edges['reciprocal_'+str(h)]=b
    return groups,graph,{k:reach(rows,v) for k,v in edges.items()}, {k:len(v) for k,v in edges.items()}


def conflict(extent,p,dt):
    lo,hi=extent;i,j=p.anchors
    return hi[i]>round(p.hi_ms/dt) or lo[j]<round(p.lo_ms/dt)


def exact_extent(rows,groups,credits):
    # Credit >=.8, using the exact chosen per-tick history even for duplicate anchors.
    by={(rows[g[0]]['camera_role'],credits[g[0]][0]):(rows[g[0]]['frame_index'],rows[g[-1]]['frame_index']) for g in groups}
    lo=[];hi=[];known=[]
    for r,(a,s) in zip(rows,credits,strict=True):
        k=(r['camera_role'],a);yes=s>=.8 and a is not None and k in by
        l,h=by[k] if yes else (r['frame_index'],r['frame_index'])
        lo.append(l);hi.append(h);known.append(yes)
    return (lo,hi),known


def evaluate(local,proposals,extents,exact,known,credits,truth,dt):
    audit=audit_paths(local,proposals,continuation_options(local,proposals,dt),credits,truth,dt)
    eligible={i for i,p in enumerate(audit['candidates']) if p['eligible']}
    labels=[]
    for i,p in enumerate(proposals):
        a,b=p.anchors
        label='eligible' if i in eligible else 'different_owner' if (
            known[a] and known[b] and credits[a][0]!=credits[b][0]) else 'other'
        labels.append(label)
    expected=[conflict(exact,p,dt) if all(known[a] for a in p.anchors) else None for p in proposals]
    result={}
    for name,extent in {'exact_history':exact,**extents}.items():
        flags=[conflict(extent,p,dt) for p in proposals]
        retained=[p for p,flag in zip(proposals,flags) if not flag]
        a=audit_paths(local,retained,continuation_options(local,retained,dt),credits,truth,dt)
        c=Counter()
        for label,wanted,flag in zip(labels,expected,flags,strict=True):
            c[label]+=1;c[label+'_flag']+=int(flag)
            if wanted is not None:
                c['target_positive' if wanted else 'target_negative']+=1
                c['tp' if wanted and flag else 'fn' if wanted else 'fp' if flag else 'tn']+=1
        result[name]=dict(matched=a['matched'],maximum_all=ConflictRecurrence(retained).max_events,
                          census=dict(c),lost_truth=sorted(set(audit['matched_truth'])-set(a['matched_truth'])))
    base=dict(matched=audit['matched'],maximum_all=ConflictRecurrence(proposals).max_events,proposals=len(proposals))
    details=[dict(direction=p.direction,lo_ms=p.lo_ms,hi_ms=p.hi_ms,anchors=p.anchors,label=l,
                  exact_conflict=w,flags={k:conflict(v,p,dt) for k,v in extents.items()})
             for p,l,w in zip(proposals,labels,expected,strict=True)]
    return dict(base=base,arms=result,proposals=details)


def inspect(source,row,f,prior):
    data=motion_source.read(source,row,f['model_sha256'],f['producer_sha256'])
    dt=1000/source.fps;rows=observation_index(data,source.fps)
    groups,graph,extents,edges=anonymous(data,rows,dt)
    original=local_paths(groups,rows);proposals=native_candidates(original,dt)
    # Only audit from here; no changes to observable extents.
    credits=frozen_credit(Path(row['audit_path']),row['audit_sha256'],data,row['observation_sha256'])['credits']
    exact=owner_groups(rows,credits,data);extent,known=exact_extent(rows,exact,credits)
    short,_,_=oracle_rows(exact,graph,125,rows,False);short=local_paths(short,rows)
    arms={'original':evaluate(original,proposals,extents,extent,known,credits,row['events'],dt),
          'short_oracle':evaluate(short,native_candidates(short,dt),extents,extent,known,credits,row['events'],dt)}
    for arm,k in [('original','original'),('short_oracle','row_125')]:
        if any(arms[arm]['base'][m]!=prior[k][m] for m in ('matched','maximum_all','proposals')):
            raise ValueError('prior capacity parity differs')
    return dict(key=row['key'],truths=len(row['events']),edges=edges,partitions=arms)


def summarize(cases):
    out={}
    for scope in ('all','dense','historical','negative','dense_negative','close','counterflow'):
        selected=[c for c in cases if scope=='all' or
                  (scope=='dense' and c['key'][0].startswith('continuation-')) or
                  (scope=='historical' and not c['key'][0].startswith('continuation-')) or
                  (scope=='negative' and c['key'][1]=='negative') or
                  (scope=='dense_negative' and c['key'][0].startswith('continuation-') and c['key'][1]=='negative') or
                  (scope=='close' and c['key'][1]=='positive' and not c['key'][0].startswith('train-')) or
                  (scope=='counterflow' and c['key'][1]=='counterflow')]
        s=dict(scenes=len(selected),truths=sum(c['truths'] for c in selected),partitions={})
        for part in ('original','short_oracle'):
            pp=[c['partitions'][part] for c in selected]
            base={k:sum(p['base'][k] for p in pp) for k in ('matched','maximum_all','proposals')}
            arms={}
            for name in ('exact_history',*ARMS):
                n=Counter()
                for p in pp:n.update(p['arms'][name]['census'])
                arms[name]=dict(matched=sum(p['arms'][name]['matched'] for p in pp),
                                maximum_all=sum(p['arms'][name]['maximum_all'] for p in pp),census=dict(n))
            s['partitions'][part]=dict(base=base,arms=arms)
        out[scope]=s
    return out


def gate(summary,name):
    def row(scope,part):return summary[scope]['partitions'][part]
    def retain(scope,part):
        x=row(scope,part);return x['arms'][name]['matched']==x['base']['matched']
    neg=row('dense_negative','short_oracle')['arms'][name]
    actual=row('dense_negative','original')
    c=row('all','short_oracle')['arms'][name]['census']
    return dict(short_retention=all(retain(s,'short_oracle') for s in ('all','close','counterflow')),
                original_retention=all(retain(s,'original') for s in ('all','close','counterflow')),
                short_negative=neg['maximum_all']==0,
                original_negative=actual['arms'][name]['maximum_all']<=actual['base']['maximum_all']//2,
                conflict_recall=c.get('tp',0)>=28,
                eligible_flags=c.get('eligible_flag',0)==0)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return bound_json(f[k],f['bindings']['files'][f[k]])
    parent=load('straight_source');obs=load('straight_observation')
    by={tuple(r['key']):r for r in obs['sources']}
    rows=[{**by[tuple(r['key'])],**r} for r in parent['sources']]
    rows += [{**r,'events':r['physical']['rendered_events']} for r in load('historical_source')['corrected_sources']]
    dense=load('dense_source');rows+=dense['sources']
    sources=motion_source.require_motion_sources(rows)
    prior={tuple(c['key']):c['arms'] for c in load('prior_graph')['cases']}
    prior.update({tuple(c['key']):c['arms'] for c in load('dense_graph')['sources']})
    if len(sources)!=30 or set(sources)!=set(prior) or any(s.fps!=16 for s in sources.values()):
        raise ValueError('scope differs')
    cases=[]
    for r in rows:
        k=tuple(r['key']);c=inspect(sources[k],r,f,prior[k]);cases.append(c)
        print(k,{p:{n:(a['matched'],a['maximum_all']) for n,a in x['arms'].items()} for p,x in c['partitions'].items()},flush=True)
    summary=summarize(cases)
    oracle=summary['all']['partitions']['short_oracle']['arms']['exact_history']
    if (oracle['matched'],oracle['census'].get('eligible_flag'),oracle['census'].get('tp'))!=(35,0,35):
        raise ValueError('privileged conflict parity differs')
    gates={name:gate(summary,name) for name in ARMS}
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gates,cases=cases,
                decision='observable_history_pass' if any(all(g.values()) for g in gates.values()) else 'observable_history_reject')
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(raw)
    print(json.dumps(dict(summary=summary['all'],dense_negative=summary['dense_negative'],gate=gates,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)

