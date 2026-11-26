"""Privileged local continuation capacity on the admitted native-mask cohort.

Build all anonymous temporal candidates before opening audit credit. Oracle
selection is a representation bound, not a trained partition or event decoder.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from pipeline.passage.benchmark.verified_mask_scene import frozen_credit
from pipeline.passage.experiment.transfer_feasibility import motion_source
from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import ConflictRecurrence
from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import (
    audit_paths, continuation_options, local_paths, native_candidates, observation_index, owner_groups,
)
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.experiment.transfer_feasibility.spatial_continuation import assign
from pipeline.passage.training.source_binding import sha256_file


HORIZONS = (125, 300, 4000)


def temporal_graph(rows, dt):
    """Every forward same-role pair <=4s; same-tick rows remain separate."""
    by=defaultdict(list)
    for r in rows:
        by[r['camera_role']].append(r)
    edges={}
    for rr in by.values():
        for i,a in enumerate(rr):
            for b in rr[i+1:]:
                gap=(b['frame_index']-a['frame_index'])*dt
                if gap>HORIZONS[-1]:break
                if gap>0:edges[a['index'],b['index']]=gap
    return edges


def chains(kept, links):
    """Null in/out slots are legal; never force a link or lose a row."""
    after=dict(links);incoming={j for _,j in links}
    if len(after)!=len(links) or len(incoming)!=len(links):
        raise ValueError('directional resource conflict')
    out=[]
    for i in sorted(kept):
        if i in incoming:continue
        g=[i]
        while g[-1] in after:
            g.append(after[g[-1]])
            if len(g)>len(kept):raise ValueError('cycle')
        out.append(g)
    if sorted(i for g in out for i in g)!=sorted(kept):
        raise ValueError('partition coverage differs')
    return out


def owner(credit):
    return credit[0] if credit[1]>=.8 else None


def stitch_candidates(groups, graph):
    """Only intact disjoint-in-time group endpoints, same camera by graph."""
    return {(i,j):graph[g[-1],h[0]] for i,g in enumerate(groups)
            for j,h in enumerate(groups) if i!=j and (g[-1],h[0]) in graph}


def stitch(groups, edges, credits):
    """Best cardinality strict-owner endpoint joins; no split or duplicate removal."""
    pure=[]
    for g in groups:
        names={owner(credits[i]) for i in g}
        pure.append(next(iter(names)) if len(names)==1 and None not in names else None)
    # Same owner only, prefer short gaps when more than one alternative exists.
    valid={(i,j):gap for (i,j),gap in edges.items() if pure[i] is not None and pure[i]==pure[j]}
    links=assign(groups,valid)
    return [[i for g in chain for i in groups[g]] for chain in chains(range(len(groups)),links)],len(links)


def oracle_rows(exact, graph, horizon, rows, retain_null):
    """Choose consecutive unique-owner rows when their anonymous edge exists."""
    kept={i for g in exact for i in g}
    desired=[(i,j) for g in exact for i,j in zip(g,g[1:])]
    links=[(i,j) for i,j in desired if graph.get((i,j),float('inf'))<=horizon]
    partition=chains(kept,links)
    if retain_null:
        partition.extend([[r['index']] for r in rows if r['index'] not in kept])
    return partition,links,desired


def evaluate(groups, rows, credits, truth, dt):
    local=local_paths(groups,rows)
    proposals=native_candidates(local,dt)
    audit=audit_paths(local,proposals,continuation_options(local,proposals,dt),credits,truth,dt)
    owners=audit['owners']
    same=[p for p in proposals if owners[p.source] is not None and owners[p.source]==owners[p.destination]]
    ma=ConflictRecurrence(proposals).max_events
    ms=ConflictRecurrence(same).max_events
    if not ma>=ms>=audit['matched']:raise ValueError('capacity ordering differs')
    mixed=sum(len({owner(credits[i]) for i in g}-{None})>1 for g in groups)
    return dict(paths=len(local),mixed_paths=mixed,rows=sum(len(g) for g in groups),
                proposals=len(proposals),matched=audit['matched'],matched_truth=audit['matched_truth'],
                maximum_all=ma,maximum_same_owner=ms,extra_all=ma-audit['matched'],
                extra_same_owner=ms-audit['matched'],misses=audit['misses'])


def inspect(source,row,prior,f):
    data=motion_source.read(source,row,f['model_sha256'],f['producer_sha256'])
    dt=1000/source.fps;rows=observation_index(data,source.fps)
    groups=prior['arms']['group']['local_resources']
    if sorted(i for g in groups for i in g)!=list(range(len(rows))):
        raise ValueError('frozen group partition differs')
    # All candidate generation is independent of credit, even for a long gap.
    graph=temporal_graph(rows,dt)
    endpoints=stitch_candidates(groups,graph)
    credit=frozen_credit(Path(row['audit_path']),row['audit_sha256'],data,row['observation_sha256'])['credits']
    truth=row['events']
    exact=owner_groups(rows,credit,data)
    exact_set={i for g in exact for i in g}
    discarded=Counter('duplicate' if owner(credit[r['index']]) is not None else 'uncredited'
                      for r in rows if r['index'] not in exact_set)
    arms={'original':evaluate(groups,rows,credit,truth,dt),
          'exact_owner':evaluate(exact,rows,credit,truth,dt)}
    if arms['original']['matched']!=prior['arms']['group']['matched'] or arms['original']['proposals']!=prior['arms']['group']['proposals']:
        raise ValueError('original capacity parity differs')
    stitched,n=stitch(groups,endpoints,credit)
    arms['stitch']=dict(evaluate(stitched,rows,credit,truth,dt),links=n)
    desired=[(i,j) for g in exact for i,j in zip(g,g[1:])]
    # Count actual competing candidate slots, not just eligible targets.
    incoming=defaultdict(list);outgoing=defaultdict(list)
    for (i,j),gap in graph.items():
        outgoing[i].append((j,gap));incoming[j].append((i,gap))
    link_audit={}
    for horizon in HORIZONS:
        g,links,wanted=oracle_rows(exact,graph,horizon,rows,False)
        if wanted!=desired:raise ValueError('oracle edge scope differs')
        name='row_'+str(horizon)
        arms[name]=dict(evaluate(g,rows,credit,truth,dt),links=len(links))
        # Control: preserve duplicate and uncredited resources as separate
        # singleton paths instead of privileged suppression.
        if horizon==HORIZONS[-1]:
            retained,_,_=oracle_rows(exact,graph,horizon,rows,True)
            arms['row_4000_keep_null']=evaluate(retained,rows,credit,truth,dt)
        n=Counter()
        for i,j in desired:
            if graph.get((i,j),float('inf'))>horizon:
                n['missing']+=1;continue
            n['available']+=1
            inc=[k for k,gap in incoming[j] if gap<=horizon]
            out=[k for k,gap in outgoing[i] if gap<=horizon]
            wrong=any(owner(credit[k])!=owner(credit[i]) for k in inc+out)
            n['competing_wrong_or_unknown']+=int(wrong)
        link_audit[str(horizon)]=dict(candidate_edges=sum(g<=horizon for g in graph.values()),**n)
    gaps=Counter(str((rows[j]['frame_index']-rows[i]['frame_index'])*dt) for i,j in desired)
    return dict(key=row['key'],truths=len(truth),discarded=dict(discarded),desired_links=len(desired),
                desired_gap_ms=dict(gaps),stitch_candidates=len(endpoints),arms=arms,link_audit=link_audit)


def summarize(cases):
    result={}
    for scope in ('all','straight','close','negative','counterflow','retreat'):
        selected=[c for c in cases if scope=='all' or
                  (scope=='straight' and c['key'][0].startswith('straight-')) or
                  (scope=='close' and c['key'][0].startswith('straight-') and c['key'][1]=='positive') or
                  (scope in ('negative','counterflow','retreat') and c['key'][1]==scope)]
        s=dict(scenes=len(selected),truths=sum(c['truths'] for c in selected),arms={})
        for arm in cases[0]['arms']:
            s['arms'][arm]={k:sum(c['arms'][arm][k] for c in selected) for k in
                            ('paths','mixed_paths','rows','proposals','matched','maximum_all','maximum_same_owner','extra_all','extra_same_owner')}
        result[scope]=s
    census={}
    for k in ('discarded','desired_gap_ms'):
        n=Counter()
        for c in cases:n.update(c[k])
        census[k]=dict(n)
    census['desired_links']=sum(c['desired_links'] for c in cases)
    census['stitch_candidates']=sum(c['stitch_candidates'] for c in cases)
    census['links']={}
    for h in HORIZONS:
        n=Counter()
        for c in cases:n.update(c['link_audit'][str(h)])
        census['links'][str(h)]=dict(n)
    return result,census


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return bound_json(f[k],f['bindings']['files'][f[k]])
    parent=load('straight_source');observed=load('straight_observation')
    by={tuple(r['key']):r for r in observed['sources']}
    rows=[{**by[tuple(r['key'])],**r} for r in parent['sources']]
    for r in load('historical_source')['corrected_sources']:
        rows.append({**r,'events':r['physical']['rendered_events']})
    sources=motion_source.require_motion_sources(rows)
    prior={tuple(c['key']):c for c in load('prior_result')['cases']}
    if len(rows)!=18 or set(sources)!=set(prior) or any(s.fps!=16 for s in sources.values()):
        raise ValueError('scope differs')
    cases=[]
    for row in rows:
        k=tuple(row['key']);c=inspect(sources[k],row,prior[k],f);cases.append(c)
        print(k,{a:(v['matched'],v['extra_same_owner']) for a,v in c['arms'].items()},flush=True)
    s,census=summarize(cases)
    original=s['all']['arms']['original']
    if (original['matched'],original['maximum_all'],original['maximum_same_owner'])!=(20,43,35):
        raise ValueError('original capacity census differs')
    def gate(arm):
        a=s['all']['arms'][arm]
        return (a['matched']==20 and s['close']['arms'][arm]['matched']==7
                and s['counterflow']['arms'][arm]['matched']==4
                and a['extra_same_owner']<=3 and a['extra_all']<=5
                and s['negative']['arms'][arm]['maximum_all']==0)
    gates={arm:gate(arm) for arm in ('stitch','row_125','row_300','row_4000','row_4000_keep_null','exact_owner')}
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=s,census=census,gate=gates,cases=cases,
                decision='native_continuation_graph_pass' if gates['row_4000'] else 'native_continuation_graph_reject')
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(raw)
    print(json.dumps(dict(summary=s,census=census,gate=gates,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)

