"""Remove privileged settlement inputs from the saved presence-aware groups.

The time-only graph consumes only anonymous roles, ticks and frozen clearance
logits. Exact roots and actor credit are confined to diagnostic controls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from pipeline.passage.experiment.joint_diverse_curriculum.compact_control import match
from pipeline.passage.experiment.transfer_feasibility import (
    anonymous_capacity, count_bound, local_pair_evidence,
    mask_memory_scope, ordered_overlap, spatial_continuation,
)


def episode_graph(groups, observed):
    kept = sorted(i for g in groups for i in g)
    remap = {i:j for j,i in enumerate(kept)}
    rows = [dict(role=observed[i]['role'], source_frame=observed[i]['tick']) for i in kept]
    ids, records, _ = anonymous_capacity.graph(rows, [[remap[i] for i in g] for g in groups])
    return [[kept[i] for i in g] for g in ids], records


def time_graph(ids, records, observed):
    """Same lifetime and clearance rules as spatial joint settlement."""
    cross = {e for e in ordered_overlap.edges(records)
             if observed[ids[e[0]][0]]['logit'] >= 0 and observed[ids[e[1]][-1]]['logit'] >= 0}
    same = {(i,j) for i,(a,_,_) in enumerate(records) for j,(b,_,_) in enumerate(records)
            if a[0]==b[0] and 0<b[1]-a[2]<=anonymous_capacity.HORIZON}
    costs = {e:abs(records[e[1]][0][1]-records[e[0]][0][2]) for e in cross|same}
    return cross, costs


def count_ranges(records, costs, cross):
    """Exact marginal count extrema over all maximum-cardinality covers.

    A separate binary objective for each direction keeps cardinality first.
    Marginal intervals do not imply every joint count combination is feasible.
    """
    cardinality = len(spatial_continuation.assign(records, costs))
    result = {}
    for role, direction in ((0,'entry'),(1,'exit')):
        target = {e for e in cross if records[e[1]][0][0]==role}
        low = spatial_continuation.assign(records,{e:int(e in target) for e in costs})
        high = spatial_continuation.assign(records,{e:int(e not in target) for e in costs})
        if len(low)!=cardinality or len(high)!=cardinality:
            raise ValueError('cardinality objective differs')
        result[direction] = [len(set(low)&target),len(set(high)&target)]
    return dict(cardinality=cardinality,counts=result)


def relaxed_tp(records, edges, events):
    return sum(match([e['timestamp_ms'] for e in events if e['direction']==d],
                     [125*(records[i][0][2]+records[j][0][1])/2 for i,j in edges
                      if records[j][0][0]==role],-500,500)
               for role,d in ((0,'entry'),(1,'exit')))


def evaluate(groups, obs, roots, events):
    # Pass a deliberately restricted observation view to anonymous inference.
    observed = [{k:r[k] for k in ('role','tick','logit')} for r in obs]
    ids, records = episode_graph(groups,observed)
    cross,costs = time_graph(ids,records,observed)
    cross_raw = set(ordered_overlap.edges(records))
    oracle = {(i,j) for i,j in cross_raw if obs[ids[i][-1]]['owner'] is not None
              and obs[ids[i][-1]]['owner']==obs[ids[j][0]]['owner']}
    spatial = spatial_continuation.evaluate(dict(groups=ids,records=records),obs,roots,events)
    # Replay two previous controls, plus the joint time-only diagnostic. No fit.
    selections = {'root_xy_joint':spatial['root_joint'], 'mlp_xy_joint':spatial['mlp_joint']}
    for mode, eligible in (('mlp_time_cross',{e:costs[e] for e in cross}),('mlp_time_joint',costs)):
        selected = spatial_continuation.assign(records,eligible)
        transfers = sorted(set(selected)&cross)
        selections[mode] = dict(eligible=sorted(eligible),selected=selected,transfers=transfers,
                                score=count_bound.score(records,transfers,oracle,events))
    exact_distances = {tuple(r['edge']) for r in spatial['distances']}
    root_cross = {e for e in cross_raw if obs[ids[e[0]][0]]['root_clear'] and obs[ids[e[1]][-1]]['root_clear']}
    stages = {'ordered':cross_raw,'root_clear':root_cross,'root_clear_xy':root_cross&exact_distances,
              'mlp_clear':cross,'mlp_clear_xy':cross&exact_distances}
    coverage = {k:dict(edges=len(v),owned_edges=len(v&oracle),owned_relaxed_tp=relaxed_tp(records,v&oracle,events),
                       relaxed_tp=relaxed_tp(records,v,events)) for k,v in stages.items()}
    truth = {d:sum(e['direction']==d for e in events) for d in ('entry','exit')}
    ranges = count_ranges(records,costs,cross)
    return dict(selections=selections,coverage=coverage,truth=truth,range=ranges,
                counts_forced=all(ranges['counts'][d]==[truth[d],truth[d]] for d in truth),
                truth_in_marginal_range=all(ranges['counts'][d][0]<=truth[d]<=ranges['counts'][d][1] for d in truth),
                groups=[dict(indices=g,role=obs[g[0]]['role'],start=obs[g[0]]['tick'],end=obs[g[-1]]['tick'],
                             owners=sorted({obs[i]['owner'] for i in g if obs[i]['owner'] is not None})) for g in ids],
                true_edges=[dict(edge=e,stages=[k for k,v in stages.items() if e in v]) for e in sorted(oracle)])


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--freeze',type=Path,required=True)
    args=parser.parse_args(); raw=args.freeze.read_bytes(); f=json.loads(raw); bound=local_pair_evidence.bound_bytes
    for path,sha in f['bindings']['files'].items():
        bound(Path(path),sha)

    def load(k):
        return json.loads(bound(Path(f[k]),f['bindings']['files'][f[k]]))

    prior=load('abstention_result'); settlement=load('settlement_result')
    cases={tuple(c['key']):c for c in prior['cases']}; previous={tuple(c['key']):c for c in settlement['cases']}
    plan={(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    old={tuple(c['binding']['key']):c for c in load('anonymous')['cases']}
    if prior['decision']!='presence_gate_passed' or len(cases)!=26 or set(cases)!=set(previous) or not set(cases)<=set(plan):
        raise ValueError('source scope differs')
    rows=[]
    for scene in local_pair_evidence.load_evidence(Path(f['pair_receipt'])):
        key=scene.key
        if key not in cases:
            continue
        c=cases[key]['arms']['presence']; s=previous[key]; obs=old[key]['observations']
        fixed=set(map(tuple,s['fixed'])); selected=set(map(tuple,c['selected'])); scope={tuple(r['edge']) for r in s['rows']}
        if not selected<=scope or fixed&selected:
            raise ValueError('partition scope differs')
        groups=mask_memory_scope.groups_from_edges(scene.retained,fixed|selected)
        spec=json.loads(bound(Path(plan[key]['spec_path']),plan[key]['spec_sha256']))
        roots={a['actor_id']:[v['position_m'][:2] for v in a['trajectory']['samples']] for a in spec['actors']}
        events=plan[key]['events']; result=evaluate(groups,obs,roots,events)
        if result['selections']['root_xy_joint']['score']!=c['score']:
            raise ValueError('privileged baseline replay differs')
        # Exact retained grouping is an audit-only control on the same mask set.
        exact=mask_memory_scope.scoped_exact(scene,fixed,scope)
        control=evaluate(exact,obs,roots,events)
        if control['selections']['root_xy_joint']['score']!=s['scoped_exact']:
            raise ValueError('scoped exact replay differs')
        rows.append(dict(key=key,candidate=result,exact_scope=control,events=events))
    if len(rows)!=26:
        raise ValueError('incomplete replay')
    summary={}
    for part in ('focus','counterflow','all'):
        cs=[c for c in rows if part=='all' or (c['key'][1]=='counterflow')==(part=='counterflow')]
        summary[part]={}
        for arm in ('candidate','exact_scope'):
            values=[c[arm] for c in cs]
            scores={mode:{k:sum(v['selections'][mode]['score'][k] for v in values) for k in ('tp','fp','fn','correct_links','wrong_links')}
                    for mode in values[0]['selections']}
            scores.update(scenes=len(values),counts_forced=sum(v['counts_forced'] for v in values),
                          truth_in_marginal_range=sum(v['truth_in_marginal_range'] for v in values),
                          coverage={stage:{k:sum(v['coverage'][stage][k] for v in values) for k in values[0]['coverage'][stage]}
                                    for stage in values[0]['coverage']})
            summary[part][arm]=scores
    checks={mode:dict(focus=summary['focus']['candidate'][mode]['tp']>=23 and summary['focus']['candidate'][mode]['fp']==0,
                      counterflow=summary['counterflow']['candidate'][mode]['tp']>=13 and summary['counterflow']['candidate'][mode]['fp']==0)
            for mode in ('mlp_time_cross','mlp_time_joint')}
    payload=dict(freeze_sha256=hashlib.sha256(raw).hexdigest(),bindings=f['bindings'],
                 decision='observable_joint_passed' if all(checks['mlp_time_joint'].values()) else 'observable_joint_failed',
                 checks=checks,summary=summary,cases=rows)
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(checks=checks,summary=summary),indent=2))


if __name__=='__main__':
    main()
