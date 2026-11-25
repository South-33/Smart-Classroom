"""Audit transfer clearance after, rather than before, same-role continuation.

Exact small-graph search. Local masks and presence grouping are frozen.
No actor credit, exact roots, or truth are used to choose the path cover.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.passage.experiment.transfer_feasibility import (
    anonymous_capacity, count_bound, joint_count_hypotheses, ordered_overlap,
)
from pipeline.passage.training.source_binding import sha256_file


def chains(n, selected):
    after=dict(selected)
    incoming={j for _,j in selected}
    if len(after)!=len(selected) or len(incoming)!=len(selected):
        raise ValueError('directional slot conflict')
    result=[]
    for i in range(n):
        if i in incoming:
            continue
        path=[i]
        while path[-1] in after:
            path.append(after[path[-1]])
            if len(path)>n:
                raise ValueError('cycle')
        result.append(path)
    if sorted(i for path in result for i in path)!=list(range(n)):
        raise ValueError('path coverage differs')
    return result


def chain_valid(groups, selected):
    """A role run needs its outer endpoint clear on each incident transfer."""
    for path in chains(len(groups),selected):
        runs=[]
        for i in path:
            if not runs or groups[runs[-1][-1]]['role']!=groups[i]['role']:
                runs.append([])
            runs[-1].append(i)
        for source,dest in zip(runs,runs[1:]):
            if not groups[source[0]]['start_clear'] or not groups[dest[-1]]['end_clear']:
                return False
    return True


def all_covers(n, edges):
    if n>16 or any(not (0<=i<j<n) for i,j in edges):
        raise ValueError('unsupported graph')
    adjacency=[sorted(j for i,j in edges if i==k) for k in range(n)]
    def visit(i,used,path):
        if i==n:
            yield path
            return
        yield from visit(i+1,used,path)
        for j in adjacency[i]:
            if j not in used:
                yield from visit(i+1,used|{j},path+((i,j),))
    yield from visit(0,set(),())


def choose(groups, edges):
    valid=[c for c in all_covers(len(groups),edges) if chain_valid(groups,c)]
    cap=max(map(len,valid))
    maximal=[c for c in valid if len(c)==cap]
    chosen=min(maximal,key=lambda c:(joint_count_hypotheses.gap(c,groups),c))
    return valid,maximal,chosen


def evaluate(case,obs,events):
    # Extract anonymous endpoint evidence only. Ownership is audit-only below.
    groups=[]
    for g in case['groups']:
        ids=g['indices']
        first,last=obs[ids[0]],obs[ids[-1]]
        if first['role']!=g['role'] or last['role']!=g['role'] or first['tick']!=g['start'] or last['tick']!=g['end']:
            raise ValueError('endpoint binding differs')
        groups.append(dict(role=g['role'],start=g['start'],end=g['end'],
                           start_clear=first['logit']>=0,end_clear=last['logit']>=0))
    records=[((0 if g['role']=='inside' else 1,g['start'],g['end']),None,None) for g in groups]
    cross=set(ordered_overlap.edges(records))
    same={(i,j) for i,a in enumerate(groups) for j,b in enumerate(groups)
          if a['role']==b['role'] and 0<b['start']-a['end']<=anonymous_capacity.HORIZON}
    old=cross & {(i,j) for i,a in enumerate(groups) for j,b in enumerate(groups)
                 if a['start_clear'] and b['end_clear']}
    baseline=case['selections']['mlp_time_joint']
    if old|same!=set(map(tuple,baseline['eligible'])):
        raise ValueError('prior graph differs')
    previous=tuple(map(tuple,baseline['selected']))
    if previous not in list(joint_count_hypotheses.covers(len(groups),old|same)):
        raise ValueError('prior cardinality differs')
    oracle={tuple(e['edge']) for e in case['true_edges']}
    def score(c):
        return count_bound.score(records,sorted(set(c)&cross),oracle,events)
    if score(previous)!=baseline['score']:
        raise ValueError('prior score differs')
    valid,maximal,chosen=choose(groups,cross|same)
    truth=tuple(sum(e['direction']==d for e in events) for d in ('entry','exit'))
    def counts(c):
        return joint_count_hypotheses.directional_counts(c,groups)
    # The best cover score is privileged capacity only.
    truth_covers=[c for c in maximal if counts(c)==truth]
    return dict(groups=groups,raw_cross_edges=sorted(cross),same_edges=sorted(same),
                added_cross_edges=sorted(cross-old),previous_cardinality=len(previous),
                previous_chain_valid=chain_valid(groups,previous),
                previous=previous,baseline=baseline['score'],chosen=chosen,score=score(chosen),
                chosen_chains=chains(len(groups),chosen),valid_covers=len(valid),
                cardinality=len(chosen),maximal_covers=len(maximal),
                truth_possible_any=any(counts(c)==truth for c in valid),
                truth_possible_max=bool(truth_covers),
                oracle_best_tp_any=max(score(c)['tp'] for c in valid),
                oracle_best_tp_max=max(score(c)['tp'] for c in maximal),
                correct_truth_covers=[c for c in truth_covers if score(c)['tp']==len(events)])


def read(path,expected):
    if sha256_file(Path(path))!=expected:
        raise ValueError('bound evidence differs: '+str(path))
    return json.loads(Path(path).read_bytes())


def run(freeze):
    f=json.loads(freeze.read_bytes()); files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper binding differs')
    for path,digest in files.items():
        if sha256_file(Path(path))!=digest:
            raise ValueError('bound input differs: '+path)
    prior=read(f['prior_receipt'],files[f['prior_receipt']])
    settlement=read(prior['result_path'],prior['result_sha256'])
    anonymous=read(f['anonymous'],files[f['anonymous']])
    observations={tuple(c['binding']['key']):c['observations'] for c in anonymous['cases']}
    if len(settlement['cases'])!=26 or len({tuple(c['key']) for c in settlement['cases']})!=26:
        raise ValueError('prior scope differs')
    cases=[dict(key=c['key'],**{mode:evaluate(c[mode],observations[tuple(c['key'])],c['events'])
                               for mode in ('candidate','exact_scope')}) for c in settlement['cases']]
    summary={}
    for mode in ('candidate','exact_scope'):
        summary[mode]={}
        for part in ('all','focus','counterflow','negative'):
            cs=[c[mode] for c in cases if part=='all' or
                (part=='focus' and c['key'][1]!='counterflow') or c['key'][1]==part]
            summary[mode][part]=dict(scenes=len(cs),valid_covers=sum(c['valid_covers'] for c in cs),
                maximal_covers=sum(c['maximal_covers'] for c in cs),
                truth_possible_any=sum(c['truth_possible_any'] for c in cs),
                truth_possible_max=sum(c['truth_possible_max'] for c in cs),
                oracle_best_tp_any=sum(c['oracle_best_tp_any'] for c in cs),
                oracle_best_tp_max=sum(c['oracle_best_tp_max'] for c in cs),
                old_chain_invalid=sum(not c['previous_chain_valid'] for c in cs),
                **{k:{v:sum(c[k][v] for c in cs) for v in ('tp','fp','fn')} for k in ('baseline','score')})
    s=summary['candidate']
    passed=(s['all']['score']['tp']>=36 and s['all']['score']['fp']==0 and s['all']['score']['fn']<=4
            and s['focus']['score']['tp']>=23 and s['counterflow']['score']['tp']>=13)
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(freeze_sha256=sha256_file(freeze),bindings=f['bindings'],
                 decision='chain_clearance_gate_passed' if passed else 'chain_clearance_gate_failed',
                 summary=summary,cases=cases)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)
