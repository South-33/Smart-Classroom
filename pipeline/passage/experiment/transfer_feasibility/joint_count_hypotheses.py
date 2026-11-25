"""Enumerate anonymous maximum-cardinality covers of consumed episode graphs.

The uniform cover count is a combinatorial diagnostic, not calibrated
probability. No roots, ownership or truth enter selection.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

from pipeline.passage.experiment.transfer_feasibility import count_bound, spatial_continuation
from pipeline.passage.training.source_binding import sha256_file


def covers(n, edges):
    if n>16 or any(not (0<=i<n and 0<=j<n and i!=j) for i,j in edges):
        raise ValueError('unsupported exact enumeration graph')
    adjacency=[tuple(sorted(j for i,j in edges if i==k)) for k in range(n)]

    @lru_cache(None)
    def capacity(i, used):
        if i==n:
            return 0
        return max([capacity(i+1,used)]+[1+capacity(i+1,used|(1<<j))
                                          for j in adjacency[i] if not used&(1<<j)])

    def visit(i,used,path):
        if i==n:
            yield path
            return
        target=capacity(i,used)
        if capacity(i+1,used)==target:
            yield from visit(i+1,used,path)
        for j in adjacency[i]:
            if not used&(1<<j) and 1+capacity(i+1,used|(1<<j))==target:
                yield from visit(i+1,used|(1<<j),path+((i,j),))

    yield from visit(0,0,())


def directional_counts(cover, groups):
    return tuple(sum(groups[i]['role']!=groups[j]['role'] and groups[j]['role']==role
                     for i,j in cover) for role in ('inside','outside'))


def gap(cover, groups):
    return sum(abs(groups[i]['end']-groups[j]['start']) for i,j in cover)


def choose(groups, eligible):
    # Project out all ownership fields before computing alternatives.
    alternatives=list(covers(len(groups),eligible))
    histogram=Counter(directional_counts(c,groups) for c in alternatives)
    # Uniform over distinct edge sets, NOT dummy permutations or calibrated
    # probabilities. Tie conservatively by fewer transfers, then direction.
    mode=min(histogram,key=lambda k:(-histogram[k],sum(k),k))
    chosen=min((c for c in alternatives if directional_counts(c,groups)==mode),
               key=lambda c:(gap(c,groups),c))
    return alternatives,histogram,mode,chosen


def transfers(cover,groups):
    return sorted((i,j) for i,j in cover if groups[i]['role']!=groups[j]['role'])


def evaluate(case,events):
    groups=[{k:g[k] for k in ('role','start','end')} for g in case['groups']]
    records=[((0 if g['role']=='inside' else 1,g['start'],g['end']),None,None) for g in groups]
    previous=case['selections']['mlp_time_joint']
    eligible=set(map(tuple,previous['eligible']))
    oracle={tuple(e['edge']) for e in case['true_edges']}
    alternatives,histogram,mode,chosen=choose(groups,eligible)
    selected=tuple(map(tuple,previous['selected']))
    if selected not in alternatives or len(selected)!=case['range']['cardinality']:
        raise ValueError('prior cover parity failed')
    if min(gap(c,groups) for c in alternatives)!=gap(selected,groups):
        raise ValueError('prior minimum-gap parity failed')
    baseline=count_bound.score(records,transfers(selected,groups),oracle,events)
    if baseline!=previous['score']:
        raise ValueError('prior settled score parity failed')
    for d,k in (('entry',0),('exit',1)):
        if [min(c[k] for c in histogram),max(c[k] for c in histogram)]!=case['range']['counts'][d]:
            raise ValueError('prior marginal range parity failed')
    truth=tuple(sum(e['direction']==d for e in events) for d in ('entry','exit'))
    if list(truth)!=[case['truth'][d] for d in ('entry','exit')]:
        raise ValueError('truth differs')
    score=count_bound.score(records,transfers(chosen,groups),oracle,events)
    best=max(count_bound.score(records,transfers(c,groups),oracle,events)['tp'] for c in alternatives)
    # Best TP is a deliberately privileged upper bound, not selection.
    exact_truth_scores=[count_bound.score(records,transfers(c,groups),oracle,events)
                        for c in alternatives if directional_counts(c,groups)==truth]
    return dict(covers=len(alternatives),cardinality=len(selected),histogram=[
        dict(counts=k,covers=v) for k,v in sorted(histogram.items())],truth=truth,
        truth_joint_possible=truth in histogram,truth_mass=histogram[truth]/len(alternatives),
        modal_count=mode,mode_tied=sum(v==histogram[mode] for v in histogram.values())>1,
        modal_mass=histogram[mode]/len(alternatives),selected=chosen,baseline=baseline,score=score,
        baseline_counts=directional_counts(selected,groups),oracle_best_tp=best,
        truth_count_best_tp=max((s['tp'] for s in exact_truth_scores),default=None))


def read(path,expected):
    if sha256_file(Path(path))!=expected:
        raise ValueError('source digest differs: '+str(path))
    return json.loads(Path(path).read_bytes())


def run(freeze_path):
    f=json.loads(freeze_path.read_bytes())
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper digest differs')
    for path,digest in f['bindings']['files'].items():
        if sha256_file(Path(path))!=digest:
            raise ValueError('frozen source differs')
    prior=read(f['prior_receipt'],f['bindings']['files'][f['prior_receipt']])
    raw=read(prior['result_path'],prior['result_sha256'])
    if len(raw['cases'])!=26 or len({tuple(c['key']) for c in raw['cases']})!=26:
        raise ValueError('scope differs')
    cases=[dict(key=c['key'],**{k:evaluate(c[k],c['events']) for k in ('candidate','exact_scope')})
           for c in raw['cases']]
    summary={}
    for mode in ('candidate','exact_scope'):
        summary[mode]={}
        for part in ('all','focus','counterflow','negative'):
            cs=[c[mode] for c in cases if part=='all' or
                (part=='focus' and c['key'][1]!='counterflow') or c['key'][1]==part]
            summary[mode][part]=dict(scenes=len(cs),covers=sum(c['covers'] for c in cs),
                ambiguous=sum(len(c['histogram'])>1 for c in cs),
                truth_joint_possible=sum(c['truth_joint_possible'] for c in cs),
                modal_count_exact=sum(c['modal_count']==c['truth'] for c in cs),
                modal_ties=sum(c['mode_tied'] for c in cs),
                baseline_count_exact=sum(c['baseline_counts']==c['truth'] for c in cs),
                oracle_best_tp=sum(c['oracle_best_tp'] for c in cs),
                **{k:{m:sum(c[k][m] for c in cs) for m in ('tp','fp','fn')} for k in ('score','baseline')})
    s=summary['candidate']
    passed=(s['all']['score']['tp']>=36 and s['all']['score']['fp']==0 and s['all']['score']['fn']<=4
            and s['focus']['score']['tp']>=23 and s['counterflow']['score']['tp']>=13)
    payload=dict(freeze_sha256=sha256_file(freeze_path),bindings=f['bindings'],
                 decision='joint_count_gate_passed' if passed else 'joint_count_gate_failed',
                 summary=summary,cases=cases)
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)
