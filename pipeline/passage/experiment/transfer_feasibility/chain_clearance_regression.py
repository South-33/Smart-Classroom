"""Broader consumed-family regression of frozen chain clearance.

The existing pair-only partitions are weaker than presence-aware groups.
Compare identical anonymous graph inputs and deterministic tie handling;
credit is used only after the selected covers have been produced.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pipeline.passage.experiment.transfer_feasibility import (
    chain_clearance, count_bound, joint_count_hypotheses, ordered_overlap,
    presence_settlement_audit,
)
from pipeline.passage.training.source_binding import sha256_file


def compare(groups, observed):
    ids, records = presence_settlement_audit.episode_graph(groups, observed)
    nodes = [dict(role=observed[g[0]]['role'], start=observed[g[0]]['tick'],
                  end=observed[g[-1]]['tick'], start_clear=observed[g[0]]['logit']>=0,
                  end_clear=observed[g[-1]]['logit']>=0) for g in ids]
    cross, costs = presence_settlement_audit.time_graph(ids, records, observed)
    raw_cross = set(ordered_overlap.edges(records))
    same = set(costs)-cross
    old_max = list(joint_count_hypotheses.covers(len(nodes), set(costs)))
    old = min(old_max, key=lambda c: (joint_count_hypotheses.gap(c,nodes),c))
    valid, maximal, new = chain_clearance.choose(nodes, raw_cross|same)
    return ids, records, nodes, raw_cross, old, new, maximal, len(valid)


def evaluate(groups, obs, events):
    observed = [{k:r[k] for k in ('role','tick','logit')} for r in obs]
    ids, records, nodes, cross, old, new, maximal, valid_count = compare(groups,observed)
    oracle = {(i,j) for i,j in cross if obs[ids[i][-1]]['owner'] is not None
              and obs[ids[i][-1]]['owner']==obs[ids[j][0]]['owner']}
    def score(cover):
        return count_bound.score(records,sorted(set(cover)&cross),oracle,events)
    truth = tuple(sum(e['direction']==d for e in events) for d in ('entry','exit'))
    return dict(groups=nodes,old_edges=old,new_edges=new,old=score(old),new=score(new),
                valid_covers=valid_count,maximal_covers=len(maximal),
                truth_possible_max=any(joint_count_hypotheses.directional_counts(c,nodes)==truth for c in maximal),
                oracle_best_tp=max(score(c)['tp'] for c in maximal))


def summarize(cases):
    result={}
    for part in ('all','focus','counterflow','negative','positive','retreat'):
        cs=[c for c in cases if part=='all' or
            (part=='focus' and c['key'][1]!='counterflow') or c['key'][1]==part]
        result[part]=dict(scenes=len(cs),truth_possible_max=sum(c['truth_possible_max'] for c in cs),
                          oracle_best_tp=sum(c['oracle_best_tp'] for c in cs),
                          **{arm:{k:sum(c[arm][k] for c in cs) for k in
                                  ('tp','fp','fn','correct_links','wrong_links','count_exact')}
                             for arm in ('old','new')})
    return result


def gate(s):
    return (s['all']['new']['tp']>=s['all']['old']['tp']+3
            and s['all']['new']['fp']<=s['all']['old']['fp']
            and s['counterflow']['new']['tp']>=s['counterflow']['old']['tp']
            and s['counterflow']['new']['fp']<=s['counterflow']['old']['fp']
            and s['negative']['new']['fp']==0)


def run(freeze):
    f=json.loads(freeze.read_bytes())
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper binding differs')
    files=f['bindings']['files']
    for name,digest in files.items():
        if sha256_file(Path(name))!=digest:
            raise ValueError('bound input differs: '+name)
    def load(name):
        return chain_clearance.read(f[name],files[f[name]])
    pair=load('pairs')
    anon=load('anonymous')
    plan=load('plan')
    observations={tuple(c['binding']['key']):c['observations'] for c in anon['cases']}
    events={(r['group'],r['arm']):r['events'] for r in plan['rows'] if r['split']=='train'}
    if len(pair['cases'])!=104 or len(observations)!=104 or len(events)!=104:
        raise ValueError('training scope differs')
    if not {tuple(c['key']) for c in pair['cases']}==set(observations)==set(events):
        raise ValueError('training membership differs')
    cases=[]
    for c in pair['cases']:
        key=tuple(c['key'])
        if c['fold']==0:
            continue
        if c['fold']!=int(key[0].rsplit('-',1)[1])%4:
            raise ValueError('fold differs')
        row=evaluate(c['candidate']['groups'],observations[key],events[key])
        cases.append(dict(key=key,fold=c['fold'],**row))
    if len(cases)!=78 or sum(c['old']['tp']+c['old']['fn'] for c in cases)!=120:
        raise ValueError('regression scope differs')
    summary=summarize(cases)
    payload=dict(freeze_sha256=sha256_file(freeze),bindings=f['bindings'],
                 decision='chain_regression_passed' if gate(summary) else 'chain_regression_failed',
                 summary=summary,cases=cases)
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)
