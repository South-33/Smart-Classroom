"""Privileged duplicate versus settlement capacity diagnostic.

Use credited synthetic mask owners only for interventions and evaluation.
Never use these partitions as deployed association.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from pipeline.passage.experiment.transfer_feasibility import (
    chain_clearance, count_bound, joint_count_hypotheses, local_pair_evidence,
    mask_memory_scope, ordered_overlap, presence_settlement_audit, spatial_continuation,
)
from pipeline.passage.training.source_binding import sha256_file


def exact_duplicate_kept(obs, area):
    """One largest mask per credited actor/role/tick; retain unknowns."""
    groups=defaultdict(list)
    for i,o in enumerate(obs):
        owner=o['owner']
        groups[o['role'],o['tick'],owner if owner is not None else ('unknown',i)].append(i)
    return sorted(max(g,key=lambda i:(int(area[i]),-i)) for g in groups.values())


def exact_temporal(scene, kept):
    remap={i:k for k,i in enumerate(kept)}
    costs={(remap[i],remap[j]):.5 for (i,j,gap),label in zip(scene.pairs.tolist(),scene.labels,strict=True)
           if gap and label==1 and i in remap and j in remap}
    links={(kept[i],kept[j]) for i,j in spatial_continuation.assign(kept,costs)}
    return mask_memory_scope.groups_from_edges(kept,links)


def evaluate(groups, obs, events, roots):
    observed=[{k:o[k] for k in ('role','tick','logit')} for o in obs]
    ids,records=presence_settlement_audit.episode_graph(groups,observed)
    nodes=[dict(role=observed[g[0]]['role'],start=observed[g[0]]['tick'],end=observed[g[-1]]['tick'],
                start_clear=observed[g[0]]['logit']>=0,end_clear=observed[g[-1]]['logit']>=0) for g in ids]
    cross,costs=presence_settlement_audit.time_graph(ids,records,observed)
    raw_cross=set(ordered_overlap.edges(records))
    same=set(costs)-cross
    # Audit-only exact physical compatibility, using existing 2m/s witness.
    before=[spatial_continuation.positions(g,obs,roots,True) for g in ids]
    after=[spatial_continuation.positions(g,obs,roots,False) for g in ids]
    physical={e for e in raw_cross|same if spatial_continuation.compatibility(before[e[0]],after[e[1]]) is not None}
    oracle={(i,j) for i,j in raw_cross if obs[ids[i][-1]]['owner'] is not None
            and obs[ids[i][-1]]['owner']==obs[ids[j][0]]['owner']}
    truth=tuple(sum(e['direction']==d for e in events) for d in ('entry','exit'))
    arms={}
    for name,edges in [('time',raw_cross|same),('physical',physical)]:
        valid,maximal,chosen=chain_clearance.choose(nodes,edges)
        def score(c):
            return count_bound.score(records,sorted(set(c)&raw_cross),oracle,events)
        arms[name]=dict(score=score(chosen),selected=chosen,cardinality=len(chosen),
                        truth_possible_max=any(joint_count_hypotheses.directional_counts(c,nodes)==truth for c in maximal),
                        oracle_best_tp=max(score(c)['tp'] for c in maximal),
                        valid_covers=len(valid),maximal_covers=len(maximal))
    selected=arms['time']['selected']
    return dict(groups=nodes,ids=ids,arms=arms,
                wrong_physical_edges=[dict(edge=e,owners=[obs[ids[e[0]][-1]]['owner'],obs[ids[e[1]][0]]['owner']],
                                          root_y=[roots[obs[ids[k][endpoint]]['owner']][obs[ids[k][endpoint]]['tick']][1]
                                                  if obs[ids[k][endpoint]]['owner'] is not None else None
                                                  for k,endpoint in ((e[0],-1),(e[1],0))])
                                      for e in selected if e in raw_cross and e not in physical])


def summarize(cases):
    result={}
    for partition in ('retained_exact','duplicate_exact'):
        result[partition]={}
        for arm in ('time','physical'):
            result[partition][arm]={}
            for part in ('all','negative','retreat','positive','counterflow'):
                cs=[c[partition]['arms'][arm] for c in cases if part=='all' or c['key'][1]==part]
                result[partition][arm][part]=dict(scenes=len(cs),
                    truth_possible_max=sum(c['truth_possible_max'] for c in cs),
                    oracle_best_tp=sum(c['oracle_best_tp'] for c in cs),
                    **{k:sum(c['score'][k] for c in cs) for k in ('tp','fp','fn','correct_links','wrong_links')})
    return result


def run(freeze):
    f=json.loads(freeze.read_bytes()); files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper digest differs')
    for path,digest in files.items():
        if sha256_file(Path(path))!=digest:
            raise ValueError('input drift: '+path)
    def load(k):
        return chain_clearance.read(f[k],files[f[k]])
    prior=load('audit')
    observations={tuple(c['binding']['key']):c['observations'] for c in load('anonymous')['cases']}
    plan={(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    keys={tuple(c['key']):c for c in prior['cases']}
    cases=[]
    for scene in local_pair_evidence.load_evidence(Path(f['pair_receipt'])):
        key=scene.key
        if key not in keys:
            continue
        obs=observations[key]
        row=plan[key]
        spec=json.loads(local_pair_evidence.bound_bytes(Path(row['spec_path']),row['spec_sha256']))
        roots={a['actor_id']:[s['position_m'][:2] for s in a['trajectory']['samples']] for a in spec['actors']}
        retained=mask_memory_scope.scoped_exact(scene,set(),mask_memory_scope.temporal_edges(scene))
        old=evaluate(retained,obs,row['events'],roots)
        previous=keys[key]['all_exact']
        if old['groups']!=previous['groups'] or old['arms']['time']['score']!=previous['new'] or json.loads(json.dumps(old['arms']['time']['selected']))!=previous['new_edges']:
            raise ValueError('previous exact-retained result differs')
        kept=exact_duplicate_kept(obs,scene.area)
        new=evaluate(exact_temporal(scene,kept),obs,row['events'],roots)
        cases.append(dict(key=key,retained_exact=old,duplicate_exact=new,
                          restored=sorted(set(kept)-scene.retained),removed=sorted(scene.retained-set(kept))))
    if len(cases)!=78 or {tuple(c['key']) for c in cases}!=set(keys):
        raise ValueError('scope differs')
    summary=summarize(cases)
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(freeze_sha256=sha256_file(freeze),bindings=f['bindings'],decision='diagnostic_complete',
                 summary=summary,cases=cases)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    run(parser.parse_args().freeze)
