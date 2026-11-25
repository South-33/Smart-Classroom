"""Cheap scope/capacity preflight for local mask-memory inference.

Release the directional slots near observable unmatched fragment endpoints.
Only the subsequent exact-link diagnostic uses synthetic ownership labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.transfer_feasibility import (
    local_context_audit, local_pair_evidence, local_pair_model, spatial_continuation,
)


def temporal_edges(scene):
    return {(i,j) for i,j,g in scene.pairs.tolist() if g and i in scene.retained and j in scene.retained}


def selected_edges(groups):
    return {(i,j) for g in groups for i,j in zip(g,g[1:])}


def open_slots(candidates, selected):
    """One deterministic conflict expansion from unmatched in/out slots."""
    if not selected <= candidates:
        raise ValueError('selected link outside candidate set')
    out = {i for i,_ in selected}; inc = {j for _,j in selected}
    seeds = {(i,j) for i,j in candidates if i not in out or j not in inc}
    outgoing = {i for i,_ in seeds}; incoming = {j for _,j in seeds}
    fixed = {(i,j) for i,j in selected if i not in outgoing and j not in incoming}
    blocked_out = {i for i,_ in fixed}; blocked_in = {j for _,j in fixed}
    scope = {(i,j) for i,j in candidates if i not in blocked_out and j not in blocked_in}
    return fixed,scope


def groups_from_edges(kept, selected):
    after = dict(selected); inc = {j for _,j in selected}
    if len(after)!=len(selected) or len(inc)!=len(selected):
        raise ValueError('directional capacity violated')
    groups = []
    for i in sorted(kept):
        if i in inc:
            continue
        chain=[i]
        while chain[-1] in after:
            chain.append(after[chain[-1]])
        groups.append(chain)
    if sorted(i for g in groups for i in g)!=sorted(kept):
        raise ValueError('partition coverage differs')
    return groups


def scoped_exact(scene, fixed, scope):
    """Privileged diagnostic: replace only released links with exact positives."""
    kept=sorted(scene.retained); remap={i:k for k,i in enumerate(kept)}
    costs={(remap[i],remap[j]):.5 for i,j in scope if scene.labels[scene.by_edge[i,j]]==1}
    repaired={(kept[i],kept[j]) for i,j in spatial_continuation.assign(kept,costs)}
    return groups_from_edges(kept,fixed|repaired)


def inference_cost(edges, observations):
    queries={(i,observations[j]['role'],observations[j]['tick']) for i,j in edges}
    queries|={(j,observations[i]['role'],observations[i]['tick']) for i,j in edges}
    return dict(pairs=len(edges),prompts=len({i for i,_,_ in queries}),directed_queries=len(queries))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze',type=Path,required=True)
    args=parser.parse_args(); raw=args.freeze.read_bytes(); f=json.loads(raw)
    bound=local_pair_evidence.bound_bytes
    for path,sha in f['bindings']['files'].items():
        bound(Path(path),sha)
    def load(k):
        return json.loads(bound(Path(f[k]),f['bindings']['files'][f[k]]))
    held=load('held_result'); plan={(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    old={tuple(c['binding']['key']):c for c in load('anonymous')['cases']}
    cases={tuple(c['key']):c for c in held['cases']}
    results=[]
    for scene in local_pair_evidence.load_evidence(Path(f['pair_receipt'])):
        key=scene.key
        if key not in cases:
            continue
        c=cases[key]; obs=old[key]['observations']; temporal=scene.pairs[:,2]>0
        spec=json.loads(bound(Path(plan[key]['spec_path']),plan[key]['spec_sha256']))
        roots={a['actor_id']:[s['position_m'][:2] for s in a['trajectory']['samples']] for a in spec['actors']}
        def score(groups):
            return local_pair_model.score_groups(groups,obs,roots,plan[key]['events'])['results']['root_joint']['score']
        bound(Path(c['logits_path']),c['logits_sha256'])
        with np.load(c['logits_path'],allow_pickle=False) as z:
            if str(z['freeze'].item())!=held['freeze_sha256'] or not np.array_equal(z['pairs'],scene.pairs[temporal]):
                raise ValueError('logit binding differs')
            logits=z['pair']
        baseline=local_pair_model.fixed_duplicate_partition(scene,obs,logits)
        selected=selected_edges(baseline); candidates=temporal_edges(scene)
        if selected!=set(map(tuple,c['selections']['pair'])) or score(baseline)!=c['scores']['pair']:
            raise ValueError('baseline replay differs')
        fixed,scope=open_slots(candidates,selected)
        exact=local_context_audit.exact_retained(scene)
        if score(exact)!=c['exact_retained']:
            raise ValueError('exact control replay differs')
        exact_edges=selected_edges(exact)
        negative_exact={e for e in exact_edges if logits[np.searchsorted(np.flatnonzero(temporal),scene.by_edge[e])]<0}
        wrong={e for e in selected if scene.labels[scene.by_edge[e]]!=1}
        repaired=scoped_exact(scene,fixed,scope)
        results.append(dict(key=key,baseline=score(baseline),exact=score(exact),scoped_exact=score(repaired),
                            full_cost=inference_cost(candidates,obs),scoped_cost=inference_cost(scope,obs),
                            wrong_selected=len(wrong),wrong_released=len(wrong & scope),
                            negative_exact=len(negative_exact),negative_exact_in_scope=len(negative_exact & scope),
                            scope=sorted(scope),fixed=sorted(fixed)))
    if len(results)!=26:
        raise ValueError('held fold scope differs')
    summary={}
    for part in ('focus','counterflow','all'):
        cs=[c for c in results if part=='all' or (c['key'][1]=='counterflow')==(part=='counterflow')]
        summary[part]={mode:{k:sum(c[mode][k] for c in cs) for k in ('tp','fp','fn')} for mode in ('baseline','exact','scoped_exact')}
        summary[part].update({mode:{k:sum(c[mode][k] for c in cs) for k in ('pairs','prompts','directed_queries')} for mode in ('full_cost','scoped_cost')})
        summary[part].update({k:sum(c[k] for c in cs) for k in ('wrong_selected','wrong_released','negative_exact','negative_exact_in_scope')})
    s=summary; checks=dict(focus=s['focus']['scoped_exact']['tp']>=23 and s['focus']['scoped_exact']['fp']==0,
                         counterflow=s['counterflow']['scoped_exact']['tp']>=13 and s['counterflow']['scoped_exact']['fp']==0)
    payload=dict(freeze_sha256=hashlib.sha256(raw).hexdigest(),bindings=f['bindings'],decision='scope_qualifies' if all(checks.values()) else 'scope_rejected',checks=checks,summary=summary,cases=results)
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(checks=checks,summary=summary),indent=2))


if __name__=='__main__':
    main()
