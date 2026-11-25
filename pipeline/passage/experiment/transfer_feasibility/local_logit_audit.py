"""Separate positive-link availability from finite assignment competition."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lap
import numpy as np

from pipeline.passage.experiment.transfer_feasibility import local_pair_evidence, local_pair_model, local_context_model


def maximum_logit_groups(scene, logits):
    """Finite incoming/outgoing capacity, unmatched utility zero.

    Unlike max-cardinality, two weak edges cannot displace a much stronger
    single edge. No new threshold or learned parameters.
    """
    kept = sorted(scene.retained); remap = {i:r for r,i in enumerate(kept)}
    n = len(kept)
    if not n:
        return []
    cost = np.ones((n,2*n)); cost[:,n:] = 0
    for (i,j,_),v in zip(scene.pairs[scene.pairs[:,2]>0].tolist(),logits,strict=True):
        if i in remap and j in remap and v>0:
            cost[remap[i],remap[j]]=-float(v)
    _,right,_=lap.lapjv(cost,extend_cost=True)
    after={i:int(j) for i,j in enumerate(right) if j<n and cost[i,j]<0}
    incoming=set(after.values()); groups=[]
    for i in range(n):
        if i in incoming:
            continue
        chain=[i]
        while chain[-1] in after:
            chain.append(after[chain[-1]])
        groups.append([kept[k] for k in chain])
    if sorted(i for g in groups for i in g)!=kept:
        raise ValueError('weighted partition coverage')
    return groups


def link_census(scene, logits, selected):
    temporal=scene.pairs[:,2]>0
    full=dict(zip(map(tuple,scene.pairs[temporal,:2].tolist()),map(float,logits),strict=True))
    true={e for e in full if set(e)<=scene.retained and scene.labels[scene.by_edge[e]]==1}
    wrong=sorted(set(map(tuple,selected))-true)
    rows=[]
    for i,j in wrong:
        alt=sorted(e for e in true if e[0]==i or e[1]==j)
        rows.append(dict(edge=[i,j],logit=full[i,j],alternatives=[dict(edge=e,logit=full[e]) for e in alt],
                         any_positive=any(full[e]>=0 for e in alt),any_higher=any(full[e]>full[i,j] for e in alt)))
    return dict(true_candidates=len(true),true_eligible=sum(full[e]>=0 for e in true),wrong=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--freeze',type=Path,required=True); args=parser.parse_args()
    f=json.loads(args.freeze.read_bytes()); bound=local_pair_evidence.bound_bytes
    bound(Path(__file__),f['bindings']['helper_sha256'])
    for path,sha in f['bindings']['files'].items(): bound(Path(path),sha)
    def load(key): return json.loads(bound(Path(f[key]),f['bindings']['files'][f[key]]))
    r=load('model_result'); plan={(v['group'],v['arm']):v for v in load('plan')['rows'] if v['split']=='train'}
    old={tuple(c['binding']['key']):c for c in load('anonymous')['cases']}
    cases={tuple(c['key']):c for c in r['cases']}; results=[]
    for scene in local_pair_evidence.load_evidence(Path(f['pair_receipt'])):
        key=scene.key
        if key not in cases: continue
        c=cases[key]; obs=old[key]['observations']; temporal=scene.pairs[:,2]>0
        spec=json.loads(bound(Path(plan[key]['spec_path']),plan[key]['spec_sha256']))
        roots={a['actor_id']:[s['position_m'][:2] for s in a['trajectory']['samples']] for a in spec['actors']}
        def score(groups): return local_pair_model.score_groups(groups,obs,roots,plan[key]['events'])['results']['root_joint']['score']
        bound(Path(c['logits_path']),c['logits_sha256'])
        arms={}
        with np.load(c['logits_path'],allow_pickle=False) as z:
            if str(z['freeze'].item())!=r['freeze_sha256'] or not np.array_equal(z['pairs'],scene.pairs[temporal]): raise ValueError('logit binding differs')
            for name in ('pair','context'):
                logits=z[name]; groups=local_context_model.fixed_partition(scene,obs,logits)
                if local_context_model.edges(groups)!=set(map(tuple,c['selections'][name])) or score(groups)!=c['scores'][name]: raise ValueError('selection replay differs')
                positive_true=np.where(scene.labels[temporal]==1,logits,-1.)
                oracle=local_context_model.fixed_partition(scene,obs,positive_true)
                weighted=maximum_logit_groups(scene,logits)
                arms[name]=dict(original=c['scores'][name],positive_true_oracle=score(oracle),maximum_logit=score(weighted),
                                original_links=link_census(scene,logits,c['selections'][name]),
                                weighted_links=link_census(scene,logits,local_context_model.edges(weighted)))
        results.append(dict(key=key,exact_retained=c['exact_retained'],arms=arms))
    if len(results)!=26: raise ValueError('completed fold scope differs')
    summary={}
    for scope in ('focus','counterflow','all'):
        cs=[c for c in results if scope=='all' or (c['key'][1]=='counterflow')==(scope=='counterflow')]
        summary[scope]=dict(exact_retained={k:sum(c['exact_retained'][k] for c in cs) for k in ('tp','fp','fn')})
        for name in ('pair','context'):
            arms=[c['arms'][name] for c in cs]; s={mode:{k:sum(a[mode][k] for a in arms) for k in ('tp','fp','fn')} for mode in ('original','positive_true_oracle','maximum_logit')}
            for mode in ('original_links','weighted_links'):
                wrong=[w for a in arms for w in a[mode]['wrong']]
                s[mode]=dict(true_candidates=sum(a[mode]['true_candidates'] for a in arms),true_eligible=sum(a[mode]['true_eligible'] for a in arms),wrong=len(wrong),with_positive_alternative=sum(w['any_positive'] for w in wrong),with_higher_alternative=sum(w['any_higher'] for w in wrong))
            summary[scope][name]=s
    path=Path(f['result_path'])
    if path.exists(): raise FileExistsError(path)
    local_context_model.publish(path,dict(freeze_sha256=local_context_model.digest(args.freeze),summary=summary,cases=results))
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
