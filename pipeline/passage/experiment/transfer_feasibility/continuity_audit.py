"""Privileged decomposition of duplicate and local continuity errors."""
import json
from collections import defaultdict
from pathlib import Path

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.transfer_feasibility.anonymous_capacity import evaluate
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE=P/'benchmark/receipts/transfer-local-continuity-v1-freeze-20261125.json'
RESULT=P/'experiment/transfer_feasibility/output/local-continuity-v1.json'


def deduplicate(groups,obs):
    """Keep the observation in the longest pure fragment at a credited tick.

    This is a fixed privileged repair, not a runtime mask suppression rule.
    Unknown rows remain untouched.
    """
    best={}; dropped=set()
    for g in groups:
        for i in g:
            r=obs[i]
            if r['owner'] is None: continue
            key=(r['role'],r['tick'],r['owner']); rank=(len(g),-i)
            if key not in best: best[key]=(rank,i); continue
            old,j=best[key]
            if rank>old:
                dropped.add(j); best[key]=(rank,i)
            else: dropped.add(i)
    return [kept for g in groups if (kept:=[i for i in g if i not in dropped])],sorted(dropped)


def repair(groups,obs,max_gap):
    """Privileged same-camera merge, with no cross-camera trajectory truth."""
    by=defaultdict(list); unknown=[]
    for g in groups:
        r=obs[g[0]]
        if r['owner'] is None: unknown.append(g); continue
        if any((obs[i]['role'],obs[i]['owner'])!=(r['role'],r['owner']) for i in g):
            raise ValueError('expected pure fragments')
        by[r['role'],r['owner']].extend(g)
    result=unknown
    for indices in by.values():
        run=[]
        for i in sorted(indices,key=lambda k:obs[k]['tick']):
            if run and obs[i]['tick']-obs[run[-1]]['tick']>max_gap:
                result.append(run); run=[]
            run.append(i)
        if run: result.append(run)
    return result


def audit_case(case,events):
    obs=case['observations']; groups,dropped=deduplicate(case['split']['groups'],obs)
    keep=sorted(i for g in groups for i in g); remap={k:i for i,k in enumerate(keep)}
    rows=[dict(role=obs[i]['role'],source_frame=obs[i]['tick']) for i in keep]
    owners=[obs[i]['owner'] for i in keep]; clear=[obs[i]['root_clear'] for i in keep]; logits=[obs[i]['logit'] for i in keep]
    results={}
    for mode,g in [('dedup',groups),('local',repair(groups,obs,2)),('full',repair(groups,obs,89))]:
        result=evaluate(rows,[[remap[i] for i in group] for group in g],owners,clear,logits,events)
        result['groups']=[[keep[i] for i in group] for group in result['groups']]
        results[mode]=result
    return dict(key=case['binding']['key'],dropped=dropped,**results)


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in f['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    prior=load('anonymous_result'); plan=load('plan'); rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}
    if len(prior['cases'])!=104 or {tuple(c['binding']['key']) for c in prior['cases']}!=set(rows): raise ValueError('scope differs')
    cases=[audit_case(c,rows[tuple(c['binding']['key'])]['events']) for c in prior['cases']]
    summary={}
    for arm in ('dedup','local','full'):
        summary[arm]={}
        for mode in ('role','root','mlp'):
            scores=[c[arm]['results'][mode]['score'] for c in cases]
            summary[arm][mode]={k:sum(s[k] for s in scores) for k in ('tp','fp','fn','correct_links','wrong_links','count_exact')}
            summary[arm][mode]['relaxed_tp']=sum(c[arm]['results'][mode]['relaxed_tp'] for c in cases)
            summary[arm][mode]['exact_scenes']=sum(s['fp']==s['fn']==0 for s in scores)
        summary[arm]['groups']=sum(len(c[arm]['groups']) for c in cases)
    summary['dropped_duplicate_rows']=sum(len(c['dropped']) for c in cases)
    publish(RESULT,dict(summary=summary,cases=cases,bindings=f['bindings']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
