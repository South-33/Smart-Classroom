"""Test owner-independent local runs against the fixed side-free decoder.

Exact height regions, their flow scale and canonical admission remain
privileged. Cached edge measurements are the only local link inputs.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    correlated_transfer as transfer, native_continuation_graph as graph,
    path_continuity as pc, side_free_runs as runs,
)
from pipeline.passage.training.source_binding import sha256_file


def links(records):
    """Mutual earliest-slot positive flow, otherwise unique geometry."""
    outgoing=defaultdict(list);incoming=defaultdict(list)
    for r in records:
        i,j=r['edge'];outgoing[i].append(r);incoming[j].append(r)
    def choose(values):
        gap=min(r['gap_ms'] for r in values)
        pool=[r for r in values if r['gap_ms']==gap]
        if len(pool)==1:return tuple(pool[0]['edge'])
        supported=[r for r in pool if r['value'] is not None]
        if not supported:return None
        best=max(min(r['fraction']) for r in supported)
        winners=[r for r in supported if abs(min(r['fraction'])-best)<=1e-12]
        return tuple(winners[0]['edge']) if len(winners)==1 else None
    return sorted(({choose(x) for x in outgoing.values()}-{None})&
                  ({choose(x) for x in incoming.values()}-{None}))


def prepare(e,records):
    selected=links(records)
    groups=graph.chains(sorted(map(int,e['exact'])),selected)
    # Only after the grouping decision, inspect supervised purity and
    # construct the legacy diagnostic displacement fields.
    truth,_=runs.merge(e);desired=runs.edges(truth)
    owners=e['credits'];chosen=set(selected)
    mixed=sum(len({owners[i][0] for i in g})>1 for g in groups)
    audit=dict(desired=len(desired),correct=len(chosen&desired),
        missed=len(desired-chosen),skip=sum(owners[i][0]==owners[j][0]
            for i,j in chosen-desired),wrong=sum(owners[i][0]!=owners[j][0]
            for i,j in chosen-desired),mixed_runs=mixed,runs=len(groups),true_runs=len(truth))
    lookup={tuple(r['edge']):r for r in records}
    pairs=[dict(edge=[i,j],exact=(np.asarray(e['exact'][str(j)])-
        e['exact'][str(i)]).tolist(),values={'flow_region_depth':lookup[i,j]['value']})
        for i,j in selected]
    return dict(e,groups=groups),pairs,audit


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return json.loads(Path(f[k]).read_bytes())
    local=load('local_raw');acq=load('evidence_raw');control=load('runs_raw');trained=load('calibration_raw')
    if not control['gate'] or not trained['gate'] or trained['coupled'] or trained['mode']!='flow_region_depth':
        raise ValueError('control differs')
    evidence={tuple(c['key']):c for c in acq['cases']}
    controls={tuple(c['key']):c for c in control['cases']}
    if len(local['cases'])!=6 or set(evidence)!=set(controls) or set(evidence)!={tuple(c['key']) for c in local['cases']}:
        raise ValueError('scope differs')
    cases=[];out=Path(f['result_path']).parent
    for c in local['cases']:
        key=tuple(c['key']);a=evidence[key]
        if files[c['source']]!=c['sha256'] or files[a['evidence_path']]!=a['evidence_sha256']:
            raise ValueError('source differs')
        raw=json.loads(Path(c['source']).read_bytes());e=json.loads(Path(a['evidence_path']).read_bytes())
        if tuple(raw['key'])!=key or tuple(e['key'])!=key:raise ValueError('scene differs')
        checkpoint=out/('-'.join(key)+'.json')
        if checkpoint.exists():
            x=json.loads(checkpoint.read_bytes())
            if x['freeze_sha256']!=digest or tuple(x['key'])!=key:raise ValueError('checkpoint differs')
        else:
            changed,pairs,audit=prepare(e,raw['records'])
            # A mixed irreversible run cannot represent the exact owner
            # partition; do not let the legacy diagnostic relabel it.
            count=0
            for _ in pc.path_candidates(changed['groups'],e['rows'],e['dt']):
                count+=1
                if count>500:break
            if audit['mixed_runs'] or count>500 or audit['runs']>12:
                result=dict(score=dict(scored=False,reason='mixed_or_excessive_fragments'))
            else:
                result=runs.evaluate(changed,pairs,trained['scale'],trained['calibration'])
            x=dict(freeze_sha256=digest,key=key,groups=changed['groups'],
                   audit=audit,candidate_paths=count,**result)
            publish(checkpoint,x)
        score=x['score'];a=x['audit'];print(key,a,'paths',x['candidate_paths'],score,flush=True)
        cases.append(dict(key=key,audit=a,candidate_paths=x['candidate_paths'],score=score,
            source=checkpoint.as_posix(),sha256=sha256_file(checkpoint)))
        if not transfer.passes(score,key[1]):break
    scored=[c['score'] for c in cases if c['score']['scored']]
    scores={k:{n:sum(s[k][n] for s in scored) for n in ('tp','fp','fn')}
            for k in ('actor_interval125','midpoint500')}
    summary={k:sum(c['audit'][k] for c in cases) for k in cases[0]['audit']}
    gate=len(cases)==6 and all(transfer.passes(c['score'],c['key'][1]) for c in cases)
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        cases=cases,scores=scores,summary=summary,gate=gate,
        decision='hybrid_local_runs_qualified' if gate else 'hybrid_local_runs_not_qualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
