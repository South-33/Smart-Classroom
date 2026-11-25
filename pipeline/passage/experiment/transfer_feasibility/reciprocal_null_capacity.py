"""Compare reciprocal transfers with a two-camera same-side resource cover.

The absence of a local alternative is not proof of a crossing: the observation
source may be fragmented. This diagnostic tests that specific structural cue.
"""
import argparse
import itertools
import json
from pathlib import Path

from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import IntervalEvidence, pure_bridges
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.source_binding import sha256_file


def same_side(local, outgoing, incoming, source_options, destination_options):
    """One observed path can explain both distinct endpoint resource sets.

    Require existing event-conditioned bridge support from each endpoint and
    at least three distinct source rows followed by three destination rows.
    No inferred link or actor identity is introduced.
    """
    if local[outgoing.source].role!=local[incoming.destination].role:
        raise ValueError('same-side endpoint roles differ')
    result=[]
    for a in source_options:
        if a.endpoint!='source':continue
        for b in destination_options:
            if b.endpoint!='destination' or b.path!=a.path:continue
            # Indices are in increasing native time within the common path.
            if sorted(a.shared)[2]<sorted(b.shared)[-3]:
                result.append(a.path)
    return tuple(sorted(set(result)))


def pairs(local, proposals, bridges):
    """All feasible opposing pairs within the frozen 1.5s source gap envelope."""
    for i,j in itertools.combinations(range(len(proposals)),2):
        a,b=proposals[i],proposals[j]
        if a.direction==b.direction or not a.capacity.isdisjoint(b.capacity):continue
        if max(a.lo_ms,b.lo_ms)-min(a.hi_ms,b.hi_ms)>1500:continue
        ab=same_side(local,a,b,bridges[i],bridges[j])
        ba=same_side(local,b,a,bridges[j],bridges[i])
        yield i,j,ab,ba


def run(path):
    f=json.loads(path.read_bytes()); digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:
        raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('bound file differs: '+p)
    ev=IntervalEvidence(f)
    prior=bound_json(f['prior_bridge_result'],f['bindings']['files'][f['prior_bridge_result']])
    old={tuple(c['key']):c for c in prior['cases']}
    cases=[]
    for s in ev.scenes:
        obs=ev.read(s); options=obs.bridges(); pp=obs.proposals
        observed=list(pairs(obs.local,pp,options))
        # Audit only after generating anonymous pairs and their local covers.
        credit=ev.audit(s,obs); truth=ev.cohort.control(s)['truth']
        edges,positive,count=ev.targets(s,obs,credit,truth)
        pure=pure_bridges(pp,options,credit)
        if count!=old[s.key]['oracle']:raise ValueError('prior capacity differs')
        valid={p for p in positive if len(p)==2 and pp[p[0]].direction!=pp[p[1]].direction}
        details=[]
        for i,j,ab,ba in observed:
            a,b=pp[i],pp[j]
            ap=same_side(obs.local,a,b,pure[i],pure[j]); bp=same_side(obs.local,b,a,pure[j],pure[i])
            details.append(dict(pair=[i,j],intervals=[[a.lo_ms,a.hi_ms],[b.lo_ms,b.hi_ms]],
                                correct=(i,j) in valid,local_cover=[ab,ba],pure_cover=[ap,bp]))
        good=[x for x in details if x['correct']]
        unopposed=[x for x in details if not all(x['local_cover'])]
        c=dict(key=list(s.key),fold=s.fold,truths=len(truth),oracle=count,correct_pairs=len(good),
               all_correct_pairs=len(valid),pairs=len(details),two_sided=sum(all(x['local_cover']) for x in details),
               pure_two_sided=sum(all(x['pure_cover']) for x in details),unopposed=len(unopposed),
               correct_unopposed=sum(not all(x['local_cover']) for x in good),
               correct_two_sided=sum(all(x['local_cover']) for x in good),
               correct_pure_two_sided=sum(all(x['pure_cover']) for x in good),details=details)
        cases.append(c)
    if len(cases)!=104 or sum(c['oracle'] for c in cases)!=154:raise ValueError('scope differs')
    summary={}
    for scope in ('all','counterflow','positive','retreat','negative'):
        rows=[c for c in cases if scope=='all' or c['key'][1]==scope]
        summary[scope]=dict(scenes=len(rows),**{k:sum(c[k] for c in rows) for k in ('truths','oracle','pairs','two_sided','pure_two_sided','unopposed','correct_pairs','all_correct_pairs','correct_unopposed','correct_two_sided','correct_pure_two_sided')},
                            scenes_with_pairs=sum(c['pairs']>0 for c in rows),scenes_with_unopposed=sum(c['unopposed']>0 for c in rows),
                            scenes_with_correct=sum(c['correct_pairs']>0 for c in rows),scenes_with_correct_unopposed=sum(c['correct_unopposed']>0 for c in rows),
                            scenes_with_all_correct=sum(c['all_correct_pairs']>0 for c in rows))
    cf=summary['counterflow']; neg=summary['negative']
    difficult=[c for c in cases if c['key'][1]=='counterflow' and c['key'][0] in ('train-15','train-23','train-26')]
    gate=dict(counterflow=10*cf['scenes_with_correct_unopposed']>=9*cf['scenes_with_all_correct'],
              negatives=neg['scenes_with_unopposed']<=1,difficult=len(difficult)==3 and all(c['correct_unopposed']>0 for c in difficult))
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,cases=cases,
                decision='reciprocal_null_cue_pass' if all(gate.values()) else 'reciprocal_null_cue_reject')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
