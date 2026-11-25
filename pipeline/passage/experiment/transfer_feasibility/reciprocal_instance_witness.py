"""Test candidate-conditioned simultaneous instance support, not counts.

Raw/track resource aliases are geometric observations, not actor identity.
Only the retrospective audit reads privileged ownership and truth.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

from pipeline.passage.benchmark.track_audit_snapshot import iou
from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import IntervalEvidence
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.source_binding import sha256_file


def row_index(frames, kind):
    return {rid:row for frame in frames for rid,row in getattr(frame,kind)}


def simultaneous(outgoing,incoming,lo,hi,rows):
    """Distinct same-role endpoint observations at the same tick.

    Keep a second, unconstrained path-overlap diagnostic to locate losses
    at the interval anchors. Only the endpoint-conditioned arm is gated.
    """
    if outgoing.role!=incoming.role:
        raise ValueError('endpoint roles differ')
    def ticks(path):
        return {r['frame_index']:rid for r,rid in zip(path.rows,path.resources,strict=True) if rid in rows}
    a,b=ticks(outgoing),ticks(incoming)
    all_ticks=[]; anchored=[]
    for t in sorted(a.keys()&b.keys()):
        i,j=a[t],b[t]
        if i==j or iou(rows[i]['bbox'],rows[j]['bbox'])>=.25:continue
        all_ticks.append((t,i,j))
        if hi<=125*t<=lo:anchored.append((t,i,j))
    return anchored,all_ticks


def observe(scene,a,b,rows):
    sides=[]
    for outgoing,incoming in ((a,b),(b,a)):
        source=scene.local[outgoing.source]; destination=scene.local[incoming.destination]
        anchored,all_ticks=simultaneous(source,destination,outgoing.lo_ms,incoming.hi_ms,rows)
        sides.append(dict(role=source.role,anchored=anchored,all_ticks=all_ticks))
    return sides


def supports(sides,field='anchored',minimum=3):
    return any(len(s[field])>=minimum for s in sides)


def run(path):
    f=json.loads(path.read_bytes()); digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('bound input differs: '+p)
    def load(k):return bound_json(f[k],f['bindings']['files'][f[k]])
    old={tuple(c['key']):c for c in load('prior_pairs')['cases']}
    conflict=load('prior_conflict'); focus={tuple(c['key']) for c in conflict['cases']
        if any(t['same_role_raw'] for s in c['sides'] for t in s['ticks'])}
    if len(focus)!=13:raise ValueError('conflict scope differs')
    ev=IntervalEvidence(f); cases=[]
    for s in ev.scenes:
        obs=ev.read(s); pp=obs.proposals; raw=row_index(obs.frames,'raw'); tracked=row_index(obs.frames,'tracked')
        detail=[]
        # Reproduce the previous frozen feasible reciprocal-pair scope.
        for i,j in combinations(range(len(pp)),2):
            a,b=pp[i],pp[j]
            if a.direction==b.direction or not a.capacity.isdisjoint(b.capacity):continue
            if max(a.lo_ms,b.lo_ms)-min(a.hi_ms,b.hi_ms)>1500:continue
            detail.append(dict(pair=[i,j],raw=observe(obs,a,b,raw),tracked=observe(obs,a,b,tracked)))
        previous=old[s.key]
        if [x['pair'] for x in detail]!=[x['pair'] for x in previous['details']]:raise ValueError('pair parity differs')
        # Truth and credit are accessed only after constructing observations.
        truth=ev.cohort.control(s)['truth']; _,positive,count=ev.targets(s,obs,ev.audit(s,obs),truth)
        credit=ev.audit_frames(s,obs); by_raw={rid:c for fr,cr in zip(obs.frames,credit,strict=True) for (rid,_),c in zip(fr.raw,cr.raw,strict=True)}
        for d,prior in zip(detail,previous['details'],strict=True):
            d['correct']=tuple(d['pair']) in positive
            if d['correct']!=prior['correct']:raise ValueError('pair target parity differs')
            d['raw_distinct_credit_ticks']=sum(by_raw[i] is not None and by_raw[j] is not None and by_raw[i]!=by_raw[j]
                                                 for side in d['raw'] for _,i,j in side['anchored'])
        def counts(kind,field,minimum):
            selected=[d for d in detail if supports(d[kind],field,minimum)]
            return dict(pairs=len(selected),correct=sum(d['correct'] for d in selected))
        cases.append(dict(key=list(s.key),focus=s.key in focus,truths=len(truth),oracle=count,pairs=len(detail),
                          correct=sum(d['correct'] for d in detail),raw=counts('raw','anchored',3),
                          tracked=counts('tracked','anchored',3),raw_single=counts('raw','anchored',1),
                          raw_full_path=counts('raw','all_ticks',3),details=detail))
    if len(cases)!=104 or sum(c['oracle'] for c in cases)!=154 or sum(c['pairs'] for c in cases)!=9089 or sum(c['correct'] for c in cases)!=310:
        raise ValueError('cohort parity differs')
    summary={}
    for scope in ('all','focus','counterflow','positive','retreat','negative'):
        rows=[c for c in cases if scope=='all' or (scope=='focus' and c['focus']) or c['key'][1]==scope]
        summary[scope]=dict(scenes=len(rows),pairs=sum(c['pairs'] for c in rows),correct=sum(c['correct'] for c in rows),
                            **{arm:dict(pairs=sum(c[arm]['pairs'] for c in rows),correct=sum(c[arm]['correct'] for c in rows),
                                        scenes_with_pairs=sum(c[arm]['pairs']>0 for c in rows),scenes_with_correct=sum(c[arm]['correct']>0 for c in rows))
                               for arm in ('raw','tracked','raw_single','raw_full_path')})
    gate=dict(focus=summary['focus']['raw']['scenes_with_correct']>=10,negative=summary['negative']['raw']['scenes_with_pairs']<=1)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,cases=cases,
                decision='instance_witness_pass' if all(gate.values()) else 'instance_witness_reject')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
