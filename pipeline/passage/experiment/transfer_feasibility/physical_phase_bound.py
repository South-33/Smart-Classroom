"""Measure availability of local physical motion phases, before any fit.

Exact synthetic ownership and roots are used only for this optimistic bound.
Camera role does not specify the sign of physical motion. No event anchors
are chosen by the detector and no new candidate is scored.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from pipeline.passage.experiment.transfer_feasibility.interval_set_evidence import IntervalEvidence
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.source_binding import sha256_file


def windows(ticks, y):
    """Half-second same-camera windows: both endpoints and >=3 observed ticks."""
    ticks=set(ticks)
    result=[]
    for t in sorted(ticks):
        u=t+4
        if u not in ticks or sum(k in ticks for k in range(t,u+1))<3:continue
        dy=y[u]-y[t]
        sign=1 if dy>=.1 else (-1 if dy<=-.1 else 0)
        result.append(dict(start=t,end=u,dy=dy,sign=sign))
    return result


def phases(observed, y, pivot_ms, sign, retreat):
    """Truth-centred windows diagnose support, never provide runtime anchors."""
    before=[];after=[]
    for role,ticks in observed.items():
        for w in windows(ticks,y):
            if pivot_ms-1500<=125*w['start'] and 125*w['end']<=pivot_ms:
                before.append(dict(role=role,**w))
            if pivot_ms<=125*w['start'] and 125*w['end']<=pivot_ms+1500:
                after.append(dict(role=role,**w))
    first={w['sign'] for w in before if w['sign']}
    second={w['sign'] for w in after if w['sign']}
    expected_after=-sign if retreat else sign
    return dict(expected=sign in first and expected_after in second,
                ambiguous=bool(first and second and (first!={sign} or second!={expected_after})),
                same_direction=bool(first&second),before=before,after=after)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('bound input differs: '+p)
    def load(k):return bound_json(f[k],f['bindings']['files'][f[k]])
    plan={(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    focus={tuple(c['key']):c for c in load('prior_connectivity')['cases']}
    ev=IntervalEvidence(f);cases=[]
    for s in ev.scenes:
        obs=ev.read(s);credit=ev.audit_frames(s,obs);control=ev.cohort.control(s)
        r=plan[s.key];spec=bound_json(r['spec_path'],r['spec_sha256']);audit=ev.cohort.audit(s)
        if audit['binding']['spec_sha256']!=r['spec_sha256'] or control['truth']!=r['events']:
            raise ValueError('source lineage differs')
        target={e['actor_id']:e for e in r['events']}; actors=[]; support={}
        observed={arm:defaultdict(lambda:defaultdict(set)) for arm in ('visible','raw','tracked')}
        for fr,cr in zip(obs.frames,credit,strict=True):
            role,t=fr.sample.camera_role,fr.sample.frame_index
            for arm,owners in [('visible',cr.visible),('raw',cr.raw),('tracked',cr.tracked)]:
                for a in owners:
                    if a is not None:observed[arm][a][role].add(t)
        for a in spec['actors']:
            name=a['actor_id']
            if name not in ('first','second'):continue
            samples=a['trajectory']['samples']; y=[v['position_m'][1] for v in samples]
            if len(y)!=89 or any(v['source_frame']!=i or abs(v['timestamp_ms']-125*i)>1e-6 for i,v in enumerate(samples)):
                raise ValueError('source clock differs')
            e=target.get(name);retreat=e is None
            if retreat:
                if min(y)<=0<=max(y):raise ValueError('retreat crosses plane')
                # Earliest closest root to plane, no detector-dependent pivot.
                pivot=125*min(range(len(y)),key=lambda i:abs(y[i]));sign=1 if y[0]<0 else -1
            else:pivot=e['timestamp_ms'];sign=1 if e['direction']=='entry' else -1
            arms={arm:phases(hist[name],y,pivot,sign,retreat) for arm,hist in observed.items()}
            support[name]={role:windows(ticks,y) for role,ticks in observed['raw'][name].items()}
            actors.append(dict(actor=name,retreat=retreat,pivot_ms=pivot,sign=sign,arms=arms))
        if len(actors)!=2:raise ValueError('target scope differs')
        ticks=[]
        for t in focus.get(s.key,{}).get('ticks',[]):
            tick,role=t['tick'],t['role']; by={a['actor']:[w for w in support[a['actor']].get(role,())
                if w['start']<=tick<=w['end'] and w['sign']==a['sign'] and tick in observed['raw'][a['actor']][role]] for a in actors}
            ticks.append(dict(role=role,tick=tick,old=t['graph'],supported=all(by.values()) and t['separate_boxes'],windows=by))
        cases.append(dict(key=list(s.key),close=bool(control['close_witnesses']),actors=actors,ticks=ticks))
    all_actors=[a for c in cases for a in c['actors']]; crossings=[a for a in all_actors if not a['retreat']];retreats=[a for a in all_actors if a['retreat']]
    close=[a for c in cases if c['close'] for a in c['actors'] if not a['retreat']];ticks=[t for c in cases for t in c['ticks']]
    if (len(cases),len(crossings),len(retreats),len(close),len(ticks),sum(t['old'] for t in ticks))!=(104,160,48,40,45,24):
        raise ValueError('cohort scope differs')
    summary={arm:{scope:dict(actors=len(rows),expected=sum(a['arms'][arm]['expected'] for a in rows),
                            ambiguous=sum(a['arms'][arm]['ambiguous'] for a in rows),same_direction=sum(a['arms'][arm]['same_direction'] for a in rows))
                  for scope,rows in [('crossing',crossings),('retreat',retreats),('close',close),
                                     ('same_direction_positive',[a for c in cases if c['key'][1]=='positive' for a in c['actors']]),
                                     ('counterflow',[a for c in cases if c['key'][1]=='counterflow' for a in c['actors']])]} for arm in observed}
    summary['conflict']=dict(ticks=len(ticks),supported=sum(t['supported'] for t in ticks),recovered=sum(t['supported'] and not t['old'] for t in ticks),
                             lost_old=sum(t['old'] and not t['supported'] for t in ticks),scenes=sum(any(t['supported'] for t in c['ticks']) for c in cases))
    raw=summary['raw'];gate=dict(crossing=raw['crossing']['expected']>=149,close=raw['close']['expected']>=36,
                                retreat=raw['retreat']['expected']>=43 and raw['retreat']['same_direction']==0,
                                conflict=summary['conflict']['recovered']>=11)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,cases=cases,
                decision='physical_phase_support_pass' if all(gate.values()) else 'physical_phase_support_reject')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
