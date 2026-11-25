"""Necessary visible-root constraints for a same-side reciprocal counterfactual.

The two original crossing trajectories supply visible inbound and outbound
samples. A paired-retreat alternative would reconnect them on their own side.
No inferred pixels, natural-turn claim, or runtime actor ownership is used.
"""
import argparse
import json
import math
from pathlib import Path

from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json, ProductionCohort
from pipeline.passage.training.source_binding import sha256_file


def lower_bound(approach, departure, speed=2.):
    """Necessary max displacement of visible roots under a speed envelope.

    Compare every cross-segment sample pair. If both can move by at most d,
    their new separation is >= old separation - 2d by triangle inequality.
    This allows arbitrary velocity/heading/contact and ignores obstacles.
    """
    if not approach or not departure:
        return dict(decision='missing_visible_endpoint',min_displacement_m=None,witness=None,
                    simultaneous_ticks=0,approach_ticks=len(approach),departure_ticks=len(departure))
    best=0.; witness=None; simultaneous=0
    for t,a in approach:
        for u,b in departure:
            dt=abs(t-u)/1000
            distance=math.dist(a,b)
            if t==u:simultaneous+=1
            displacement=max(0.,(distance-speed*dt)/2)
            if displacement>best:
                best=displacement
                witness=dict(approach_ms=t,departure_ms=u,approach_xy=a,departure_xy=b,
                             distance_m=distance,available_s=dt)
    return dict(decision='incompatible' if best>1e-8 else 'not_excluded',min_displacement_m=best,witness=witness,
                simultaneous_ticks=simultaneous,approach_ticks=len(approach),departure_ticks=len(departure),
                last_approach_ms=approach[-1][0],first_departure_ms=departure[0][0])


def inspect(spec, boxes, truth):
    by={e['actor_id']:e for e in truth}
    if len(by)!=2 or {e['direction'] for e in by.values()}!={'entry','exit'}:
        raise ValueError('expected reciprocal crossing truth')
    visible={a:{r['source_frame'] for r in boxes if r['actor_id']==a and r['bbox'] is not None} for a in by}
    segments={}
    for actor in spec['actors']:
        name=actor['actor_id']
        if name not in by:continue
        e=by[name]; samples=actor['trajectory']['samples']; t=e['timestamp_ms']; sign=1 if e['direction']=='entry' else -1
        if len(samples)!=89 or any(r['source_frame']!=i or abs(r['timestamp_ms']-125*i)>1e-6 for i,r in enumerate(samples)):
            raise ValueError('source clock differs')
        pre=[];post=[];plane=[]
        for i in sorted(visible[name]):
            r=samples[i]; xy=r['position_m'][:2]; ms=r['timestamp_ms']
            if not r['actor_present']:raise ValueError('visible absent actor')
            if ms<t and sign*xy[1]<0:pre.append((ms,xy))
            elif ms>t and sign*xy[1]>0:post.append((ms,xy))
            else:plane.append(i)
        # Report ambiguous plane samples rather than inventing an ordering.
        segments[e['direction']]=dict(actor=name,pre=pre,post=post,plane_ticks=plane)
    if set(segments)!={'entry','exit'}:raise ValueError('missing target')
    outside=lower_bound(segments['entry']['pre'],segments['exit']['post'])
    inside=lower_bound(segments['exit']['pre'],segments['entry']['post'])
    values=[outside['decision'],inside['decision']]
    status='incompatible' if 'incompatible' in values else ('missing_visible_endpoint' if 'missing_visible_endpoint' in values else 'not_excluded')
    return dict(decision=status,inside=inside,outside=outside,segments=segments)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('bound file differs: '+p)
    plan=bound_json(f['plan'],f['bindings']['files'][f['plan']]); cohort=ProductionCohort(f['manifest'],f['bindings']['files'][f['manifest']]);
    rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train' and r['arm']=='counterflow'}
    cases=[]
    for s in cohort.scenes:
        if s.key[1]!='counterflow':continue
        r=rows[s.key]; spec=bound_json(r['spec_path'],r['spec_sha256']); audit=cohort.audit(s); control=cohort.control(s)
        if audit['binding']['spec_sha256']!=r['spec_sha256'] or control['truth']!=r['events']:
            raise ValueError('source lineage differs')
        cases.append(dict(key=list(s.key),spec_sha256=r['spec_sha256'],source_sha256=audit['binding']['source_sha256'],
                          truth=r['events'],**inspect(spec,audit['boxes'],r['events'])))
    if len(cases)!=32 or sum(len(c['truth']) for c in cases)!=64:raise ValueError('scope differs')
    summary=dict(scenes=len(cases),incompatible=sum(c['decision']=='incompatible' for c in cases),
                 not_excluded=sum(c['decision']=='not_excluded' for c in cases),missing_visible_endpoint=sum(c['decision']=='missing_visible_endpoint' for c in cases),
                 both_sides_incompatible=sum(c['inside']['decision']==c['outside']['decision']=='incompatible' for c in cases),
                 simultaneous_incompatible=sum(any(c[k]['simultaneous_ticks'] and c[k]['decision']=='incompatible' for k in ('inside','outside')) for c in cases),
                 focus=[dict(key=c['key'],decision=c['decision'],inside=c['inside'],outside=c['outside']) for c in cases if c['key'][0] in f['focus']])
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,cases=cases,
                decision='exact_visible_root_counterfactual_not_excluded' if all(c['decision']=='not_excluded' for c in summary['focus']) else 'exact_visible_root_counterfactual_restricted')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
