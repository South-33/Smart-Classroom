"""Test whether known local approach/departure contradicts a cross-role edge.

This is a consumed-scene diagnostic, not a calibrated motion estimator. The
privileged arm uses observed-tick roots only. Neither arm requires motion in
the unobserved gap, a minimum displacement, or positive evidence at both ends.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from pipeline.passage.experiment.transfer_feasibility import (
    count_bound, local_pair_evidence, normal_motion, presence_settlement_audit,
    probe, spatial_continuation,
)


def logit_progress(group, obs, source):
    end=obs[group[-1 if source else 0]]['tick']
    window=round(probe.WINDOW/.125)
    rows=[obs[i] for i in group if abs(obs[i]['tick']-end)<=window]
    if len(rows)<2:
        return None
    # Clearance evidence should decrease approaching and increase departing.
    # This is a proxy, not a metric distance or calibrated velocity.
    return (rows[0]['logit']-rows[-1]['logit'])*(1 if source else -1)


def filter_cross(cross, costs, progress):
    rejected={e for e in cross if any(v is not None and v < -probe.EPS
                                     for v in (progress[e[0]][0],progress[e[1]][1]))}
    return cross-rejected,{e:v for e,v in costs.items() if e not in rejected},rejected


def evaluate(partition, obs, roots, events):
    groups=[g['indices'] for g in partition['groups']]
    ids,records=presence_settlement_audit.episode_graph(groups,obs)
    if ids!=groups:
        raise ValueError('saved episode order differs')
    cross,costs=presence_settlement_audit.time_graph(ids,records,obs)
    oracle={tuple(r['edge']) for r in partition['true_edges']}
    old=partition['selections']['mlp_time_joint']
    selected=spatial_continuation.assign(records,costs)
    if (selected!=list(map(tuple,old['selected'])) or set(costs)!=set(map(tuple,old['eligible']))
            or count_bound.score(records,sorted(set(selected)&cross),oracle,events)!=old['score']
            or presence_settlement_audit.count_ranges(records,costs,cross)!=partition['range']):
        raise ValueError('original time-only replay differs')
    arms={}
    for name in ('root','logit'):
        progress=[tuple(normal_motion.progress(g,obs,roots,source) if name=='root' else logit_progress(g,obs,source)
                        for source in (True,False)) for g in ids]
        remaining,eligible,rejected=filter_cross(cross,costs,progress)
        selected=spatial_continuation.assign(records,eligible)
        score=count_bound.score(records,sorted(set(selected)&remaining),oracle,events)
        ranges=presence_settlement_audit.count_ranges(records,eligible,remaining)
        truth=partition['truth']
        arms[name]=dict(score=score,range=ranges,counts_forced=all(ranges['counts'][d]==[truth[d]]*2 for d in truth),
                        truth_in_marginal_range=all(ranges['counts'][d][0]<=truth[d]<=ranges['counts'][d][1] for d in truth),
                        rejected_true=len(rejected&oracle),rejected_other=len(rejected-oracle),
                        owned_relaxed_tp=presence_settlement_audit.relaxed_tp(records,remaining&oracle,events),
                        selected=selected,rejected=sorted(rejected),progress=progress)
    return dict(baseline=dict(score=old['score'],range=partition['range'],counts_forced=partition['counts_forced'],
                              truth_in_marginal_range=partition['truth_in_marginal_range'],owned_relaxed_tp=partition['coverage']['mlp_clear']['owned_relaxed_tp']),**arms)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--freeze',type=Path,required=True)
    args=parser.parse_args(); raw=args.freeze.read_bytes(); f=json.loads(raw)
    for path,digest in f['bindings']['files'].items(): local_pair_evidence.bound_bytes(Path(path),digest)
    def load(key): return json.loads(Path(f[key]).read_bytes())
    prior=load('prior'); plan={(r['group'],r['arm']):r for r in load('plan')['rows'] if r['split']=='train'}
    old={tuple(c['binding']['key']):c for c in load('anonymous')['cases']}
    if len(prior['cases'])!=26 or prior['decision']!='observable_joint_failed': raise ValueError('prior scope differs')
    cases=[]
    for c in prior['cases']:
        key=tuple(c['key']); row=plan[key]; obs=old[key]['observations']
        spec=json.loads(local_pair_evidence.bound_bytes(Path(row['spec_path']),row['spec_sha256']))
        roots={a['actor_id']:[v['position_m'][:2] for v in a['trajectory']['samples']] for a in spec['actors']}
        cases.append(dict(key=key,**{arm:evaluate(c[arm],obs,roots,row['events']) for arm in ('candidate','exact_scope')}))
    summary={}
    for partition in ('candidate','exact_scope'):
        summary[partition]={}
        for part in ('focus','counterflow','all'):
            rows=[c[partition] for c in cases if part=='all' or (c['key'][1]=='counterflow')==(part=='counterflow')]
            summary[partition][part]={mode:dict(**{k:sum(c[mode]['score'][k] for c in rows) for k in ('tp','fp','fn','correct_links','wrong_links')},
                **{k:sum(c[mode][k] for c in rows) for k in ('counts_forced','truth_in_marginal_range','owned_relaxed_tp')},
                **({k:sum(c[mode][k] for c in rows) for k in ('rejected_true','rejected_other')} if mode!='baseline' else {})) for mode in ('baseline','root','logit')}
    c=summary['candidate']; checks={mode:dict(focus=c['focus'][mode]['tp']>=23 and c['focus'][mode]['fp']==0,
         counterflow=c['counterflow'][mode]['tp']>=13 and c['counterflow'][mode]['fp']==0,
         ambiguity=c['all'][mode]['counts_forced']>=23 and c['all'][mode]['truth_in_marginal_range']>=c['all']['baseline']['truth_in_marginal_range']) for mode in ('root','logit')}
    decision='motion_support_warrants_new_source' if all(checks['root'].values()) else 'reject_motion_contradiction'
    payload=dict(freeze_sha256=hashlib.sha256(raw).hexdigest(),bindings=f['bindings'],decision=decision,checks=checks,summary=summary,cases=cases)
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as stream: stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(checks=checks,summary=summary),indent=2))


if __name__=='__main__': main()
