"""Cheap privileged clearance-state ablation, before any observable learner."""
import json
from pathlib import Path

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P, read_bound, publish
from pipeline.passage.experiment.transfer_feasibility import probe, count_bound
from pipeline.passage.training.source_binding import sha256_file as h

FREEZE=P/'benchmark/receipts/transfer-endpoint-clearance-v1-freeze-20261125.json'
RESULT=P/'experiment/transfer_feasibility/output/endpoint-clearance-v1.json'


def eligible_edges(candidates,endpoints,mode):
    def clear(r):
        if mode=='root': return (1 if r['role']==0 else -1)*r['root_y_m']>=probe.RADIUS-probe.EPS
        if mode=='lower_range': return r['lower_bound_forces_role']
        if mode=='interval_range': return r['interval_forces_role']
        if mode=='unclipped': return not r['clipped']
        raise ValueError(mode)
    return [(i,j) for i,j in candidates if clear(endpoints[i,0]) and clear(endpoints[j,-1])]


def main():
    if RESULT.exists(): raise FileExistsError(RESULT)
    f=json.loads(FREEZE.read_bytes())
    if h(Path(__file__))!=f['bindings']['helper_sha256']: raise ValueError('helper drift')
    for path,digest in f['bindings']['files'].items():
        if h(Path(path))!=digest: raise ValueError(f'input drift: {path}')
    def load(key):
        path=f[key]; return read_bound(Path(path),f['bindings']['files'][path])
    roles=load('role_result')['scenes']; plan=load('plan'); audit=load('anchor_audit'); control=load('count_result')
    rows={(r['group'],r['arm']):r for r in plan['rows'] if r['split']=='train'}
    audits={tuple(c['key']):c for c in audit['scenes']}; controls={tuple(c['binding']['key']):c for c in control['cases']}
    if len(rows)!=104 or set(rows)!=set(audits) or set(rows)!=set(controls): raise ValueError('scope differs')
    cases=[]; modes=('root','lower_range','interval_range','unclipped')
    for s in roles:
        key=(s['group'],s['arm']); a=audits[key]; records=s['records']; oracle={tuple(e) for e in s['oracle']}; events=rows[key]['events']; endpoints={(r['record'],r['end']):r for r in a['endpoints']}; result={}
        for mode in modes:
            eligible=eligible_edges(s['candidates'],endpoints,mode); selected=count_bound.assignment(records,eligible)
            result[mode]=dict(eligible=eligible,selected=selected,score=count_bound.score(records,selected,oracle,events))
        cases.append(dict(key=key,exact=controls[key]['exact']['score'],baseline=controls[key]['baseline'],**result))
    summary={}
    for mode in modes+('exact','baseline'):
        scores=[c[mode]['score'] if mode in modes else c[mode] for c in cases]
        summary[mode]={k:sum(s[k] for s in scores) for k in ('tp','fp','fn','correct_links','wrong_links','count_exact')}
        summary[mode]['standalone_negative_fp']=sum(s['fp'] for c,s in zip(cases,scores,strict=True) if c['key'][1]=='negative')
    publish(RESULT,dict(summary=summary,cases=cases,bindings=f['bindings']))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
