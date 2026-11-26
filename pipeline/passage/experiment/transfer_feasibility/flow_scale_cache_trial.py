"""Benchmark the cached workflow on the consumed deciding counterflow."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    flow_scale_cache as cache, hybrid_local_runs as hybrid,
    local_link_evidence as local, side_free_runs as runs, visible_geometry as v,
)
from pipeline.passage.training.source_binding import sha256_file


def parity(a,b):
    """Exact discrete evidence, bounded floating point drift."""
    if len(a)!=len(b):raise ValueError('measurement extent differs')
    maximum=0.
    for x,y in zip(a,b,strict=True):
        for k in ('edge','gap_ms','fraction'):
            if x[k]!=y[k]:raise ValueError('discrete flow evidence differs: '+k)
        p,q=x['value'],y['value']
        if (p is None)!=(q is None):raise ValueError('measurement availability differs')
        if p is None:continue
        if p['support']!=q['support']:raise ValueError('support differs')
        u=np.r_[p['delta'],p['condition'],p['cycle_m']]
        w=np.r_[q['delta'],q['condition'],q['cycle_m']]
        maximum=max(maximum,float(np.max(np.abs(u-w))))
    if maximum>1e-10:raise ValueError('numeric replay differs')
    return maximum


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return json.loads(Path(f[k]).read_bytes())
    key=('continuation-02','counterflow')
    acq=load('evidence_raw');trim=load('trimmed_raw');local_raw=load('local_raw')
    qualified=load('hybrid_raw');trained=load('calibration_raw')
    if not trim['geometry_gate'] or trim['gate'] or not qualified['gate'] or not trained['gate'] or trained['coupled'] or trained['mode']!='flow_region_depth':
        raise ValueError('control differs')
    def case(raw):return next(c for c in raw['cases'] if tuple(c['key'])==key)
    a=case(acq);b=case(trim);c=case(local_raw);d=case(qualified)
    for p,h in [(a['evidence_path'],a['evidence_sha256'])]+[(x['source'],x['sha256']) for x in (b,c,d)]:
        if files[p]!=h:raise ValueError('case differs')
    e=json.loads(Path(a['evidence_path']).read_bytes())
    broad=json.loads(Path(b['source']).read_bytes())
    old=json.loads(Path(c['source']).read_bytes())
    control=json.loads(Path(d['source']).read_bytes())
    co=v.NativeMaskCohort(Path(f['cohort']),files[f['cohort']])
    if any(files.get(k)!=h for k,h in co.data_bindings().items()):raise ValueError('cohort differs')
    s=next(s for s in co.scenes if s.key==key);data=co.observations(s)
    if e['rows']!=v.observation_index(data,s.source.fps) or e['observation_binding']!=data['binding']:
        raise ValueError('observations differ')
    spec=next(c['spec_path'] for c in load('cohort')['rows'] if tuple(c['key'])==key)
    cameras=json.loads(Path(spec).read_bytes())['cameras']
    cv2.setNumThreads(1)
    t=perf_counter();tape=cache.acquire(s,data,e['rows'],cameras,e['dt'])
    build_seconds=perf_counter()-t
    out=Path(f['result_path']).parent;tape_path=out/'flow-cache.json'
    t=perf_counter();publish(tape_path,tape);write_seconds=perf_counter()-t
    t=perf_counter();tape=json.loads(tape_path.read_bytes());read_seconds=perf_counter()-t
    arms=[]
    for name,bounds,previous in (
        ('owned',e['bounds'],old['records']),
        ('trimmed',[r['bounds'] if r['bounds'] is not None else e['bounds'][i]
                    for i,r in enumerate(broad['records'])],broad['decoded']['records']),
    ):
        changed=dict(e,bounds=bounds)
        _,possible=local.candidates(sorted(map(int,e['exact'])),e['rows'],bounds,e['dt'])
        t=perf_counter();fresh,n=local.measure(s,data,changed,cameras,possible)
        direct_seconds=perf_counter()-t
        fresh_drift=parity(fresh,previous)
        t=perf_counter();replay=cache.replay(tape,s,data,e['rows'],cameras,e['dt'],bounds,possible)
        replay_seconds=perf_counter()-t
        drift=parity(fresh,replay)
        if hybrid.links(fresh)!=hybrid.links(replay):raise ValueError('local link replay differs')
        prepared,pairs,audit=hybrid.prepare(changed,replay)
        expected=control if name=='owned' else broad['decoded']
        if prepared['groups']!=expected['groups'] or audit!=expected['audit']:
            raise ValueError('local run replay differs')
        score=None
        if name=='owned':
            score=runs.evaluate(prepared,pairs,trained['scale'],trained['calibration'])['score']
            actual=json.loads(json.dumps(score));prior=expected['score']
            if any(actual[k]!=prior[k] for k in prior if k not in ('margin','objective')):
                raise ValueError('settlement replay differs')
            if not np.allclose([score['margin'],score['objective']],[prior['margin'],prior['objective']],rtol=0,atol=1e-7):
                raise ValueError('settlement objective differs')
        else:
            if audit['mixed_runs']!=1 or expected['score']['scored']:raise ValueError('failed control differs')
        arms.append(dict(name=name,edges=len(replay),frame_pairs=n,direct_seconds=direct_seconds,
            replay_seconds=replay_seconds,fresh_prior_max_drift=fresh_drift,cache_max_drift=drift,
            local_audit=audit,score=score,previous_score=expected['score']))
        print(name,arms[-1],flush=True)
    total_direct=sum(a['direct_seconds'] for a in arms)
    total_replay=sum(a['replay_seconds'] for a in arms)
    total_cached=build_seconds+write_seconds+read_seconds+total_replay
    summary=dict(cache_build_seconds=build_seconds,cache_write_seconds=write_seconds,
        cache_read_seconds=read_seconds,cache_bytes=tape_path.stat().st_size,
        cache_edges=len(tape['records']),cache_frame_pairs=tape['frame_pairs'],
        direct_seconds=total_direct,replay_seconds=total_replay,cached_total_seconds=total_cached,
        repeat_speedup=total_direct/(total_replay+read_seconds),
        two_arm_speedup=total_direct/total_cached)
    gate=summary['repeat_speedup']>=5 and summary['two_arm_speedup']>1
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],key=key,
        cases=[dict(source=tape_path.as_posix(),sha256=sha256_file(tape_path))],
        arms=arms,summary=summary,gate=gate,decision='adopt_flow_scale_cache' if gate else 'flow_scale_cache_not_qualified'))
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
