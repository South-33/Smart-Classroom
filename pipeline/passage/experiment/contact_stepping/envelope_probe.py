"""Evaluate measured route preflight against frozen exact collision results."""
import json
from pathlib import Path
import time

import numpy as np

from pipeline.passage.experiment.contact_stepping.body_envelope import measure,screen,world_bounds
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import P,publish,read_bound
from pipeline.passage.training.source_binding import sha256_file as h

OUT=Path(__file__).parent/'output/body-envelope-workflow-v1'
FREEZE=P/'benchmark/receipts/body-envelope-workflow-v1-freeze-20261125.json'
RESULT=OUT/'v1.json'


def main():
    f=json.loads(FREEZE.read_bytes()); b=f['bindings']; assert not RESULT.exists() and h(Path(__file__))==b['helper_sha256']
    for p,d in b['files'].items(): assert h(Path(p))==d,p
    lane=read_bound(Path(f['lane_freeze_path']),f['lane_freeze_sha256']); old=read_bound(Path(f['lane_result_path']),f['lane_result_sha256'])
    spec=read_bound(Path(f['spec_path']),f['spec_sha256']); samples={a['actor_id']:a['trajectory']['samples'] for a in spec['actors']}
    rows=[r for r in json.loads(Path(lane['boundary_path']).read_bytes()) if r['camera_index']==0]; envelopes={}; vertices={}
    started=time.perf_counter()
    for name,binding in lane['cache'].items():
        with np.load(binding['path'],allow_pickle=False) as data: v=data['vertices']
        assert len(v)==len(rows)==len(samples[name])
        import hashlib
        assert all(hashlib.sha256(frame.tobytes()).hexdigest()==row['actors'][name]['mesh_sha256'] for frame,row in zip(v,rows,strict=True))
        vertices[name]=v; envelopes[name]=measure(v,samples[name])
    measure_seconds=time.perf_counter()-started
    checks={}
    for arm,shift in [('baseline',0.),('shifted',lane['shift_first_m'])]:
        paths={}; tight={}
        for name,ss in samples.items():
            dx=shift if name=='first' else 0.; paths[name]=[dict(s,position_m=[s['position_m'][0]+dx,*s['position_m'][1:]]) for s in ss]
            v=vertices[name]+np.array([dx,0.,0.]); lo,hi,present=world_bounds(envelopes[name],paths[name],margin=f['margin_m'])
            assert np.all(v[present]>=lo[present,None,:]) and np.all(v[present]<=hi[present,None,:])
            tight[name]=(v.min(axis=1),v.max(axis=1),present)
        def query(): return screen({n:world_bounds(envelopes[n],ss,margin=f['margin_m']) for n,ss in paths.items()},lane['obstacles'])
        estimated=query(); exact_box=screen(tight,lane['obstacles']); actual=old['results'][arm]
        truth={'actor':{(r['tick'],'first','second') for r in actual['actor_overlap_ticks']},'scenery':{(r['tick'],r['actor'],r['obstacle']) for r in actual['scenery_overlap_rows']}}
        stats={}
        for key in truth:
            broad=set(estimated[key]); tight_keys=set(exact_box[key]); assert truth[key]<=tight_keys<=broad
            stats[key]=dict(exact_hits=len(truth[key]),tight_box_hits=len(tight_keys),envelope_hits=len(broad),missed_exact=0)
        start=time.perf_counter()
        for _ in range(100): assert query()==estimated
        checks[arm]=dict(stats=stats,mean_query_seconds=(time.perf_counter()-start)/100,possible_overlaps=estimated)
    publish(RESULT,dict(bindings=b,decision='accept_measured_envelope_preflight',envelopes=envelopes,measure_seconds=measure_seconds,checks=checks,serialized_envelope_bytes=len(json.dumps(envelopes,separators=(',',':')).encode())))
    print(json.dumps(dict(envelopes=envelopes,measure_seconds=measure_seconds,checks={k:{q:v for q,v in r.items() if q!='possible_overlaps'} for k,r in checks.items()}),indent=2))


if __name__=='__main__': main()
