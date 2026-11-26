"""Extend the qualified adaptive scale search to the remaining train scenes."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    adaptive_body_scale as adaptive, correlated_row_motion as model,
    correlated_row_solver as solver, correlated_transfer as transfer,
    path_continuity as pc, shared_body_scale as shared,
)
from pipeline.passage.training.source_binding import sha256_file


def control_matches(score,old):
    def semantic(s):
        return {k:v for k,v in s.items() if k not in ('margin','objective')}
    return (json.loads(json.dumps(semantic(score)))==semantic(old)
            and score['scored'] and score['exact_partition']
            and score['margin']>pc.COST_TOL
            and np.allclose([score['margin'],score['objective']],
                            [old['margin'],old['objective']],rtol=0,atol=1e-7))


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    first=json.loads(Path(f['first_raw']).read_bytes())
    prior=json.loads(Path(f['prior_raw']).read_bytes())
    trained=json.loads(Path(f['calibration_raw']).read_bytes())
    if not first['gate'] or first['key']!=['continuation-00','negative']:
        raise ValueError('first case differs')
    if not trained['gate'] or trained['mode']!=shared.MODE or trained['coupled']:
        raise ValueError('calibration differs')
    edges=np.linspace(*f['height_range'],2**adaptive.DEPTH+1)
    if first['edges']!=edges.tolist():raise ValueError('scale grid differs')
    order=[tuple(k) for k in f['order']]
    expected={(k,t) for k in ('continuation-00','continuation-02')
              for t in ('negative','positive','counterflow')}
    if len(order)!=6 or set(order)!=expected or order[0]!=tuple(first['key']):
        raise ValueError('scope differs')
    scale=trained['scale'];cal=trained['calibration'];radius=np.asarray(f['radius'])
    controls={tuple(c['key']):c['side']['control'] for c in prior['cases']}
    # Preserve the first deciding result. Consume verified scene measurements
    # in their original order, without keeping all raw ray maps in memory.
    cv2.setNumThreads(1);out=Path(f['result_path']).parent
    cases={order[0]:dict(key=first['key'],result=first['result'],control=first['control'],
                        reused=True,source=f['first_raw'],sha256=files[f['first_raw']])}
    # The original loader follows the manifest order, not the requested
    # experiment order. Reorder only compact metadata by using a filtered
    # generator per scene would replay the full cohort repeatedly; instead
    # score each scene once in manifest order. The freeze records that order.
    for item in shared.load_items(f):
        key=tuple(item['e']['key'])
        if key==order[0]:continue
        if key!=order[len(cases)]:raise ValueError('scene order differs')
        checkpoint=out/('-'.join(key)+'.json')
        if checkpoint.exists():
            c=json.loads(checkpoint.read_bytes())
            if c['freeze_sha256']!=digest or tuple(c['key'])!=key:
                raise ValueError('checkpoint differs')
        else:
            _,control,_=solver.settle_certified(model.prepare(item['e'],item['pairs'],shared.MODE),scale,cal,False)
            if not control_matches(control,controls[key]):raise ValueError('exact-height control differs')
            result=adaptive.search(item,radius,scale,cal,edges)
            c=dict(freeze_sha256=digest,key=key,result=result,control=control)
            publish(checkpoint,c)
        cases[key]=dict(key=key,result=c['result'],control=c['control'],reused=False,
            source=checkpoint.as_posix(),sha256=sha256_file(checkpoint))
        print(key,c['result']['score'],flush=True)
        if not transfer.passes(c['result']['score'],key[1]):break
    scored=[c['result']['score'] for c in cases.values() if c['result']['score']['scored']]
    counts={k:{n:sum(s[k][n] for s in scored) for n in ('tp','fp','fn')}
            for k in ('actor_interval125','midpoint500')}
    gate=len(cases)==6 and all(transfer.passes(c['result']['score'],c['key'][1]) for c in cases.values())
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        cases=list(cases.values()),scores=counts,not_run=[k for k in order if k not in cases],
        gate=gate,decision='adaptive_body_scale_training_qualified' if gate
        else 'adaptive_body_scale_training_not_qualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
