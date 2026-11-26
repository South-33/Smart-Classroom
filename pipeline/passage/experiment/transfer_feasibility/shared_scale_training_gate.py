"""Complete the frozen training-only adaptive scale gate.

Reuse the four completed decisions. Apply the same certificate-only
refinement to the remaining two scenes without selecting by truth.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    adaptive_body_scale as adaptive, adaptive_body_scale_cohort as cohort,
    adaptive_scale_certificate as certificate, correlated_row_motion as model,
    correlated_row_solver as solver, correlated_transfer as transfer,
    path_continuity as pc, shared_body_scale as shared,
)
from pipeline.passage.training.source_binding import sha256_file


def needs_refinement(result):
    score=result['score']
    return bool(score['scored'] and score['margin'] is not None and score['margin']<=pc.COST_TOL)


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    def load(k):return json.loads(Path(f[k]).read_bytes())
    prior=load('cohort_raw');refined=load('certificate_raw');trained=load('calibration_raw')
    if prior['gate'] or len(prior['cases'])!=4 or not refined['gate']:
        raise ValueError('prior gate differs')
    if prior['cases'][-1]['key']!=refined['key']:raise ValueError('refined case differs')
    if not trained['gate'] or trained['mode']!=shared.MODE or trained['coupled']:
        raise ValueError('calibration differs')
    old=prior['cases'][-1]['result']['score'];new=refined['result']['score']
    if {k:v for k,v in old.items() if k!='margin'}!={k:v for k,v in new.items() if k!='margin'}:
        raise ValueError('refinement changed witness')
    cases=[dict(key=c['key'],score=c['result']['score'],reused=True,
                source=c['source'],sha256=c['sha256']) for c in prior['cases'][:3]]
    cases.append(dict(key=refined['key'],score=new,reused=True,source=f['certificate_raw'],
                      sha256=files[f['certificate_raw']]))
    for c in cases:
        if files.get(c['source'])!=c['sha256'] or not transfer.passes(c['score'],c['key'][1]):
            raise ValueError('reused case differs')
    remaining=prior['not_run']
    if remaining!=[['continuation-02','positive'],['continuation-02','counterflow']]:
        raise ValueError('remaining scope differs')
    controls={tuple(c['key']):c['side']['control'] for c in load('prior_raw')['cases']}
    scale=trained['scale'];cal=trained['calibration'];radius=np.asarray(f['radius'])
    edges=np.linspace(*f['height_range'],2**adaptive.DEPTH+1)
    fine=np.linspace(*f['height_range'],2**adaptive.DEPTH*certificate.FACTOR+1)
    cv2.setNumThreads(1);out=Path(f['result_path']).parent
    for item in shared.load_items(f):
        key=item['e']['key']
        if key not in remaining:continue
        if key!=remaining[len(cases)-4]:raise ValueError('order differs')
        checkpoint=out/('-'.join(key)+'.json')
        if checkpoint.exists():
            c=json.loads(checkpoint.read_bytes())
            if c['freeze_sha256']!=digest or c['key']!=key:raise ValueError('checkpoint differs')
        else:
            _,control,_=solver.settle_certified(model.prepare(item['e'],item['pairs'],shared.MODE),scale,cal,False)
            if not cohort.control_matches(control,controls[tuple(key)]):raise ValueError('control differs')
            first=adaptive.search(item,radius,scale,cal,edges)
            # JSON canonicalization matches the original refinement input.
            refined_result=certificate.refine(item,json.loads(json.dumps(first)),radius,scale,cal,fine) if needs_refinement(first) else None
            score=(refined_result or first)['score']
            c=dict(freeze_sha256=digest,key=key,control=control,first=first,
                   refined=refined_result,score=score)
            publish(checkpoint,c)
        cases.append(dict(key=key,score=c['score'],reused=False,source=checkpoint.as_posix(),
                          sha256=sha256_file(checkpoint),refined=c['refined'] is not None,
                          first_margin=c['first']['score'].get('margin')))
        print(key,c['score'],flush=True)
        if not transfer.passes(c['score'],key[1]):break
    scored=[c['score'] for c in cases if c['score']['scored']]
    scores={k:{n:sum(s[k][n] for s in scored) for n in ('tp','fp','fn')}
            for k in ('actor_interval125','midpoint500')}
    gate=len(cases)==6 and all(transfer.passes(c['score'],c['key'][1]) for c in cases)
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        cases=cases,scores=scores,gate=gate,not_run=remaining[len(cases)-4:],
        decision='shared_scale_training_qualified' if gate else 'shared_scale_training_not_qualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
