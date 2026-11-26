"""Refine only continuous-scale path bounds that can change settlement."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    adaptive_body_scale as adaptive, correlated_row_motion as model,
    correlated_row_solver as solver, full_row_continuity as full,
    path_continuity as pc, shared_body_scale as shared,
)
from pipeline.passage.training.source_binding import sha256_file


FACTOR=4
MAX_PATHS=4
MAX_INTERVALS=64


def candidates(result,cal,done):
    """Select from overlapping covers; truth and event scores are not used."""
    parts=result['partitions'];paths={tuple(p['path']):p for p in result['paths']}
    finite=[p for p in parts if p['motion_cost'] is not None]
    if not finite:return []
    def cost(p,lower=False):return pc.cost(p,cal,lower=lower)-cal['reward']*p['links']
    best=min(finite,key=lambda p:(cost(p),p['paths']))
    overlap=[p for p in parts if p['paths']!=best['paths'] and
             cost(p,True)<=cost(best)+pc.COST_TOL]
    choices={tuple(k) for p in overlap for k in p['paths']}-done
    def width(k):
        p=paths[k]
        return float('inf') if p['motion_cost'] is None else p['motion_cost']-p['motion_lower']
    return sorted(choices,key=lambda k:(-width(k),k))


def cells(intervals):
    """Partition retained intervals without dropping any possible scale."""
    total=sum((hi-lo)*FACTOR for lo,hi in intervals)
    step=max(1,(total+MAX_INTERVALS-1)//MAX_INTERVALS)
    return [(i,min(i+step,hi*FACTOR))
            for lo,hi in intervals for i in range(lo*FACTOR,hi*FACTOR,step)]


def maps(prior):
    lower={};upper={}
    for p in prior['paths']:
        key=tuple(p['path'])
        if p['excluded']:
            lower[key]=dict(strict=False,reason='outer_empty',clock_seconds=0.)
            upper[key]=dict(strict=False,reason='outer_empty',clock_seconds=0.)
        else:
            lower[key]=dict(strict=True,motion_lower=p['motion_lower'],clock_seconds=p['clock_seconds'])
            upper[key]=dict(strict=p['motion_cost'] is not None,
                            motion_cost=p['motion_cost'],clock_seconds=p['clock_seconds'])
    return lower,upper


def refine(item,prior,radius,scale,cal,edges):
    g=adaptive.Geometry(item,radius,edges)
    prepared=model.prepare(item['e'],item['pairs'],shared.MODE)
    search={tuple(p['path']):p for p in prior['search']}
    lower,upper=maps(prior);done=set();records=[]
    result=shared.combine(item,[lower],[upper],cal)
    for _ in range(MAX_PATHS):
        choices=candidates(result,cal,done)
        if not choices:break
        path=choices[0];done.add(path)
        problem=solver.path_motion_inputs(prepared,scale,False,path)
        seq,target,weights,limits,design,clock=problem
        old=lower[path]['motion_lower'];fits=[]
        for lo,hi in cells(search[path]['intervals']):
            if not g.reachable(seq,lo,hi):
                fits.append(dict(lo=lo,hi=hi,strict=False,reason='outer_empty'));continue
            bounds=np.asarray([g.bounds(i,lo,hi,False) for i in seq])
            geometry=full.row_geometry(bounds,[item['e']['side'][i] for i in seq])
            r=solver.fit(geometry,target,weights,limits,design,scale['bias'])
            fits.append(dict(lo=lo,hi=hi,**r))
        possible=[r for r in fits if r['strict'] or r['reason']=='unresolved']
        if not possible:
            if upper[path]['strict']:raise ValueError('prior witness excluded')
            lower[path]=dict(strict=False,reason='outer_empty',clock_seconds=clock)
        else:
            value=max(old,min(r['motion_lower'] if r['strict'] else 0. for r in possible))
            if upper[path]['strict'] and value>upper[path]['motion_cost']+1e-7:
                raise ValueError('refined lower exceeds prior witness')
            lower[path]=dict(strict=True,motion_lower=value,clock_seconds=clock)
        result=shared.combine(item,[lower],[upper],cal)
        records.append(dict(path=path,old_lower=old,new_lower=lower[path].get('motion_lower'),
                            fits=fits,margin=result['score'].get('margin')))
        print(path,'old',old,'new',lower[path].get('motion_lower'),
              'margin',result['score'].get('margin'),flush=True)
    result['refinements']=records
    return result


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    prior=json.loads(Path(f['cohort_raw']).read_bytes())
    if prior['gate'] or prior['cases'][-1]['key']!=['continuation-00','counterflow']:
        raise ValueError('deciding case differs')
    old=prior['cases'][-1]['result']
    trained=json.loads(Path(f['calibration_raw']).read_bytes())
    if not trained['gate'] or trained['mode']!=shared.MODE or trained['coupled']:
        raise ValueError('calibration differs')
    scale=trained['scale'];cal=trained['calibration'];radius=np.asarray(f['radius'])
    edges=np.linspace(*f['height_range'],2**adaptive.DEPTH*FACTOR+1)
    cv2.setNumThreads(1)
    item=next(a for a in shared.load_items(f) if a['e']['key']==['continuation-00','counterflow'])
    result=refine(item,old,radius,scale,cal,edges)
    s=result['score']
    gate=s['scored'] and s['exact_partition'] and (s['margin'] is None or s['margin']>pc.COST_TOL) and all(
        s[k]==dict(tp=2,fp=0,fn=0) for k in ('actor_interval125','midpoint500'))
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],key=item['e']['key'],
        edges=edges.tolist(),result=result,gate=gate,decision='adaptive_scale_certificate_qualified'
        if gate else 'adaptive_scale_certificate_not_qualified'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
