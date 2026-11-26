"""Localize unknown body scale with geometry before full-path optimization.

Keep all potentially feasible dyadic intervals. Never use the exact actor
height to choose a midpoint. A common interval across runs is necessary, not
sufficient; test the complete path and then bound the unchanged motion cost.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import publish
from pipeline.passage.experiment.transfer_feasibility import (
    correlated_row_motion as model, correlated_row_solver as solver,
    full_row_continuity as full, ground_region_capacity as region,
    joint_episode_association as joint, path_continuity as pc,
    shared_body_scale as shared,
)
from pipeline.passage.training.source_binding import sha256_file


DEPTH=8
GAP=.05
POINT_LIMIT=5


def spans(bins):
    """Convert a set of dyadic leaf indices into consecutive index intervals."""
    result=[]
    for i in sorted(bins):
        if result and result[-1][1]==i:
            result[-1]=(result[-1][0],i+1)
        else:result.append((i,i+1))
    return result


def dyadic_bins(possible,count):
    """Enumerate all non-excluded leaves, without scoring or truth."""
    result=set()
    def visit(lo,hi):
        if not possible(lo,hi):return
        if hi-lo==1:result.add(lo);return
        mid=(lo+hi)//2
        visit(lo,mid);visit(mid,hi)
    visit(0,count)
    return result


class Geometry:
    def __init__(self,item,radius,edges):
        self.item=item;self.radius=radius;self.edges=edges
        self.e=item['e'];self.rows=self.e['rows'];self.dt=self.e['dt']
        # Per-scene compact bound cache; raw ray data are owned by the item.
        self.bounds=lru_cache(maxsize=32768)(self._bounds)
        self.polygon=lru_cache(maxsize=32768)(self._polygon)
        self.checks=0

    def _bounds(self,i,lo,hi,point):
        a,b=self.edges[lo],self.edges[hi]
        if point:
            return shared.point_support(self.item['samples'][i],(a+b)/2,
                self.radius,self.item['coarse'][i])
        return shared.interval_support(self.item['rays'][i],a,b,self.radius)

    def _polygon(self,i,lo,hi,point):
        b=self.bounds(i,lo,hi,point)
        if b is None:return np.empty((0,2))
        poly=region.region(b)
        normal=np.array([0.,-1. if self.e['side'][i]=='inside' else 1.])
        return region.clip(poly,normal,0.)

    def reachable(self,seq,lo,hi,point=False):
        self.checks+=1
        # Reject empty endpoints/middle first; a proof on a subset is safe.
        for i in (seq[0],seq[len(seq)//2],seq[-1]):
            if not len(self.polygon(i,lo,hi,point)):return False
        reachable=self.polygon(seq[0],lo,hi,point)
        for i,j in zip(seq,seq[1:]):
            p=self.polygon(j,lo,hi,point)
            if not len(p):return False
            t=(self.rows[j]['frame_index']-self.rows[i]['frame_index'])*self.dt/1000
            if t<=0:raise ValueError('nonchronological candidate')
            support=(reachable@region.NORMALS.T).max(0)+joint.SPEED*t+1e-9
            reachable=region.region(support,initial=p)
            if not len(reachable):return False
        return True

    def fit(self,problem,lo,hi,point,scale):
        seq,target,weights,limits,design,_=problem
        b=[self.bounds(i,lo,hi,point) for i in seq]
        if any(x is None for x in b):raise ValueError('unavailable point passed reachability')
        geometry=full.row_geometry(np.asarray(b),[self.e['side'][i] for i in seq])
        return solver.fit(geometry,target,weights,limits,design,scale['bias'],bound_gap=GAP)


def search(item,radius,scale,cal,edges):
    g=Geometry(item,radius,edges);count=len(edges)-1
    e=item['e'];groups=e['groups'];rows=e['rows'];dt=e['dt']
    runs=[dyadic_bins(lambda lo,hi:g.reachable(run,lo,hi),count) for run in groups]
    run_summary=[dict(run=k,rows=len(run),intervals=spans(bins),possible_bins=len(bins))
                 for k,(run,bins) in enumerate(zip(groups,runs,strict=True))]
    prepared=model.prepare(e,item['pairs'],shared.MODE)
    lower={};upper={};details=[]
    for path in pc.path_candidates(groups,rows,dt):
        problem=solver.path_motion_inputs(prepared,scale,False,path)
        seq=problem[0];clock=problem[-1]
        common=set.intersection(*(runs[k] for k in path))
        possible={i for i in sorted(common) if g.reachable(seq,i,i+1)}
        points=[i for i in sorted(possible) if g.reachable(seq,i,i+1,True)]
        record=dict(path=path,common_bins=len(common),possible_bins=len(possible),
                    intervals=spans(possible),point_outer_bins=len(points),lower_fits=[],point_fits=[])
        if not possible:
            lower[path]=dict(strict=False,reason='outer_empty',clock_seconds=clock)
            upper[path]=dict(strict=False,reason='outer_empty',clock_seconds=clock)
            details.append(record);continue
        # Merged spans preserve all continuous scales. An unresolved fit has
        # a zero lower bound, not an exclusion. No point results select bins.
        for lo,hi in spans(possible):
            r=g.fit(problem,lo,hi,False,scale)
            record['lower_fits'].append(dict(lo=lo,hi=hi,**r))
        value=min(r['motion_lower'] if r['strict'] else 0. for r in record['lower_fits'])
        lower[path]=dict(strict=True,motion_lower=value,clock_seconds=clock)
        selected=sorted({points[i] for i in np.linspace(0,len(points)-1,min(POINT_LIMIT,len(points))).round().astype(int)}) if points else []
        for i in selected:
            r=g.fit(problem,i,i+1,True,scale)
            record['point_fits'].append(dict(bin=i,scale=float((edges[i]+edges[i+1])/2),**r))
        witnesses=[r for r in record['point_fits'] if r['strict']]
        if witnesses:
            best=min(witnesses,key=lambda r:r['motion_cost'])
            upper[path]=dict(strict=True,motion_cost=best['motion_cost'],clock_seconds=clock)
            record['witness_scale']=best['scale']
            if value>best['motion_cost']+1e-7:raise ValueError('lower bound exceeds point witness')
        else:upper[path]=dict(strict=False,reason='no_point_witness',clock_seconds=clock)
        details.append(record)
        print(path,'common',len(common),'possible',len(possible),'point_outer',len(points),
              'witnesses',len(witnesses),flush=True)
    result=shared.combine(item,[lower],[upper],cal)
    result.update(runs=run_summary,search=details,geometry_checks=g.checks,
                  bound_cache=g.bounds.cache_info()._asdict(),polygon_cache=g.polygon.cache_info()._asdict())
    return result


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path);files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in files.items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    prior=json.loads(Path(f['prior_raw']).read_bytes())
    if prior['gate'] or prior['cases'][0]['key']!=['continuation-00','negative']:
        raise ValueError('deciding case differs')
    if not prior['cases'][0]['result']['target_possible'] or prior['cases'][0]['result']['target_witness']:
        raise ValueError('prior scale result differs')
    trained=json.loads(Path(f['calibration_raw']).read_bytes())
    if not trained['gate'] or trained['mode']!=shared.MODE or trained['coupled']:
        raise ValueError('control differs')
    scale=trained['scale'];cal=trained['calibration'];radius=np.asarray(f['radius'])
    edges=np.linspace(*f['height_range'],2**DEPTH+1)
    cv2.setNumThreads(1)
    item=next(shared.load_items(f))
    if item['e']['key']!=['continuation-00','negative']:raise ValueError('scope differs')
    # Check unchanged objective on the exact-height control using the same
    # path compiler now shared with the standard solver.
    _,control,_=solver.settle_certified(model.prepare(item['e'],item['pairs'],shared.MODE),scale,cal,False)
    old=prior['cases'][0]['side']['control']
    def semantic(score):
        return {k:v for k,v in score.items() if k not in ('margin','objective')}
    if (json.loads(json.dumps(semantic(control)))!=semantic(old) or
            not control['scored'] or not control['exact_partition'] or
            control['margin']<=pc.COST_TOL or
            not np.allclose([control['margin'],control['objective']],
                            [old['margin'],old['objective']],rtol=0,atol=1e-7)):
        raise ValueError('control replay differs')
    result=search(item,radius,scale,cal,edges)
    s=result['score'];gate=s['scored'] and s['exact_partition'] and (
        s['margin'] is None or s['margin']>pc.COST_TOL) and all(s[k]==dict(tp=0,fp=0,fn=0)
            for k in ('actor_interval125','midpoint500'))
    publish(Path(f['result_path']),dict(freeze_sha256=digest,bindings=f['bindings'],
        key=item['e']['key'],edges=edges.tolist(),control=control,result=result,gate=gate,
        decision='adaptive_body_scale_first_negative_qualified' if gate else
        'adaptive_body_scale_first_negative_not_qualified'))
    print(s,'target_possible',result['target_possible'],'target_witness',result['target_witness'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
