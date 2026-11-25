"""Optimistic geometry-only edge support on native samples of frozen paths.

The body envelope encloses the existing analytic body samples across four
gait phases. It is not a mesh bound or an occlusion-aware observation.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random

import numpy as np

from pipeline.passage.experiment.joint_diverse_curriculum import plan
from pipeline.passage.experiment.transfer_feasibility.local_pair_evidence import bound_bytes
from pipeline.passage.training.physical_worlds import Camera, articulated_body_points
from pipeline.passage.training.rendered_observation import active_camera_payload, sampled_actor_trajectory_on_clock


def reconstruct(group, meta):
    """Replay the source owner's seeded path generator, not sampled interpolation."""
    i = int(group.split('-')[-1]); seed = meta['seed']; rng = random.Random(seed)
    direction = 'entry' if (i//4+i%2)%2==0 else 'exit'
    opposite = 'exit' if direction=='entry' else 'entry'
    if plan.camera_settings(rng,i,'train') != meta['camera']:
        raise ValueError('camera seed replay differs')
    gap = (0.,125.,450.,900.,-450.,-900.,1500.,-1500.)[(i//4+i%4)%8]
    if gap != meta['gap_ms']:
        raise ValueError('gap replay differs')
    center = rng.uniform(4600,6400); t1,t2 = center-gap/2,center+gap/2
    x1,x2 = rng.uniform(1.96,2.10),rng.uniform(2.62,2.77)
    if rng.randrange(2): x1,x2 = x2,x1
    h1,h2 = rng.uniform(1.35,1.88),rng.uniform(1.35,1.88)
    speed1,speed2 = rng.uniform(.9,1.5),rng.uniform(.9,1.5)
    first = plan.target('first',x1,h1,t1,speed1,direction)
    return {arm:(first,plan.target('second',x2,h2,t2,speed2,opposite if arm=='counterflow' else direction,arm=='retreat'))
            for arm in ('positive','retreat','counterflow')}


def verify_path(actor, frozen):
    if actor.actor_id != frozen['actor_id'] or actor.height != frozen['actor_height_m']:
        raise ValueError('actor replay differs')
    replay=sampled_actor_trajectory_on_clock(actor,fps=8.,duration_seconds=plan.DURATION/1000)
    if replay['samples']!=frozen['trajectory']['samples']:
        raise ValueError(f'original native path replay differs: {actor.actor_id}')


def camera(role, row, width, height):
    return Camera(slot_id=row['slot_id'],role=role,origin=tuple(row['origin']),forward=tuple(row['forward']),
                  hfov_deg=row['hfov_deg'],hfov_source=row['hfov_source'],width=width,height=height)


def envelope(position, heading, height):
    points = np.array([p for phase in (0.,math.pi/2,math.pi,3*math.pi/2)
                       for p in articulated_body_points(position,height=height,heading=heading,gait_phase=phase)])
    return list(zip(points.min(axis=0),points.max(axis=0),strict=True))


def edge_support(cam, bounds):
    """Intersect a world AABB with each horizontal frustum boundary.

    Depth and vertical constraints must hold at the same feasible point.
    No partition, furniture or actor occlusion is applied.
    """
    forward,right,up = map(np.asarray,(cam.forward,cam.right,cam.up))
    origin=np.asarray(cam.origin); h=cam.width/(2*cam.focal_x); v=cam.height/(2*cam.focal_y)
    a=np.array([-forward, up-v*forward, -up-v*forward]); b=a@origin; b[0]-=1e-5
    low,high=np.asarray(bounds).T
    a=np.concatenate((a,np.eye(3),-np.eye(3)))
    b=np.concatenate((b,high,-low))
    pairs=np.array(list(combinations(range(len(a)),2)))
    output=[]
    for sign in (-1,1):
        normal=right-sign*h*forward
        # The feasible set is bounded by the box. If nonempty, its planar
        # polygon has a vertex at two active, independent inequality planes.
        matrices=np.concatenate((np.broadcast_to(normal,(len(pairs),1,3)),a[pairs]),axis=1)
        rhs=np.column_stack((np.full(len(pairs),normal@origin),b[pairs]))
        valid=np.abs(np.linalg.det(matrices))>1e-10
        vertices=np.linalg.solve(matrices[valid],rhs[valid,:,None]).reshape(-1,3)
        output.append(bool(np.any(np.all(vertices@a.T<=b+1e-9,axis=1))))
    return output


def measure(actor, cameras, fps):
    rows=[]
    trajectory=sampled_actor_trajectory_on_clock(actor,fps=fps,duration_seconds=plan.DURATION/1000)
    for sample in trajectory['samples']:
        tick=sample['source_frame']; position=sample['position_m']; heading=sample['heading_xy']
        if not sample['actor_present']:
            continue
        if abs(position[1])>.25:
            continue
        bounds=envelope(position,heading,actor.height)
        edges={role:edge_support(cam,bounds) for role,cam in cameras.items()}
        rows.append(dict(tick=tick,y_m=position[1],edges=edges))
    by={r['tick']:r['edges'] for r in rows}
    adjacent=any(t+1 in by and by[t][role][side] and by[t+1][role][side]
                 for t in by for role in cameras for side in (0,1))
    return dict(actor=actor.actor_id,band_ticks=len(rows),edge_ticks=sum(any(any(v) for v in r['edges'].values()) for r in rows),
                adjacent_same_edge=adjacent,samples=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--freeze',type=Path,required=True); args=parser.parse_args()
    raw=args.freeze.read_bytes(); f=json.loads(raw)
    for path,digest in f['bindings']['files'].items(): bound_bytes(Path(path),digest)
    source=json.loads(Path(f['plan']).read_bytes()); old=json.loads(Path(f['previous']).read_bytes())
    scope={tuple(r['key']) for r in old['cases'] if r['key'][1]!='negative'}
    groups=sorted({g for g,_ in scope})
    if len(groups)!=6 or len(scope)!=18 or set(map(tuple,f['cases']))!=scope:
        raise ValueError('scope differs')
    nominal=active_camera_payload(); rows=[]
    if nominal!=f['nominal_cameras']: raise ValueError('nominal camera payload differs')
    by={(r['group'],r['arm']):r for r in source['rows'] if r['split']=='train'}
    # Replay every selected physical path and camera binding before measurement.
    prepared=[]
    for g in groups:
        for arm,actors in reconstruct(g,source['metadata'][g]).items():
            r=by[g,arm]; spec=json.loads(bound_bytes(Path(r['spec_path']),r['spec_sha256']))
            for actor in actors: verify_path(actor,next(a for a in spec['actors'] if a['actor_id']==actor.actor_id))
            if any(spec['cameras'][role]['origin']!=nominal[role]['origin'] for role in nominal): raise ValueError('nominal lens placement differs')
            prepared.append((g,arm,actors,spec))
    for g,arm,actors,spec in prepared:
        arms={}
        for name,payload in (('original',spec['cameras']),('nominal',nominal)):
            cams={role:camera(role,value,spec['width'],spec['height']) for role,value in payload.items()}
            for fps in (8,15):
                arms[f'{name}_{fps}']=[measure(a,cams,fps) for a in actors]
        rows.append(dict(key=[g,arm],arms=arms)); print('measured',g,arm,flush=True)
    summary={}
    for name in ('original_8','original_15','nominal_8','nominal_15'):
        v=[a for r in rows for a in r['arms'][name]]
        summary[name]=dict(actors=len(v),band_ticks=sum(a['band_ticks'] for a in v),edge_ticks=sum(a['edge_ticks'] for a in v),
                           adjacent_actors=sum(a['adjacent_same_edge'] for a in v),
                           qualified_families=[g for g in groups if all(a['adjacent_same_edge'] for r in rows if r['key'][0]==g for a in r['arms'][name])])
    qualified=any(len(summary[name]['qualified_families'])>=4 for name in ('original_15','nominal_15'))
    payload=dict(freeze_sha256=hashlib.sha256(raw).hexdigest(),bindings=f['bindings'],decision='render_confirmation_warranted' if qualified else 'geometry_support_gate_failed',summary=summary,cases=rows)
    out=Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8',newline='\n') as stream: stream.write(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
