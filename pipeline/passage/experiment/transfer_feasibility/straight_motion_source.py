"""Prediction-blind, corrected straight-walking source qualification.

This intentionally excludes turns and holds: it is a crossing/multiplicity
and continuous occupied-negative source, not a return or retreat substitute.
"""
import argparse
import json
import math
from pathlib import Path
import random

import numpy as np
from shapely.geometry import LineString

from pipeline.passage.experiment.joint_diverse_curriculum import plan
from pipeline.passage.experiment.joint_diverse_curriculum.acquire import validate_physical, source_digest
from pipeline.passage.experiment.transfer_feasibility import motion_source
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.matched_curriculum_preflight import physical_events, layout_digest
from pipeline.passage.training.rendered_observation import build_owned_world_render_spec, discover_blender, _run_blender
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.worlds import Actor


DURATION=4000.
SEED=202611260743


def line(name,height,start,end):
    return Actor(actor_id=name,scenario='goal_walk',x=start[0],height=height,start_ms=0.,end_ms=DURATION,
                 floor_trajectory=((0.,*start),(1.,*end)))


def clear(actors,floor):
    endpoints=[np.array([[x,y] for _,x,y in a.floor_trajectory]) for a in actors]
    wall=[];pair=[];speeds=[]
    for p in endpoints:
        path=LineString(p);distance=path.distance(floor.boundary);speed=np.linalg.norm(p[1]-p[0])/4
        if not floor.covers(path) or distance<.20 or not .65<=speed<=1.2:raise ValueError('straight path clearance or speed differs')
        wall.append(float(distance));speeds.append(float(speed))
    for i,p in enumerate(endpoints):
        for q in endpoints[i+1:]:
            r=p-q;d=r[1]-r[0];u=np.clip(-np.dot(r[0],d)/max(1e-15,np.dot(d,d)),0,1);gap=np.linalg.norm(r[0]+u*d)
            if gap<.4:raise ValueError('swept actor clearance differs')
            pair.append(float(gap))
    return dict(wall_m=min(wall),pair_m=min(pair),speed_m_s=speeds)


def build(output,old_layouts):
    scene,_=reference_classroom();floor=walkable_floor(scene);door=(scene.doorway_min_x,scene.doorway_max_x);rows=[];layouts=set()
    for i in range(4):
        seed=SEED+i;rng=random.Random(seed);name=f'straight-{i:02d}';sign=1 if i%2==0 else -1
        optical=plan.camera_settings(rng,i,'train');heights=[rng.uniform(1.40,1.85) for _ in range(2)]
        # Both actors move continuously on straight paths. The crossing gap is
        # 0, 125, 250 or 375 ms, with the outside end kept inside the corridor.
        gap=(0.,125.,250.,375.)[i];center=1150. if sign==1 else 2850.;speed=.82
        def crossing(j):
            t=center+(-gap/2 if j==0 else gap/2);x=(2.04,2.70)[j]+rng.uniform(-.035,.035)
            return line(('first','second')[j],heights[j],(x,sign*speed*(-t/1000)),(x,sign*speed*(4-t/1000)))
        first,second=crossing(0),crossing(1)
        # Same-side pass-bys on opposite sides, never reverse or stop. Two
        # families include a normal component without a physical crossing.
        # The second walks on the source side and is the matched mixed-arm
        # substitution; first remains exactly identical in positive/mixed.
        def passby(j):
            side=-sign if j==1 else sign
            if i>=2:
                ys=(side*.37,side*1.27)
            else:ys=(side*.80,side*.80)
            # Left-to-right pass-by arrives near the aisle late; avoid the
            # first crossing's source path with an exact swept check.
            return line(('first','second')[j],heights[j],(-.85,ys[0]),(2.85,ys[1]))
        n1,n2=passby(0),passby(1)
        for arm,actors,expected in [('positive',(first,second),2),('mixed',(first,n2),1),('negative',(n1,n2),0)]:
            clearance=clear(actors,floor);folder=output/name/arm/'render'
            s=build_owned_world_render_spec(output_dir=folder,actors=actors,fps=16.,width=320,height=240,
                                            clip='Walk_Loop',animation_phase_seed=seed,post_world_tail_ms=0.)
            for role in ('inside','outside'):
                c=s['cameras'][role];x,y,z=c['forward'];yaw=math.atan2(y,x)+math.radians(optical[f'{role}_yaw_deg']);pitch=math.asin(z)+math.radians(optical[f'{role}_pitch_delta_deg'])
                c['forward']=[math.cos(yaw)*math.cos(pitch),math.sin(yaw)*math.cos(pitch),math.sin(pitch)];c['hfov_deg']=optical[f'{role}_hfov_deg'];c['hfov_source']+='; independent straight source variation'
            s['render_options']={**s.get('render_options',{}),'actor_instance_masks':True};s['renderer']={'purpose':'straight_motion_source_v1'}
            layout=layout_digest(s);events=physical_events(s,door)
            if layout in old_layouts or len(events)!=expected:raise ValueError('layout or truth differs')
            if arm=='positive':
                if layout in layouts or abs(abs(events[0]['timestamp_ms']-events[1]['timestamp_ms'])-gap)>.001:raise ValueError('close source differs')
                layouts.add(layout)
            rows.append(dict(key=[name,arm],layout_sha256=layout,events=events,clearance=clearance,spec=s))
    return rows


def write_plan(path,old):
    rows=build(path.parent,{r['layout_sha256'] for r in old['rows']})
    for r in rows:
        p=path.parent.joinpath(*r['key'],'render-spec.json');p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(r.pop('spec'),sort_keys=True,indent=2)+'\n')
        r.update(spec_path=p.as_posix(),spec_sha256=sha256_file(p))
    with path.open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(dict(seed=SEED,rows=rows),indent=2)+'\n')


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    rows=bound_json(f['plan'],f['bindings']['files'][f['plan']])['rows'];cases=[]
    for r in rows:
        spec=bound_json(r['spec_path'],r['spec_sha256']);folder=Path(spec['output_dir']);print('render',r['key'],flush=True)
        _run_blender(discover_blender(),Path(r['spec_path']));m=json.loads((folder/'render-manifest.json').read_bytes());physical=validate_physical(r,spec,m);integrity=validate_visible_actor_masks(folder,m);boxes=integrity.pop('visible_boxes');by={}
        for b in boxes:
            if b['visible_pixels']>0:by.setdefault((spec['actors'][b['actor_index']]['actor_id'],b['role']),set()).add(b['source_frame'])
        visible={a['actor_id']:{role:len(by.get((a['actor_id'],role),set())) for role in spec['cameras']} for a in spec['actors']}
        c={**r,'source_sha256':source_digest(folder,m),'physical':physical,'mask_integrity':integrity,'visible_ticks':visible};cases.append(c)
        print(r['key'],visible,flush=True)
    motion_source.require_motion_sources(cases)
    summary=dict(scenes=len(cases),events=sum(len(c['events']) for c in cases),layouts=len({c['layout_sha256'] for c in cases}),
                 visible_actors=sum(max(v.values())>=8 for c in cases for v in c['visible_ticks'].values()),actors=sum(len(c['visible_ticks']) for c in cases),
                 occupied_negative_scenes=sum(c['key'][1]=='negative' and all(max(v.values())>=8 for v in c['visible_ticks'].values()) for c in cases))
    gate=dict(source=len(cases)==12 and summary['layouts']==4 and summary['events']==12,visibility=summary['visible_actors']==24 and summary['occupied_negative_scenes']==4)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,cases=cases,decision='straight_source_pass' if all(gate.values()) else 'straight_source_reject')
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path);p.add_argument('--plan',type=Path);p.add_argument('--old-plan',type=Path);p.add_argument('--old-sha256');a=p.parse_args()
    if a.freeze:run(a.freeze)
    else:write_plan(a.plan,bound_json(a.old_plan,a.old_sha256))
