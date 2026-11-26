"""Corrected native-clock training-source expansion for short local continuation.

Straight walking only: no turn, retreat, return or natural-gait claim.
Every preselected scene remains in the source qualification denominator.
"""
import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
import random

import numpy as np
from shapely.geometry import LineString

from pipeline.passage.experiment.joint_diverse_curriculum.acquire import source_digest, validate_physical, publish
from pipeline.passage.experiment.joint_diverse_curriculum.plan import camera_settings
from pipeline.passage.experiment.transfer_feasibility import motion_source
from pipeline.passage.experiment.transfer_feasibility.native_interval_capacity import clock_intervals
from pipeline.passage.experiment.transfer_feasibility.observed_transition_intervals import compare
from pipeline.passage.experiment.transfer_feasibility.production_cohort import bound_json
from pipeline.passage.training.actor_masks import validate_visible_actor_masks
from pipeline.passage.training.classroom_scene import reference_classroom
from pipeline.passage.training.crowd_motion import walkable_floor
from pipeline.passage.training.matched_curriculum_preflight import layout_digest, physical_events
from pipeline.passage.training.rendered_observation import build_owned_world_render_spec, discover_blender, _run_blender
from pipeline.passage.training.source_binding import sha256_file
from pipeline.passage.training.worlds import Actor


SEED=202611260900


def actor(name,height,start,end,duration):
    return Actor(actor_id=name,scenario='goal_walk',x=start[0],height=height,start_ms=0.,end_ms=duration*1000,
                 floor_trajectory=((0.,*start),(1.,*end)))


def clearance(actors,floor,duration):
    paths=[np.asarray([(x,y) for _,x,y in a.floor_trajectory]) for a in actors]
    walls=[];speeds=[];pairs=[]
    for p in paths:
        line=LineString(p);wall=line.distance(floor.boundary);speed=float(np.linalg.norm(p[1]-p[0])/duration)
        if not floor.covers(line) or wall<.2 or not .65<=speed<=1.2:
            raise ValueError(f'linear path fails clearance/speed: {p}, {wall}, {speed}')
        walls.append(wall);speeds.append(speed)
    for p,q in itertools.combinations(paths,2):
        r=p-q;d=r[1]-r[0]
        u=np.clip(-np.dot(r[0],d)/max(1e-15,np.dot(d,d)),0,1)
        gap=float(np.linalg.norm(r[0]+u*d))
        if gap<.4:raise ValueError(f'swept actor gap {gap}')
        pairs.append(gap)
    return dict(wall_m=min(walls),pair_m=min(pairs),speed_m_s=speeds)


def build(output,old_layouts):
    scene,_=reference_classroom();floor=walkable_floor(scene);door=(scene.doorway_min_x,scene.doorway_max_x)
    rows=[];layouts=set()
    for i in range(4):
        rng=random.Random(SEED+i);name=f'continuation-{i:02d}';sign=1 if i%2==0 else -1
        optical=camera_settings(rng,i,'train');heights=[rng.uniform(1.36,1.86) for _ in range(3)]
        xs=[2.02+rng.uniform(-.03,.03),2.71+rng.uniform(-.03,.03)]
        gap=(0.,125.,250.,375.)[i]
        def cross(j,direction,t,speed):
            return actor(('first','second')[j],heights[j],(xs[j],-direction*speed*t),
                         (xs[j],direction*speed*(4-t)),4)
        center=1.15 if sign==1 else 2.85
        speed=.82+rng.uniform(0,.04)
        pos=(cross(0,sign,center-gap/2000,speed),cross(1,sign,center+gap/2000,speed))
        # At .65m/s, co-timed opposite traversals fit the existing hallway
        # extent without stopping or extending its physical geometry.
        cf_gap=0. if i%2==0 else .125
        cf=(cross(0,sign,2-cf_gap/2,.65),cross(1,-sign,2+cf_gap/2,.65))
        nuisance=actor('passby',heights[2],(-2.65,2.6),(.15,2.6),4)
        if i%2: nuisance=actor('passby',heights[2],(.15,2.6),(-2.65,2.6),4)
        # Two long, separate inside lanes and a hallway pass-by. No turn,
        # teleport, hold, or clip reset. Inspect occupancy after rendering.
        a=((-2.9,2.5),(2.6,2.5));b=((2.6,3.35),(-2.9,3.35));c=((-3.1,-.82),(2.6,-.82))
        if i%2:a=a[::-1];b=b[::-1];c=c[::-1]
        neg=tuple(actor(n,h,*p,8) for n,h,p in zip(('first','second','passby'),heights,(a,b,c),strict=True))
        for arm,actors,duration,expected in (('positive',(*pos,nuisance),4,2),
                                             ('counterflow',(*cf,nuisance),4,2),
                                             ('negative',neg,8,0)):
            geometry=clearance(actors,floor,duration)
            folder=output/name/arm/'render'
            s=build_owned_world_render_spec(output_dir=folder,actors=actors,fps=16.,width=320,height=240,
                                            clip='Walk_Loop',animation_phase_seed=SEED+i,post_world_tail_ms=0.)
            for role in ('inside','outside'):
                cam=s['cameras'][role];x,y,z=cam['forward']
                yaw=math.atan2(y,x)+math.radians(optical[f'{role}_yaw_deg'])
                pitch=math.asin(z)+math.radians(optical[f'{role}_pitch_delta_deg'])
                cam['forward']=[math.cos(yaw)*math.cos(pitch),math.sin(yaw)*math.cos(pitch),math.sin(pitch)]
                cam['hfov_deg']=optical[f'{role}_hfov_deg'];cam['hfov_source']+='; continuation training variation'
            s['render_options']={**s.get('render_options',{}),'actor_instance_masks':True}
            s['renderer']={'purpose':'continuation_training_source_v1'}
            layout=layout_digest(s);events=physical_events(s,door)
            if layout in old_layouts or len(events)!=expected:raise ValueError('source layout/truth differs')
            if arm=='positive':
                if layout in layouts or abs(abs(events[0]['timestamp_ms']-events[1]['timestamp_ms'])-gap)>.001:
                    raise ValueError('close source differs')
                layouts.add(layout)
            if arm=='counterflow' and {e['direction'] for e in events}!={'entry','exit'}:raise ValueError('counterflow differs')
            rows.append(dict(key=[name,arm],layout_sha256=layout,events=events,clearance=geometry,spec=s))
    return rows


def write_plan(path,old_layouts):
    rows=build(path.parent,old_layouts)
    for r in rows:
        p=path.parent.joinpath(*r['key'],'render-spec.json');p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(r.pop('spec'),sort_keys=True,indent=2)+'\n')
        r.update(spec_path=p.as_posix(),spec_sha256=sha256_file(p))
    with path.open('x',encoding='utf-8',newline='\n') as h:h.write(json.dumps(dict(seed=SEED,rows=rows),indent=2)+'\n')


def visibility(spec,boxes,events):
    ticks=defaultdict(set);roles=defaultdict(lambda:defaultdict(set))
    for b in boxes:
        if b['visible_pixels']<=0:continue
        actor_id=spec['actors'][b['actor_index']]['actor_id'];role=b['role'];t=b['source_frame']
        ticks[actor_id,role].add(t);roles[actor_id][t].add(role)
    extent=round(spec['duration_seconds']*spec['fps'])+1
    counts={a['actor_id']:{role:len(ticks[a['actor_id'],role]) for role in spec['cameras']} for a in spec['actors']}
    occupied={r:set().union(*(ticks[a['actor_id'],r] for a in spec['actors'])) for r in spec['cameras']}
    simultaneous={r:sum(sum(t in ticks[a['actor_id'],r] for a in spec['actors'])>=2 for t in range(extent)) for r in spec['cameras']}
    role_score=Counter()
    for a in spec['actors']:
        name=a['actor_id'];truth=[e for e in events if e['actor_id']==name]
        result=compare(truth,clock_intervals(roles[name],1000/spec['fps']),125)
        role_score.update({k:result[k] for k in ('tp','fp','fn')})
    return dict(visible_ticks=counts,occupied_ticks={r:len(v) for r,v in occupied.items()},
                simultaneous_ticks=simultaneous,clock_ticks=extent,role_score=dict(role_score),
                continuous_single=any(len(v)==extent for v in occupied.values()),
                continuous_any=len(set().union(*occupied.values()))==extent)


def qualify(row,freeze_sha):
    spec=bound_json(row['spec_path'],row['spec_sha256']);folder=Path(spec['output_dir'])
    checkpoint=Path(row['spec_path']).parent/'source.json'
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_bytes());case=saved['case']
        if saved['freeze_sha256']!=freeze_sha or case['spec_sha256']!=row['spec_sha256']:
            raise ValueError('source checkpoint differs')
        manifest=json.loads((folder/'render-manifest.json').read_bytes())
        if source_digest(folder,manifest)!=case['source_sha256']:raise ValueError('source bytes differ')
        return case
    print('render',row['key'],flush=True)
    _run_blender(discover_blender(),Path(row['spec_path']))
    manifest=json.loads((folder/'render-manifest.json').read_bytes())
    physical=validate_physical(row,spec,manifest)
    integrity=validate_visible_actor_masks(folder,manifest);boxes=integrity.pop('visible_boxes')
    case=dict(row,source_sha256=source_digest(folder,manifest),physical=physical,mask_integrity=integrity,
              visibility=visibility(spec,boxes,row['events']))
    publish(checkpoint,dict(freeze_sha256=freeze_sha,case=case))
    return case


def qualification(cases, planned):
    """Report observed scope and whether any frozen gate is unreachable."""
    summary={}; gates={}
    for arm in ('positive','counterflow','negative'):
        cs=[c for c in cases if c['key'][1]==arm]
        expected=[r for r in planned if r['key'][1]==arm]
        remaining=len(expected)-len(cs)
        role_score=Counter()
        for c in cs:role_score.update(c['visibility']['role_score'])
        summary[arm]=s=dict(scenes=len(cs),planned_scenes=len(expected),
                            events=sum(len(c['events']) for c in cs),
                            actors=sum(len(c['visibility']['visible_ticks']) for c in cs),
                            visible_actors=sum(max(v.values())>=8 for c in cs for v in c['visibility']['visible_ticks'].values()),
                            continuous_single=sum(c['visibility']['continuous_single'] for c in cs),
                            continuous_any=sum(c['visibility']['continuous_any'] for c in cs),
                            simultaneous_ticks=sum(sum(c['visibility']['simultaneous_ticks'].values()) for c in cs),
                            role_score=dict(role_score))
        gates[arm+'_visibility']=False if s['actors']!=s['visible_actors'] else True if not remaining else None
        gates[arm+'_competition']=True if s['simultaneous_ticks']>=32 else False if not remaining else None
        if arm=='negative':
            gates['occupancy']=False if s['continuous_single']!=len(cs) else True if not remaining else None
        else:
            tp=role_score['tp']
            gates[arm+'_crossing_capacity']=True if tp>=6 else False if tp+2*remaining<6 else None
    gates['scope']=None if len(cases)<len(planned) else (
        len(cases)==12 and len({c['layout_sha256'] for c in cases})==4
        and sum(s['events'] for s in summary.values())==16)
    return summary,gates


def run(path):
    f=json.loads(path.read_bytes());digest=sha256_file(path)
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for p,h in f['bindings']['files'].items():
        if sha256_file(Path(p))!=h:raise ValueError('binding differs: '+p)
    rows=bound_json(f['plan'],f['bindings']['files'][f['plan']])['rows']
    if len(rows)!=12 or Counter(r['key'][1] for r in rows)!=dict(positive=4,counterflow=4,negative=4):
        raise ValueError('planned scope differs')
    cases=[]
    # The strict negative occupancy gate can reject on its first failure.
    for r in sorted(rows,key=lambda r:r['key'][1]!='negative'):
        c=qualify(r,digest);cases.append(c);print(c['key'],c['visibility'],flush=True)
        _,gate=qualification(cases,rows)
        if False in gate.values():
            print('frozen gate unreachable',gate,flush=True)
            break
    sources=motion_source.require_motion_sources(cases)
    if any(s.fps!=16 for s in sources.values()):raise ValueError('native scope differs')
    summary,gate=qualification(cases,rows)
    result=dict(freeze_sha256=digest,bindings=f['bindings'],summary=summary,gate=gate,cases=cases,
                unrendered=[r['key'] for r in rows if tuple(r['key']) not in sources],
                decision='continuation_training_source_pass' if all(gate.values()) else 'continuation_training_source_reject')
    raw=json.dumps(result,indent=2,allow_nan=False)+'\n'
    with Path(f['result_path']).open('x',encoding='utf-8',newline='\n') as h:h.write(raw)
    print(json.dumps(dict(summary=summary,gate=gate,decision=result['decision']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)

