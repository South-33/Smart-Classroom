"""Measure both rigs, solve contacts, and evaluate joint surfaces before pixels."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0,str(Path(__file__).parent))
import joint_replay
import reach_plan
from surface_clearance import mesh_tree,obstacle_trees,scenery_overlaps


def write(path,payload):
    with path.open('x',encoding='utf-8') as f: json.dump(payload,f)


def run(raw,spec,output):
    trial=joint_replay.load(Path(__file__).with_name('renderer_trial.py')); r=trial._r
    inspection=joint_replay.load(Path(__file__).parents[2]/'training/inspection_view_blender.py')
    geometry={a['actor_id']:[] for a in spec['actors']}; offsets={}; builds={}; boundaries=[]; neutral_calls=0
    boxes=obstacle_trees(spec['renderer']['obstacles']); names=list(geometry); roles=len(spec['cameras'])
    def build(actor_spec,**kw):
        name=actor_spec['actor_id']; trial._target_actor=name
        value=trial._build_actor(actor_spec,**kw); builds[name]=value; return value
    def measure(**kw):
        root=trial._original_place(**kw); arm=kw['armature']; name=trial._state[arm.name]['spec']['actor_id']; sample=kw['sample']
        yaw=math.atan2(sample['heading_xy'][1],sample['heading_xy'][0]); forward=Vector((math.cos(yaw),math.sin(yaw),0)); lateral=Vector((-math.sin(yaw),math.cos(yaw),0))
        hips=[]; lengths=[]
        for leg in ('l','r'):
            h,k,a=(trial.head(arm,trial.bone(arm,f'{part}_{leg}')) for part in ('thigh','calf','foot'))
            hips.append(list(h)); lengths.append((h-k).length+(k-a).length)
            if not geometry[name]:
                d=a-root; offsets.setdefault(name,{})[leg]=(d.dot(forward),d.dot(lateral),a.z)
        geometry[name].append(dict(hips=hips,lengths=lengths,root=list(root))); return root
    def neutral_render(**_kw):
        nonlocal neutral_calls
        neutral_calls+=1; return {'FINISHED'}
    def install(place,render):
        r.bpy=inspection.Proxy(bpy,ops=inspection.Proxy(bpy.ops,render=inspection.Proxy(bpy.ops.render,render=render)))
        r._build_actor=build; r._sample_action_poses=trial._sample_action_poses; r._place_actor_on_current_pose=place; r._actor_mask_outputs=lambda *_a,**_kw: []
    install(measure,neutral_render)
    neutral=r._render_multi_actor(raw,dict(spec,output_dir=str(output/'neutral')))
    count=len(neutral['samples']); assert neutral_calls==count*roles
    schedules={}
    for a in spec['actors']:
        name=a['actor_id']; rows=geometry[name]; samples=a['trajectory']['samples']; assert len(rows)==len(samples)==count
        schedule,diagnostic=reach_plan.solve(samples,offsets[name],[q['hips'] for q in rows],[q['lengths'] for q in rows]); schedules[name]=schedule
        write(output/f'neutral-{name}.json',dict(rows=rows,offsets=offsets[name]))
        write(output/f'schedule-{name}.json',dict(schedule=schedule,diagnostic=diagnostic))
    if any(s is None for s in schedules.values()): return
    trial._state.clear(); builds.clear()
    def place(**kw):
        state=trial._state[kw['armature'].name]; name=state['spec']['actor_id']
        def planned(samples,actual_offsets):
            assert samples==state['spec']['trajectory']['samples']
            assert all(math.dist(offsets[name][leg],actual_offsets[leg])<1e-5 for leg in offsets[name]); return schedules[name]
        trial._plan=planned; return trial._place_actor_on_current_pose(**kw)
    def boundary(**_kw):
        tick,camera=divmod(len(boundaries),roles); trees={}; hashes={}; scenery=[]
        for name in names:
            v,t=joint_replay.surface(builds[name][-1]); hashes[name]=dict(mesh_sha256=hashlib.sha256(v.tobytes()).hexdigest(),vertex_count=len(v))
            if camera==0:
                trees[name]=mesh_tree(v,np.asarray(t)); scenery.extend(dict(actor=name,**row) for row in scenery_overlaps(v,trees[name],boxes))
        pairs=len(trees[names[0]].overlap(trees[names[1]])) if camera==0 else None
        boundaries.append(dict(tick=tick,camera_index=camera,actors=hashes,actor_surface_overlap_pairs=pairs,scenery=scenery if camera==0 else None)); return {'FINISHED'}
    install(place,boundary); manifest=r._render_multi_actor(raw,dict(spec,output_dir=str(output)))
    assert len(manifest['samples'])==count and len(boundaries)==count*roles
    for name in names:
        state=trial._state[builds[name][1].name]; targets,bounds=state['targets']
        write(output/f'contacts-{name}.json',dict(rows=state['rows'],bounds=bounds,targets=targets,sole_counts={n:len(v) for n,v in state['sole'].items()}))
    write(output/'boundaries.json',boundaries)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--spec',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args(sys.argv[sys.argv.index('--')+1:]); assert not a.output.exists(); raw=a.spec.read_bytes(); run(raw,json.loads(raw),a.output)
