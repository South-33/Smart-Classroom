"""Measure neutral rig geometry, plan support, replay the frozen contact evaluator."""
import json
import math
from pathlib import Path

import bpy
from mathutils import Vector

from importlib.util import spec_from_file_location,module_from_spec


def load(name):
    spec=spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
    module=module_from_spec(spec); spec.loader.exec_module(module)
    return module


trial=load('renderer_trial')
solver=load('reach_plan')
_r=trial._r
_actor_mask_outputs=trial._actor_mask_outputs
_root_position=trial._root_position


def _render_multi_actor(raw,spec):
    # First traverse the actual renderer loop with the neutral lower-body pose.
    # Suppress pixel and mask output in both passes; no alternate physical clock.
    folder=Path(spec['output_dir']); ref=dict(spec,output_dir=str(folder/'neutral'))
    trial._target_actor=spec.get('renderer',{}).get('contact_actor','second')
    original=trial._original_place; geometry=[]; offsets={}
    def measure(**kw):
        root=original(**kw); arm=kw['armature']; state=trial._state.get(arm.name)
        if state is None: return root
        sample=kw['sample']; yaw=math.atan2(sample['heading_xy'][1],sample['heading_xy'][0]); forward=Vector((math.cos(yaw),math.sin(yaw),0)); lateral=Vector((-math.sin(yaw),math.cos(yaw),0))
        hips=[]; lengths=[]
        for name in ('l','r'):
            h,k,a=(trial.head(arm,trial.bone(arm,f'{part}_{name}')) for part in ('thigh','calf','foot'))
            hips.append(list(h)); lengths.append((h-k).length+(k-a).length)
            if not geometry:
                d=a-root; offsets[name]=(d.dot(forward),d.dot(lateral),a.z)
        geometry.append(dict(hips=hips,lengths=lengths,root=list(root)))
        return root
    _r.bpy=bpy; _r._build_actor=trial._build_actor; _r._actor_mask_outputs=_actor_mask_outputs
    _r._sample_action_poses=trial._sample_action_poses; _r._place_actor_on_current_pose=measure
    _r._render_multi_actor(raw,ref)
    samples=next(a['trajectory']['samples'] for a in spec['actors'] if a['actor_id']==trial._target_actor)
    assert len(geometry)==len(samples)
    (folder/'neutral_geometry.json').write_text(json.dumps(dict(rows=geometry,offsets=offsets)),encoding='utf-8')
    schedule,diagnostic=solver.solve(samples,offsets,[r['hips'] for r in geometry],[r['lengths'] for r in geometry])
    (folder/'schedule.json').write_text(json.dumps(dict(diagnostic=diagnostic,schedule=schedule)),encoding='utf-8')
    if schedule is None:
        return json.loads((folder/'neutral/render-manifest.json').read_bytes())
    trial._state.clear()
    def planned(actual_samples,actual_offsets):
        assert actual_samples==samples
        assert all(math.dist(offsets[n],actual_offsets[n])<1e-5 for n in offsets)
        return schedule
    trial._plan=planned; trial.bpy=bpy; trial._actor_mask_outputs=_actor_mask_outputs
    return trial._render_multi_actor(raw,spec)
