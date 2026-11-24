"""Opt-in idle/walk blend, retaining the actual renderer loop for inspection."""
import importlib.util
import json
import math
from pathlib import Path

import bpy
from mathutils import Matrix

_path = Path(__file__).parents[2] / 'training/rendered_observation_blender.py'
_spec = importlib.util.spec_from_file_location('actual_renderer', _path)
_r = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_r)
_original_build = _r._build_actor
_original_sample = _r._sample_action_poses
_original_place = _r._place_actor_on_current_pose
_root_position = _r._root_position
_actor_mask_outputs = _r._actor_mask_outputs
_state = {}


def _build_actor(spec, **kw):
    before = set(bpy.data.actions)
    result = _original_build(spec, **kw)
    arm = result[1]
    idle = [a for a in bpy.data.actions if a not in before and
            (a.name == 'Idle_Loop' or a.name.startswith('Idle_Loop.'))]
    if len(idle) != 1:
        raise RuntimeError('expected one owned idle action')
    _state[arm.name] = dict(spec=spec, idle=idle[0], rows=[], weights=[])
    return result


def weights(samples):
    """Three-tick smooth start/stop envelope; moving turns retain walk action."""
    moving = [False]+[b['path_distance_m']-a['path_distance_m']>1e-6
                      for a,b in zip(samples,samples[1:])]
    result = [0.]*len(samples)
    i = 0
    while i<len(samples):
        if not moving[i]:
            i += 1
            continue
        end = i
        while end+1<len(samples) and moving[end+1]:
            end += 1
        for t in range(i,end+1):
            x = min(1.,(t-i+1)/3,(end-t+1)/3)
            result[t] = x*x*(3-2*x)
        i = end+1
    return result


def _sample_action_poses(*,armature,action,phases,timeline_frames):
    state = _state[armature.name]
    spec = state['spec']
    if spec.get('pose_trial') != 'idle_blend':
        state['weights'] = [1.]*len(phases)
        return _original_sample(armature=armature,action=action,phases=phases,timeline_frames=timeline_frames)
    samples = spec['trajectory']['samples']
    w = weights(samples)
    state['weights'] = w
    idle = state['idle']
    start,end = map(float,idle.frame_range)
    fps = float(spec['clip_fps'])
    idle_phases = [start+(float(s['timestamp_ms'])*fps/1000)%(end-start) for s in samples]
    idle_poses = _original_sample(armature=armature,action=idle,phases=idle_phases,timeline_frames=timeline_frames)
    walk_poses = _original_sample(armature=armature,action=action,phases=phases,timeline_frames=timeline_frames)
    output = []
    for a,b,f in zip(idle_poses,walk_poses,w,strict=True):
        if a.keys()!=b.keys():
            raise RuntimeError('pose bone membership differs')
        if f==0 or f==1:
            output.append(a if f==0 else b)
            continue
        pose = {}
        for name in a:
            loc,rot,scale = a[name].decompose()
            loc2,rot2,scale2 = b[name].decompose()
            pose[name] = Matrix.LocRotScale(loc.lerp(loc2,f),rot.slerp(rot2,f),scale.lerp(scale2,f))
        output.append(pose)
    return output


def _place_actor_on_current_pose(**kw):
    root = _original_place(**kw)
    arm = kw['armature']
    state = _state[arm.name]
    graph = bpy.context.evaluated_depsgraph_get()
    ev = arm.evaluated_get(graph)
    feet = {}
    for name in ('foot_l','foot_r'):
        matches = [b for b in ev.pose.bones if b.name.casefold()==name]
        if len(matches)!=1:
            raise RuntimeError(f'expected one foot bone {name}')
        bone = matches[0]
        feet[name] = dict(head=list(ev.matrix_world@bone.head),tail=list(ev.matrix_world@bone.tail))
    if any(not math.isfinite(v) for foot in feet.values() for p in foot.values() for v in p):
        raise RuntimeError('nonfinite ankle position')
    state['rows'].append(dict(tick=len(state['rows']),root_m=list(root),feet=feet))
    return root


def _render_multi_actor(raw,spec):
    # The inspection worker replaces these two boundary hooks on this module.
    _r.bpy = bpy
    _r._build_actor = _build_actor
    _r._actor_mask_outputs = _actor_mask_outputs
    _r._sample_action_poses = _sample_action_poses
    _r._place_actor_on_current_pose = _place_actor_on_current_pose
    result = _r._render_multi_actor(raw,spec)
    data = {v['spec']['actor_id']:dict(rows=v['rows'],weights=v['weights']) for v in _state.values()}
    (Path(spec['output_dir'])/'feet.json').write_text(json.dumps(data),encoding='utf-8')
    return result
