"""Geometric support-foot trial on the existing renderer's physical clock."""
import importlib.util
import json
import math
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


def load(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_r=load(Path(__file__).parents[2]/'training/rendered_observation_blender.py')
_plan=load(Path(__file__).with_name('plan.py')).plan
_original_build=_r._build_actor
_original_sample=_r._sample_action_poses
_original_place=_r._place_actor_on_current_pose
_root_position=_r._root_position
_actor_mask_outputs=_r._actor_mask_outputs
_state={}
_target_actor='second'


def _build_actor(spec,**kw):
    before=set(bpy.data.actions)
    value=_original_build(spec,**kw)
    if spec['actor_id']==_target_actor:
        idle=[a for a in bpy.data.actions if a not in before and
              (a.name=='Idle_Loop' or a.name.startswith('Idle_Loop.'))]
        if len(idle)!=1:
            raise RuntimeError('missing owned idle action')
        _state[value[1].name]=dict(spec=spec,idle=idle[0],objects=value[-1],rows=[])
    return value


def _sample_action_poses(*,armature,action,phases,timeline_frames):
    state=_state.get(armature.name)
    if state is None:
        return _original_sample(armature=armature,action=action,phases=phases,timeline_frames=timeline_frames)
    spec=state['spec']; idle=state['idle']; start,end=map(float,idle.frame_range)
    samples=spec['trajectory']['samples']; fps=float(spec['clip_fps'])
    ip=[start+(float(s['timestamp_ms'])*fps/1000)%(end-start) for s in samples]
    poses=_original_sample(armature=armature,action=idle,phases=ip,timeline_frames=timeline_frames)
    walk=_original_sample(armature=armature,action=action,phases=phases,timeline_frames=timeline_frames)
    # Retain authored upper-body swing; lower body and pelvis use the idle rig
    # as a neutral base for world-space geometric stepping.
    for t,(a,b) in enumerate(zip(poses,walk,strict=True)):
        step=0. if t==0 else samples[t]['path_distance_m']-samples[t-1]['path_distance_m']
        f=min(1.,max(0.,step/.10))
        for name in a:
            if not any(k in name.casefold() for k in ('spine','clavicle','arm','hand','neck','head','finger','thumb')):
                continue
            loc,rot,scale=a[name].decompose(); loc2,rot2,scale2=b[name].decompose()
            a[name]=Matrix.LocRotScale(loc.lerp(loc2,f),rot.slerp(rot2,f),scale.lerp(scale2,f))
    return poses


def bone(arm,name):
    b=[b for b in arm.pose.bones if b.name.casefold()==name]
    if len(b)!=1:
        raise RuntimeError(f'expected one {name} bone')
    return b[0]


def head(arm,b):
    return arm.matrix_world@b.head


def set_world(arm,b,m):
    b.matrix=arm.matrix_world.inverted()@m
    bpy.context.view_layer.update()


def aim(arm,b,current,target):
    origin=head(arm,b)
    rotation=(current-origin).rotation_difference(target-origin)
    m=arm.matrix_world@b.matrix
    set_world(arm,b,Matrix.Translation(origin)@rotation.to_matrix().to_4x4()@Matrix.Translation(-origin)@m)


def mesh_data(objects):
    graph=bpy.context.evaluated_depsgraph_get(); data={}
    for obj in objects:
        ev=obj.evaluated_get(graph); mesh=ev.to_mesh()
        try:
            data[obj.name]=[ev.matrix_world@v.co for v in mesh.vertices]
        finally:
            ev.to_mesh_clear()
    return data


def _place_actor_on_current_pose(**kw):
    root=_original_place(**kw); arm=kw['armature']; state=_state.get(arm.name)
    if state is None:
        return root
    t=len(state['rows']); sample=kw['sample']; yaw=math.atan2(sample['heading_xy'][1],sample['heading_xy'][0]); forward=Vector((math.cos(yaw),math.sin(yaw),0)); lateral=Vector((-math.sin(yaw),math.cos(yaw),0))
    legs={name:tuple(bone(arm,f'{part}_{name}') for part in ('thigh','calf','foot')) for name in ('l','r')}
    pelvis=bone(arm,'pelvis')
    if t==0:
        offsets={}; orientation={}; mesh=mesh_data(state['objects']); sole={name:[] for name in legs}
        for name,(_,_,foot) in legs.items():
            q=head(arm,foot); delta=q-root; offsets[name]=(delta.dot(forward),delta.dot(lateral),q.z)
            orientation[name]=(arm.matrix_world@foot.matrix).to_3x3().copy()
        # Identify material sole points by low idle geometry and skin weights.
        lowest=min(v.z for points in mesh.values() for v in points)
        for obj in state['objects']:
            groups={g.index:g.name.casefold() for g in obj.vertex_groups}
            points=mesh[obj.name]
            if len(points)!=len(obj.data.vertices):
                raise RuntimeError('mesh topology differs')
            for v in obj.data.vertices:
                if points[v.index].z>lowest+.012:
                    continue
                for name in legs:
                    weight=sum(g.weight for g in v.groups if groups[g.group] in (f'foot_{name}',f'ball_{name}',f'ball_leaf_{name}'))
                    if weight>.5:
                        sole[name].append((obj.name,v.index))
        if any(not points for points in sole.values()):
            raise RuntimeError(f'cannot identify weighted idle sole points: {sole}')
        state.update(targets=_plan(state['spec']['trajectory']['samples'],offsets),orientation=orientation,initial_yaw=yaw,sole=sole,previous_sole={})
    targets,bounds=state['targets']; target=targets[t]
    # Move only the pelvis vertically when required for reach, never the physical root.
    drop=0.
    for name,(thigh,calf,foot) in legs.items():
        hip,knee,ankle=(head(arm,b) for b in (thigh,calf,foot)); goal=Vector(target[name]['position']); length=(hip-knee).length+(knee-ankle).length-.012
        xy=(hip-goal).xy.length
        allowed=math.sqrt(max(0.,length**2-xy**2))
        drop=max(drop,hip.z-goal.z-allowed)
    drop=min(.12,max(0.,drop))
    if drop:
        m=arm.matrix_world@pelvis.matrix; m.translation.z-=drop; set_world(arm,pelvis,m)
    detail={}
    for name,(thigh,calf,foot) in legs.items():
        hip,knee,ankle=(head(arm,b) for b in (thigh,calf,foot)); a=(hip-knee).length; b=(knee-ankle).length
        goal=Vector(target[name]['position']); direction=goal-hip; distance=direction.length
        if distance<1e-6:
            raise RuntimeError('degenerate leg target')
        unit=direction.normalized(); d=max(abs(a-b)+1e-5,min(distance,a+b-1e-5))
        along=(a*a-b*b+d*d)/(2*d); bend=math.sqrt(max(0.,a*a-along*along)); pole=forward-unit*forward.dot(unit)
        if pole.length<1e-5: pole=lateral-unit*lateral.dot(unit)
        new_knee=hip+unit*along+pole.normalized()*bend
        aim(arm,thigh,knee,new_knee); aim(arm,calf,head(arm,foot),hip+unit*d)
        reached=head(arm,foot); m=(Matrix.Rotation(target[name]['yaw']-state['initial_yaw'],3,'Z')@state['orientation'][name]).to_4x4(); m.translation=reached; set_world(arm,foot,m)
        detail[name]=dict(target=target[name],ankle=list(head(arm,foot)),reach_error_m=(head(arm,foot)-goal).length,
                          knee_flexion_deg=math.degrees(math.pi-math.acos(max(-1.,min(1.,(a*a+b*b-d*d)/(2*a*b))))))
    mesh=mesh_data(state['objects']); ground=min(v.z for points in mesh.values() for v in points)
    for name,info in detail.items():
        points=[mesh[obj][i] for obj,i in state['sole'][name]]; previous=state['previous_sole'].get(name)
        info['sole_z_range_m']=[min(p.z for p in points),max(p.z for p in points)]
        info['planted_step_m']=max((p-q).length for p,q in zip(points,previous[1],strict=True)) if previous and previous[0] and target[name]['stance'] and target[name]['position']==targets[t-1][name]['position'] else None
        state['previous_sole'][name]=(target[name]['stance'],points)
    actual=_root_position(arm,kw['root_bone']); state['rows'].append(dict(tick=t,root_error_m=(actual-root).length,pelvis_drop_m=drop,ground_min_z_m=ground,feet=detail))
    return actual


def _render_multi_actor(raw,spec):
    global _target_actor
    _target_actor=spec.get('renderer',{}).get('contact_actor','second')
    _r.bpy=bpy; _r._build_actor=_build_actor; _r._actor_mask_outputs=_actor_mask_outputs
    _r._sample_action_poses=_sample_action_poses; _r._place_actor_on_current_pose=_place_actor_on_current_pose
    result=_r._render_multi_actor(raw,spec)
    state=next(iter(_state.values())); targets,bounds=state['targets']
    (Path(spec['output_dir'])/'contacts.json').write_text(json.dumps(dict(rows=state['rows'],bounds=bounds,targets=targets,sole_counts={n:len(v) for n,v in state['sole'].items()})),encoding='utf-8')
    return result
