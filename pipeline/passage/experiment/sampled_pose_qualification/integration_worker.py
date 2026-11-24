"""Verify the integrated multi-actor render loop without emitting pixels."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import bpy
import numpy as np


def load(path):
    module = importlib.util.spec_from_file_location('renderer', path)
    renderer = importlib.util.module_from_spec(module)
    module.loader.exec_module(renderer)
    return renderer


def state(actor, tick, mesh_ticks):
    _, arm, bone, _, _, _, _, _, objects = actor
    graph = bpy.context.evaluated_depsgraph_get()
    ev = arm.evaluated_get(graph)
    root = ev.matrix_world @ ev.pose.bones[bone.name].head
    bones = np.asarray([list(row) for b in sorted(ev.pose.bones, key=lambda b:b.name) for row in b.matrix])
    vertices = []
    if tick in mesh_ticks:
        for obj in sorted(objects, key=lambda o:o.name):
            ev_obj = obj.evaluated_get(graph)
            mesh = ev_obj.to_mesh()
            try:
                vertices.extend(list(ev_obj.matrix_world @ v.co-root) for v in mesh.vertices)
            finally:
                ev_obj.to_mesh_clear()
    return bones, np.asarray(vertices), np.asarray(root)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--renderer', type=Path, required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--spec', type=Path, required=True)
    p.add_argument('--result', type=Path, required=True)
    args = p.parse_args(sys.argv[sys.argv.index('--')+1:])
    spec_bytes = args.spec.read_bytes()
    spec = json.loads(spec_bytes)
    spec['output_dir'] = str(args.result.parent / (args.result.stem+'-pose-only-reference'))
    ticks = range(89)
    mesh_ticks = {0,1,39,47,49,50,60,88}
    actor_specs = spec['actors']
    assert spec['render_options']['actor_instance_masks'] is True
    assert all(len(a['trajectory']['samples'])==len(ticks) for a in actor_specs)
    reference = load(args.reference)
    actors, phases = [], []
    build = reference._build_actor

    def capture_actor(*a, **kw):
        value = build(*a, **kw)
        actors.append(value)
        return value

    class Ready(Exception):
        pass

    def stop(*_a, **_kw):
        raise Ready()

    reference._build_actor = capture_actor
    reference._configure_animated_action_time = lambda **kw: phases.append(kw)
    reference._actor_mask_outputs = stop
    try:
        reference._render_multi_actor(spec_bytes,spec)
    except Ready:
        pass
    else:
        raise RuntimeError('reference setup interception failed')
    assert len(actors)==len(phases)==len(actor_specs)
    refs = {}
    phase_values = [list(c['phases']) for c in phases]
    for i, (root,arm,bone,action,_,stride,_,_,_) in enumerate(actors):
        ad=arm.animation_data
        for track in list(ad.nla_tracks):
            ad.nla_tracks.remove(track)
        ad.use_nla=False
        ad.action=action
        for t in ticks:
            reference._place_actor_on_trajectory(route_root=root,armature=arm,root_bone=bone,stride=stride,
                phase=phase_values[i][t],sample=actor_specs[i]['trajectory']['samples'][t])
            refs[i,t]=state(actors[i],t,mesh_ticks)

    # Use the actual new renderer setup and loop. Suppress only pixel rendering
    # and mask file creation; verify both camera boundaries at every native tick.
    renderer = load(args.renderer)
    actors = []
    build = renderer._build_actor
    renderer._build_actor = capture_actor
    renderer._actor_mask_outputs = lambda *_a, **_kw: []
    spec['output_dir'] = str(args.result.parent / (args.result.stem+'-pose-only-candidate'))
    rows = []
    camera_calls = 0
    first_camera = []

    def capture_render(**_kw):
        nonlocal camera_calls, first_camera
        tick, camera = divmod(camera_calls, 2)
        if tick not in ticks or len(actors)!=len(actor_specs):
            raise RuntimeError('unexpected render-loop coverage')
        current = [state(actor,tick,mesh_ticks) for actor in actors]
        if camera == 0:
            first_camera = current
        else:
            for actual, previous in zip(current,first_camera,strict=True):
                if any(not np.array_equal(a,b) for a,b in zip(actual,previous,strict=True)):
                    raise RuntimeError('pose changed between cameras')
            for i, actual in enumerate(current):
                expected = refs[i,tick]
                if any(a.shape!=b.shape for a,b in zip(actual,expected,strict=True)):
                    raise RuntimeError('pose or mesh membership differs')
                diffs = [float(np.max(np.abs(a-b))) if a.size else None for a,b in zip(actual,expected,strict=True)]
                rows.append(dict(actor=actor_specs[i]['actor_id'],tick=tick,phase=phase_values[i][tick],
                    max_bone_difference=diffs[0],max_vertex_difference_m=diffs[1],max_root_difference_m=diffs[2],
                    pose_change_from_initial=float(np.max(np.abs(actual[0]-refs[i,0][0])))))
        camera_calls += 1
        return {'FINISHED'}

    class Proxy:
        def __init__(self, target, **overrides):
            self.target = target
            self.overrides = overrides

        def __getattr__(self, name):
            return self.overrides[name] if name in self.overrides else getattr(self.target,name)

    renderer.bpy = Proxy(bpy,ops=Proxy(bpy.ops,render=Proxy(bpy.ops.render,render=capture_render)))
    manifest = renderer._render_multi_actor(spec_bytes,spec)
    assert camera_calls==len(ticks)*2 and len(rows)==len(ticks)*len(actor_specs)
    assert all(a['animation_phase_evaluation']=='direct_action_sampled_bone_basis_on_world_frame' for a in manifest['actors'])
    for t, sample in enumerate(manifest['samples']):
        for i, actor in enumerate(sample['actors']):
            if abs(actor['animation_frame']-phase_values[i][t])>1e-6:
                raise RuntimeError('requested phase changed from direct reference')
            position = actor_specs[i]['trajectory']['samples'][t]['position_m']
            if np.max(np.abs(np.asarray(actor['root_m'][:2])-position[:2]))>1e-4:
                raise RuntimeError('physical root differs')
    args.result.write_text(json.dumps(dict(rows=rows,blender=bpy.app.version_string,camera_calls=camera_calls)),encoding='utf-8')


if __name__=='__main__':
    main()
