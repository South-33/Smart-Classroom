"""Blender-only evaluation trial; does not render or modify frozen inputs."""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--renderer', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--mechanisms', nargs='+', choices=['owned_strip','sampled_basis'], required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    module = importlib.util.spec_from_file_location('renderer', args.renderer)
    r = importlib.util.module_from_spec(module)
    module.loader.exec_module(r)
    spec_bytes = args.spec.read_bytes()
    spec = json.loads(spec_bytes)
    spec['output_dir'] = str(args.result.parent/'unused-render')
    started = time.perf_counter()
    actors, phases = [], []
    build = r._build_actor
    configure = r._configure_animated_action_time

    def capture_actor(*a, **kw):
        value = build(*a, **kw)
        actors.append(value)
        return value

    def capture_phase(**kw):
        phases.append(kw)

    class Ready(Exception):
        pass

    def stop(*_a, **_kw):
        raise Ready()

    r._build_actor = capture_actor
    r._configure_animated_action_time = capture_phase
    r._actor_mask_outputs = stop
    assert spec['render_options']['actor_instance_masks'] is True
    try:
        r._render_multi_actor(spec_bytes, spec)
    except Ready:
        pass
    else:
        raise RuntimeError('setup interception failed')
    assert len(actors)==len(phases)==len(spec['actors'])
    scene = bpy.context.scene
    ticks = range(len(phases[0]['phases']))
    mesh_ticks = {0, 1, 39, 47, 49, 50, 60, 88}

    def state(i, tick):
        _, arm, bone, _, _, _, _, _, objects = actors[i]
        graph = bpy.context.evaluated_depsgraph_get()
        ev = arm.evaluated_get(graph)
        root = ev.matrix_world @ ev.pose.bones[bone.name].head
        bones = np.asarray([list(row) for b in ev.pose.bones for row in b.matrix], dtype=np.float64)
        vertices = []
        if tick in mesh_ticks:
            for obj in objects:
                mesh_obj = obj.evaluated_get(graph)
                mesh = mesh_obj.to_mesh()
                try:
                    vertices.extend(list(mesh_obj.matrix_world @ v.co - root) for v in mesh.vertices)
                finally:
                    mesh_obj.to_mesh_clear()
        return bones, np.asarray(vertices), np.asarray(root)

    # Direct action is an independent pose reference for each actor and tick.
    setup_seconds = time.perf_counter()-started
    reference_started = time.perf_counter()
    refs, basis = {}, {}
    for i, (root, arm, bone, action, _, stride, _, _, _) in enumerate(actors):
        ad = arm.animation_data
        for track in list(ad.nla_tracks):
            ad.nla_tracks.remove(track)
        ad.use_nla = False
        ad.action = action
        for t in ticks:
            r._place_actor_on_trajectory(route_root=root,armature=arm,root_bone=bone,stride=stride,
                phase=phases[i]['phases'][t],sample=spec['actors'][i]['trajectory']['samples'][t])
            refs[i,t] = state(i,t)
            basis[i,t] = {b.name:b.matrix_basis.copy() for b in arm.pose.bones}

    reference_seconds = time.perf_counter()-reference_started
    def owned_strip():
        for i, (_, arm, _, action, _, _, _, _, _) in enumerate(actors):
            ad = arm.animation_data_create()
            ad.action = action
            ad.use_nla = True
            configure(**phases[i])
            strip = ad.nla_tracks[0].strips[0]
            strip.use_animated_influence = True
            strip.influence = 1.0
            ad.nla_tracks[0].mute = False
            assert strip.action == action and len(ad.nla_tracks)==1

    def sampled_basis():
        for _, arm, _, _, _, _, _, _, _ in actors:
            arm.animation_data_clear()

    results, times = {}, {}
    for mechanism in args.mechanisms:
        if mechanism in results:
            raise ValueError('duplicate mechanism')
        begin = time.perf_counter()
        if mechanism == 'owned_strip':
            owned_strip()
        else:
            sampled_basis()
        rows = []
        for t in ticks:
            scene.frame_set(phases[0]['timeline_frames'][t])
            if mechanism == 'sampled_basis':
                for i, (_, arm, _, _, _, _, _, _, _) in enumerate(actors):
                    for bone in arm.pose.bones:
                        bone.matrix_basis = basis[i,t][bone.name]
                bpy.context.view_layer.update()
            for i, (root, arm, bone, _, _, stride, _, _, _) in enumerate(actors):
                r._place_actor_on_current_pose(route_root=root,armature=arm,root_bone=bone,stride=stride,
                    sample=spec['actors'][i]['trajectory']['samples'][t])
            for i in range(len(actors)):
                actual = state(i,t)
                expected = refs[i,t]
                if any(a.shape!=b.shape for a,b in zip(actual,expected)):
                    raise RuntimeError('incompatible pose/mesh membership')
                diffs = [float(np.max(np.abs(a-b))) if a.size else None for a,b in zip(actual,expected)]
                motion = float(np.max(np.abs(actual[0]-refs[i,0][0])))
                rows.append(dict(actor=spec['actors'][i]['actor_id'],tick=t,phase=phases[i]['phases'][t],
                                 max_bone_difference=diffs[0],max_vertex_difference_m=diffs[1],
                                 max_root_difference_m=diffs[2],pose_change_from_initial=motion))
        results[mechanism]=rows
        times[mechanism]=time.perf_counter()-begin
    args.result.write_text(json.dumps(dict(blender=bpy.app.version_string,rows=results,
                           timings=dict(setup_seconds=setup_seconds,reference_seconds=reference_seconds,mechanisms=times))),encoding='utf-8')


if __name__=='__main__':
    main()
