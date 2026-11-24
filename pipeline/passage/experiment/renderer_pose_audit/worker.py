"""Blender-only diagnostic: instrument the unchanged renderer before rendering."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import bpy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--renderer', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--result', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    module = importlib.util.spec_from_file_location('renderer', args.renderer)
    renderer = importlib.util.module_from_spec(module)
    module.loader.exec_module(renderer)
    spec_bytes = args.spec.read_bytes()
    spec = json.loads(spec_bytes)
    # Use the production setup, including all actors, cameras and scene lights.
    # Intercept the first render call; no render or source-file writes are needed.
    captured = []
    original = renderer._configure_animated_action_time

    def capture(**kwargs):
        original(**kwargs)
        captured.append(kwargs)

    renderer._configure_animated_action_time = capture
    actors = []
    build = renderer._build_actor

    def capture_actor(*args, **kwargs):
        result = build(*args, **kwargs)
        actors.append(result)
        return result

    renderer._build_actor = capture_actor

    class Ready(Exception):
        pass

    # Stop after exact setup, before mask outputs or any RGB rendering.
    def stop(*_args, **_kwargs):
        raise Ready()

    renderer._actor_mask_outputs = stop
    assert spec['render_options']['actor_instance_masks'] is True
    # Isolate the output path even though the interception precedes rendering.
    spec['output_dir'] = str(args.result.parent/'unused-render')
    try:
        renderer._render_multi_actor(spec_bytes, spec)
    except Ready:
        pass
    else:
        raise RuntimeError('renderer did not stop at setup boundary')
    assert len(actors) == len(captured) == len(spec['actors'])
    scene = bpy.context.scene

    def snapshot(index, frame, mode):
        root, armature, bone, action, _, stride, _, _, objects = actors[index]
        c = captured[index]
        strips = [s for t in armature.animation_data.nla_tracks for s in t.strips]
        evaluated = armature.evaluated_get(bpy.context.evaluated_depsgraph_get())
        root_world = evaluated.matrix_world @ evaluated.pose.bones[bone.name].head
        def flat(matrix):
            return [float(x) for row in matrix for x in row]
        bones = {b.name: flat(b.matrix) for b in evaluated.pose.bones}
        meshes = {}
        graph = bpy.context.evaluated_depsgraph_get()
        for obj in objects:
            ev = obj.evaluated_get(graph)
            mesh = ev.to_mesh()
            try:
                meshes[obj.name] = [list(ev.matrix_world@v.co-root_world) for v in mesh.vertices]
            finally:
                ev.to_mesh_clear()
        return dict(frame=frame,mode=mode,actor=spec['actors'][index]['actor_id'],
                    requested_phase=c['phases'][frame],actual_strip_times=[float(s.strip_time) for s in strips],
                    strips=[dict(name=s.name,action=s.action.name,slot=str(getattr(s,'action_slot',None)),
                                 slot_handle=getattr(s,'action_slot_handle',None),blend=s.blend_type,
                                 influence=s.influence,animated=s.use_animated_time,
                                 time_curves=[dict(path=f.data_path,value=f.evaluate(c['timeline_frames'][frame]),
                                                   key_count=len(f.keyframe_points)) for f in s.fcurves]) for s in strips],
                    active_action=armature.animation_data.action.name if armature.animation_data.action else None,
                    requested_action=action.name,requested_slots=[str(s.identifier) for s in getattr(action,'slots',[])],
                    root=list(root_world),route=flat(root.matrix_world),bones=bones,meshes=meshes)

    def place(frame):
        scene.frame_set(captured[0]['timeline_frames'][frame])
        for i,(root,armature,bone,_,_,stride,_,_,_) in enumerate(actors):
            renderer._place_actor_on_current_pose(route_root=root,armature=armature,root_bone=bone,
                stride=stride,sample=spec['actors'][i]['trajectory']['samples'][frame])

    rows = []
    # Reproduce chronological evaluation through the selected samples.
    for frame in range(89):
        place(frame)
        if frame in (49,88):
            rows.append(snapshot(0,frame,'nla'))
    # Direct evaluation of the same imported action at the requested phase.
    # Other actors are irrelevant to this bone/mesh control.
    root,armature,bone,action,_,stride,_,_,_ = actors[0]
    for track in armature.animation_data.nla_tracks:
        track.mute = True
    armature.animation_data.action = action
    for frame in (49,88):
        renderer._place_actor_on_trajectory(route_root=root,armature=armature,root_bone=bone,stride=stride,
            phase=captured[0]['phases'][frame],sample=spec['actors'][0]['trajectory']['samples'][frame])
        rows.append(snapshot(0,frame,'direct'))
    args.result.write_text(json.dumps(dict(blender=bpy.app.version_string,rows=rows)),encoding='utf-8')


if __name__=='__main__':
    main()
