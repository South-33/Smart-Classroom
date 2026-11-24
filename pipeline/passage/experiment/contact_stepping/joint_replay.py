"""Simultaneous exact-schedule replay, with evaluated mesh evidence at camera boundaries."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from importlib.util import spec_from_file_location, module_from_spec


def load(path):
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bound(binding):
    data = Path(binding['path']).read_bytes()
    if hashlib.sha256(data).hexdigest() != binding['sha256']:
        raise ValueError('bound replay input changed')
    return json.loads(data)


def surface(objects):
    """Same ordered world vertices as the inspection worker, plus triangle topology."""
    graph = bpy.context.evaluated_depsgraph_get()
    vertices, triangles = [], []
    for obj in objects:
        ev = obj.evaluated_get(graph); mesh = ev.to_mesh()
        try:
            base = len(vertices)
            vertices.extend(tuple(ev.matrix_world @ v.co) for v in mesh.vertices)
            mesh.calc_loop_triangles()
            triangles.extend(tuple(base+i for i in tri.vertices) for tri in mesh.loop_triangles)
        finally:
            ev.to_mesh_clear()
    points = np.asarray(vertices, dtype=np.float64)
    if not points.size or not np.isfinite(points).all() or not triangles:
        raise ValueError('invalid evaluated actor surface')
    return points, triangles


def main(observe=None, pose_transform=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.output.exists(): raise FileExistsError(args.output)
    raw = args.spec.read_bytes(); spec = json.loads(raw); spec['output_dir'] = str(args.output)
    trial = load(Path(__file__).with_name('renderer_trial.py'))
    inspection = load(Path(__file__).parents[2]/'training/inspection_view_blender.py')
    r = trial._r; configs = spec['renderer']['contact_schedules']; schedules = {}
    for name, config in configs.items():
        schedule = bound(config['schedule'])['schedule']; offsets = bound(config['neutral'])['offsets']
        expected = bound(config['inspection_geometry'])
        if expected['actor'] != name: raise ValueError('inspection actor differs')
        schedules[name] = (schedule, offsets, expected['rows'])
    actor_ids = [a['actor_id'] for a in spec['actors']]
    if len(actor_ids) != 2 or set(actor_ids) != set(schedules):
        raise ValueError('joint replay requires two bound actor schedules')
    builds = {}; boundaries = []
    def build(actor_spec, **kw):
        name = actor_spec['actor_id']; trial._target_actor = name
        value = trial._build_actor(actor_spec, **kw); builds[name] = value
        return value
    def place(**kw):
        state = trial._state[kw['armature'].name]; name = state['spec']['actor_id']
        schedule, offsets, _ = schedules[name]
        def planned(samples, actual_offsets):
            if samples != state['spec']['trajectory']['samples'] or len(samples) != len(schedule[0]):
                raise ValueError('schedule clock differs')
            if any(math.dist(offsets[n],actual_offsets[n]) >= 1e-5 for n in offsets):
                raise ValueError('idle offsets differ')
            return schedule
        trial._plan = planned
        return trial._place_actor_on_current_pose(**kw)
    def boundary(**_kw):
        tick, camera = divmod(len(boundaries),len(spec['cameras']))
        trees = {}; hashes = {}
        for name in actor_ids:
            vertices, triangles = surface(builds[name][-1])
            digest = hashlib.sha256(vertices.tobytes()).hexdigest()
            hashes[name] = dict(mesh_sha256=digest,vertex_count=len(vertices),
                matches_inspection=digest==schedules[name][2][tick]['mesh_sha256'])
            if camera==0:
                trees[name] = BVHTree.FromPolygons(vertices.tolist(),triangles,all_triangles=True)
                if observe is not None:
                    observe(tick,name,builds[name][-1],vertices,triangles)
        overlaps = len(trees[actor_ids[0]].overlap(trees[actor_ids[1]])) if camera==0 else None
        boundaries.append(dict(tick=tick,camera_index=camera,actors=hashes,actor_surface_overlap_pairs=overlaps))
        return {'FINISHED'}
    r.bpy = inspection.Proxy(bpy,ops=inspection.Proxy(bpy.ops,render=inspection.Proxy(bpy.ops.render,render=boundary)))
    def sample(**kw):
        poses = trial._sample_action_poses(**kw)
        return poses if pose_transform is None else pose_transform(trial,spec,poses,kw)
    r._build_actor = build; r._sample_action_poses = sample
    r._place_actor_on_current_pose = place; r._actor_mask_outputs = lambda *_a, **_kw: []
    manifest = r._render_multi_actor(raw,spec)
    count = len(manifest['samples']); assert len(boundaries)==count*len(spec['cameras'])
    for name in actor_ids:
        state = trial._state[builds[name][1].name]; targets,bounds = state['targets']
        payload = dict(rows=state['rows'],bounds=bounds,targets=targets,sole_counts={n:len(v) for n,v in state['sole'].items()})
        (args.output/f'contacts-{name}.json').write_text(json.dumps(payload),encoding='utf-8')
    (args.output/'boundaries.json').write_text(json.dumps(boundaries),encoding='utf-8')


if __name__=='__main__': main()
