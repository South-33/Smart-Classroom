"""Measure ground-near material points on the rejected native motion pilot."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

def contact_metrics(points, height=.02):
    """Track material IDs, not the moving lowest point during foot roll."""
    near = points[:, :, 2] <= height
    speeds = np.linalg.norm(np.diff(points[:, :, :2], axis=0), axis=2)*60
    shared = near[:-1] & near[1:]
    return dict(lowest_z_m=points[:,:,2].min(axis=1).tolist(),
                contact_count=near.sum(axis=1).tolist(),
                shared_count=shared.sum(axis=1).tolist(),
                min_shared_speed_m_s=[float(v[m].min()) if m.any() else None for v,m in zip(speeds,shared,strict=True)],
                median_shared_speed_m_s=[float(np.median(v[m])) if m.any() else None for v,m in zip(speeds,shared,strict=True)])


def longest_run(flags):
    best = current = 0
    for flag in flags:
        current = current+1 if flag else 0
        best = max(best,current)
    return best


def summarize(points):
    data = contact_metrics(points)
    return dict(frame_count=len(points), min_z_m=min(data['lowest_z_m']),
                max_lowest_z_m=max(data['lowest_z_m']),
                no_contact_ticks=sum(n==0 for n in data['contact_count']),
                longest_no_contact_ticks=longest_run(n==0 for n in data['contact_count']),
                no_shared_intervals=sum(n==0 for n in data['shared_count']),
                longest_all_shared_sliding_intervals=longest_run(v is not None and v>=.2 for v in data['min_shared_speed_m_s']))


def worker(spec_path):
    import hashlib
    import bpy

    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'training'))
    from inspection_view_blender import mesh_vertices

    spec = json.loads(spec_path.read_bytes())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 60
    bpy.ops.import_scene.gltf(filepath=spec['glb'])
    arm, = [o for o in scene.objects if o.type=='ARMATURE']
    meshes = [o for o in arm.children_recursive if o.type=='MESH']
    arm.location = spec['offset']
    indices = {s:[] for s in 'lr'}
    base = 0
    for obj in meshes:
        names = {g.index:g.name.casefold() for g in obj.vertex_groups}
        for v in obj.data.vertices:
            for s in 'lr':
                if sum(g.weight for g in v.groups if names[g.group] in (f'foot_{s}',f'ball_{s}',f'ball_leaf_{s}'))>.5:
                    indices[s].append(base+v.index)
        base += len(obj.data.vertices)
    if not all(indices.values()):
        raise ValueError('missing foot-weighted material points')
    rows = {s:[] for s in 'lr'}
    for old in spec['reference']:
        scene.frame_set(old['frame'])
        bpy.context.view_layer.update()
        vertices = mesh_vertices(meshes)
        if len(vertices)!=base or hashlib.sha256(vertices.tobytes()).hexdigest()!=old['mesh_sha256']:
            raise ValueError('evaluated mesh differs from visual pilot')
        for s in 'lr':
            rows[s].append(vertices[indices[s]])
    np.savez_compressed(spec_path.parent/'feet.npz',**{s:np.stack(v) for s,v in rows.items()})


if __name__=='__main__':
    if '--worker' not in sys.argv:
        raise SystemExit('Use --worker SPEC after Blender --')
    worker(Path(sys.argv[sys.argv.index('--worker')+1]))
