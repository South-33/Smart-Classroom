"""Inspection-only view of actual renderer poses; never a perception input."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view


class Proxy:
    def __init__(self, target, **overrides):
        self.target = target
        self.overrides = overrides

    def __getattr__(self, name):
        return self.overrides[name] if name in self.overrides else getattr(self.target, name)


def mesh_vertices(objects):
    graph = bpy.context.evaluated_depsgraph_get()
    result = []
    for obj in objects:
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        try:
            result.extend(tuple(evaluated.matrix_world @ v.co) for v in mesh.vertices)
        finally:
            evaluated.to_mesh_clear()
    return np.asarray(result, dtype=np.float64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--renderer', type=Path, required=True)
    p.add_argument('--spec', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--actor', required=True)
    p.add_argument('--fixed-world', action='store_true')
    args = p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    raw = args.spec.read_bytes()
    spec = json.loads(raw)
    spec['output_dir'] = str(args.output/'intercepted-loop')
    module = importlib.util.spec_from_file_location('renderer', args.renderer)
    r = importlib.util.module_from_spec(module)
    module.loader.exec_module(r)
    capture = []
    build = r._build_actor
    target = next(i for i,a in enumerate(spec['actors']) if a['actor_id']==args.actor)
    n = round(spec['duration_seconds']*spec['fps'])+1

    def actor(*a, **kw):
        result = build(*a, **kw)
        capture.append(result)
        return result

    r._build_actor = actor
    r._actor_mask_outputs = lambda *_a, **_kw: []
    rows = []
    calls = 0
    camera = None
    ground = None
    grid = None
    other_meshes = []
    original_render = bpy.ops.render.render

    def inspect(**_kw):
        nonlocal calls, camera, ground, grid, other_meshes
        t, role = divmod(calls, len(spec['cameras']))
        calls += 1
        if role:
            return {'FINISHED'}
        scene = bpy.context.scene
        _, arm, bone, _, _, _, _, _, objects = capture[target]
        assert spec['actors'][target]['trajectory']['samples'][t]['actor_present']
        before = mesh_vertices(objects)
        if before.size==0 or not np.isfinite(before).all():
            raise RuntimeError('invalid evaluated mesh')
        if camera is None:
            # This is a separate diagnostic render. Remove occluding scenery and
            # other actors; use a neutral floor at the original world z=0.
            other_meshes = [o for o in scene.objects if o.type=='MESH' and o not in objects]
            data = bpy.data.cameras.new('InspectionOnly')
            data.type = 'ORTHO'
            data.ortho_scale = 3.2
            camera = bpy.data.objects.new('InspectionOnly', data)
            scene.collection.objects.link(camera)
            bpy.ops.mesh.primitive_plane_add(size=200, location=(0,0,0))
            ground = bpy.context.object
            ground.name = 'InspectionOnlyGround'
            mat = bpy.data.materials.new('InspectionOnlyFloor')
            mat.diffuse_color = (.45,.45,.45,1)
            ground.data.materials.append(mat)
            if args.fixed_world:
                samples = spec['actors'][target]['trajectory']['samples']
                path = np.asarray([row['position_m'][:2] for row in samples])
                lo, hi = path.min(0), path.max(0)
                delta = Vector((*list(path[-1]-path[0]),0.0))
                if delta.length < 1e-6:
                    raise ValueError('fixed side inspection requires a moving path')
                lateral = Vector((-delta.y,delta.x,0)).normalized()
                center = (lo+hi)/2
                aim = Vector((center[0],center[1],.9))
                camera.location = aim + lateral*6 + Vector((0,0,1.2))
                camera.rotation_euler = (aim-camera.location).to_track_quat('-Z','Y').to_euler()
                data.ortho_scale = max(3.2,float(np.linalg.norm(hi-lo))+1.8)
                # Thin stationary floor markings, not collision geometry.
                verts=[]; faces=[]
                for axis in (0,1):
                    for q in np.arange(np.floor((lo[axis]-2)*4)/4,hi[axis]+2.25,.25):
                        low,high=lo[1-axis]-2,hi[1-axis]+2
                        strip=[(q-.004,low),(q+.004,low),(q+.004,high),(q-.004,high)]
                        start=len(verts)
                        verts.extend((x,y,.0001) if axis==0 else (y,x,.0001) for x,y in strip)
                        faces.append(tuple(range(start,start+4)))
                mesh=bpy.data.meshes.new('InspectionGroundMarks');mesh.from_pydata(verts,[],faces);mesh.update()
                grid=bpy.data.objects.new('InspectionGroundMarks',mesh);scene.collection.objects.link(grid)
                ink=bpy.data.materials.new('InspectionMarks');ink.diffuse_color=(.12,.12,.12,1)
                grid.data.materials.append(ink)

        previous = [(o,o.hide_render) for o in other_meshes]
        previous_camera, previous_path = scene.camera, scene.render.filepath
        previous_resolution = scene.render.resolution_x, scene.render.resolution_y
        try:
            for o,_ in previous:
                o.hide_render=True
            ground.hide_render=False
            if grid is not None:grid.hide_render=False
            # Fixed world-aligned side/oblique view tracks XY but never adjusts z.
            root = r._root_position(arm,bone)
            if not args.fixed_world:
                aim = Vector((root.x,root.y,0.95))
                camera.location = aim+Vector((4.0,-2.6,1.25))
                camera.rotation_euler = (aim-camera.location).to_track_quat('-Z','Y').to_euler()
            scene.camera=camera
            scene.render.resolution_x=scene.render.resolution_y=640 if args.fixed_world else 480
            bpy.context.view_layer.update()
            projected = np.asarray([tuple(world_to_camera_view(scene,camera,Vector(v))) for v in before])
            margins = np.minimum(projected[:,:2],1-projected[:,:2]).min(axis=0)
            if min(margins)<=0 or projected[:,2].min()<=0:
                raise RuntimeError(f'inspection view clips mesh at tick {t}')
            scene.render.filepath=str((args.output/f'frame-{t:04d}.png').resolve())
            original_render(write_still=True)
            after = mesh_vertices(objects)
            if not np.array_equal(before,after):
                raise RuntimeError('inspection camera changed evaluated mesh')
            rows.append(dict(tick=t,vertex_count=len(before),min_z_m=float(before[:,2].min()),
                max_z_m=float(before[:,2].max()),min_image_margin=float(min(margins)),
                mesh_sha256=hashlib.sha256(before.tobytes()).hexdigest(),root_m=list(root)))
        finally:
            scene.camera=previous_camera
            scene.render.filepath=previous_path
            scene.render.resolution_x,scene.render.resolution_y=previous_resolution
            ground.hide_render=True
            if grid is not None:grid.hide_render=True
            for o,hidden in previous:
                o.hide_render=hidden
        return {'FINISHED'}

    r.bpy = Proxy(bpy,ops=Proxy(bpy.ops,render=Proxy(bpy.ops.render,render=inspect)))
    manifest = r._render_multi_actor(raw,spec)
    assert calls==n*len(spec['cameras']) and [r['tick'] for r in rows]==list(range(n))
    for row,sample in zip(rows,manifest['samples'],strict=True):
        assert np.max(np.abs(np.asarray(row['root_m'])-sample['actors'][target]['root_m']))<1e-7
    (args.output/'geometry.json').write_text(json.dumps(dict(actor=args.actor,rows=rows,
        source_spec_sha256=hashlib.sha256(raw).hexdigest(),blender=bpy.app.version_string,
        **({'fixed_world':True,'floor_grid_m':.25,'camera_world_matrix':[list(row) for row in camera.matrix_world]} if args.fixed_world else {}))),encoding='utf-8')


if __name__=='__main__':
    main()
