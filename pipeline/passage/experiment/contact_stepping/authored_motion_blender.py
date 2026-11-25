"""Inspect the imported native-clock action in a fixed world reference."""
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'training'))
from inspection_view_blender import mesh_vertices


def main():
    path = Path(sys.argv[sys.argv.index('--')+1])
    spec = json.loads(path.read_bytes())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 60
    bpy.ops.import_scene.gltf(filepath=spec['glb'])
    arm, = [o for o in scene.objects if o.type=='ARMATURE']
    meshes = [o for o in arm.children_recursive if o.type=='MESH']
    for o in scene.objects:
        if o.type=='MESH' and o not in meshes:
            o.hide_render = True
    arm.location = spec['offset']
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.resolution_x = scene.render.resolution_y = 480
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    shading = scene.display.shading
    shading.light = 'STUDIO'
    shading.color_type = 'MATERIAL'
    shading.show_shadows = True
    shading.show_cavity = True

    def plane(name, x, y, width, length, z, color):
        bpy.ops.mesh.primitive_plane_add(size=1, location=(x,y,z))
        obj = bpy.context.object
        obj.name = name
        obj.scale = (width,length,1)
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*color,1)
        obj.data.materials.append(mat)

    plane('Floor',2.35,0,20,20,-.002,(.48,.48,.48))
    for i in range(-8,9):
        plane('GridX',2.35+i*.25,0,.012,4,0,(.25,.25,.25))
        plane('GridY',2.35,i*.25,4,.012,0,(.25,.25,.25))
    plane('Door plane',2.35,0,1.44,.035,.001,(.12,.48,.75))
    camera_data = bpy.data.cameras.new('FixedInspection')
    camera_data.type = 'ORTHO'
    camera_data.ortho_scale = 3.5
    camera = bpy.data.objects.new('FixedInspection',camera_data)
    scene.collection.objects.link(camera)
    aim = Vector((2.35,.35,.9))
    camera.location = aim+Vector((4,-2.6,2.2))
    camera.rotation_euler = (aim-camera.location).to_track_quat('-Z','Y').to_euler()
    scene.camera = camera
    rows = []
    lo, hi = spec['lo'], spec['hi']
    for tick in range(lo,hi+1):
        scene.frame_set(tick)
        bpy.context.view_layer.update()
        root = arm.matrix_world@arm.pose.bones['root'].head
        vertices = mesh_vertices(meshes)
        if not len(vertices) or not np.isfinite(vertices).all():
            raise ValueError('invalid evaluated mesh')
        # Project the enclosing box, a conservative orthographic framing check.
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        box = [world_to_camera_view(scene,camera,Vector((x,y,z))) for x in (lower[0],upper[0]) for y in (lower[1],upper[1]) for z in (lower[2],upper[2])]
        margin = min(min(v.x,1-v.x,v.y,1-v.y) for v in box)
        row = dict(frame=tick, root=list(root), root_error_m=float(np.linalg.norm(np.array(root)-spec['expected_root'][tick-lo])), min_z_m=float(lower[2]), max_z_m=float(upper[2]), image_margin=margin, feet={side:list(arm.matrix_world@arm.pose.bones['foot_'+side].head) for side in ('l','r')}, mesh_sha256=hashlib.sha256(vertices.tobytes()).hexdigest())
        if (tick-lo)%4==0:
            image = path.parent/f'frame-{tick:04d}.png'
            scene.render.filepath = str(image.resolve())
            bpy.ops.render.render(write_still=True)
            row['image_sha256'] = hashlib.sha256(image.read_bytes()).hexdigest()
        rows.append(row)
    detail = path.parent/'frames.json'
    detail.write_text(json.dumps(rows),encoding='utf-8')
    summary = dict(blender=bpy.app.version_string, frames=len(rows), rgb_frames=sum('image_sha256' in r for r in rows), root_error_m=max(r['root_error_m'] for r in rows), min_z_m=min(r['min_z_m'] for r in rows), min_image_margin=min(r['image_margin'] for r in rows), unique_meshes=len({r['mesh_sha256'] for r in rows}), frame_sha256=hashlib.sha256(detail.read_bytes()).hexdigest())
    (path.parent/'geometry.json').write_text(json.dumps(summary),encoding='utf-8')


if __name__=='__main__':
    main()
