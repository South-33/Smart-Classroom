"""Blender: apply native global poses to the licensed mannequin; measure actual surfaces."""
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'training'))
from inspection_view_blender import mesh_vertices


def run(spec):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(Path(spec['asset']).resolve()))
    arm, = [o for o in bpy.context.scene.objects if o.type == 'ARMATURE']
    mesh, = [o for o in arm.children_recursive if o.type == 'MESH']
    arm.animation_data_clear()
    if not np.allclose(np.asarray(arm.matrix_world), np.eye(4), atol=1e-6):
        raise ValueError('unexpected armature world transform')
    bones = list(arm.pose.bones)
    if any(b.constraints for b in bones):
        raise ValueError('unexpected pose constraints')
    rest = {b.name: b.bone.matrix_local.copy() for b in bones}
    mapped = spec['mapping']
    if not set(mapped) <= rest.keys() or len(set(mapped.values())) != len(mapped):
        raise ValueError('invalid source to rig mapping')
    # Xsens segment coordinates coincide with the X-forward/Y-left/Z-up
    # reference axes in T-pose. The mannequin faces -Y with +X left.
    c = Matrix(((0, 1, 0), (-1, 0, 0), (0, 0, 1)))
    yaw = Matrix.Rotation(np.deg2rad(spec['yaw_deg']), 3, 'Z')
    offset = Vector(spec['offset_m'])
    names = {g.index: g.name for g in mesh.vertex_groups}
    static = np.array([tuple(mesh.matrix_world @ v.co) for v in mesh.data.vertices])
    foot_ids, region_ids = {}, {}
    for side in ('l', 'r'):
        ids = np.array([v.index for v in mesh.data.vertices
                        if sum(g.weight for g in v.groups if names[g.group] in
                               (f'foot_{side}', f'ball_{side}', f'ball_leaf_{side}')) > .5])
        middle = (rest[f'foot_{side}'].translation.y + rest[f'ball_{side}'].translation.y)/2
        foot_ids[side] = ids
        region_ids[side] = [ids[static[ids, 1] >= middle], ids[static[ids, 1] < middle]]
    if not all(len(ids) for regions in region_ids.values() for ids in regions):
        raise ValueError('missing pressure proxy regions')
    rows = []
    for i, tick in enumerate(spec['poses']):
        desired = {}
        for b in bones:
            if b.parent and b.parent.name not in desired:
                raise ValueError('expected parent-first Blender bone order')
            if b.name in mapped:
                pos, q = tick[mapped[b.name]]
                quat = Quaternion(q).normalized()
                m = (yaw @ quat.to_matrix() @ c.transposed() @ rest[b.name].to_3x3()).to_4x4()
                m.translation = yaw @ Vector(pos) + offset
                kw = {'parent_matrix': desired[b.parent.name], 'parent_matrix_local': rest[b.parent.name]} if b.parent else {}
                b.matrix_basis = b.bone.convert_local_to_pose(m, rest[b.name], invert=True, **kw)
                desired[b.name] = m
            else:
                b.matrix_basis = Matrix.Identity(4)
                desired[b.name] = (desired[b.parent.name] @ rest[b.parent.name].inverted() @ rest[b.name]
                                   if b.parent else rest[b.name])
        bpy.context.view_layer.update()
        # Do not merely check assigned values: evaluate the actual armature and mesh.
        graph = bpy.context.evaluated_depsgraph_get()
        evaluated = arm.evaluated_get(graph)
        errors = [float((evaluated.pose.bones[name].head-desired[name].translation).length) for name in mapped]
        rotation_errors = [float(np.rad2deg(evaluated.pose.bones[name].matrix.to_quaternion().rotation_difference(
            desired[name].to_quaternion()).angle)) for name in mapped]
        vertices = mesh_vertices([mesh])
        if len(vertices) != len(static) or not np.isfinite(vertices).all():
            raise ValueError('invalid evaluated mesh extent')
        rows.append(dict(index=i, timestamp_ms=spec['timestamps_ms'][i], head_error_m=max(errors),
                         angle_error_deg=max(min(a, abs(360-a)) for a in rotation_errors),
                         min_z_m=float(vertices[:, 2].min()),
                         foot_min_z_m=[float(vertices[foot_ids[s], 2].min()) for s in ('l','r')],
                         region_min_z_m=[[float(vertices[ids, 2].min()) for ids in region_ids[s]] for s in ('l','r')],
                         mesh_sha256=hashlib.sha256(vertices.tobytes()).hexdigest()))
    result = dict(blender=bpy.app.version_string, mesh_vertices=len(static), mapped_bones=len(mapped),
                  foot_vertices=[len(foot_ids[s]) for s in ('l','r')], rows=rows)
    Path(spec['worker_result']).write_bytes((json.dumps(result, indent=2)+'\n').encode())


if __name__ == '__main__':
    run(json.loads(Path(sys.argv[sys.argv.index('--')+1]).read_bytes()))
