"""Extend the existing reference worker with static anchors and simultaneous actors."""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from depth_reference_blender import renderer, read_mask, reference  # noqa: E402


def static_anchors(output, rows, width, height):
    occupied=np.logical_or.reduce([read_mask(output/r['path'],width,height) for r in rows])
    padded=np.pad(occupied,3,mode='constant',constant_values=True)
    excluded=np.logical_or.reduce([padded[y:y+height,x:x+width] for y in range(7) for x in range(7)])
    scene=bpy.context.scene; cam=scene.camera; graph=bpy.context.evaluated_depsgraph_get()
    corners=cam.data.view_frame(scene=scene); z=corners[0].z
    xmin=min(v.x for v in corners); xmax=max(v.x for v in corners); ymin=min(v.y for v in corners); ymax=max(v.y for v in corners)
    origin=cam.matrix_world.translation; rotation=cam.matrix_world.to_quaternion(); forward=rotation@Vector((0,0,-1))
    result=[]
    for iy,y in enumerate(range(8,height,16)):
        for ix,x in enumerate(range(8,width,16)):
            if excluded[y,x]: continue
            ray=rotation@Vector((xmin+(x+.5)/width*(xmax-xmin),ymax-(y+.5)/height*(ymax-ymin),z)); ray.normalize()
            cosine=ray.dot(forward); start=origin+ray*(cam.data.clip_start/cosine)
            hit,loc,_,_,obj,_=scene.ray_cast(graph,start,ray,distance=(cam.data.clip_end-cam.data.clip_start)/cosine)
            if not hit or obj.pass_index!=0 or obj.hide_render or 'glass' in obj.name.lower(): continue
            value=float((loc-origin).dot(forward))
            if not 0<value<=10.: continue
            result.append(dict(x=x,y=y,axial_m=value,object=obj.name,held=(ix+iy)%2==1))
    return result


def main():
    args=renderer._args(); spec=json.loads(args.spec.read_bytes()); probe=spec['static_depth_probe']; original=renderer._save_actor_mask_files; refs=[]
    def save(output,targets,*,role,source_frame):
        rows=original(output,targets,role=role,source_frame=source_frame)
        if (role,source_frame)==(probe['role'],probe['source_frame']):
            refs.append(dict(anchors=static_anchors(output,rows,spec['width'],spec['height']),actors=[reference(output,r,spec['width'],spec['height']) for r in rows if r['actor_id'] in probe['actors']]))
        return rows
    renderer._save_actor_mask_files=save; manifest=renderer.render(args.spec.resolve())
    if len(refs)!=1 or len(refs[0]['actors'])!=len(probe['actors']): raise ValueError('reference coverage differs')
    path=Path(spec['output_dir'])/'static-reference.json'
    with path.open('x',encoding='utf-8',newline='\n') as stream: stream.write(json.dumps(dict(spec_sha256=manifest['spec_sha256'],**refs[0]),indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
