"""Offline Blender worker: sample actual first-hit depth at owned mask pixels.

Use the existing RGB/AOV renderer unchanged. Only the diagnostic wrapper
reads scene geometry; never supply this reference to the pretrained model.
"""
import hashlib
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'training'))
import rendered_observation_blender as renderer  # noqa: E402


def read_mask(path, width, height):
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        if tuple(image.size) != (width, height):
            raise ValueError('mask size differs')
        pixels = np.empty(width*height*4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(height,width,4)[::-1,:,0] > .5
    finally:
        bpy.data.images.remove(image)


def reference(output, row, width, height):
    mask=read_mask(output/row['path'],width,height)
    # Exclude anti-aliased/occluding edges, but allow image-border clipping.
    padded=np.pad(mask,1,mode='edge')
    interior=np.logical_and.reduce([padded[dy:dy+height,dx:dx+width] for dy in range(3) for dx in range(3)])
    candidates=np.argwhere(interior)
    if len(candidates)<16:
        raise ValueError('too few interior owned pixels')
    indices=np.linspace(0,len(candidates)-1,min(64,len(candidates)),dtype=int)
    scene=bpy.context.scene; cam=scene.camera; graph=bpy.context.evaluated_depsgraph_get()
    corners=cam.data.view_frame(scene=scene)
    z=corners[0].z; xmin=min(v.x for v in corners); xmax=max(v.x for v in corners)
    ymin=min(v.y for v in corners); ymax=max(v.y for v in corners)
    if z>=0 or any(abs(v.z-z)>1e-6 for v in corners): raise ValueError('not a perspective image plane')
    origin=cam.matrix_world.translation; rotation=cam.matrix_world.to_quaternion(); forward=rotation@Vector((0,0,-1))
    points=[]
    for y,x in candidates[indices]:
        ray=rotation@Vector((xmin+(int(x)+.5)/width*(xmax-xmin),ymax-(int(y)+.5)/height*(ymax-ymin),z))
        ray.normalize()
        # Rasterization clips against a plane at camera-forward clip_start,
        # not a sphere around the camera. Match that plane in the reference.
        cosine=ray.dot(forward)
        start=origin+ray*(cam.data.clip_start/cosine)
        raw_hit,raw_location,_,_,raw_obj,_=scene.ray_cast(graph,origin,ray)
        hit,location,_,_,obj,_=scene.ray_cast(graph,start,ray,distance=(cam.data.clip_end-cam.data.clip_start)/cosine)
        owned=bool(hit and obj.pass_index==row['actor_index']+1 and not obj.hide_render)
        points.append(dict(x=int(x),y=int(y),owned_hit=owned,axial_m=float((location-origin).dot(forward)) if owned else None,
                           world_m=list(location) if owned else None,hit_index=int(obj.pass_index) if hit else None,
                           hit_object=obj.name if hit else None,raw_hit_object=raw_obj.name if raw_hit else None,
                           raw_hit_axial_m=float((raw_location-origin).dot(forward)) if raw_hit else None))
    yy,xx=np.nonzero(mask)
    return dict(role=row['role'],actor=row['actor_id'],source_frame=row['source_frame'],mask_area=int(mask.sum()),
                clipped=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any()),
                mask_height=int(yy.max()-yy.min()+1),focal_y=float(height*(-z)/(ymax-ymin)),clip_start_m=float(cam.data.clip_start),
                points=points,mask_sha256=hashlib.sha256((output/row['path']).read_bytes()).hexdigest())


def main():
    args=renderer._args(); spec=json.loads(args.spec.read_bytes()); probe=spec['depth_probe']; original=renderer._save_actor_mask_files; refs=[]
    def save(output,targets,*,role,source_frame):
        rows=original(output,targets,role=role,source_frame=source_frame)
        for row in rows:
            if (role,source_frame,row['actor_id'])==(probe['role'],probe['source_frame'],probe['actor']):
                refs.append(reference(output,row,spec['width'],spec['height']))
        return rows
    renderer._save_actor_mask_files=save
    manifest=renderer.render(args.spec.resolve())
    if len(refs)!=1: raise ValueError('missing selected reference')
    path=Path(spec['output_dir'])/'depth-reference.json'
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(dict(spec_sha256=manifest['spec_sha256'],reference=refs[0]),indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
