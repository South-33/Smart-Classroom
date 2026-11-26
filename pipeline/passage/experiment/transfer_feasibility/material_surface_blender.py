"""Privileged same-camera material transport on exact replayed mesh surfaces.

Use stored visible AOV masks for inter-object visibility and an actor-local
triangle BVH for material coordinates and self-occlusion. No RGB render,
appearance feature, amodal fill or persistent real identity.
"""
import argparse
from collections import deque
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mesh_surface(objects):
    vertices=[];triangles=[]
    depsgraph=bpy.context.evaluated_depsgraph_get()
    for obj in objects:
        evaluated=obj.evaluated_get(depsgraph)
        mesh=evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            start=len(vertices)
            vertices.extend(evaluated.matrix_world@v.co for v in mesh.vertices)
            triangles.extend(tuple(start+i for i in t.vertices) for t in mesh.loop_triangles)
        finally:
            evaluated.to_mesh_clear()
    if not vertices or not triangles:
        raise ValueError('empty actor surface')
    digest=hashlib.sha256(np.asarray(triangles,np.int32).tobytes()).hexdigest()
    return dict(vertices=vertices,triangles=triangles,topology=(len(vertices),len(triangles),digest),
                bvh=BVHTree.FromPolygons(vertices,triangles,all_triangles=True))


def read_mask(path,w,h):
    image=bpy.data.images.load(str(path),check_existing=False)
    try:
        if tuple(image.size)!=(w,h):raise ValueError('mask dimensions differ')
        data=np.asarray(image.pixels[:],np.float32).reshape(h,w,4)[::-1,:,0]
        if np.any((data!=0)&(data!=1)):raise ValueError('nonbinary source mask')
        return data>0
    finally:
        bpy.data.images.remove(image)


def pixel_ray(scene,camera,w,h):
    frame=camera.data.view_frame(scene=scene)
    x0=min(p.x for p in frame);x1=max(p.x for p in frame)
    y0=min(p.y for p in frame);y1=max(p.y for p in frame)
    z=frame[0].z
    if any(abs(p.z-z)>1e-6 for p in frame):raise ValueError('nonperspective camera')
    rotation=camera.matrix_world.to_3x3()
    def ray(x,y):
        p=Vector((x0+(x1-x0)*(x+.5)/w,y1-(y1-y0)*(y+.5)/h,z))
        return (rotation@p).normalized()
    return ray


def pixels_on_surface(scene,camera,surface,mask,ray,w,h):
    origin=camera.matrix_world.translation
    points=[];error=0.;outside_barycentric=0
    axes=(Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
    for y,x in zip(*np.nonzero(mask),strict=True):
        hit,_,tri,_=surface['bvh'].ray_cast(origin,ray(x,y))
        if hit is None:continue
        a,b,c=(surface['vertices'][j] for j in surface['triangles'][tri])
        weights=barycentric_transform(hit,a,b,c,*axes)
        if min(weights)<-1e-4 or max(weights)>1.0001:
            outside_barycentric+=1;continue
        projected=world_to_camera_view(scene,camera,hit)
        error=max(error,abs(projected.x*w-(x+.5)),abs((1-projected.y)*h-(y+.5)))
        points.append((int(tri),tuple(weights)))
    return points,dict(pixels=int(mask.sum()),ray_hits=len(points),max_reprojection_error_px=error,
                       outside_barycentric=outside_barycentric)


def transport(scene,camera,source,target,actor,w,h):
    points=source['points'][actor]
    surface=target['surfaces'].get(actor)
    n=dict(source_pixels=source['counts'][actor]['pixels'],ray_hits=len(points),common=0,
           other_owner_projection=0,background_projection=0,self_hidden=0,out_of_frame=0,absent=0)
    if surface is None:
        n['absent']=len(points);return n
    origin=camera.matrix_world.translation
    for tri,weights in points:
        a,b,c=(surface['vertices'][j] for j in surface['triangles'][tri])
        p=a*weights[0]+b*weights[1]+c*weights[2]
        q=world_to_camera_view(scene,camera,p)
        if q.z<=0 or not (0<=q.x<1 and 0<q.y<=1):
            n['out_of_frame']+=1;continue
        x=int(q.x*w);y=int((1-q.y)*h)
        owner=target['owners'][y,x]
        if owner==0:
            n['background_projection']+=1;continue
        if owner!=target['ids'][actor]:
            n['other_owner_projection']+=1;continue
        direction=p-origin;distance=direction.length
        hit,_,_,depth=surface['bvh'].ray_cast(origin,direction.normalized())
        if hit is None or abs(depth-distance)>.001:
            n['self_hidden']+=1;continue
        n['common']+=1
    if sum(n[k] for k in ('common','other_owner_projection','background_projection','self_hidden',
                         'out_of_frame','absent'))!=len(points):
        raise ValueError('material transport accounting differs')
    return n


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--renderer',type=Path,required=True)
    p.add_argument('--proxy',type=Path,required=True)
    p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--role',required=True)
    p.add_argument('--first',type=int,required=True)
    p.add_argument('--last',type=int,required=True)
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    raw=args.spec.read_bytes();spec=json.loads(raw)
    folder=Path(spec['output_dir'])
    original=json.loads((folder/'render-manifest.json').read_bytes())
    if original['spec_sha256']!=hashlib.sha256(raw).hexdigest():raise ValueError('spec differs')
    spec['output_dir']=str(args.output/'intercepted-loop')
    renderer=load_module('surface_renderer',args.renderer)
    Proxy=load_module('surface_proxy',args.proxy).Proxy
    actor_ids=[a['actor_id'] for a in spec['actors']]
    ids={a:i+1 for i,a in enumerate(actor_ids)}
    by={(m['role'],m['source_frame'],m['actor_id']):m['path'] for m in original['actor_masks']}
    w,h=spec['width'],spec['height']
    captures=[];build=renderer._build_actor
    def actor(*a,**kw):
        result=build(*a,**kw);captures.append(result[-1]);return result
    renderer._build_actor=actor
    renderer._actor_mask_outputs=lambda *_a,**_kw:[]
    calls=0;recent=deque(maxlen=2);frames=[];pairs=[];topology={}
    roles=list(spec['cameras'])
    def inspect(**_kw):
        nonlocal calls
        tick,k=divmod(calls,len(roles));calls+=1
        if roles[k]!=args.role or not args.first<=tick<=args.last:
            return {'FINISHED'}
        scene=bpy.context.scene;camera=scene.camera
        if camera.name!=args.role:raise ValueError('camera differs')
        masks={a:read_mask(folder/by[args.role,tick,a],w,h) for a in actor_ids}
        owners=np.zeros((h,w),np.uint8)
        surfaces={};points={};counts={}
        ray=pixel_ray(scene,camera,w,h)
        for i,a in enumerate(actor_ids):
            mask=masks[a]
            if np.any(owners[mask]):raise ValueError('overlapping source masks')
            owners[mask]=ids[a]
            if not spec['actors'][i]['trajectory']['samples'][tick]['actor_present']:
                if mask.any():raise ValueError('absent actor is visible')
                points[a]=[];counts[a]=dict(pixels=0,ray_hits=0,max_reprojection_error_px=0.,outside_barycentric=0)
                continue
            surface=mesh_surface(captures[i]);surfaces[a]=surface
            if a in topology and topology[a]!=surface['topology']:raise ValueError('material topology changed')
            topology[a]=surface['topology']
            points[a],counts[a]=pixels_on_surface(scene,camera,surface,mask,ray,w,h)
        current=dict(tick=tick,surfaces=surfaces,points=points,counts=counts,owners=owners,ids=ids)
        frames.append(dict(tick=tick,actors=counts))
        for before in recent:
            if tick-before['tick'] not in (1,2):raise ValueError('material clock differs')
            pair=dict(first=before['tick'],last=tick,actors={})
            for a in actor_ids:
                pair['actors'][a]=dict(forward=transport(scene,camera,before,current,a,w,h),
                                      backward=transport(scene,camera,current,before,a,w,h))
            pairs.append(pair)
        recent.append(current)
        return {'FINISHED'}
    renderer.bpy=Proxy(bpy,ops=Proxy(bpy.ops,render=Proxy(bpy.ops.render,render=inspect)))
    replay=renderer._render_multi_actor(raw,spec)
    if calls!=original['source_frames']*len(roles) or replay['samples']!=original['samples'] or replay['actors']!=original['actors']:
        raise ValueError('original native pose replay differs')
    if [x['tick'] for x in frames]!=list(range(args.first,args.last+1)):
        raise ValueError('material window incomplete')
    result=dict(spec_sha256=hashlib.sha256(raw).hexdigest(),blender=bpy.app.version_string,
                role=args.role,first=args.first,last=args.last,pose_replay=True,
                topology=topology,frames=frames,pairs=pairs)
    (args.output/'result.json').write_text(json.dumps(result,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
