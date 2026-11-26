"""Export sparse directed pixel transport maps on the original synthetic clock.

Only the same-camera renderer supplies these privileged labels. No RGB render.
Each map retains every owned source pixel, including ray misses and nulls.
"""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.geometry import barycentric_transform


# Map columns: source flat index, projected target flat index (-1 if absent
# or outside), disposition. Missing source/background pixels have no row.
MISS, COMMON, OTHER, BACKGROUND, SELF, OUTSIDE, ABSENT=range(7)


def sample(surface,mask,scene,camera,ray,w,h):
    origin=camera.matrix_world.translation
    axes=(Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
    pixels=np.flatnonzero(mask).astype(np.int32)
    points=[];error=0.;bad=0
    for flat in pixels:
        y,x=divmod(int(flat),w)
        hit,_,tri,_=surface['bvh'].ray_cast(origin,ray(x,y))
        if hit is None:
            points.append(None);continue
        a,b,c=(surface['vertices'][j] for j in surface['triangles'][tri])
        weights=barycentric_transform(hit,a,b,c,*axes)
        if min(weights)<-1e-4 or max(weights)>1.0001:
            bad+=1;points.append(None);continue
        q=world_to_camera_view(scene,camera,hit)
        error=max(error,abs(q.x*w-(x+.5)),abs((1-q.y)*h-(y+.5)))
        points.append((int(tri),tuple(weights)))
    return (pixels,points),dict(pixels=len(pixels),ray_hits=sum(p is not None for p in points),
                               max_reprojection_error_px=error,outside_barycentric=bad)


def project(scene,camera,source,target,actor,w,h):
    pixels,points=source['points'][actor]
    result=np.empty((len(pixels),3),np.int32)
    result[:,0]=pixels;result[:,1]=-1;result[:,2]=MISS
    surface=target['surfaces'].get(actor)
    origin=camera.matrix_world.translation
    for k,point in enumerate(points):
        if point is None:continue
        if surface is None:
            result[k,2]=ABSENT;continue
        tri,weights=point
        a,b,c=(surface['vertices'][j] for j in surface['triangles'][tri])
        p=a*weights[0]+b*weights[1]+c*weights[2]
        q=world_to_camera_view(scene,camera,p)
        if q.z<=0 or not (0<=q.x<1 and 0<q.y<=1):
            result[k,2]=OUTSIDE;continue
        x=int(q.x*w);y=int((1-q.y)*h)
        result[k,1]=y*w+x
        owner=target['owners'][y,x]
        if owner==0:result[k,2]=BACKGROUND;continue
        if owner!=target['ids'][actor]:result[k,2]=OTHER;continue
        direction=p-origin;distance=direction.length
        hit,_,_,depth=surface['bvh'].ray_cast(origin,direction.normalized())
        result[k,2]=SELF if hit is None or abs(depth-distance)>.001 else COMMON
    return result


def main():
    p=argparse.ArgumentParser()
    for name in ('renderer','proxy','base','spec','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    import importlib.util
    def load(name,path):
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    base=load('material_base',args.base)
    renderer=load('material_renderer',args.renderer)
    Proxy=load('material_proxy',args.proxy).Proxy
    raw=args.spec.read_bytes();spec=json.loads(raw)
    folder=Path(spec['output_dir'])
    original=json.loads((folder/'render-manifest.json').read_bytes())
    if original['spec_sha256']!=hashlib.sha256(raw).hexdigest():raise ValueError('spec differs')
    spec['output_dir']=str(args.output/'intercepted-loop')
    actors=[a['actor_id'] for a in spec['actors']]
    ids={a:i+1 for i,a in enumerate(actors)}
    if len(ids)!=len(actors) or len(ids)>255:raise ValueError('invalid actors')
    by={(m['role'],m['source_frame'],m['actor_id']):m['path'] for m in original['actor_masks']}
    w,h=spec['width'],spec['height'];roles=list(spec['cameras'])
    captures=[];build=renderer._build_actor
    def actor(*a,**kw):
        result=build(*a,**kw);captures.append(result[-1]);return result
    renderer._build_actor=actor
    renderer._actor_mask_outputs=lambda *_a,**_kw:[]
    calls=0;recent={r:deque(maxlen=2) for r in roles};frames={r:[] for r in roles}
    maps={r:[] for r in roles};keys={r:[] for r in roles};offsets={r:[0] for r in roles}
    topology={};surfaces={}
    def inspect(**_kw):
        nonlocal calls,surfaces
        tick,k=divmod(calls,len(roles));calls+=1;role=roles[k]
        scene=bpy.context.scene;camera=scene.camera
        if camera.name!=role:raise ValueError('camera differs')
        if k==0:
            surfaces={}
            for i,a in enumerate(actors):
                if not spec['actors'][i]['trajectory']['samples'][tick]['actor_present']:continue
                surface=base.mesh_surface(captures[i])
                if a in topology and topology[a]!=surface['topology']:raise ValueError('topology changed')
                topology[a]=surface['topology'];surfaces[a]=surface
        owners=np.zeros((h,w),np.uint8);points={};counts={}
        ray=base.pixel_ray(scene,camera,w,h)
        for a in actors:
            mask=base.read_mask(folder/by[role,tick,a],w,h)
            if np.any(owners[mask]):raise ValueError('overlapping source masks')
            owners[mask]=ids[a]
            if a not in surfaces:
                if mask.any():raise ValueError('absent actor is visible')
                points[a]=(np.empty(0,np.int32),[])
                counts[a]=dict(pixels=0,ray_hits=0,max_reprojection_error_px=0.,outside_barycentric=0)
            else:
                points[a],counts[a]=sample(surfaces[a],mask,scene,camera,ray,w,h)
        current=dict(tick=tick,surfaces=surfaces,points=points,counts=counts,owners=owners,ids=ids)
        frames[role].append(dict(tick=tick,actors=counts))
        for before in recent[role]:
            for src,dst in ((before,current),(current,before)):
                if abs(src['tick']-dst['tick']) not in (1,2):raise ValueError('clock differs')
                arr=np.concatenate([project(scene,camera,src,dst,a,w,h) for a in actors])
                arr=arr[np.argsort(arr[:,0],kind='stable')]
                if len(arr)!=int(np.count_nonzero(src['owners'])) or len(np.unique(arr[:,0]))!=len(arr):
                    raise ValueError('map extent differs')
                maps[role].append(arr);keys[role].append((src['tick'],dst['tick']))
                offsets[role].append(offsets[role][-1]+len(arr))
        recent[role].append(current)
        return {'FINISHED'}
    renderer.bpy=Proxy(bpy,ops=Proxy(bpy.ops,render=Proxy(bpy.ops.render,render=inspect)))
    replay=renderer._render_multi_actor(raw,spec)
    n=original['source_frames']
    if calls!=n*len(roles) or replay['samples']!=original['samples'] or replay['actors']!=original['actors']:
        raise ValueError('original native pose replay differs')
    for r in roles:
        if [x['tick'] for x in frames[r]]!=list(range(n)):raise ValueError('frame clock differs')
        expected={(i,j) for i in range(n) for j in range(max(0,i-2),min(n,i+3)) if i!=j}
        if len(keys[r])!=len(expected) or set(keys[r])!=expected:raise ValueError('pair clock differs')
        np.savez_compressed(args.output/(r+'.npz'),keys=np.asarray(keys[r],np.int32),
                            offsets=np.asarray(offsets[r],np.int64),maps=np.concatenate(maps[r]))
    result=dict(spec_sha256=hashlib.sha256(raw).hexdigest(),blender=bpy.app.version_string,
                shape=[h,w],pose_replay=True,topology=topology,frames=frames)
    (args.output/'result.json').write_text(json.dumps(result,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
