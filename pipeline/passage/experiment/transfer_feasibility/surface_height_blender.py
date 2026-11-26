"""No-RGB pose replay for privileged body-height evidence.

Calibration exports conservative per-height-band body-radius bounds from
evaluated triangles. Measurement exports actual AOV-owned visible ray hits.
Neither output is an observable runtime input.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.geometry import barycentric_transform


EDGES=np.arange(-.25,2.5,.25)


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def envelope(surface,root):
    vertices=np.asarray(surface['vertices'],np.float64)
    tri=vertices[np.asarray(surface['triangles'])]
    z0=tri[:,:,2].min(1);z1=tri[:,:,2].max(1)
    radius=np.linalg.norm(tri[:,:,:2]-root[:2],axis=2).max(1)
    if z0.min()<EDGES[0] or z1.max()>EDGES[-1]:raise ValueError('mesh outside fixed height bands')
    return np.array([radius[(z0<=hi)&(z1>=lo)].max(initial=0.)
                     for lo,hi in zip(EDGES[:-1],EDGES[1:],strict=True)])


def ray_hits(surface,mask,scene,camera,ray,w,h):
    origin=camera.matrix_world.translation
    axes=(Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1)))
    pixels=np.flatnonzero(mask).astype(np.int32)
    xyz=np.full((len(pixels),3),np.nan,np.float32)
    bad=0;error=0.
    for k,flat in enumerate(pixels):
        y,x=divmod(int(flat),w)
        hit,_,tri,_=surface['bvh'].ray_cast(origin,ray(x,y))
        if hit is None:continue
        a,b,c=(surface['vertices'][j] for j in surface['triangles'][tri])
        weights=barycentric_transform(hit,a,b,c,*axes)
        if min(weights)<-1e-4 or max(weights)>1.0001:
            bad+=1;continue
        q=world_to_camera_view(scene,camera,hit)
        error=max(error,abs(q.x*w-(x+.5)),abs((1-q.y)*h-(y+.5)))
        xyz[k]=hit
    return pixels,xyz,dict(pixels=len(pixels),ray_hits=int(np.isfinite(xyz[:,0]).sum()),
                           outside_barycentric=bad,max_reprojection_error_px=error)


def main():
    p=argparse.ArgumentParser()
    for name in ('renderer','proxy','base','spec','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--mode',choices=('calibrate','measure'),required=True)
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    base=load('height_base',args.base);renderer=load('height_renderer',args.renderer)
    Proxy=load('height_proxy',args.proxy).Proxy
    raw=args.spec.read_bytes();spec=json.loads(raw)
    folder=Path(spec['output_dir']);original=json.loads((folder/'render-manifest.json').read_bytes())
    if original['spec_sha256']!=hashlib.sha256(raw).hexdigest():raise ValueError('spec differs')
    spec['output_dir']=str(args.output/'intercepted-loop')
    actors=[a['actor_id'] for a in spec['actors']]
    by={(m['role'],m['source_frame'],m['actor_id']):m['path'] for m in original['actor_masks']}
    w,h=spec['width'],spec['height'];roles=list(spec['cameras'])
    captures=[];build=renderer._build_actor
    def actor(*a,**kw):
        result=build(*a,**kw);captures.append(result[-1]);return result
    renderer._build_actor=actor;renderer._actor_mask_outputs=lambda *_a,**_kw:[]
    calls=0;surfaces={};topology={};radius=np.zeros(len(EDGES)-1)
    frames={r:[] for r in roles};keys={r:[] for r in roles}
    indices={r:[] for r in roles};hits={r:[] for r in roles};offsets={r:[0] for r in roles}
    pose_count=0
    def inspect(**_kw):
        nonlocal calls,surfaces,radius,pose_count
        tick,k=divmod(calls,len(roles));calls+=1;role=roles[k]
        scene=bpy.context.scene;camera=scene.camera
        if camera.name!=role:raise ValueError('camera differs')
        if k==0:
            surfaces={}
            for i,a in enumerate(actors):
                sample=spec['actors'][i]['trajectory']['samples'][tick]
                if not sample['actor_present']:continue
                s=base.mesh_surface(captures[i])
                if a in topology and topology[a]!=s['topology']:raise ValueError('topology differs')
                topology[a]=s['topology'];surfaces[a]=s;pose_count+=1
                if args.mode=='calibrate':radius=np.maximum(radius,envelope(s,np.asarray(sample['position_m'])))
        if args.mode=='calibrate':return {'FINISHED'}
        ray=base.pixel_ray(scene,camera,w,h);counts={};owners=np.zeros((h,w),bool)
        for i,a in enumerate(actors):
            mask=base.read_mask(folder/by[role,tick,a],w,h)
            if np.any(owners&mask):raise ValueError('overlapping masks')
            owners|=mask
            if a not in surfaces:
                if mask.any():raise ValueError('absent actor visible')
                pix=np.empty(0,np.int32);xyz=np.empty((0,3),np.float32)
                c=dict(pixels=0,ray_hits=0,outside_barycentric=0,max_reprojection_error_px=0.)
            else:pix,xyz,c=ray_hits(surfaces[a],mask,scene,camera,ray,w,h)
            counts[a]=c;keys[role].append((tick,i));indices[role].append(pix);hits[role].append(xyz)
            offsets[role].append(offsets[role][-1]+len(pix))
        frames[role].append(dict(tick=tick,actors=counts))
        return {'FINISHED'}
    renderer.bpy=Proxy(bpy,ops=Proxy(bpy.ops,render=Proxy(bpy.ops.render,render=inspect)))
    replay=renderer._render_multi_actor(raw,spec)
    if (calls!=original['source_frames']*len(roles) or replay['samples']!=original['samples'] or
            replay['actors']!=original['actors']):raise ValueError('original pose replay differs')
    if args.mode=='measure':
        for r in roles:
            np.savez_compressed(args.output/(r+'.npz'),keys=np.asarray(keys[r],np.int32),
                                offsets=np.asarray(offsets[r],np.int64),
                                pixels=np.concatenate(indices[r]),xyz=np.concatenate(hits[r]))
    result=dict(spec_sha256=hashlib.sha256(raw).hexdigest(),pose_replay=True,mode=args.mode,
                topology=topology,poses=pose_count,actors=actors,shape=[h,w],edges=EDGES.tolist(),
                radius=radius.tolist() if args.mode=='calibrate' else None,frames=frames)
    (args.output/'result.json').write_text(json.dumps(result,allow_nan=False),encoding='utf-8')


if __name__=='__main__':main()
