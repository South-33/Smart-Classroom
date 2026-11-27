"""Attach a delivered animation to its explicitly matching delivered skin.

No retargeting, root warp, animation resampling or geometry modification.
"""
import argparse
import copy
import json
from pathlib import Path
import struct
import subprocess
import zipfile

import numpy as np

from pipeline.passage.experiment.contact_stepping.style_landmark_audit import landmarks
from pipeline.passage.experiment.contact_stepping.style_material_contact import contact_metrics, write_new
from pipeline.passage.training.source_binding import sha256_file


def split(raw):
    magic,version,size,n,kind=struct.unpack_from('<4sIIII',raw)
    if (magic,version,size,kind)!=(b'glTF',2,len(raw),0x4e4f534a):raise ValueError('invalid GLB')
    doc=json.loads(raw[20:20+n]);length,kind=struct.unpack_from('<II',raw,20+n);data=raw[28+n:]
    if kind!=0x004e4942 or len(data)!=length or len(doc['buffers'])!=1 or doc['buffers'][0]['byteLength']!=length:
        raise ValueError('unexpected binary buffer')
    return doc,data


def transform(node,key):
    return node.get(key,{'translation':[0,0,0],'rotation':[0,0,0,1],'scale':[1,1,1]}[key])


def attach(body_raw,clip_raw):
    body,base=split(body_raw);clip,extra=split(clip_raw)
    if not body.get('skins') or clip.get('skins') or clip.get('meshes') or clip.get('extensionsUsed'):
        raise ValueError('expected separate matching skin and animation')
    anim,=clip['animations'];joints=body['skins'][0]['joints'];joint_set=set(joints)
    if len(joint_set)!=66 or any(set(s['joints'])!=joint_set for s in body['skins']):raise ValueError('unexpected skin joints')
    animated={(c['target']['node'],c['target']['path']) for c in anim['channels']}
    if len(animated)!=len(anim['channels']) or any(i not in joint_set or k not in ('rotation','translation') for i,k in animated):raise ValueError('unexpected channels')
    if {i for i,k in animated if k=='rotation'}!=joint_set:raise ValueError('incomplete joint rotation channels')
    for i in joints:
        a,b=body['nodes'][i],clip['nodes'][i]
        if a['name']!=b['name'] or a.get('children',[])!=b.get('children',[]) or 'matrix' in a or 'matrix' in b:
            raise ValueError('joint hierarchy differs')
        for key in ('translation','rotation','scale'):
            if (i,key) in animated:
                if key in b:a[key]=copy.deepcopy(b[key])
                else:a.pop(key,None)
            elif not np.array_equal(transform(a,key),transform(b,key)):
                raise ValueError('unanimated joint transform differs')
    # The source wrappers are identity transforms; the supplied skin wrappers
    # are identical apart from the extra skinned mesh children and outer name.
    for doc in (body,clip):
        for i,n in enumerate(doc['nodes']):
            if i not in joint_set and 'mesh' not in n:
                if 'matrix' in n or any(transform(n,k)!=v for k,v in [('translation',[0,0,0]),('rotation',[0,0,0,1]),('scale',[1,1,1])]):
                    raise ValueError('nonidentity wrapper')
    if len(base)%4 or len(extra)%4:raise ValueError('unaligned binary')
    view_offset=len(body['bufferViews']);accessor_offset=len(body['accessors'])
    for row in clip['bufferViews']:
        if row['buffer']!=0:raise ValueError('unexpected buffer')
        body['bufferViews'].append(dict(row,byteOffset=len(base)+row.get('byteOffset',0)))
    for row in clip['accessors']:
        if 'sparse' in row:raise ValueError('sparse animation accessor')
        body['accessors'].append(dict(row,bufferView=row['bufferView']+view_offset))
    for row in anim['samplers']:
        row['input']+=accessor_offset;row['output']+=accessor_offset
    body['animations']=[anim];body['buffers'][0]['byteLength']=len(base)+len(extra)
    doc=json.dumps(body,separators=(',',':'),allow_nan=False).encode();doc+=b' '*((-len(doc))%4)
    return struct.pack('<4sIIII',b'glTF',2,28+len(doc)+len(base)+len(extra),len(doc),0x4e4f534a)+doc+struct.pack('<II',len(base)+len(extra),0x004e4942)+base+extra


def run(path):
    f=json.loads(path.read_bytes());files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for name,h in files.items():
        if sha256_file(Path(name))!=h:raise ValueError('binding differs: '+name)
    if sha256_file(Path(f['blender']))!=f['blender_sha256']:raise ValueError('Blender differs')
    out=Path(f['result_path']);out.parent.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(f['archive']) as z:
        body=z.read(f['body']);clip=z.read(f['clip'])
    motion=out.parent/'motion.glb';native=out.parent/'native.glb';motion.write_bytes(clip);native.write_bytes(attach(body,clip))
    t,a=landmarks(motion,['pelvis','foot_l','foot_r','ball_l','ball_r'],0,f['ticks']-1,native_fps=30,static_scale=True)
    u,b=landmarks(native,list(a),0,f['ticks']-1,native_fps=30,static_scale=True)
    if len(t)!=f['ticks'] or not np.allclose(t,np.arange(len(t))/30,rtol=0,atol=1e-6) or not np.array_equal(t,u) or any(not np.array_equal(a[k],b[k]) for k in a):raise ValueError('native motion parity differs')
    spec=out.parent/'spec.json';capture=out.parent/'capture.npz'
    write_new(spec,dict(asset=native.as_posix(),asset_sha256=sha256_file(native),clock_s=t.tolist(),native_fps=30,root_bone='pelvis'))
    subprocess.run([str(Path(f['blender']).resolve()),'--background','--factory-startup','--python-exit-code','1','--python',str(Path(f['worker']).resolve()),'--',str(spec.resolve()),str(capture.resolve())],check=True)
    with np.load(capture,allow_pickle=False) as z:
        if z['spec_sha256'].item()!=sha256_file(spec) or not np.array_equal(z['clock_s'],t):raise ValueError('capture clock differs')
        err=float(np.linalg.norm(z['roots']-a['pelvis'],axis=1).max())
        if err>.002:raise ValueError('delivered pelvis differs')
        floor=float(z['bounds'][:,0,2].min());metrics=contact_metrics({s:z[s] for s in 'lr'},t)
    travel=float(np.linalg.norm(a['pelvis'][-1,:2]-a['pelvis'][0,:2]));speed=float((np.linalg.norm(np.diff(a['pelvis'][:,:2],axis=0),axis=1)/np.diff(t)).max())
    r=dict(freeze_sha256=sha256_file(path),bindings=f['bindings'],native_joint_parity=True,ticks=len(t),pelvis_parity_m=err,travel_m=travel,max_speed_m_s=speed,min_mesh_z_m=floor,contact=metrics,passed=bool(floor>=-.01 and metrics['passed'] and speed<=2),outputs={p.as_posix():sha256_file(p) for p in (motion,native,spec,capture)})
    write_new(out,r);print(json.dumps(r,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
