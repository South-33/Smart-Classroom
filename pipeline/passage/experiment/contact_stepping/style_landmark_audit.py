"""Attribute native motion versus retarget geometry without modifying either."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

from pipeline.passage.experiment.contact_stepping.style_source_screen import channels
from pipeline.passage.experiment.contact_stepping.style_material_contact import write_new
from pipeline.passage.training.source_binding import sha256_file


def rotate(q, v):
    xyz = q[..., :3]
    t = 2 * np.cross(xyz, v)
    return v + q[..., 3:] * t + np.cross(xyz, t)


def multiply(a, b):
    x, y = a[..., :3], b[..., :3]
    w, z = a[..., 3:], b[..., 3:]
    return np.concatenate((w*y + z*x + np.cross(x,y), w*z - np.sum(x*y,axis=-1,keepdims=True)),axis=-1)


def landmarks(path, names, lo, hi, *, native_fps=60, static_scale=False):
    raw = path.read_bytes()
    doc = json.loads(raw[20:20+struct.unpack_from('<I',raw,12)[0]])
    nodes = doc['nodes']; by_name = {n['name']:i for i,n in enumerate(nodes)}
    parents = {child:i for i,n in enumerate(nodes) for child in n.get('children',[])}
    required = set()
    for name in names:
        i = by_name[name]
        while i not in required:
            required.add(i)
            if i not in parents: break
            i = parents[i]
    requested = {(nodes[c['target']['node']]['name'],c['target']['path']) for c in doc['animations'][0]['channels'] if c['target']['node'] in required}
    time, samples = channels(path,requested,native_fps=native_fps)
    time = time[lo:hi+1]; count = len(time); cache={}
    def pose(i):
        if i in cache: return cache[i]
        n=nodes[i]
        if 'matrix' in n or (not static_scale and n.get('scale',[1,1,1]) != [1,1,1]): raise ValueError('unexpected node transform')
        def value(key,default):
            k=(n['name'],key)
            return samples[k][lo:hi+1] if k in samples else np.broadcast_to(n.get(key,default),(count,len(default)))
        t=value('translation',[0,0,0]); q=value('rotation',[0,0,0,1])
        if not np.allclose(np.linalg.norm(q,axis=1),1,atol=1e-5): raise ValueError('nonunit quaternion')
        if static_scale:
            scale=np.asarray(n.get('scale',[1,1,1]),dtype=float)
            if scale.shape!=(3,) or not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError('invalid static scale')
            basis=np.broadcast_to(np.eye(3),(count,3,3))
            q=rotate(q[:,None,:],basis).transpose(0,2,1)*scale
            if i in parents:
                pt,pq=pose(parents[i]);t=pt+np.einsum('nij,nj->ni',pq,t);q=pq@q
        elif i in parents:
            pt,pq=pose(parents[i]); t=pt+rotate(pq,t);q=multiply(pq,q)
        cache[i]=(t,q); return t,q
    return time,{name:pose(by_name[name])[0][:,[0,2,1]]*[1,-1,1] for name in names}


def compare(source, target, clock, scale):
    """Compare homologous landmark increments, not unequal absolute heights."""
    a=source*scale; b=target; dt=np.diff(clock)
    av=np.diff(a,axis=0)/dt[:,None];bv=np.diff(b,axis=0)/dt[:,None]
    # Predeclared geometric low-speed/low-height heuristic, not force truth.
    low=(a[:-1,2]<=a[:,2].min()+.03)&(a[1:,2]<=a[:,2].min()+.03)
    stationary=low&(np.linalg.norm(av[:,:2],axis=1)<=.2)
    excess=np.linalg.norm(bv[:,:2],axis=1)>.2
    drift=b-a; delta=drift-drift.mean(axis=0)
    return dict(source_min_z_m=float(a[:,2].min()),target_min_z_m=float(b[:,2].min()),
                source_z_span_m=float(np.ptp(a[:,2])),target_z_span_m=float(np.ptp(b[:,2])),
                mean_offset_m=drift.mean(axis=0).tolist(),p95_offset_variation_m=float(np.quantile(np.linalg.norm(delta,axis=1),.95)),
                source_stationary_intervals=int(stationary.sum()),target_fast_on_source_stationary=int((stationary&excess).sum()),
                source_stationary_indices=np.flatnonzero(stationary).tolist(),target_fast_indices=np.flatnonzero(stationary&excess).tolist())


def run(path):
    f=json.loads(path.read_bytes()); files=f['bindings']['files']
    if sha256_file(Path(__file__))!=f['bindings']['helper_sha256']:raise ValueError('helper differs')
    for name,h in files.items():
        if sha256_file(Path(name))!=h:raise ValueError('binding differs: '+name)
    mapping=f['mapping'];lo,hi=f['crop']; scale=f['scale']
    t,a=landmarks(Path(f['source']),['Hips',*mapping],lo,hi)
    u,b=landmarks(Path(f['engine']),['root',*mapping.values()],lo,hi)
    with np.load(f['capture'],allow_pickle=False) as cache:
        if not np.array_equal(t,u) or not np.array_equal(t,cache['clock_s']):raise ValueError('clock mismatch')
        root_error=float(np.linalg.norm(b['root']-cache['roots'],axis=1).max())
        if root_error>.002:raise ValueError('FK root differs from Blender')
        floor=cache['bounds'][:,0,2]; worst=int(np.argmin(floor)); near={s:cache[s][:,:,2].min(axis=1) for s in 'lr'}
        rows={name:compare(a[name],b[other],t,scale) for name,other in mapping.items()}
        points={name:dict(source_scaled_z_m=float(a[name][worst,2]*scale),target_z_m=float(b[other][worst,2])) for name,other in mapping.items()}
        detail=dict(worst_source_index=lo+worst,mesh_min_z_m=float(floor[worst]),landmarks=points,foot_min_z_m={s:float(v[worst]) for s,v in near.items()})
    result=dict(freeze_sha256=sha256_file(path),bindings=f['bindings'],root_parity_m=root_error,frames=len(t),landmarks=rows,worst_penetration=detail,decision='landmark_attribution_diagnostic_only')
    write_new(Path(f['result_path']),result)
    print(json.dumps({**result,'bindings':None,'landmarks':{k:{i:v for i,v in row.items() if not i.endswith('indices')} for k,row in rows.items()}},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',type=Path,required=True);run(p.parse_args().freeze)
