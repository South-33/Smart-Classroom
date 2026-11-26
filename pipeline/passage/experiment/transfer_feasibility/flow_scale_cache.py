"""Reusable anonymous same-camera flow evidence, independent of metric depth.

Acquire every short temporal pair once; geometry selects candidate edges
and supplies depths later. The cache is compact and never stores identity,
RGB or dense flow fields. Source/observation/calibration/engine bindings
must match before replay; the experiment receipt binds the cache bytes.
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np

from pipeline.passage.benchmark.mask_observations import unpack
from pipeline.passage.experiment.transfer_feasibility import (
    native_continuation_graph as graph, relative_ground_motion as relative,
    region_scaled_motion as scaled,
)
from pipeline.passage.training.source_binding import sha256_file


def context(scene,data,rows,cameras,dt):
    return dict(version=1,source_sha256=scene.source.source_sha256,
        observation_binding=data['binding'],shape=list(map(int,data['shape'])),
        cameras=cameras,dt=dt,rows=rows,
        engine=dict(opencv=cv2.__version__,numpy=np.__version__,
            build=hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),
            threads=cv2.getNumThreads(),
            measurement_sha256=sha256_file(Path(relative.__file__)),
            cache_sha256=sha256_file(Path(__file__))))


def short_edges(rows,dt):
    return {e:t for e,t in graph.temporal_graph(rows,dt).items() if t<=125}


def unit_measurement(a,b,forward,backward,cal):
    counts=[len(forward[0]),len(backward[0])]
    fraction=[n/int(m.sum()) for n,m in zip(counts,(a,b),strict=True)]
    fits=None
    if all(n>=10 and n>=.2*m.sum() for n,m in zip(counts,(a,b),strict=True)):
        x=relative.translation(*forward,cal,1.)
        y=relative.translation(*backward,cal,1.)
        if x is not None and y is not None:
            fits=dict(forward=x[0].tolist(),backward=y[0].tolist(),
                      condition=max(x[1],y[1]),support=counts)
    return fraction,fits


def scale_value(unit,da,db,focal):
    if unit is None:return None
    if not (np.isfinite(da) and np.isfinite(db) and da>0 and db>0):
        return None
    # Huber's resolution floor scales with depth; the absolute 1e-12
    # residual denominator cannot affect weights in this domain.
    if min(da,db)/focal<1e-12 or 1./focal<1e-12:
        raise ValueError('depth outside scale-homogeneous fit domain')
    x=np.asarray(unit['forward'])*da;y=np.asarray(unit['backward'])*db
    return dict(delta=((x-y)/2).tolist(),condition=unit['condition'],
                cycle_m=float(np.linalg.norm(x+y)),support=unit['support'])


def acquire(scene,data,rows,cameras,dt):
    ctx=context(scene,data,rows,cameras,dt)
    shape=tuple(data['shape']);cal={r:relative.basis(c,shape) for r,c in cameras.items()}
    possible=short_edges(rows,dt)
    ids={i for edge in possible for i in edge}
    masks={i:unpack(data['masks'][i],shape) for i in ids}
    frames={(r['role'],r['source_frame']):r['path'] for r in data['rows']}
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    def framekey(edge):
        i,j=edge;return rows[i]['camera_role'],rows[i]['frame_index'],rows[j]['frame_index']
    last=None;frame_pairs=0;out=[]
    for i,j in sorted(possible,key=framekey):
        key=framekey((i,j));role,t,u=key
        if key!=last:
            aa,bb=[cv2.imread(str(scene.source.folder/frames[role,k]),cv2.IMREAD_GRAYSCALE) for k in (t,u)]
            if aa is None or bb is None or aa.shape!=shape or bb.shape!=shape:
                raise ValueError('source image differs')
            fw=dis.calc(aa,bb,None);bw=dis.calc(bb,aa,None)
            last=key;frame_pairs+=1
        a,b=masks[i],masks[j]
        f=relative.flow_pairs(a,b,fw,bw);g=relative.flow_pairs(b,a,bw,fw)
        fraction,unit=unit_measurement(a,b,f,g,cal[role])
        out.append(dict(edge=[i,j],gap_ms=possible[i,j],fraction=fraction,unit=unit))
    return dict(context=ctx,records=out,frame_pairs=frame_pairs)


def replay(cache,scene,data,rows,cameras,dt,bounds,possible):
    if cache['context']!=context(scene,data,rows,cameras,dt):
        raise ValueError('flow cache context differs')
    all_edges=short_edges(rows,dt)
    lookup={tuple(r['edge']):r for r in cache['records']}
    if len(lookup)!=len(cache['records']) or set(lookup)!=set(all_edges):
        raise ValueError('flow cache edge extent differs')
    if any(r['gap_ms']!=all_edges[e] for e,r in lookup.items()):
        raise ValueError('flow cache clock differs')
    if any(e not in lookup or lookup[e]['gap_ms']!=t for e,t in possible.items()):
        raise ValueError('requested edge outside flow cache')
    cal={r:relative.basis(c,tuple(data['shape'])) for r,c in cameras.items()}
    ids={i for edge in possible for i in edge}
    depths={i:sum(scaled.depth_interval(np.asarray(bounds[i]),cal[rows[i]['camera_role']]))/2 for i in ids}
    def framekey(edge):
        i,j=edge;return rows[i]['camera_role'],rows[i]['frame_index'],rows[j]['frame_index']
    out=[]
    # Preserve original measure's stable ordering for equal frame keys.
    for i,j in sorted(possible,key=framekey):
        r=lookup[i,j];role=rows[i]['camera_role']
        out.append(dict(edge=[i,j],gap_ms=r['gap_ms'],fraction=r['fraction'],
                        value=scale_value(r['unit'],depths[i],depths[j],cal[role][-1])))
    return out
