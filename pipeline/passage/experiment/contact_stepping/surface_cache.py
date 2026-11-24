"""Capture evaluated surfaces once; query collision attribution without pose replay.

Run under Blender. Cache coordinates are world-space float64, not a new source.
Dominant triangle skin groups and triangle bounds are diagnostic proxies.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from mathutils.bvhtree import BVHTree


def triangle_groups(objects,triangles,vertex_count):
    weights=[]
    source_triangles=[]
    for obj in objects:
        names={g.index:g.name for g in obj.vertex_groups}
        base=len(weights)
        obj.data.calc_loop_triangles()
        source_triangles.extend(tuple(base+i for i in tri.vertices) for tri in obj.data.loop_triangles)
        weights.extend({names[g.group]:float(g.weight) for g in v.groups} for v in obj.data.vertices)
    if len(weights)!=vertex_count or not np.array_equal(source_triangles,triangles):
        raise ValueError('source/evaluated topology differs')
    groups=[]
    for tri in triangles:
        sums=Counter()
        for i in tri: sums.update(weights[i])
        groups.append(max(sums,key=lambda k:(sums[k],k)) if sums else 'unweighted')
    return np.asarray(groups)


def capture(spec,output):
    sys.path.insert(0,str(Path(__file__).parent))
    import joint_replay
    frames={}; topology={}; groups={}
    def observe(tick,name,objects,vertices,triangles):
        tris=np.asarray(triangles,dtype=np.int32)
        if name not in frames:
            frames[name]=[]; topology[name]=tris
            groups[name]=triangle_groups(objects,triangles,len(vertices))
        if tick!=len(frames[name]) or not np.array_equal(tris,topology[name]):
            raise ValueError('cache clock or topology changed')
        frames[name].append(vertices)
    sys.argv=[sys.argv[0],'--','--spec',str(spec),'--output',str(output)]
    joint_replay.main(observe=observe)
    for name,rows in frames.items():
        np.savez(output/f'surface-{name}.npz',vertices=np.stack(rows),triangles=topology[name],groups=groups[name])


def query(cache,boundaries,output):
    if output.exists(): raise FileExistsError(output)
    start=time.perf_counter()
    rows=[r for r in json.loads(boundaries.read_bytes()) if r['camera_index']==0]
    names=list(rows[0]['actors']); assert len(names)==2
    arrays={}
    for name in names:
        with np.load(cache/f'surface-{name}.npz',allow_pickle=False) as data:
            arrays[name]={k:data[k] for k in ('vertices','triangles','groups')}
        a=arrays[name]; v,t,g=(a[k] for k in ('vertices','triangles','groups'))
        assert v.dtype==np.float64 and v.ndim==3 and v.shape[0]==len(rows) and v.shape[2]==3 and np.isfinite(v).all()
        assert t.ndim==2 and t.shape[1]==3 and t.min()>=0 and t.max()<v.shape[1] and len(t)==len(g)
    reports=[]
    for tick,row in enumerate(rows):
        assert row['tick']==tick
        trees=[]; points=[]
        for name in names:
            a=arrays[name]; v=a['vertices'][tick]; t=a['triangles']; points.append(v)
            assert len(v)==row['actors'][name]['vertex_count'] and hashlib.sha256(v.tobytes()).hexdigest()==row['actors'][name]['mesh_sha256']
            trees.append(BVHTree.FromPolygons(v.tolist(),t.tolist(),all_triangles=True))
        pairs=trees[0].overlap(trees[1]); assert len(pairs)==row['actor_surface_overlap_pairs']
        if not pairs: continue
        hist=Counter((str(arrays[names[0]]['groups'][a]),str(arrays[names[1]]['groups'][b])) for a,b in pairs)
        bounds={}
        for i,name in enumerate(names):
            tris=arrays[name]['triangles'][sorted({pair[i] for pair in pairs})]
            vertices=points[i][tris].reshape(-1,3)
            bounds[name]=dict(min_m=vertices.min(axis=0).tolist(),max_m=vertices.max(axis=0).tolist(),triangles=len(tris))
        reports.append(dict(tick=tick,pairs=len(pairs),group_pairs=[dict(first=a,second=b,count=n) for (a,b),n in hist.most_common()],triangle_bounds=bounds))
    result=dict(ticks=len(rows),actor_mesh_hashes=len(rows)*len(names),overlap_counts_exact=True,overlaps=reports,query_seconds=time.perf_counter()-start)
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    c=sub.add_parser('capture'); c.add_argument('--spec',type=Path,required=True); c.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('query'); q.add_argument('--cache',type=Path,required=True); q.add_argument('--boundaries',type=Path,required=True); q.add_argument('--output',type=Path,required=True)
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if args.action=='capture': capture(args.spec,args.output)
    else: query(args.cache,args.boundaries,args.output)


if __name__=='__main__': main()
