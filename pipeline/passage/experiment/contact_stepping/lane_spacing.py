"""Test one rigid lateral shift of cached qualified surfaces, without pose evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from mathutils.bvhtree import BVHTree


def tree(vertices, triangles):
    return BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)


def box_tree(lo, hi):
    vertices=[(x,y,z) for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]
    faces=[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)]
    return BVHTree.FromPolygons(vertices,faces)


def run(f):
    rows=[r for r in json.loads(Path(f['boundary_path']).read_bytes()) if r['camera_index']==0]
    arrays={}
    for name, binding in f['cache'].items():
        path=Path(binding['path']); assert hashlib.sha256(path.read_bytes()).hexdigest()==binding['sha256']
        with np.load(path,allow_pickle=False) as data:
            arrays[name]=(data['vertices'],data['triangles'])
        v,t=arrays[name]
        assert v.shape[0]==len(rows) and v.ndim==3 and v.shape[2]==3 and np.isfinite(v).all()
        assert t.ndim==2 and t.shape[1]==3 and t.min()>=0 and t.max()<v.shape[1]
    boxes=[(o['id'],np.array(o['min_m']),np.array(o['max_m'])) for o in f['obstacles']]
    boxes=[(name,lo,hi,box_tree(lo,hi)) for name,lo,hi in boxes]
    results={}
    for label,dx in [('baseline',0.),('shifted',f['shift_first_m'])]:
        pair_rows=[]; scenery=[]; lateral=[]
        for tick,row in enumerate(rows):
            assert row['tick']==tick
            trees={}; points={}
            for name,(v,t) in arrays.items():
                raw=v[tick]; assert hashlib.sha256(raw.tobytes()).hexdigest()==row['actors'][name]['mesh_sha256']
                points[name]=raw+np.array([dx,0.,0.]) if name=='first' and dx else raw
                trees[name]=tree(points[name],t)
                p=points[name]; pmin=p.min(axis=0); pmax=p.max(axis=0)
                for oid,lo,hi,bt in boxes:
                    if np.any(pmax<lo) or np.any(pmin>hi): continue
                    pairs=len(trees[name].overlap(bt)); inside=int(np.sum(np.all((p>lo)&(p<hi),axis=1)))
                    if pairs or inside: scenery.append(dict(tick=tick,actor=name,obstacle=oid,triangle_pairs=pairs,interior_vertices=inside))
            pairs=len(trees['first'].overlap(trees['second']))
            if label=='baseline': assert pairs==row['actor_surface_overlap_pairs']
            if pairs: pair_rows.append(dict(tick=tick,pairs=pairs))
            lateral.append(float(points['second'][:,0].max()-points['first'][:,0].min()))
        results[label]=dict(actor_overlap_ticks=pair_rows,scenery_overlap_rows=scenery,max_lateral_projection_overlap_m=max(lateral),ticks=len(rows))
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--freeze',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:]); assert not args.output.exists()
    f=json.loads(args.freeze.read_bytes()); assert hashlib.sha256(Path(f['boundary_path']).read_bytes()).hexdigest()==f['boundary_sha256']
    args.output.write_text(json.dumps(run(f),indent=2),encoding='utf-8')
