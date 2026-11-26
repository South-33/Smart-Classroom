"""Reusable anonymous short-clock graph over packed mask observations.

Exactly the single-observation motion cost (zero predicted displacement);
not the multi-observation velocity cost used by causal tracking. Costs are
computed once, before credit, and shared by link and history diagnostics.
"""
from collections import defaultdict

import numpy as np

from pipeline.passage.experiment.transfer_feasibility.motion_groups import iou_box
from pipeline.passage.experiment.transfer_feasibility.observable_history import reach, reciprocal


def short_edges(rows, dt, horizon=300):
    """Forward same-camera resources, including all competitors, never self/ties."""
    if not 0 < dt or not 0 < horizon:
        raise ValueError('invalid clock or horizon')
    by = defaultdict(list)
    for i,r in enumerate(rows):
        if r['index']!=i:
            raise ValueError('resource order differs')
        rr=by[r['camera_role']]
        if rr and r['frame_index']<rr[-1]['frame_index']:
            raise ValueError('nonmonotone camera clock')
        rr.append(r)
    return {(a['index'],b['index']):gap
            for rr in by.values() for i,a in enumerate(rr)
            for b,gap in forward(rr,i,dt,horizon)}


def forward(rows,i,dt,horizon):
    for j in range(i+1,len(rows)):
        b=rows[j]
        gap=(b['frame_index']-rows[i]['frame_index'])*dt
        if gap>horizon:
            break
        if gap>0:
            yield b,gap


def packed_costs(data, rows, dt, horizon=300):
    """Exact zero-motion cost; no mask decoding, warp, or long-edge allocation.

    Popcount intersections in bounded batches. All original scalar box
    arithmetic is retained, including gate boundaries and strict ties.
    """
    gaps=short_edges(rows,dt,horizon)
    masks=np.ascontiguousarray(data['masks'])
    boxes=np.asarray(data['boxes'])
    pixels=int(np.prod(data['shape']))
    if masks.dtype!=np.uint8 or masks.shape!=(len(rows),(pixels+7)//8) or boxes.shape!=(len(rows),4):
        raise ValueError('mask/box geometry differs')
    if pixels%8 and np.any(masks[:,-1]>> (pixels%8)):
        raise ValueError('nonzero padding bits')
    if masks.shape[1]%8==0:
        masks=masks.view(np.uint64)
    areas=np.bitwise_count(masks).sum(axis=1,dtype=np.int64)
    # Cache immutable per-row quantities, not any owner/label information.
    centers=(boxes[:,:2]+boxes[:,2:])/2
    sizes=boxes[:,2:]-boxes[:,:2]
    predicted=np.concatenate((centers-sizes/2,centers+sizes/2),axis=1)
    box_areas=[max(1,float(np.prod(size))) for size in sizes]
    costs={}
    eligible=[]
    for (i,j),gap in gaps.items():
        center=float(np.linalg.norm(centers[j]-centers[i]))/max(1,sizes[i,1],sizes[j,1])
        a,b=box_areas[i],box_areas[j]
        ratio=max(a,b)/min(a,b)
        if center>.75 or ratio>2.5:
            costs[i,j]=(gap,1000.)
        else:
            eligible.append((i,j,gap,center,ratio))
    for start in range(0,len(eligible),128):
        chunk=eligible[start:start+128]
        i,j=np.asarray([(x[0],x[1]) for x in chunk],dtype=np.intp).T
        inter=np.bitwise_count(masks[i]&masks[j]).sum(axis=1,dtype=np.int64)
        union=areas[i]+areas[j]-inter
        for (a,b,gap,center,ratio),hit,total in zip(chunk,inter,union,strict=True):
            iou=hit/max(1,total)
            c=.55*(1-iou)+.25*(1-iou_box(predicted[a],boxes[b]))+.15*min(center/.75,1)+.05*min(np.log(ratio)/np.log(2.5),1)
            costs[a,b]=(gap,c)
    # Preserve deterministic original traversal, including rejected edges.
    return {edge:costs[edge] for edge in gaps}


def histories(rows,costs,groups):
    """The existing history arms, reusing the same exact cost table."""
    if sorted(i for g in groups for i in g)!=list(range(len(rows))):
        raise ValueError('anonymous partition differs')
    edges={'causal':{(i,j) for g in groups for i,j in zip(g,g[1:])}}
    for h in (125,300):
        a,b=reciprocal(rows,costs,h)
        edges['all_'+str(h)]=a
        edges['reciprocal_'+str(h)]=b
    return ({k:reach(rows,v) for k,v in edges.items()},
            {k:len(v) for k,v in edges.items()})
