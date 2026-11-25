"""Fixed physical-width ray regions, rather than exact measured center rays."""

import numpy as np
import shapely

from pipeline.passage.experiment.transfer_feasibility import probe, count_bound


def grid_nodes(floor):
    x0,y0,x1,y1=floor.bounds
    x=np.arange(np.ceil(x0/probe.STEP),np.floor(x1/probe.STEP)+1)*probe.STEP
    y=np.arange(np.ceil(y0/probe.STEP),np.floor(y1/probe.STEP)+1)*probe.STEP
    points=np.column_stack([v.reshape(-1) for v in np.meshgrid(x,y)])
    shapes=shapely.points(points)
    keep=shapely.covers(floor,shapes)&(shapely.distance(shapes,floor.boundary)>=probe.RADIUS-probe.EPS)
    return points[keep]


def tube_nodes(grid,ray):
    _,ox,oy,dx,dy=ray
    v=grid-[ox,oy]; perpendicular=np.abs(v[:,0]*dy-v[:,1]*dx); forward=v@[dx,dy]
    distance=np.where(forward>=0,perpendicular,np.linalg.norm(v,axis=1))
    return grid[distance<=probe.RADIUS+probe.EPS]


def evaluate(scene,history,events,floor,doorway,grid):
    records=scene['records']; oracle={tuple(e) for e in scene['oracle']}
    # Compute each supported ray's candidate set once, across competing links.
    rays=[[r[:5] for r in run['predicted']] for run in history]
    nodes=[[tube_nodes(grid,r) for r in run] for run in rays]
    edges=[]
    for i,j in scene['candidates']:
        end=records[i][0][2]*.125; start=records[j][0][1]*.125
        pairs=[(r,n) for r,n in zip(rays[i],nodes[i],strict=True) if r[0]>end-probe.WINDOW]+[(r,n) for r,n in zip(rays[j],nodes[j],strict=True) if r[0]<start+probe.WINDOW]
        trace=[r for r,_ in pairs]; candidates=[n for _,n in pairs]
        w=probe.witnesses(trace,floor,doorway,nodes=candidates,ray_tolerance=probe.RADIUS)
        direction='entry' if records[j][0][0]==0 else 'exit'
        edges.append(dict(edge=[i,j],direction=direction,ray_count=len(trace),
                          desired_witness=direction+'_once' in w,
                          no_cross_witness=bool({'inside_zero','outside_zero'}&w.keys()),hypotheses=w))
    return count_bound.evaluate(records,edges,oracle,events)
