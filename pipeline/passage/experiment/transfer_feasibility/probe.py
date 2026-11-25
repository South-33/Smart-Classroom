"""Witness-based physical feasibility on exact, scale-ambiguous root bearings.

This is a finite grid search for feasible paths, not an impossibility proof.
Actor credit is used only to construct privileged rays and evaluate links.
"""
from __future__ import annotations


import numpy as np
import shapely


RADIUS = .20  # original source plan's swept-disk qualification radius
SPEED = 2.0  # generous ceiling from existing failure-reconstruction envelope
STEP = .05  # radial sample interval, not an observation threshold
WINDOW = 1.5  # unchanged 12 native tick endpoint support windows
EPS = 1e-8
ROLES = ('inside', 'outside')
STATES = ('outside_zero', 'inside_zero', 'entry_once', 'exit_once', 'multiple')


def exact_rays(records, history, spec):
    actors = {a['actor_id']:a for a in spec['actors']}
    result = []
    for ((role,_,_),actor,_),hist in zip(records,history,strict=True):
        origin = np.asarray(spec['cameras'][ROLES[role]]['origin'][:2]); rays=[]
        for t,ox,oy,_,_,_ in hist['predicted']:
            tick = round(t/.125); sample = actors[actor]['trajectory']['samples'][tick]
            if sample['source_frame']!=tick or sample['timestamp_ms']!=1000*t or not sample['actor_present']:
                raise ValueError('source tick differs')
            if not np.array_equal(origin,[ox,oy]): raise ValueError('origin differs')
            d = np.asarray(sample['position_m'][:2])-origin
            d /= np.linalg.norm(d)
            rays.append((t,*origin,*d))
        result.append(rays)
    return result


def ray_nodes(ray,floor,radial_step=STEP):
    _,ox,oy,dx,dy=ray
    xmin,ymin,xmax,ymax=floor.bounds
    extent=max(np.hypot(x-ox,y-oy) for x in (xmin,xmax) for y in (ymin,ymax))
    points=np.array([ox,oy])+np.arange(radial_step,extent+radial_step,radial_step)[:,None]*np.array([dx,dy])
    shapes=shapely.points(points)
    keep=shapely.covers(floor,shapes)&(shapely.distance(shapes,floor.boundary)>=RADIUS-EPS)
    return points[keep]


def transitions(a,b,dt,floor,doorway):
    if dt<=0: raise ValueError('unordered rays')
    dist=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
    i,j=np.nonzero(dist<=SPEED*dt+EPS)
    if not len(i): return i,j,np.empty(0,dtype=np.int8),np.empty(0)
    p,q=a[i],b[j]
    change=(q[:,1]>0).astype(np.int8)-(p[:,1]>0).astype(np.int8)
    cross=change!=0
    x=np.zeros(len(i)); x[cross]=p[cross,0]+(q[cross,0]-p[cross,0])*(-p[cross,1]/(q[cross,1]-p[cross,1]))
    valid=~cross|((x>=doorway[0]-EPS)&(x<=doorway[1]+EPS))
    i,j,change=i[valid],j[valid],change[valid]
    # Zero-length movement is legal. Shapely lines with identical endpoints are
    # invalid; the already checked point supplies clearance in that case.
    moving=dist[i,j]>EPS
    valid=np.ones(len(i),dtype=bool)
    # Distance to a boundary is 1-Lipschitz. The clearance balls at the two
    # endpoints cover the segment if their excess radii sum to its length.
    # Certify only strictly safe segments; check all remaining segments exactly.
    # Preparation indexes the unchanged polygon for repeated covers queries.
    shapely.prepare(floor)
    boundary=floor.boundary
    pa,pb=shapely.points(a),shapely.points(b)
    da,db=shapely.distance(pa,boundary),shapely.distance(pb,boundary)
    inside_a=shapely.covers(floor,pa)&(da>=RADIUS)
    inside_b=shapely.covers(floor,pb)&(db>=RADIUS)
    certified=inside_a[i]&inside_b[j]&(da[i]+db[j]>=2*RADIUS+dist[i,j]+EPS)
    check=moving&~certified
    seg=shapely.linestrings(np.stack((a[i[check]],b[j[check]]),axis=1))
    valid[check]=shapely.covers(floor,seg)&(shapely.distance(seg,boundary)>=RADIUS-EPS)
    return i[valid],j[valid],change[valid],dist[i[valid],j[valid]]/dt


def next_state(state,change):
    if change==0: return state
    if state==0 and change==1: return 2
    if state==1 and change==-1: return 3
    return 4


def verify_witness(rays,points,floor,doorway,state,ray_tolerance=0.,*,incomplete=False):
    p=np.asarray(points); times=np.array([r[0] for r in rays]); velocities=np.diff(p,axis=0)/np.diff(times)[:,None]
    speed=float(np.linalg.norm(velocities,axis=1).max(initial=0))
    intervals=np.diff(times)
    acceleration=np.linalg.norm(np.diff(velocities,axis=0),axis=1)/((intervals[1:]+intervals[:-1])/2)
    acc=float(acceleration.max(initial=0))
    state_check=0 if p[0,1]<=0 else 1
    crossings=[]; clearance=float('inf'); ray_error=0.
    for ray,point in zip(rays,p,strict=True):
        d=point-np.asarray(ray[1:3]); direction=np.asarray(ray[3:5]); error=abs(d[0]*direction[1]-d[1]*direction[0])
        forward=d@direction
        if ray_tolerance:
            error=error if forward>=0 else float(np.linalg.norm(d))
        elif forward<=0:
            raise ValueError('witness ray mismatch')
        if error>ray_tolerance+EPS: raise ValueError('witness ray mismatch')
        ray_error=max(ray_error,error)
        geom=shapely.Point(point); clearance=min(clearance,geom.distance(floor.boundary))
        if not floor.covers(geom): raise ValueError('point outside floor')
    for t,u,a,b in zip(times[:-1],times[1:],p[:-1],p[1:],strict=True):
        geom=shapely.LineString([a,b]) if np.linalg.norm(b-a)>EPS else shapely.Point(a)
        clearance=min(clearance,geom.distance(floor.boundary))
        if not floor.covers(geom): raise ValueError('segment outside floor')
        change=int(b[1]>0)-int(a[1]>0)
        state_check=next_state(state_check,change)
        if change:
            f=-a[1]/(b[1]-a[1]); x=float(a[0]+f*(b[0]-a[0]))
            if not doorway[0]-EPS<=x<=doorway[1]+EPS: raise ValueError('crossing outside doorway')
            crossings.append(dict(time_s=float(t+f*(u-t)),x_m=x,direction='entry' if change==1 else 'exit'))
    if incomplete:
        valid_state=(state==5 and np.all(p[:,1]<RADIUS-EPS)) or (state==6 and np.all(p[:,1]>-RADIUS+EPS))
    else:
        valid_state=state_check==state and min(abs(p[0,1]),abs(p[-1,1]))>=RADIUS-EPS
    if not valid_state or speed>SPEED+EPS or clearance<RADIUS-EPS:
        raise ValueError('witness contract differs')
    result=dict(points=p.tolist(),times_s=times.tolist(),crossings=crossings,peak_speed_mps=speed,
                peak_sample_acceleration_mps2=acc,min_swept_clearance_m=clearance)
    if ray_tolerance: result['max_ray_distance_m']=float(ray_error)
    return result


def witnesses(rays,floor,doorway,*,nodes=None,ray_tolerance=0.,include_incomplete=False):
    """Find witnesses for no crossing, one entry/exit, or multiple crossings.

    DP minimizes peak segment speed within each reachable state/node. Endpoints
    must lie one body radius beyond the plane, without any minimum speed or
    observed run duration. A missing witness is only grid/straight-segment failure.
    """
    if not rays: return {}
    if nodes is None: nodes=[ray_nodes(ray,floor) for ray in rays]
    if len(nodes)!=len(rays): raise ValueError('node count differs from ray count')
    if any(len(n)==0 for n in nodes): return {}
    states=STATES+('outside_or_band','inside_or_band') if include_incomplete else STATES
    nstates=len(states)
    score=np.full((nstates,len(nodes[0])),np.inf)
    score[0,nodes[0][:,1]<=-RADIUS+EPS]=0
    score[1,nodes[0][:,1]>=RADIUS-EPS]=0
    if include_incomplete:
        score[5,nodes[0][:,1]<RADIUS-EPS]=0
        score[6,nodes[0][:,1]>-RADIUS+EPS]=0
    parents=[]
    for tick,(a,b) in enumerate(zip(nodes,nodes[1:])):
        i,j,change,speed=transitions(a,b,rays[tick+1][0]-rays[tick][0],floor,doorway)
        new=np.full((nstates,len(b)),np.inf); parent=np.full((nstates,len(b),2),-1,dtype=np.int32)
        for old in range(nstates):
            for delta in (-1,0,1):
                active=(change==delta)&np.isfinite(score[old,i])
                if old==5: active &= b[j,1]<RADIUS-EPS
                if old==6: active &= b[j,1]>-RADIUS+EPS
                ii,jj,ss=i[active],j[active],speed[active]
                if not len(ii): continue
                state=old if old>=5 else next_state(old,delta); values=np.maximum(score[old,ii],ss)
                # A stable smallest-cost predecessor per destination.
                order=np.lexsort((ii,values,jj)); ii,jj,values=ii[order],jj[order],values[order]
                unique=np.r_[True,jj[1:]!=jj[:-1]]; ii,jj,values=ii[unique],jj[unique],values[unique]
                improve=values<new[state,jj]
                ii,jj,values=ii[improve],jj[improve],values[improve]
                new[state,jj]=values; parent[state,jj]=np.column_stack((np.full(len(ii),old),ii))
        score=new; parents.append(parent)
        if not np.isfinite(score).any(): return {}
    score[:5,abs(nodes[-1][:,1])<RADIUS-EPS]=np.inf
    result={}
    for state,name in enumerate(states):
        j=int(np.argmin(score[state]))
        if not np.isfinite(score[state,j]): continue
        points=[nodes[-1][j]]; previous=state
        for k in range(len(parents)-1,-1,-1):
            previous,j=map(int,parents[k][previous,j]); points.append(nodes[k][j])
        result[name]=verify_witness(rays,points[::-1],floor,doorway,state,ray_tolerance,incomplete=state>=5)
    return result
