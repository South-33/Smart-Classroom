"""Alternating, world-space foot anchors for a bounded locomotion episode."""
import math


def _angle(a,b):
    return math.atan2(math.sin(b-a),math.cos(b-a))


def plan(samples, offsets, *, step_length=.38, yaw_radius=.15, lift=.10):
    """Preserve root samples; swing one foot at a time, hold the other in world space.

    Offsets are forward/lateral/height in the idle pose, relative to the root XY.
    This is a geometric hypothesis, not a learned gait or verified contact model.
    """
    yaw=[math.atan2(s['heading_xy'][1],s['heading_xy'][0]) for s in samples]
    pos=[s['position_m'] for s in samples]
    progress=[0.]
    for i in range(1,len(samples)):
        progress.append(progress[-1]+math.dist(pos[i][:2],pos[i-1][:2])+yaw_radius*abs(_angle(yaw[i-1],yaw[i])))
    active=[i for i in range(1,len(samples)) if progress[i]-progress[i-1]>1e-8]
    if not active or active!=list(range(active[0],active[-1]+1)):
        raise ValueError('trial requires one continuous moving episode')
    start,end=active[0]-1,active[-1]
    n=max(2,math.ceil(progress[end]/step_length)); n+=n%2
    bounds=[start]
    for j in range(1,n):
        bounds.append(min(range(start+1,end),key=lambda i:abs(progress[i]-j*progress[end]/n)))
    bounds.append(end)
    if any(b-a<2 for a,b in zip(bounds,bounds[1:])):
        raise ValueError('step schedule undersampled')
    def anchor(name,t):
        f,l,z=offsets[name]; c,s=math.cos(yaw[t]),math.sin(yaw[t]); x,y=pos[t][:2]
        return ([x+c*f-s*l,y+s*f+c*l,z],yaw[t])
    names=('l','r'); current={name:anchor(name,start) for name in names}; rows=[]
    def held():
        return {name:dict(position=list(v[0]),yaw=v[1],stance=True) for name,v in current.items()}
    for _ in range(start+1): rows.append(held())
    for j,(a,b) in enumerate(zip(bounds,bounds[1:])):
        name=names[j%2]; begin=current[name]
        # Land ahead of the root to support the following step. The last two
        # placements gather both feet at the terminal idle stance.
        landing=end if j>=n-2 else (b+bounds[j+2])//2
        target=anchor(name,landing)
        for t in range(a+1,b+1):
            u=(t-a)/(b-a); f=u*u*(3-2*u)
            row=held(); point=[x+(y-x)*f for x,y in zip(begin[0],target[0])]
            point[2]+=lift*math.sin(math.pi*u)**2
            row[name]=dict(position=point,yaw=begin[1]+_angle(begin[1],target[1])*f,stance=t==b)
            rows.append(row)
        current[name]=target
    for _ in range(end+1,len(samples)): rows.append(held())
    assert len(rows)==len(samples)
    return rows,bounds
