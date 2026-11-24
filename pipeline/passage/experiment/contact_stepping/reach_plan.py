"""Bounded beam search over alternating swing intervals and world anchors."""
import math

import numpy as np


def solve(samples, offsets, hips, lengths, *, beam=48):
    names=('l','r'); pos=np.asarray([s['position_m'][:2] for s in samples]); yaw=np.unwrap([math.atan2(s['heading_xy'][1],s['heading_xy'][0]) for s in samples]); count=len(pos)
    active=np.flatnonzero((np.linalg.norm(np.diff(pos,axis=0),axis=1)+np.abs(np.diff(yaw)))>1e-8)
    if not len(active):
        raise ValueError('no moving episode')
    start,end=max(0,int(active[0])-4),min(count-1,int(active[-1])+1+5)
    anchors=np.empty((2,count,3))
    for i,name in enumerate(names):
        f,l,z=offsets[name]; anchors[i,:,0]=pos[:,0]+np.cos(yaw)*f-np.sin(yaw)*l; anchors[i,:,1]=pos[:,1]+np.sin(yaw)*f+np.cos(yaw)*l; anchors[i,:,2]=z
    hips=np.asarray(hips); lengths=np.asarray(lengths)-.012
    def evaluate(a,b,leg,indices,landing,previous_drop):
        ts=np.arange(a+1,b+1); u=(ts-a)/(b-a); blend=u*u*(3-2*u)
        points=np.repeat(anchors[np.arange(2),indices][None,:,:],len(ts),axis=0)
        points[:,leg,:]+=blend[:,None]*(anchors[leg,landing]-anchors[leg,indices[leg]])
        points[:,leg,2]+=.10*np.sin(np.pi*u)**2
        delta=hips[ts]-points; horizontal=np.linalg.norm(delta[:,:,:2],axis=2)
        if (horizontal>lengths[ts]).any() or (np.linalg.norm(points[:,0]-points[:,1],axis=1)<.08).any():
            return None
        drop=np.maximum(0.,np.max(delta[:,:,2]-np.sqrt(np.maximum(0.,lengths[ts]**2-horizontal**2)),axis=1))
        change=np.diff(np.r_[previous_drop,drop]);
        if max(drop)>.12 or max(abs(change))>.045:
            return None
        # Prefer small, smooth pelvis excursions and avoid excessive swing length.
        cost=float(np.sum(drop**2)+4*np.sum(change**2)+.002+ .003*np.linalg.norm(anchors[leg,landing]-anchors[leg,indices[leg]])**2)
        return cost,float(drop[-1])
    # (cost, last drop, anchor indices, next swing leg, path). Anchors at the
    # motion endpoints are canonical so terminal stance is gathered exactly.
    layers={start:[(0.,0.,(start,start),leg,[]) for leg in range(2)]}; examined=0
    for a in range(start,end):
        states=layers.pop(a,[])
        if not states: continue
        best={}
        for state in states:
            key=(state[2],state[3]); prior=best.get(key)
            if prior is None or state[0]<prior[0]: best[key]=state
        for cost,drop,indices,leg,path in sorted(best.values(),key=lambda q:q[0])[:beam]:
            for b in range(a+2,min(end,a+6)+1):
                # Land at a stance appropriate to a nearby future or past root.
                choices=sorted({*range(max(start,b-3),min(end,b+4)+1),end} if b>=end-6 else range(max(start,b-3),min(end,b+4)+1))
                for landing in choices:
                    if np.linalg.norm(anchors[leg,landing]-anchors[leg,indices[leg]])>.65: continue
                    new=list(indices); new[leg]=landing; new=tuple(new)
                    if b==end and new!=(end,end): continue
                    examined+=1; result=evaluate(a,b,leg,indices,landing,drop)
                    if result is None: continue
                    c,d=result; layers.setdefault(b,[]).append((cost+c,d,new,1-leg,path+[(a,b,leg,landing)]))
    finalists=[q for q in layers.get(end,[]) if q[2]==(end,end) and q[1]<=.045]
    if not finalists:
        return None,dict(examined=examined,start=start,end=end,beam=beam)
    cost,_,_,_,path=min(finalists,key=lambda q:q[0]); indices=[start,start]; rows=[]
    def held():
        return {name:dict(position=anchors[i,indices[i]].tolist(),yaw=float(yaw[indices[i]]),stance=True) for i,name in enumerate(names)}
    for _ in range(start+1): rows.append(held())
    for a,b,leg,landing in path:
        before=anchors[leg,indices[leg]]; after=anchors[leg,landing]; angle=yaw[landing]-yaw[indices[leg]]
        for t in range(a+1,b+1):
            u=(t-a)/(b-a); f=u*u*(3-2*u); point=before+(after-before)*f; point=point.copy(); point[2]+=.10*math.sin(math.pi*u)**2
            row=held(); row[names[leg]]=dict(position=point.tolist(),yaw=float(yaw[indices[leg]]+angle*f),stance=t==b); rows.append(row)
        indices[leg]=landing
    for _ in range(end+1,count): rows.append(held())
    assert len(rows)==count
    return (rows,[start]+[b for _,b,_,_ in path]),dict(examined=examined,start=start,end=end,beam=beam,cost=cost,path=path)
