"""Unchanged causal mask motion grouping from the frozen fragment study."""
import cv2
import numpy as np
from pipeline.passage.benchmark.mask_observations import unpack

def iou_box(a,b):
    wh=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    inter=float(np.prod(wh));return inter/max(1,float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))

def cost(track,i,j,boxes,masks,times):
    k,a=track[-1];last=boxes[k][a];c=(last[:2]+last[2:])/2
    pred=c.copy()
    if len(track)>1:
        h,b=track[-2];prev=boxes[h][b]
        pred+=(c-(prev[:2]+prev[2:])/2)*(times[i]-times[k])/(times[k]-times[h])
    size=last[2:]-last[:2];pb=np.r_[pred-size/2,pred+size/2]
    db=boxes[i][j];dc=(db[:2]+db[2:])/2
    center=float(np.linalg.norm(dc-pred))/max(1,size[1],db[3]-db[1])
    area=max(1,float(np.prod(size)));other=max(1,float(np.prod(db[2:]-db[:2])))
    ratio=max(area,other)/min(area,other)
    if center>.75 or ratio>2.5:return 1000.
    dx,dy=pred-c;mask=masks[k][a];h,w=mask.shape
    shifted=cv2.warpAffine(mask.astype(np.uint8),np.array([[1,0,dx],[0,1,dy]],np.float32),(w,h),flags=cv2.INTER_NEAREST).astype(bool)
    target=masks[i][j];iou=np.count_nonzero(shifted&target)/max(1,np.count_nonzero(shifted|target))
    return .55*(1-iou)+.25*(1-iou_box(pb,db))+.15*min(center/.75,1)+.05*min(np.log(ratio)/np.log(2.5),1)

def associate(masks,boxes,times):
    from ultralytics.trackers.utils.matching import linear_assignment
    tracks=[]
    for i,ms in enumerate(masks):
        active=[t for t in tracks if times[i]-times[t[-1][0]]<=300.00001]
        used=set()
        if active and ms:
            mat=np.array([[cost(t,i,j,boxes,masks,times) for j in range(len(ms))] for t in active],np.float32)
            pairs,_,_=linear_assignment(mat,thresh=.85,use_lap=True)
            for a,j in np.asarray(pairs,dtype=int).reshape(-1,2):
                active[a].append((i,j));used.add(j)
        for j in range(len(ms)):
            if j not in used:tracks.append([(i,j)])
    return tracks

def motion_groups(data):
    """Use the previously tested causal mask/box motion association unchanged."""
    groups=[]
    for role in ("inside","outside"):
        frames=[i for i,r in enumerate(data["rows"]) if r["role"]==role]
        ids=[list(range(*data["offsets"][i:i+2])) for i in frames]
        masks=[[unpack(data["masks"][j],tuple(data["shape"])) for j in js] for js in ids]
        boxes=[[data["boxes"][j] for j in js] for js in ids]
        times=[float(data["rows"][i]["timestamp_ms"]) for i in frames]
        groups.extend([[ids[i][j] for i,j in group] for group in associate(masks,boxes,times)])
    return groups
