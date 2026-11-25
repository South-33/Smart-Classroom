"""Anonymous mask transport: compare fine silhouettes and pixel motion.

Motion uses only nearby same-camera grayscale frames, not appearance
descriptors or cross-camera matching. Actor credit is audit-only.
"""
from __future__ import annotations

import cv2
import numpy as np

from pipeline.passage.benchmark import mask_observations, mask_state_rows


def silhouette(mask):
    ys,xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError('empty observed mask')
    crop = mask[ys.min():ys.max()+1,xs.min():xs.max()+1]
    return cv2.resize(crop.astype(np.float32),(64,64),interpolation=cv2.INTER_AREA)


def silhouette_similarity(a,b):
    """Soft IoU of fine box-aligned occupancy, not absolute image position."""
    return float(np.minimum(a,b).sum()/max(float(np.maximum(a,b).sum()),1e-8))


def clip_edges(mask):
    return [bool(v.any()) for v in (mask[0],mask[-1],mask[:,0],mask[:,-1])]


def transport_points(mask, forward, backward):
    """Map visible pixels and mark those with cycle-consistent motion.

    Fractions later use the original visible pixel count: leaving the image
    or lacking reliable motion does not become affirmative evidence.
    """
    y,x = np.nonzero(mask)
    h,w = mask.shape
    uv = forward[y,x]
    u,v = x.astype(np.float32)+uv[:,0],y.astype(np.float32)+uv[:,1]
    inside = (u>=0)&(u<=w-1)&(v>=0)&(v<=h-1)
    # remap destination samples in a single row; chunk to stay below OpenCV's
    # signed-short remap dimension limit even for a nearly full-frame mask.
    reverse = np.empty_like(uv)
    for start in range(0,len(x),16000):
        sl = slice(start,start+16000)
        reverse[sl] = cv2.remap(backward,u[sl][None,:],v[sl][None,:],cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT)[0]
    residual = np.linalg.norm(uv+reverse,axis=1)
    valid = inside & (residual<=1.5+0.05*np.linalg.norm(uv,axis=1))
    return np.rint(v[valid]).astype(np.intp),np.rint(u[valid]).astype(np.intp),len(x),int(inside.sum())


def membership(points, target):
    y,x,total,inside = points
    hits = int(target[y,x].sum())
    return dict(hit=hits/total,cycle_support=len(x)/total,in_bounds=inside/total,
                conditional_hit=hits/len(x) if len(x) else None)


def transport_similarity(a,b):
    """Require motion-supported visible correspondence in both directions."""
    return 2*a['hit']*b['hit']/max(a['hit']+b['hit'],1e-8)


class SceneMotion:
    def __init__(self, folder, data, scene):
        self.folder,self.data,self.scene = folder,data,scene
        self.shape = tuple(data['shape'])
        self.frame = np.repeat(np.arange(len(data['rows'])),np.diff(data['offsets']))
        if len(self.frame)!=len(scene.area):
            raise ValueError('observation index coverage differs')
        self.masks,self.shapes,self.points,self.flows,self.gray = {},{},{},{},{}
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def mask(self,i):
        if i not in self.masks:
            m = mask_observations.unpack(self.data['masks'][i],self.shape)
            if int(m.sum())!=int(self.scene.area[i]):
                raise ValueError('cached mask area differs')
            self.masks[i]=m
            self.shapes[i]=silhouette(m)
        return self.masks[i]

    def image(self,k):
        if k not in self.gray:
            image=cv2.imread(str(self.folder/self.data['rows'][k]['path']),cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape!=self.shape:
                raise ValueError('invalid source image')
            self.gray[k]=image
        return self.gray[k]

    def motion(self,i,j):
        if (i,j) not in self.flows:
            self.flows[i,j]=self.dis.calc(self.image(i),self.image(j),None)
        return self.flows[i,j]

    def mapped(self,i,k):
        if (i,k) not in self.points:
            f=int(self.frame[i])
            self.points[i,k]=transport_points(self.mask(i),self.motion(f,k),self.motion(k,f))
        return self.points[i,k]

    def features(self,r):
        i,j,g=self.scene.pairs[r].tolist()
        f,k=int(self.frame[i]),int(self.frame[j]); a,b=self.data['rows'][f],self.data['rows'][k]
        if a['role']!=b['role'] or b['source_frame']-a['source_frame']!=g or g not in (1,2):
            raise ValueError('cached pair frame alignment differs')
        ma,mb=self.mask(i),self.mask(j)
        for m,feat in [(ma,self.scene.features[r,:18]),(mb,self.scene.features[r,18:36])]:
            if not np.array_equal(mask_state_rows.mask_feature(m).numpy(),feat):
                raise ValueError('cached mask geometry differs')
        fw=membership(self.mapped(i,k),mb); bw=membership(self.mapped(j,f),ma)
        return dict(silhouette=silhouette_similarity(self.shapes[i],self.shapes[j]),
                    transport=transport_similarity(fw,bw),forward=fw,backward=bw,
                    source_clip=clip_edges(ma),target_clip=clip_edges(mb))
