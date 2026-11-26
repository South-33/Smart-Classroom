"""Inspect anonymous detector tensors on the exact frozen observation batches.

No truth, new thresholds, or second forward pass. Preserve the stock predictor's
preprocessing, NMS and mask decoding; expose pre-mutation copies for diagnostics.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.segment.predict import SegmentationPredictor
from ultralytics.utils import ops

from pipeline.passage.benchmark import mask_observations as obs
from pipeline.passage.training.source_binding import sha256_file


@dataclass(frozen=True)
class FrameInspection:
    index: int
    row: dict
    input_hw: tuple[int, int]
    original_hw: tuple[int, int]
    prototypes: np.ndarray
    candidates: np.ndarray  # Nx(4+1+C): xywh, person probability, coefficients
    selected: np.ndarray  # Nx(6+C): input xyxy, score, class, coefficients
    masks: np.ndarray  # normal packed native masks
    boxes: np.ndarray  # normal native xyxy
    confidence: np.ndarray


def batch_indices(rows):
    """Keep the original per-role batches, including both short final batches."""
    ordered=[]
    for role in ('inside','outside'):
        indices=[i for i,r in enumerate(rows) if r['role']==role]
        if not indices:raise ValueError('missing camera role')
        for start in range(0,len(indices),obs.BATCH):
            ordered.append(indices[start:start+obs.BATCH])
    if [i for batch in ordered for i in batch]!=list(range(len(rows))):
        raise ValueError('rows are not in observation order')
    return ordered


class InspectionPredictor(SegmentationPredictor):
    def __init__(self,*args,inspection,**kwargs):
        super().__init__(*args,**kwargs)
        self.inspection=inspection

    def postprocess(self,preds,img,orig_imgs):
        if self.model.end2end or len(self.model.names)!=1:
            raise ValueError('expected frozen single-class non-end2end segmentation predictor')
        raw,proto=preds[0]
        if raw.ndim!=3 or proto.ndim!=4 or raw.shape[1]!=5+proto.shape[1]:
            raise ValueError('unexpected raw segmentation output')
        self.inspection.update(input_hw=tuple(img.shape[-2:]),
                               candidates=raw.detach().transpose(1,2).contiguous().cpu().numpy().copy(),
                               prototypes=proto.detach().cpu().numpy().copy())
        return super().postprocess(preds,img,orig_imgs)

    def construct_results(self,preds,img,orig_imgs,protos):
        # Stock construct_result rescales boxes in-place, so copy before it.
        self.inspection['selected']=[p.detach().cpu().numpy().copy() for p in preds]
        return super().construct_results(preds,img,orig_imgs,protos)


def normal_arrays(result):
    shape=tuple(result.orig_shape);masks=[];boxes=[];confidence=[]
    if result.masks is not None:
        for m,b,c in zip(result.masks.data.cpu().numpy(),result.boxes.xyxy.cpu().numpy(),
                         result.boxes.conf.cpu().numpy(),strict=True):
            mask=cv2.resize((m>.5).astype(np.uint8),(shape[1],shape[0]),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
            if mask.any():masks.append(obs.pack(mask));boxes.append(b);confidence.append(c)
    return (np.asarray(masks,dtype=np.uint8).reshape(-1,(shape[0]*shape[1]+7)//8),
            np.asarray(boxes,dtype=np.float32).reshape(-1,4),
            np.asarray(confidence,dtype=np.float32))


def inspect_scene(folder:Path, rows, source_sha256, model_path:Path, model_sha256):
    """Yield CPU snapshots one frame at a time; retain at most one inference batch.

    Source and model bytes must match their receipts. The caller can run a
    separate synthetic audit after anonymous inference, outside inference_mode.
    """
    verified,_=obs.source_rows(folder,source_sha256)
    if verified!=rows or sha256_file(model_path)!=model_sha256:
        raise ValueError('inspection source/model binding differs')
    model=YOLO(str(model_path),task='segment');capture={}
    for batch in batch_indices(rows):
        capture.clear()
        results=model.predict(source=[str(folder/rows[i]['path']) for i in batch],
                              predictor=partial(InspectionPredictor,inspection=capture),**obs.SETTINGS)
        if not (len(results)==len(batch)==len(capture['candidates'])==len(capture['prototypes'])==len(capture['selected'])):
            raise ValueError('inspection batch coverage differs')
        for j,(i,r) in enumerate(zip(batch,results,strict=True)):
            if Path(r.path).resolve()!=(folder/rows[i]['path']).resolve():
                raise ValueError('inspection frame order differs')
            masks,boxes,confidence=normal_arrays(r)
            yield FrameInspection(i,rows[i],capture['input_hw'],tuple(r.orig_shape),
                                  capture['prototypes'][j],capture['candidates'][j],capture['selected'][j],
                                  masks,boxes,confidence)


def decode_selected(frame,device='cuda'):
    """Use the unmodified mask decoder on exact pre-crop selected coefficients."""
    proto=torch.as_tensor(frame.prototypes,device=device)
    selected=torch.as_tensor(frame.selected,device=device)
    with torch.inference_mode():
        decoded=ops.process_mask(proto,selected[:,6:],selected[:,:4],frame.input_hw,upsample=True).cpu().numpy()
    h,w=frame.original_hw
    masks=[obs.pack(m) for raw in decoded
           if (m:=cv2.resize(raw,(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)).any()]
    return np.asarray(masks,dtype=np.uint8).reshape(-1,(h*w+7)//8)


def assert_observation_parity(frame, data):
    if data['rows'][frame.index]!=frame.row or tuple(data['shape'])!=frame.original_hw:
        raise ValueError('inspection clock or shape differs')
    a,b=map(int,data['offsets'][frame.index:frame.index+2])
    for k in ('masks','boxes','confidence'):
        if not np.array_equal(getattr(frame,k),data[k][a:b]):
            raise ValueError(f'inspection {k} differs at frame {frame.index}')

