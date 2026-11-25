"""Ephemeral single-object mask prompting on grayscale synthetic frames.

The observer receives one source mask and a same-camera query image. It
never receives actor credit, a target mask, or a persistent identity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics.models.sam.predict import SAM2DynamicInteractivePredictor


def iou(a, b):
    intersection = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return intersection / union if union else 0.


def square_gray(image):
    """Pad bottom/right before SAM, retaining exact source pixel coordinates."""
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError('expected native uint8 grayscale image')
    h, w = image.shape
    side = max(h, w)
    square = np.full((side, side), 114, dtype=np.uint8)
    square[:h, :w] = image
    return cv2.cvtColor(square, cv2.COLOR_GRAY2BGR)


class LocalObserver:
    def __init__(self, model):
        self.predictor = SAM2DynamicInteractivePredictor(
            overrides=dict(model=str(model), imgsz=1024, device=0, quantize=32,
                           conf=0., verbose=False, save=False, task='segment'),
            max_obj_num=1,
        )

    def reset(self):
        self.predictor.memory_bank.clear()
        self.predictor.obj_idx_set.clear()

    def run(self, image, **kwargs):
        h, w = image.shape
        results = self.predictor(source=square_gray(image), stream=False, **kwargs)
        if len(results) != 1:
            raise ValueError('unexpected image batch')
        result = results[0]
        if result.masks is None or len(result.masks.data) == 0:
            return np.zeros((h, w), dtype=bool), 0.
        if len(result.masks.data) != 1 or tuple(result.masks.data.shape[1:]) != (max(h,w),)*2:
            raise ValueError('unexpected object count or output coordinates')
        return result.masks.data[0,:h,:w].cpu().numpy().astype(bool), float(result.boxes.conf[0].cpu())

    def prompt(self, image, mask):
        if mask.shape != image.shape or not mask.any():
            raise ValueError('empty or incompatible prompt')
        self.reset()
        side = max(image.shape)
        padded = np.zeros((side, side), dtype=np.uint8)
        padded[:mask.shape[0], :mask.shape[1]] = mask
        result = self.run(image, masks=padded[None], obj_ids=[0], update_memory=True)
        if len(self.predictor.memory_bank) != 1 or self.predictor.obj_idx_set != {0}:
            raise ValueError('prompt memory not isolated')
        return result

    def query(self, image):
        if len(self.predictor.memory_bank) != 1 or self.predictor.obj_idx_set != {0}:
            raise ValueError('missing single prompt memory')
        result = self.run(image)
        if len(self.predictor.memory_bank) != 1:
            raise ValueError('query changed prompt memory')
        return result


def fixture(offset):
    """Asymmetric objects at different locations on a nonsquare canvas."""
    image = np.full((240, 320), 40, dtype=np.uint8)
    a = np.zeros_like(image); b = np.zeros_like(image)
    cv2.ellipse(a, (75+offset, 160), (27, 43), 18, 0, 360, 1, -1)
    cv2.rectangle(b, (190, 31+offset), (250, 102+offset), 1, -1)
    image[a > 0] = 190; image[b > 0] = 125
    cv2.circle(image, (72+offset, 155), 9, 90, -1)
    return image, a.astype(bool), b.astype(bool)


def smoke(model):
    observer = LocalObserver(model)
    image, a, b = fixture(0)
    later, aa, bb = fixture(9)
    pa, sa = observer.prompt(image, a)
    qa, qsa = observer.query(later)
    pb, sb = observer.prompt(image, b)
    qb, qsb = observer.query(later)
    repeat, _ = observer.prompt(image, a)
    repeat_query, _ = observer.query(later)
    observer.reset()
    values = dict(prompt_a=iou(pa,a), prompt_b=iou(pb,b), query_a=iou(qa,aa), query_b=iou(qb,bb),
                  query_a_wrong=iou(qa,bb), query_b_wrong=iou(qb,aa),
                  repeat_prompt_identical=bool(np.array_equal(pa,repeat)),
                  repeat_query_identical=bool(np.array_equal(qa,repeat_query)),
                  presence=[sa,sb,qsa,qsb], memory_after_reset=len(observer.predictor.memory_bank))
    passed = (min(values['prompt_a'],values['prompt_b']) >= .85
              and min(values['query_a'],values['query_b']) >= .70
              and max(values['query_a_wrong'],values['query_b_wrong']) <= .05
              and values['repeat_prompt_identical'] and values['repeat_query_identical']
              and values['memory_after_reset']==0)
    return dict(decision='smoke_passed' if passed else 'smoke_failed', metrics=values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True)
    args = parser.parse_args()
    raw = args.freeze.read_bytes(); f = json.loads(raw)
    for path, expected in f['bindings']['files'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
            raise ValueError('binding differs: '+path)
    result = smoke(Path(f['model']))
    result.update(freeze_sha256=hashlib.sha256(raw).hexdigest(), bindings=f['bindings'])
    out = Path(f['result_path']); out.parent.mkdir(parents=True,exist_ok=True)
    encoded = json.dumps(result,indent=2,allow_nan=False)+'\n'
    with out.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(encoded)
    print(encoded)


if __name__ == '__main__':
    main()
