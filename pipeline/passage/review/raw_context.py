"""Build exact, prediction-blind source-frame context sheets in one pass.

The coordinator chooses frames; this tool does not decide truth. Publish the
existing boundary-context ledger and PNGs without overwriting earlier evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile

import cv2
import numpy as np

from pipeline.passage.review import independent_video, raw_video
from pipeline.passage.training.source_binding import sha256_file


def parse_sheet(value):
    name, sep, ticks = value.partition('=')
    if not sep or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name):
        raise ValueError('expected NAME=FRAME,FRAME,...')
    return name, [int(t) for t in ticks.split(',')]


def frame_digest(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest()


def extract(raw_dir, groups):
    raw_dir = raw_dir.resolve()
    source_path = raw_dir/'source.json'
    source = json.loads(source_path.read_bytes())
    manifest, _, _ = independent_video._inputs(raw_dir/'manifest.json')
    if source['kind'] != 'passage_raw_review_preparation' or source['pixel_parity'] is not True:
        raise ValueError('raw preparation not qualified')
    clips = source['clips']
    total = source['source_frames']
    raw_video._check_coverage(clips, total)
    evidence = [raw_video._binding(source_path), raw_video._binding(raw_dir/'source-clock.json')]
    if evidence[1]['sha256'] != source['clock_sha256']:
        raise ValueError('source clock differs')
    for case, clip in zip(manifest['cases'], clips, strict=True):
        if (case['evidence'] != evidence or Path(case['video']['path']).resolve() != raw_dir/clip['file']
                or case['video']['sha256'] != clip['sha256']):
            raise ValueError('raw clip binding differs')
    if not groups or len({name for name, _ in groups}) != len(groups):
        raise ValueError('missing or duplicate sheet name')
    for name, ticks in groups:
        if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name) or not 1 <= len(ticks) <= 12
                or any(type(t) is not int or not 0 <= t < total for t in ticks)):
            raise ValueError('invalid sheet name or source-frame range (1–12 frames per sheet)')
    # Assign each requested tick once. _check_coverage already guarantees the
    # same expected pixel digest in every overlapping clip.
    assigned = [[] for _ in clips]
    for t in sorted({t for _, ticks in groups for t in ticks}):
        i = next(i for i, c in enumerate(clips) if c['bounds'][0] <= t <= c['bounds'][1])
        assigned[i].append(t)
    frames, digests = {}, {}
    width, height = source['native_dimensions']
    shape = (height+source['header_pixels'], width*2, 3)
    for clip, ticks in zip(clips, assigned, strict=True):
        if not ticks:
            continue
        capture = cv2.VideoCapture(str(raw_dir/clip['file']))
        try:
            if not capture.isOpened():
                raise ValueError('raw clip cannot be decoded')
            pos = 0
            for t in ticks:
                index = t-clip['bounds'][0]
                if index-pos > 64:
                    if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                        raise ValueError('raw seek failed')
                else:
                    for _ in range(index-pos):
                        if not capture.grab():
                            raise ValueError('raw clip ended early')
                ok, frame = capture.read()
                if not ok or frame.shape != shape:
                    raise ValueError('raw frame extent differs')
                digest = frame_digest(frame)
                if digest != clip['frame_sha256'][index]:
                    raise ValueError(f'raw frame pixel digest differs at F{t}')
                frames[t], digests[t] = frame, digest
                pos = index+1
        finally:
            capture.release()
        if sha256_file(raw_dir/clip['file']) != clip['sha256']:
            raise ValueError('raw clip changed during extraction')
    sheets = {f'{name}-context.png': np.concatenate([frames[t] for t in ticks], axis=0)
              for name, ticks in groups}
    ledger = [dict(tick=t, pixel_sha256=digests[t], sheet=f'{name}-context.png', row=i)
              for name, ticks in groups for i, t in enumerate(ticks)]
    return sheets, ledger


def write(raw_dir, groups, output):
    output = output.resolve()
    if not output.is_dir():
        raise ValueError('context output directory must exist')
    sheets, ledger = extract(raw_dir, groups)
    names = [*sheets, 'boundary-context.json']
    if any((output/name).exists() for name in names):
        raise FileExistsError('context evidence already exists; use a new review or separate trial directory')
    with tempfile.TemporaryDirectory(prefix='raw-context-', dir=output) as temp:
        stage = Path(temp)
        for name, pixels in sheets.items():
            path = stage/name
            if not cv2.imwrite(str(path), pixels) or not np.array_equal(cv2.imread(str(path)), pixels):
                raise ValueError('context PNG pixel parity failed')
            if path.stat().st_size > 6*1024*1024:
                raise ValueError('context sheet exceeds image viewer limit; split the sheet')
        (stage/'boundary-context.json').write_bytes((json.dumps(ledger, indent=2)+'\n').encode())
        # Publish without replacing any existing file, ledger last.
        published = []
        try:
            for name in names:
                with (output/name).open('xb') as stream:
                    published.append(output/name)
                    stream.write((stage/name).read_bytes())
        except BaseException:
            for path in published:
                path.unlink()
            raise
    return dict(frames=len(ledger), unique_frames=len({r['tick'] for r in ledger}),
                sheets={name:sha256_file(output/name) for name in sheets},
                ledger_sha256=sha256_file(output/'boundary-context.json'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-dir', type=Path, required=True)
    p.add_argument('--sheet', type=parse_sheet, action='append', required=True)
    p.add_argument('--output', type=Path, help='Existing separate trial directory; defaults to raw-dir')
    a = p.parse_args()
    print(json.dumps(write(a.raw_dir, a.sheet, a.output or a.raw_dir), indent=2))


if __name__ == '__main__':
    main()
