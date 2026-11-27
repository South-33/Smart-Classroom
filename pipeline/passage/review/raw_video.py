"""Prepare size-bounded, pixel-exact independent review media from raw pairs.

Only original video pixels and source frame numbers reach the reviewer.
The ordinary annotated review package remains the owner of canonical saves.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from datetime import datetime

import cv2
import numpy as np

from pipeline.passage.review import independent_video, package
from pipeline.passage.training.source_binding import sha256_file


MAX_BYTES = 100_000_000
MAX_FRAMES = 2100
OVERLAP = 100
HEADER = 24
SOURCE_NAMES = ('camera_a.mp4', 'camera_b.mp4', 'manifest.json', 'timing.jsonl')


def _binding(path: Path) -> dict:
    return dict(path=str(path.resolve()), sha256=sha256_file(path))


def _source_bindings(session: Path) -> dict:
    remote = session / 'remote-sha256.txt'
    hashes = {}
    for line in remote.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        path = Path(name.strip())
        if (not re.fullmatch(r'[0-9a-f]{64}', digest) or path.parent.name != session.name
                or path.name not in SOURCE_NAMES or path.name in hashes):
            raise ValueError('invalid remote raw source hash inventory')
        hashes[path.name] = digest
    if set(hashes) != set(SOURCE_NAMES):
        raise ValueError('remote raw source inventory is incomplete')
    result = {name: _binding(session / name) for name in SOURCE_NAMES}
    if any(result[name]['sha256'] != digest for name, digest in hashes.items()):
        raise ValueError('raw source bytes differ from remote hash inventory')
    result['remote-sha256.txt'] = _binding(remote)
    return result


def _spans(total: int):
    if total <= MAX_FRAMES:
        yield 0, total
        return
    step = MAX_FRAMES - OVERLAP
    count = (total - OVERLAP + step - 1) // step
    unique = total - OVERLAP
    for index in range(count):
        yield index * unique // count, (index+1) * unique // count + OVERLAP


def _encode(session: Path, path: Path, start: int, end: int, total: int, width: int, height: int, fps: float) -> list[str]:
    """Decode sequentially, then verify every encoded frame including its header."""
    captures = [cv2.VideoCapture(str(session / name)) for name in ('camera_b.mp4', 'camera_a.mp4')]
    command = [package._ffmpeg(), '-hide_banner', '-loglevel', 'error', '-n',
               '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{width*2}x{height+HEADER}',
               '-framerate', f'{fps/4:.9f}', '-i', '-', '-an', '-c:v', 'libx264rgb',
               '-crf', '0', '-preset', 'medium', '-threads', '4', '-pix_fmt', 'bgr24', str(path)]
    digests = []
    try:
        if not all(c.isOpened() for c in captures):
            raise ValueError('could not open paired raw videos')
        for _ in range(start):
            if not all(c.grab() for c in captures):
                raise ValueError('raw source ended before requested span')
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for index in range(start, end):
                    a, b = (c.read() for c in captures)
                    if not a[0] or not b[0] or a[1].shape != (height, width, 3) or b[1].shape != a[1].shape:
                        raise ValueError('raw source frame extent or dimensions differ')
                    frame = np.zeros((height+HEADER, width*2, 3), np.uint8)
                    frame[HEADER:, :width] = a[1]
                    frame[HEADER:, width:] = b[1]
                    cv2.putText(frame, f'F{index}   outside / inside', (4, 17),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                    data = frame.tobytes()
                    digests.append(hashlib.sha256(data).hexdigest())
                    encoder.stdin.write(data)
                if end == total and any(c.grab() for c in captures):
                    raise ValueError('raw source extends past manifest frame count')
                encoder.stdin.close()
                if encoder.wait():
                    raise ValueError('lossless review encoding failed')
            except BaseException:
                encoder.kill()
                encoder.wait()
                raise
    finally:
        for c in captures:
            c.release()
    decoded = cv2.VideoCapture(str(path))
    try:
        for digest in digests:
            ok, frame = decoded.read()
            if not ok or hashlib.sha256(frame.tobytes()).hexdigest() != digest:
                raise ValueError('lossless review pixel parity failed')
        if decoded.grab():
            raise ValueError('review contains unexpected extra frames')
    finally:
        decoded.release()
    return digests


def _fit(session, staging, start, end, total, width, height, fps):
    path = staging / f'F{start}-{end-1}.mp4'
    digests = _encode(session, path, start, end, total, width, height, fps)
    size = path.stat().st_size
    if size <= MAX_BYTES:
        yield dict(file=path.name, bounds=[start, end-1], frames=end-start, bytes=size,
                   sha256=sha256_file(path), frame_sha256=digests)
        return
    path.unlink()  # Only our unpublished oversized derivative, never source evidence.
    if end-start <= 1:
        raise ValueError('one lossless source frame exceeds reviewer limit')
    middle = (start+end)//2
    # Keep context at the seam while guaranteeing strictly smaller children.
    padding = min(OVERLAP//2, (end-start-2)//2)
    yield from _fit(session, staging, start, middle+padding, total, width, height, fps)
    yield from _fit(session, staging, middle-padding, end, total, width, height, fps)


def _check_coverage(clips: list[dict], total: int) -> None:
    seen = {}
    for clip in clips:
        start, end = clip['bounds']
        if not 0 <= start <= end < total or clip['frames'] != end-start+1 or len(clip['frame_sha256']) != clip['frames']:
            raise ValueError('invalid raw review clip extent')
        for index, digest in enumerate(clip['frame_sha256'], start):
            if seen.setdefault(index, digest) != digest:
                raise ValueError('overlapping raw review pixels differ')
    if len(seen) != total:
        raise ValueError('raw review coverage is incomplete')


def _review_manifest(template, output, source, clock, clips, session_id):
    manifest = {key: template[key] for key in ('model', 'effort', 'prompt', 'schema')}
    manifest['prompt'] += (' Review only the supplied consecutive source-frame span. F numbers remain original '
                           'source indices. Defer activity clipped at a boundary unless the completed traversal '
                           'itself is visible within this span.')
    evidence = [dict(path=str(output / 'source.json'), sha256=source),
                dict(path=str(output / 'source-clock.json'), sha256=clock)]
    manifest['cases'] = [dict(id=f'{session_id}-F{clip["bounds"][0]}-{clip["bounds"][1]}',
                              video=dict(path=str(output / clip['file']), sha256=clip['sha256']),
                              evidence=evidence) for clip in clips]
    return manifest


def prepare(session: Path, output: Path, template_path: Path) -> dict:
    session, output, template_path = (p.resolve() for p in (session, output, template_path))
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', session.name):
        raise ValueError('invalid session ID')
    if output == session or session in output.parents:
        raise ValueError('review output must be outside original raw source directory')
    sources = _source_bindings(session)
    template = json.loads(template_path.read_bytes())
    template['schema'] = _binding(independent_video._bound(template['schema']))
    for key in ('model', 'effort', 'prompt'):
        if not template[key].strip():
            raise ValueError('missing review configuration')
    config = dict(template=_binding(template_path), max_bytes=MAX_BYTES, max_frames=MAX_FRAMES, overlap=OVERLAP,
                  encoder='libx264rgb medium crf0', slowdown=4)
    if output.exists():
        receipt = json.loads((output / 'source.json').read_bytes())
        if receipt['sources'] != sources or receipt['config'] != config:
            raise ValueError('cached raw review inputs differ')
        _check_coverage(receipt['clips'], receipt['source_frames'])
        expected = _review_manifest(template, output, sha256_file(output/'source.json'), receipt['clock_sha256'],
                                    receipt['clips'], session.name)
        if json.loads((output/'manifest.json').read_bytes()) != expected:
            raise ValueError('cached raw review manifest differs')
        independent_video._inputs(output/'manifest.json')
        return dict(receipt=receipt, manifest=str(output/'manifest.json'), cached=True)

    started = time.perf_counter()
    m = json.loads((session/'manifest.json').read_bytes())
    n = m['paired_samples']
    if m['state'] != 'complete' or type(n) is not int or n <= 0 or m['timing']['index_file'] != 'timing.jsonl':
        raise ValueError('raw source is not finalized or source timing is missing')
    rows = package._timing_rows(session, m)
    if len(rows) != n or any(row.get('sample_index') != i or row.get('video_index') != i for i, row in enumerate(rows)):
        raise ValueError('source timing index differs from paired frame extent')
    a, b = (package._probe(session/name) for name in ('camera_a.mp4', 'camera_b.mp4'))
    width, height, fps = a['width'], a['height'], a['fps']
    if any(v['frame_count'] != n or (v['width'], v['height'], v['fps']) != (width, height, fps) for v in (a,b)):
        raise ValueError('paired video metadata differs from finalized source extent')
    clock = package._source_clock(m, rows, list(range(n)))
    timing = package._timing_summary(rows)
    timestamp_span = None
    if all(row['recorded_at'] is not None for row in clock):
        timestamp_span = (datetime.fromisoformat(clock[-1]['recorded_at']) - datetime.fromisoformat(clock[0]['recorded_at'])).total_seconds()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='raw-review-', dir=output.parent) as temp:
        staging = Path(temp) / 'prepared'
        staging.mkdir()
        clips = [clip for start,end in _spans(n) for clip in _fit(session, staging, start, end, n, width, height, fps)]
        _check_coverage(clips, n)
        if _source_bindings(session) != sources or _binding(template_path) != config['template']:
            raise ValueError('raw source or review template changed during preparation')
        (staging/'source-clock.json').write_bytes((json.dumps(clock, separators=(',', ':'))+'\n').encode())
        clock_hash = sha256_file(staging/'source-clock.json')
        receipt = dict(kind='passage_raw_review_preparation', session=session.name, sources=sources, config=config,
                       source_frames=n, native_dimensions=[width,height], source_fps=fps, header_pixels=HEADER,
                       review_fps=fps/4, source_cadence=timing['source_cadence'], recorded_timestamp_span_seconds=timestamp_span,
                       clock_sha256=clock_hash, clips=clips, pixel_parity=True, wall_seconds=time.perf_counter()-started,
                       limits='Geometry, source-clock eligibility, review completeness and crossing truth remain separate gates.')
        package._write_json(staging/'source.json', receipt)
        manifest = _review_manifest(template, output, sha256_file(staging/'source.json'), clock_hash, clips, session.name)
        package._write_json(staging/'manifest.json', manifest)
        staging.rename(output)
    independent_video._inputs(output/'manifest.json')
    return dict(receipt=receipt, manifest=str(output/'manifest.json'), cached=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True, help='Existing independent review prompt/schema/model; cases are replaced.')
    args = parser.parse_args()
    result = prepare(args.source, args.output, args.template)
    r = result['receipt']
    print(json.dumps(dict(manifest=result['manifest'], cached=result['cached'], source_frames=r['source_frames'],
                          clips=[{k:v for k,v in c.items() if k != 'frame_sha256'} for c in r['clips']],
                          source_cadence=r['source_cadence'], recorded_timestamp_span_seconds=r['recorded_timestamp_span_seconds'],
                          wall_seconds=r['wall_seconds']), indent=2))


if __name__ == '__main__':
    main()
