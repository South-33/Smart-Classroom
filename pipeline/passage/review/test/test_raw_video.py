import hashlib
import json
import shutil

import cv2
import numpy as np
import pytest

from pipeline.passage.review import raw_video
from pipeline.passage.training.source_binding import sha256_file


def _fixture(tmp_path):
    session = tmp_path / 'recording'
    session.mkdir()
    for name, base in [('camera_a.mp4', 25), ('camera_b.mp4', 180)]:
        writer = cv2.VideoWriter(str(session/name), cv2.VideoWriter_fourcc(*'mp4v'), 15, (160, 90))
        assert writer.isOpened()
        for i in range(10):
            frame = np.full((90, 160, 3), base+i, np.uint8)
            frame[10:25, i*5:i*5+15] = (250, 10, 100)
            writer.write(frame)
        writer.release()
    manifest = dict(state='complete', paired_samples=10, timing=dict(index_file='timing.jsonl',
                    anchor=dict(wall_unix_ns='1795660426307692757')))
    (session/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    rows = [dict(sample_index=i, video_index=i, pair_source_offset_ms=i*1000/15,
                 recorded_monotonic_offset_ms=i*1000/15, cameras={side:dict(source_offset_ms=i*1000/15, frame_key=str(i))
                 for side in ('A','B')}) for i in range(10)]
    (session/'timing.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
    (session/'remote-sha256.txt').write_text(''.join(f'{sha256_file(session/name)}  /archive/recording/{name}\n'
                                             for name in raw_video.SOURCE_NAMES)+'\n', encoding='utf-8')
    schema = tmp_path/'schema.json'
    schema.write_text('{}', encoding='utf-8')
    template = tmp_path/'template.json'
    template.write_text(json.dumps(dict(prompt='Inspect @review.mp4', model='test', effort='medium',
                                        schema=raw_video._binding(schema), cases=[dict(id='old')])), encoding='utf-8')
    return session, template


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='lossless encoder required')
def test_prepare_raw_review_preserves_pixels_overlap_and_cache(tmp_path, monkeypatch):
    session, template = _fixture(tmp_path)
    output = tmp_path/'out'
    monkeypatch.setattr(raw_video, 'MAX_FRAMES', 6)
    monkeypatch.setattr(raw_video, 'OVERLAP', 2)
    result = raw_video.prepare(session, output, template)
    assert not result['cached']
    receipt = result['receipt']
    assert receipt['pixel_parity'] and receipt['source_frames'] == 10
    assert [c['bounds'] for c in receipt['clips']] == [[0,5],[4,9]]
    assert receipt['clips'][0]['frame_sha256'][-2:] == receipt['clips'][1]['frame_sha256'][:2]
    assert len(json.loads((output/'source-clock.json').read_bytes())) == 10
    originals = []
    a,b = (cv2.VideoCapture(str(session/name)) for name in ('camera_b.mp4','camera_a.mp4'))
    for _ in range(10):
        ok_a,x = a.read(); ok_b,y = b.read()
        assert ok_a and ok_b
        originals.append(np.concatenate((x,y),axis=1))
    a.release(); b.release()
    for clip in receipt['clips']:
        capture = cv2.VideoCapture(str(output/clip['file']))
        for index in range(clip['bounds'][0], clip['bounds'][1]+1):
            ok, frame = capture.read()
            assert ok and np.array_equal(frame[raw_video.HEADER:], originals[index])
        assert not capture.grab()
        capture.release()
    monkeypatch.setattr(raw_video, '_encode', lambda *args: pytest.fail('cached review must not re-encode'))
    assert raw_video.prepare(session, output, template)['cached']
    with (session/'timing.jsonl').open('ab') as f:
        f.write(b'\n')
    with pytest.raises(ValueError, match='raw source bytes differ'):
        raw_video.prepare(session, output, template)


def test_size_fallback_retains_coverage(tmp_path, monkeypatch):
    monkeypatch.setattr(raw_video, 'MAX_BYTES', 6)
    monkeypatch.setattr(raw_video, 'OVERLAP', 2)

    def encode(session, path, start, end, *args):
        path.write_bytes(bytes(end-start))
        return [hashlib.sha256(str(i).encode()).hexdigest() for i in range(start,end)]

    monkeypatch.setattr(raw_video, '_encode', encode)
    clips = list(raw_video._fit(tmp_path, tmp_path, 0, 10, 10, 160, 90, 15))
    assert [c['bounds'] for c in clips] == [[0,5],[4,9]]
    raw_video._check_coverage(clips, 10)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['F0-5.mp4','F4-9.mp4']
    clips[1]['frame_sha256'][0] = 'bad'
    with pytest.raises(ValueError, match='overlapping raw review pixels differ'):
        raw_video._check_coverage(clips, 10)


def test_reject_missing_remote_source_binding(tmp_path):
    session, template = _fixture(tmp_path)
    (session/'remote-sha256.txt').unlink()
    with pytest.raises(FileNotFoundError):
        raw_video.prepare(session, tmp_path/'out', template)
    assert not (tmp_path/'out').exists()
