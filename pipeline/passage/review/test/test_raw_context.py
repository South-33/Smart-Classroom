import json
import shutil

import cv2
import pytest

from pipeline.passage.review import raw_context, raw_video
from pipeline.passage.review.test.test_raw_video import _fixture


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='lossless encoder required')
def test_context_exact_pixels_and_overlap(tmp_path, monkeypatch):
    session, template = _fixture(tmp_path)
    raw = tmp_path/'raw'
    monkeypatch.setattr(raw_video, 'MAX_FRAMES', 6)
    monkeypatch.setattr(raw_video, 'OVERLAP', 2)
    receipt = raw_video.prepare(session, raw, template)['receipt']
    groups = [('seam', [5, 4, 6]), ('ends', [0, 9, 5])]
    result = raw_context.write(raw, groups, raw)
    assert result['frames'] == 6 and result['unique_frames'] == 5
    rows = json.loads((raw/'boundary-context.json').read_bytes())
    h = 90 + raw_video.HEADER
    for row in rows:
        pixels = cv2.imread(str(raw/row['sheet']))[row['row']*h:(row['row']+1)*h]
        assert raw_context.frame_digest(pixels) == row['pixel_sha256']
        for clip in receipt['clips']:
            lo, hi = clip['bounds']
            if lo <= row['tick'] <= hi:
                assert row['pixel_sha256'] == clip['frame_sha256'][row['tick']-lo]
    with pytest.raises(FileExistsError):
        raw_context.write(raw, groups, raw)
    with pytest.raises(ValueError, match='source-frame range'):
        raw_context.extract(raw, [('bad', [10])])
    with (raw/receipt['clips'][0]['file']).open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='bound input changed'):
        raw_context.extract(raw, groups)


def test_sheet_parser_rejects_path_components():
    assert raw_context.parse_sheet('seam=2,1,3') == ('seam', [2, 1, 3])
    with pytest.raises(ValueError):
        raw_context.parse_sheet('../outside=1')
