set -eu
root=output/face_exposure_calibration
latest=$(find "$root" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort | tail -1)
echo "latest=$latest"
find "$root/$latest" -maxdepth 2 -type f -printf '%p\n' | sort
echo '=== summary ==='
cat "$root/$latest/summary.json"
echo '=== rejection/profile summaries ==='
.venv/bin/python - "$root/$latest" <<'PY'
from collections import Counter
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
for path in sorted(run.glob('video*/results.json')):
    payload = json.loads(path.read_text())
    samples = payload['samples']
    print(f"--- {path.parent.name}")
    print('recommendation', payload['recommendation'])
    print('samples', len(samples))
    print('person', sum(bool(row.get('person_detected')) for row in samples))
    print('face', sum(bool(row.get('face_detected')) for row in samples))
    print('usable', sum(bool(row.get('usable_for_face_id')) for row in samples))
    print('target_accepted', sum(bool(row.get('target_accepted')) for row in samples))
    print('rejections', Counter(row.get('rejection', 'none') for row in samples))
    print('person_counts', Counter(row.get('person_count', 0) for row in samples))
    print('gain summaries')
    for item in payload['gain_summaries']:
        print({key: item.get(key) for key in (
            'readback_gain', 'objective_score', 'person_rate', 'face_rate',
            'usable_face_id_rate', 'target_accept_rate', 'metered_luma_median',
            'highlight_luma_p90', 'white_clip_ratio_p90', 'quality_score_median',
            'target_score_median', 'pad_live_rate', 'pad_score_median',
        )})
PY
