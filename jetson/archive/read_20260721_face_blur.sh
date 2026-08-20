set -eu
.venv/bin/python - <<'PY'
import json
from pathlib import Path

root = Path('output/face_exposure_calibration/20260721_151530')
for path in sorted(root.glob('video*/results.json')):
    data = json.loads(path.read_text())
    print(path.parent.name)
    for item in data['gain_summaries']:
        print(
            item['readback_gain'],
            'luma', item.get('metered_luma_median'),
            'blur', item.get('blur_median'),
            'quality', item.get('quality_score_median'),
            'id', item.get('target_accept_rate'),
        )
PY
