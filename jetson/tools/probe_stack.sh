#!/usr/bin/env bash
set -u
echo '--- units ---'
for unit in smartcampus-engine.service smartcampus-kiosk.service smartcampus-operator-display.service smartcampus-operator.service; do
  printf '%-42s ' "$unit"
  systemctl --user is-active "$unit" 2>/dev/null || true
done
echo '--- IPC ---'
ls -lh /dev/shm/smartcampus 2>/dev/null || true
python - <<'PY'
from smartcampus.preview_ipc import read_status
import json
status = read_status(max_age_seconds=5)
if status is None:
    print('status: unavailable/stale')
else:
    print(json.dumps({
        'state': status.get('state'),
        'age_seconds': round(status.get('age_seconds', 0), 2),
        'error': status.get('error'),
        'jobs': {
            slot: {
                'status': item.get('status'),
                'error': item.get('error'),
                'camera': (item.get('camera') or {}).get('name'),
                'preview_frame_index': item.get('preview_frame_index'),
                'fps': (item.get('metrics') or {}).get('current_processed_fps'),
            }
            for slot, item in (status.get('jobs') or {}).items()
        },
    }, indent=2))
PY
echo '--- processes ---'
ps -eo pid,rss,%cpu,cmd --sort=-rss | grep -E 'run_pipeline|run_kiosk|smartcampus.desktop|Xvfb :1|x11vnc -display :1|xfce4-session' | grep -v grep || true
echo '--- memory ---'
free -h
echo '--- recent engine log ---'
journalctl --user -u smartcampus-engine.service --no-pager -n 35 -o short-iso
echo '--- recent kiosk log ---'
journalctl --user -u smartcampus-kiosk.service --no-pager -n 15 -o short-iso
echo '--- recent operator log ---'
journalctl --user -u smartcampus-operator.service --no-pager -n 20 -o short-iso
