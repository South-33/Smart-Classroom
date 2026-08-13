#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
service=smartcampus-engine.service
was_active=0

if systemctl --user is-active --quiet "$service" 2>/dev/null; then
  was_active=1
  echo "Temporarily stopping $service for exclusive CUDA model preparation"
  systemctl --user stop "$service"
fi

restore_service() {
  if [[ "$was_active" == 1 ]]; then
    echo "Restarting $service"
    systemctl --user start "$service"
  fi
}
trap restore_service EXIT

cd "$repo_root"
test -f pipeline/models/person/yolo26n-pose.pt || {
  echo "Missing pipeline/models/person/yolo26n-pose.pt; deploy once with -WithPipelineModels." >&2
  exit 31
}
test -f pipeline/models/face/adaface_ir101_webface12m.pt || {
  echo "Missing pipeline/models/face/adaface_ir101_webface12m.pt; deploy once with -WithPipelineModels." >&2
  exit 32
}

.venv/bin/python jetson/tools/jetson_prepare_adaface_engine.py
.venv/bin/python jetson/tools/jetson_prepare_yolo_engine.py \
  --task pose \
  --output yolo26n-pose.engine \
  --write-config

trap - EXIT
restore_service
