#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
service=smartcampus-engine.service
was_active=0
if systemctl --user is-active --quiet "$service" 2>/dev/null; then
  was_active=1
  systemctl --user stop "$service"
fi
restore_service() {
  if [[ "$was_active" == 1 ]]; then
    systemctl --user start "$service"
  fi
}
trap restore_service EXIT
.venv/bin/python -m jetson.deploy.prepare_models "$@"