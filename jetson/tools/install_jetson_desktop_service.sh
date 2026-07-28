#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
echo "install_jetson_desktop_service.sh now installs the detached kiosk stack." >&2
exec "$repo_root/jetson/tools/install_jetson_kiosk_services.sh" "$@"
