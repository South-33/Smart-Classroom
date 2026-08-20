#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This launcher installer must run on the Jetson." >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/../.." && pwd)"
runner="${repo_root}/jetson/calibration/launch_face_exposure_calibration.sh"
desktop_dir="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
if [[ -z "${desktop_dir}" ]]; then
  desktop_dir="${HOME}/Desktop"
fi
launcher="${desktop_dir}/SmartCampus Face Calibration.desktop"

mkdir -p "${desktop_dir}"
chmod +x "${runner}"

escaped_runner="${runner//%/%%}"
# Invoke through Bash because archives created on Windows do not reliably
# preserve the runner's executable bit on the Jetson.
cat >"${launcher}" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=SmartCampus Face Calibration
Comment=Guided face-lighting sweep for both identity cameras
Exec=/usr/bin/bash ${escaped_runner}
Path=${repo_root}
Icon=camera-photo
Terminal=true
Categories=Utility;
StartupNotify=true
EOF

chmod +x "${launcher}"
if command -v gio >/dev/null 2>&1; then
  gio set "${launcher}" metadata::trusted true >/dev/null 2>&1 || true
fi

echo "Installed clickable launcher: ${launcher}"
