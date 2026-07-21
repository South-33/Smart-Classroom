#!/usr/bin/env bash

# Interactive entry point used by the Jetson desktop launcher. Keep this
# wrapper tiny so the actual calibration behavior remains owned by the Python
# harness and the terminal always stays open for the operator.
set -u

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
cd "${repo_root}"

if [[ ! -x .venv/bin/python ]]; then
  echo "SmartCampus virtual environment is missing: ${repo_root}/.venv"
  status=1
else
  .venv/bin/python tools/calibrate_live_face_exposure.py \
    --with-pad \
    --countdown-seconds 10
  status=$?
fi

# The user may close the kiosk before launching this shortcut. The Python
# manager restores a service it stopped itself; this also covers the already-
# inactive case and is harmless if the service is running.
if ! systemctl --user start smartcampus-desktop.service; then
  echo "WARNING: SmartCampus terminal could not be restarted automatically."
fi

echo
if [[ ${status} -eq 0 ]]; then
  echo "Calibration finished. The SmartCampus terminal should restart automatically."
else
  echo "Calibration stopped with status ${status}. Camera controls and the terminal were restored when possible."
fi
echo "You can close this window after reviewing the messages above."
read -r -p "Press Enter to close... "
exit "${status}"
