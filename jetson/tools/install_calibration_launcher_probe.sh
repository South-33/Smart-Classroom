set -eu
bash -n jetson/tools/run_jetson_face_calibration.sh
bash -n jetson/tools/install_jetson_calibration_launcher.sh
bash jetson/tools/install_jetson_calibration_launcher.sh
desktop_dir="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
[ -n "$desktop_dir" ] || desktop_dir="$HOME/Desktop"
launcher="$desktop_dir/SmartCampus Face Calibration.desktop"
ls -l "$launcher"
sed -n '1,20p' "$launcher"
gio info -a metadata::trusted "$launcher" 2>/dev/null || true
systemctl --user show smartcampus-desktop.service -p ActiveState -p SubState -p MainPID
