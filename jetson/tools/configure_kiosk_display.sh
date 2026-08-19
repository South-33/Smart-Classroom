#!/usr/bin/env bash
set -euo pipefail

output="DP-1"
rotation="right"
width=600
height=1024
refresh_fps=15
restart_service=1

while (($#)); do
  case "$1" in
    --output) output="$2"; shift 2 ;;
    --rotation) rotation="$2"; shift 2 ;;
    --width) width="$2"; shift 2 ;;
    --height) height="$2"; shift 2 ;;
    --refresh-fps) refresh_fps="$2"; shift 2 ;;
    --no-restart) restart_service=0; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$rotation" in
  normal|left|right|inverted) ;;
  *) echo "Rotation must be normal, left, right, or inverted" >&2; exit 2 ;;
esac
for value in "$width" "$height" "$refresh_fps"; do
  if [[ ! "$value" =~ ^[0-9]+$ ]] || ((value <= 0)); then
    echo "Width, height, and refresh FPS must be positive integers" >&2
    exit 2
  fi
done

export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}"
if ! /usr/bin/xrandr --query | grep -Eq "^${output}[[:space:]]+connected"; then
  echo "Display output '$output' is not connected on $DISPLAY" >&2
  /usr/bin/xrandr --query >&2
  exit 3
fi

settings_dir="$HOME/.config/smartcampus"
settings_path="$settings_dir/kiosk.env"
mkdir -p "$settings_dir"
temporary="$(mktemp "$settings_dir/kiosk.env.XXXXXX")"
cleanup() { rm -f -- "$temporary"; }
trap cleanup EXIT
cat >"$temporary" <<EOF
# Managed by jetson/tools/configure_kiosk_display.sh.
SMARTCAMPUS_KIOSK_WIDTH=$width
SMARTCAMPUS_KIOSK_HEIGHT=$height
SMARTCAMPUS_KIOSK_REFRESH_FPS=$refresh_fps
SMARTCAMPUS_KIOSK_OUTPUT=$output
SMARTCAMPUS_KIOSK_OUTPUT_ROTATION=$rotation
SMARTCAMPUS_KIOSK_APP_ROTATION=0
EOF
chmod 0644 "$temporary"
mv -f -- "$temporary" "$settings_path"
trap - EXIT

if ((restart_service)); then
  systemctl --user restart smartcampus-kiosk.service
fi
echo "Configured $output rotation=$rotation with a ${width}x${height} kiosk canvas at ${refresh_fps} FPS."
