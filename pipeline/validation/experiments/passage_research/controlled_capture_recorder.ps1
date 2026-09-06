param(
    [Parameter(Position = 0)]
    [ValidateSet('start', 'stop', 'status')]
    [string]$Action = 'status'
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path
$Dev = Join-Path $RepoRoot 'dev.ps1'

function Invoke-Jetson([string]$Command) {
    & $Dev jetson exec $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Jetson recorder capture command failed with exit $LASTEXITCODE"
    }
}

if ($Action -eq 'status') {
    Invoke-Jetson @'
set -e
env_file="$HOME/.config/smartcampus/recorder.env"
state_file="$HOME/.local/state/smartcampus/recorder/controlled-capture.env"
echo "recorder_env:"
grep -E '^SMARTCAMPUS_RECORDING_(BACKGROUND_FPS|BACKGROUND_CHUNK_SECONDS|EVENT_FPS)=' "$env_file"
echo "capture_override_state:"
if [ -f "$state_file" ]; then cat "$state_file"; else echo inactive; fi
echo "recorder_status:"
cat "$HOME/.local/state/smartcampus/recorder/status.json"
'@
    return
}

if ($Action -eq 'start') {
    Invoke-Jetson @'
set -e
env_file="$HOME/.config/smartcampus/recorder.env"
state_dir="$HOME/.local/state/smartcampus/recorder"
state_file="$state_dir/controlled-capture.env"
mkdir -p "$state_dir"
if [ ! -f "$env_file" ]; then
  echo "missing recorder env: $env_file" >&2
  exit 2
fi
if [ -f "$state_file" ]; then
  echo "controlled capture is already active; refusing to overwrite restore state" >&2
  exit 3
fi
old_fps=$(sed -n 's/^SMARTCAMPUS_RECORDING_BACKGROUND_FPS=//p' "$env_file" | tail -1)
old_chunk=$(sed -n 's/^SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=//p' "$env_file" | tail -1)
if [ -z "$old_fps" ] || [ -z "$old_chunk" ]; then
  echo "recorder env is missing background settings" >&2
  exit 4
fi
printf 'SMARTCAMPUS_RECORDING_BACKGROUND_FPS=%s\nSMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=%s\n' "$old_fps" "$old_chunk" > "$state_file"
sed -i \
  -e 's/^SMARTCAMPUS_RECORDING_BACKGROUND_FPS=.*/SMARTCAMPUS_RECORDING_BACKGROUND_FPS=15/' \
  -e 's/^SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=.*/SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=3600/' \
  "$env_file"
systemctl --user restart smartcampus-recorder.service
for _ in $(seq 1 160); do
  status="$HOME/.local/state/smartcampus/recorder/status.json"
  if [ -f "$status" ] && jq -e '.health_allowed == true and .effective_fps >= 14.9' "$status" >/dev/null 2>&1; then
    echo "controlled capture recorder ready"
    cat "$status"
    exit 0
  fi
  sleep 0.25
done
echo "recorder did not reach healthy 15 FPS capture" >&2
cat "$HOME/.local/state/smartcampus/recorder/status.json" >&2 || true
# Do not leave a failed validation override active. Restore the exact values
# saved above, restart once more, and keep the state file only if rollback
# itself cannot be completed.
. "$state_file"
sed -i \
  -e "s/^SMARTCAMPUS_RECORDING_BACKGROUND_FPS=.*/SMARTCAMPUS_RECORDING_BACKGROUND_FPS=$SMARTCAMPUS_RECORDING_BACKGROUND_FPS/" \
  -e "s/^SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=.*/SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=$SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS/" \
  "$env_file"
systemctl --user restart smartcampus-recorder.service || true
rm -f "$state_file"
exit 5
'@
    return
}

Invoke-Jetson @'
set -e
env_file="$HOME/.config/smartcampus/recorder.env"
state_file="$HOME/.local/state/smartcampus/recorder/controlled-capture.env"
if [ ! -f "$state_file" ]; then
  echo "controlled capture restore state is missing; refusing to guess prior recorder settings" >&2
  exit 6
fi
. "$state_file"
sed -i \
  -e "s/^SMARTCAMPUS_RECORDING_BACKGROUND_FPS=.*/SMARTCAMPUS_RECORDING_BACKGROUND_FPS=$SMARTCAMPUS_RECORDING_BACKGROUND_FPS/" \
  -e "s/^SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=.*/SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=$SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS/" \
  "$env_file"
rm -f "$state_file"
systemctl --user restart smartcampus-recorder.service
for _ in $(seq 1 160); do
  status="$HOME/.local/state/smartcampus/recorder/status.json"
  if [ -f "$status" ] && jq -e --argjson fps "$SMARTCAMPUS_RECORDING_BACKGROUND_FPS" '.health_allowed == true and ((.effective_fps - $fps) | if . < 0 then -. else . end) < 0.11' "$status" >/dev/null 2>&1; then
    echo "controlled capture recorder restored"
    cat "$status"
    exit 0
  fi
  sleep 0.25
done
echo "recorder did not return to its saved background rate" >&2
cat "$HOME/.local/state/smartcampus/recorder/status.json" >&2 || true
exit 7
'@
