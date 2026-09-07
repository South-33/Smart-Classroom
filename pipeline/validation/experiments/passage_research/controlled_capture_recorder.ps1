param(
    [Parameter(Position = 0)]
    [ValidateSet('preflight', 'start', 'stop', 'status', 'last')]
    [string]$Action = 'status',

    [string]$AcceptancePlan
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path
$Dev = Join-Path $RepoRoot 'dev.ps1'
$DefaultAcceptancePlan = Join-Path $PSScriptRoot 'frozen\sep07_controlled_real_acceptance_v9_bound_runtime_live_v30.json'

function Get-AcceptancePlanBinding([string]$Path) {
    if (-not $Path) {
        $Path = $DefaultAcceptancePlan
    }
    $Resolved = (Resolve-Path $Path).Path
    $Plan = Get-Content -Raw $Resolved | ConvertFrom-Json
    $PlanId = [string]$Plan.plan_id
    if (-not $PlanId -or $PlanId -notmatch '^[A-Za-z0-9._-]+$') {
        throw "Acceptance plan has a missing or unsafe plan_id: $Resolved"
    }
    if ($Plan.created_before_capture -ne $true) {
        throw "Acceptance plan is not marked created_before_capture: $Resolved"
    }
    $PlanSha = (Get-FileHash -Algorithm SHA256 $Resolved).Hash.ToLowerInvariant()
    $ExpectedHelperSha = [string]$Plan.frozen_dependencies.controlled_capture_helper.sha256
    $HelperSha = (Get-FileHash -Algorithm SHA256 $PSCommandPath).Hash.ToLowerInvariant()
    if (-not $ExpectedHelperSha -or $HelperSha -ne $ExpectedHelperSha.ToLowerInvariant()) {
        throw "This controlled-capture helper does not match the frozen acceptance plan"
    }

    $DeploymentNames = @(
        'production_config',
        'personvit_model',
        'passage_logic_source',
        'v30_source',
        'v30_runtime_source',
        'v30_profile_source',
        'edge_engine_source',
        'automatic_recording_source',
        'recording_sessions_source',
        'production_config_source',
        'runtime_backends_source',
        'frame_signal_source',
        'person_tracker_source',
        'topdown_pose_tracker_source',
        'tracker_config',
        'yolo_pose_frame_source',
        'detector_engine',
        'pose_engine',
        'personvit_runtime_source'
    )
    $Deployment = [ordered]@{}
    foreach ($Name in $DeploymentNames) {
        $Dependency = $Plan.frozen_dependencies.$Name
        $DependencyPath = [string]$Dependency.path
        $DependencySha = ([string]$Dependency.sha256).ToLowerInvariant()
        if (
            -not $DependencyPath -or
            $DependencyPath -notmatch '^[A-Za-z0-9._/-]+$' -or
            $DependencySha -notmatch '^[0-9a-f]{64}$'
        ) {
            throw "Frozen deployment dependency is incomplete or unsafe: $Name"
        }
        $Deployment[$Name] = [ordered]@{
            path = $DependencyPath
            sha256 = $DependencySha
        }
    }
    [PSCustomObject]@{
        Path = $Resolved
        PlanId = $PlanId
        Sha256 = $PlanSha
        Deployment = $Deployment
    }
}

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
state_file="$HOME/.local/state/smartcampus/recorder/controlled-capture.json"
capture_dir="$HOME/.local/state/smartcampus/recorder/controlled-captures"
echo "recorder_env:"
grep -E '^SMARTCAMPUS_RECORDING_(BACKGROUND_FPS|BACKGROUND_CHUNK_SECONDS|EVENT_FPS)=' "$env_file"
echo "capture_override_state:"
if [ -f "$state_file" ]; then cat "$state_file"; else echo inactive; fi
echo "latest_capture_manifest:"
latest=$(find "$capture_dir" -maxdepth 1 -type f -name '*.json' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2- || true)
if [ -n "$latest" ]; then echo "$latest"; else echo none; fi
echo "recorder_status:"
cat "$HOME/.local/state/smartcampus/recorder/status.json"
'@
    return
}

if ($Action -eq 'last') {
    Invoke-Jetson @'
set -e
capture_dir="$HOME/.local/state/smartcampus/recorder/controlled-captures"
latest=$(find "$capture_dir" -maxdepth 1 -type f -name '*.json' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2- || true)
if [ -z "$latest" ]; then
  echo "no controlled capture manifest exists" >&2
  exit 8
fi
cat "$latest"
sha256sum "$latest"
'@
    return
}

if ($Action -eq 'preflight') {
    $PlanBinding = Get-AcceptancePlanBinding $AcceptancePlan
    $DeploymentChecks = @()
    foreach ($Item in $PlanBinding.Deployment.GetEnumerator()) {
        $Name = [string]$Item.Key
        $DependencyPath = [string]$Item.Value.path
        $DependencySha = [string]$Item.Value.sha256
        $DeploymentChecks += "actual=`$(sha256sum '$DependencyPath' | awk '{print `$1}')"
        $DeploymentChecks += "if [ `"`$actual`" != '$DependencySha' ]; then echo 'deployed dependency SHA256 mismatch: $Name' >&2; exit 9; fi"
    }
    $DeploymentChecks = $DeploymentChecks -join "`n"
    Write-Output "acceptance_plan=$($PlanBinding.Path)"
    Write-Output "acceptance_plan_id=$($PlanBinding.PlanId)"
    Write-Output "acceptance_plan_sha256=$($PlanBinding.Sha256)"
    $PreflightCommand = @'
set -e
env_file="$HOME/.config/smartcampus/recorder.env"
state_file="$HOME/.local/state/smartcampus/recorder/controlled-capture.json"
status="$HOME/.local/state/smartcampus/recorder/status.json"
if [ ! -f "$env_file" ]; then
  echo "missing recorder env: $env_file" >&2
  exit 2
fi
if [ -f "$state_file" ]; then
  echo "controlled capture is already active; preflight requires an inactive recorder override" >&2
  exit 3
fi
__DEPLOYMENT_CHECKS__
old_fps=$(sed -n 's/^SMARTCAMPUS_RECORDING_BACKGROUND_FPS=//p' "$env_file" | tail -1)
old_chunk=$(sed -n 's/^SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=//p' "$env_file" | tail -1)
event_fps=$(sed -n 's/^SMARTCAMPUS_RECORDING_EVENT_FPS=//p' "$env_file" | tail -1)
if [ -z "$old_fps" ] || [ -z "$old_chunk" ] || [ -z "$event_fps" ]; then
  echo "recorder env is missing required recording settings" >&2
  exit 4
fi
if [ ! -f "$status" ]; then
  echo "recorder status is missing: $status" >&2
  exit 10
fi
if ! jq -e '.health_allowed == true and .mode == "background" and (.writer_pairs // 0) >= 2 and (.writer_drops // 0) == 0 and (.session // "") != "" and (.root // "") != "" and .event_group_id == null' "$status" >/dev/null 2>&1; then
  echo "recorder is not in a clean healthy background state for controlled capture" >&2
  cat "$status" >&2
  exit 10
fi
echo "controlled capture preflight passed"
echo "normal_background_fps=$old_fps"
echo "normal_background_chunk_seconds=$old_chunk"
echo "normal_event_fps=$event_fps"
cat "$status"
'@
    $PreflightCommand = $PreflightCommand.Replace('__DEPLOYMENT_CHECKS__', $DeploymentChecks)
    Invoke-Jetson $PreflightCommand
    return
}

if ($Action -eq 'start') {
    $PlanBinding = Get-AcceptancePlanBinding $AcceptancePlan
    $DeploymentChecks = @()
    foreach ($Item in $PlanBinding.Deployment.GetEnumerator()) {
        $Name = [string]$Item.Key
        $DependencyPath = [string]$Item.Value.path
        $DependencySha = [string]$Item.Value.sha256
        $DeploymentChecks += "actual=`$(sha256sum '$DependencyPath' | awk '{print `$1}')"
        $DeploymentChecks += "if [ `"`$actual`" != '$DependencySha' ]; then echo 'deployed dependency SHA256 mismatch: $Name' >&2; exit 9; fi"
    }
    $DeploymentChecks = $DeploymentChecks -join "`n"
    $DeploymentJson = ConvertTo-Json $PlanBinding.Deployment -Compress -Depth 4
    Write-Output "acceptance_plan=$($PlanBinding.Path)"
    Write-Output "acceptance_plan_id=$($PlanBinding.PlanId)"
    Write-Output "acceptance_plan_sha256=$($PlanBinding.Sha256)"
    $StartCommand = @'
set -e
env_file="$HOME/.config/smartcampus/recorder.env"
state_dir="$HOME/.local/state/smartcampus/recorder"
state_file="$state_dir/controlled-capture.json"
capture_dir="$state_dir/controlled-captures"
mkdir -p "$state_dir" "$capture_dir"
if [ ! -f "$env_file" ]; then
  echo "missing recorder env: $env_file" >&2
  exit 2
fi
if [ -f "$state_file" ]; then
  echo "controlled capture is already active; refusing to overwrite restore state" >&2
  exit 3
fi
__DEPLOYMENT_CHECKS__
old_fps=$(sed -n 's/^SMARTCAMPUS_RECORDING_BACKGROUND_FPS=//p' "$env_file" | tail -1)
old_chunk=$(sed -n 's/^SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=//p' "$env_file" | tail -1)
if [ -z "$old_fps" ] || [ -z "$old_chunk" ]; then
  echo "recorder env is missing background settings" >&2
  exit 4
fi
jq -n \
  --arg fps "$old_fps" \
  --arg chunk "$old_chunk" \
  --arg acceptance_plan_id "__ACCEPTANCE_PLAN_ID__" \
  --arg acceptance_plan_sha256 "__ACCEPTANCE_PLAN_SHA256__" \
  --argjson deployed_dependencies '__DEPLOYMENT_JSON__' \
  '{schema_version:3, acceptance_plan_id:$acceptance_plan_id, acceptance_plan_sha256:$acceptance_plan_sha256, deployed_dependencies:$deployed_dependencies, original_background_fps:$fps, original_background_chunk_seconds:$chunk}' \
  > "$state_file"
sed -i \
  -e 's/^SMARTCAMPUS_RECORDING_BACKGROUND_FPS=.*/SMARTCAMPUS_RECORDING_BACKGROUND_FPS=15/' \
  -e 's/^SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=.*/SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=3600/' \
  "$env_file"
systemctl --user restart smartcampus-recorder.service
for _ in $(seq 1 160); do
  status="$HOME/.local/state/smartcampus/recorder/status.json"
  if [ -f "$status" ] && jq -e '.health_allowed == true and .effective_fps >= 14.9 and (.writer_pairs // 0) >= 2 and (.session // "") != "" and (.root // "") != ""' "$status" >/dev/null 2>&1; then
    started_at=$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)
    compact=$(date -u +%Y%m%dT%H%M%SZ)
    session_id=$(jq -r '.session' "$status")
    recording_root=$(jq -r '.root' "$status")
    capture_id="controlled_${compact}"
    tmp=$(mktemp)
    jq \
      --arg capture_id "$capture_id" \
      --arg started_at "$started_at" \
      --arg session_id "$session_id" \
      --arg recording_root "$recording_root" \
      '. + {
        capture_id:$capture_id,
        capture_started_at_utc:$started_at,
        first_session_id:$session_id,
        recording_root:$recording_root,
        required_minimum_fps:15
      }' "$state_file" > "$tmp"
    mv "$tmp" "$state_file"
    echo "controlled capture recorder ready"
    echo "capture_id=$capture_id"
    echo "acceptance_plan_id=__ACCEPTANCE_PLAN_ID__"
    echo "acceptance_plan_sha256=__ACCEPTANCE_PLAN_SHA256__"
    cat "$status"
    exit 0
  fi
  sleep 0.25
done
echo "recorder did not reach healthy 15 FPS capture" >&2
cat "$HOME/.local/state/smartcampus/recorder/status.json" >&2 || true
# Do not leave a failed validation override active. Restore the exact values
# saved above and keep the state only if rollback itself cannot be completed.
old_fps=$(jq -r '.original_background_fps' "$state_file")
old_chunk=$(jq -r '.original_background_chunk_seconds' "$state_file")
sed -i \
  -e "s/^SMARTCAMPUS_RECORDING_BACKGROUND_FPS=.*/SMARTCAMPUS_RECORDING_BACKGROUND_FPS=$old_fps/" \
  -e "s/^SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=.*/SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=$old_chunk/" \
  "$env_file"
systemctl --user restart smartcampus-recorder.service || true
rm -f "$state_file"
exit 5
'@
    $StartCommand = $StartCommand.Replace('__ACCEPTANCE_PLAN_ID__', $PlanBinding.PlanId)
    $StartCommand = $StartCommand.Replace('__ACCEPTANCE_PLAN_SHA256__', $PlanBinding.Sha256)
    $StartCommand = $StartCommand.Replace('__DEPLOYMENT_CHECKS__', $DeploymentChecks)
    $StartCommand = $StartCommand.Replace('__DEPLOYMENT_JSON__', $DeploymentJson)
    Invoke-Jetson $StartCommand
    return
}

Invoke-Jetson @'
set -e
env_file="$HOME/.config/smartcampus/recorder.env"
state_dir="$HOME/.local/state/smartcampus/recorder"
state_file="$state_dir/controlled-capture.json"
capture_dir="$state_dir/controlled-captures"
if [ ! -f "$state_file" ]; then
  echo "controlled capture restore state is missing; refusing to guess prior recorder settings" >&2
  exit 6
fi
capture_id=$(jq -r '.capture_id // empty' "$state_file")
capture_started_at=$(jq -r '.capture_started_at_utc // empty' "$state_file")
recording_root=$(jq -r '.recording_root // empty' "$state_file")
old_fps=$(jq -r '.original_background_fps // empty' "$state_file")
old_chunk=$(jq -r '.original_background_chunk_seconds // empty' "$state_file")
if [ -z "$capture_id" ] || [ -z "$capture_started_at" ] || [ -z "$recording_root" ] || [ -z "$old_fps" ] || [ -z "$old_chunk" ]; then
  echo "controlled capture state is incomplete; refusing to guess capture provenance or restore values" >&2
  cat "$state_file" >&2
  exit 6
fi
# Keep the full-rate recorder alive for one final engine-status publication
# and several 15 FPS samples. V30 can confirm a crossing shortly after the
# actor has cleared the doorway; this tail makes the hash-bound samples carry
# the final live event ring before recorder policy is restored.
sleep 1
capture_stopped_at=$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ)

# Restore policy first. Keep the state file until restoration and manifest
# generation both succeed so a partial stop remains recoverable.
sed -i \
  -e "s/^SMARTCAMPUS_RECORDING_BACKGROUND_FPS=.*/SMARTCAMPUS_RECORDING_BACKGROUND_FPS=$old_fps/" \
  -e "s/^SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=.*/SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=$old_chunk/" \
  "$env_file"
systemctl --user restart smartcampus-recorder.service
restored=0
for _ in $(seq 1 160); do
  status="$HOME/.local/state/smartcampus/recorder/status.json"
  env_fps=$(sed -n 's/^SMARTCAMPUS_RECORDING_BACKGROUND_FPS=//p' "$env_file" | tail -1)
  env_chunk=$(sed -n 's/^SMARTCAMPUS_RECORDING_BACKGROUND_CHUNK_SECONDS=//p' "$env_file" | tail -1)
  if [ "$env_fps" = "$old_fps" ] && [ "$env_chunk" = "$old_chunk" ] && [ -f "$status" ] && jq -e '.health_allowed == true and .mode != "stopped"' "$status" >/dev/null 2>&1; then
    restored=1
    break
  fi
  sleep 0.25
done
if [ "$restored" -ne 1 ]; then
  echo "recorder policy was restored but the recorder did not return healthy" >&2
  cat "$HOME/.local/state/smartcampus/recorder/status.json" >&2 || true
  exit 7
fi

manifest_path=$(python - "$state_file" "$capture_dir" "$capture_stopped_at" <<'PY'
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import hashlib
import sys

state_path = Path(sys.argv[1])
capture_dir = Path(sys.argv[2])
capture_stopped_at = sys.argv[3]
state = json.loads(state_path.read_text(encoding="utf-8"))
recording_root = Path(state["recording_root"])
capture_start = datetime.fromisoformat(state["capture_started_at_utc"].replace("Z", "+00:00")).astimezone(timezone.utc)
capture_stop = datetime.fromisoformat(capture_stopped_at.replace("Z", "+00:00")).astimezone(timezone.utc)
acceptance_plan_id = str(state.get("acceptance_plan_id") or "").strip()
acceptance_plan_sha256 = str(state.get("acceptance_plan_sha256") or "").strip().lower()
deployed_dependencies = state.get("deployed_dependencies")
deployed_dependencies = deployed_dependencies if isinstance(deployed_dependencies, dict) else {}

def parse_time(value: object) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)

sessions: list[dict[str, object]] = []
intervals: list[tuple[datetime, datetime]] = []

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

for session_dir in sorted(path for path in recording_root.iterdir() if path.is_dir()):
    manifest_path = session_dir / "manifest.json"
    if not manifest_path.is_file():
        continue
    try:
        source = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError):
        continue
    started = parse_time(source.get("started_at"))
    finished = parse_time(source.get("finished_at"))
    if started is None or started > capture_stop:
        continue
    effective_finished = finished or capture_stop
    if effective_finished < capture_start:
        continue
    required_files = (
        "manifest.json",
        "samples.jsonl",
        "timing.jsonl",
        "camera_a.mp4",
        "camera_b.mp4",
    )
    files: dict[str, dict[str, object]] = {}
    for name in required_files:
        file_path = session_dir / name
        present = file_path.is_file()
        files[name] = {
            "present": present,
            "bytes": file_path.stat().st_size if present else None,
            "sha256": sha256_file(file_path) if present else None,
        }
    row = {
        "session_id": str(source.get("session_id") or session_dir.name),
        "started_at": source.get("started_at"),
        "finished_at": source.get("finished_at"),
        "target_fps": float(source.get("target_fps") or 0.0),
        "state": str(source.get("state") or ""),
        "paired_samples": int(source.get("paired_samples") or 0),
        "dropped_pairs": int(source.get("dropped_pairs") or 0),
        "timing_coverage_gaps": list((source.get("timing") or {}).get("coverage_gaps") or []),
        "files": files,
    }
    sessions.append(row)
    intervals.append((max(started, capture_start), min(effective_finished, capture_stop)))

intervals.sort(key=lambda item: item[0])
gaps: list[float] = []
cursor = capture_start
for start, end in intervals:
    if start > cursor:
        gaps.append((start - cursor).total_seconds())
    if end > cursor:
        cursor = end
if cursor < capture_stop:
    gaps.append((capture_stop - cursor).total_seconds())
max_gap = max(gaps, default=0.0)
minimum_fps = float(state.get("required_minimum_fps") or 15.0)
checks = {
    "acceptance_plan_binding_present": bool(acceptance_plan_id) and len(acceptance_plan_sha256) == 64,
    "deployed_dependency_binding_present": bool(deployed_dependencies),
    "has_recording_sessions": bool(sessions),
    "all_sessions_at_or_above_minimum_fps": bool(sessions) and all(float(item["target_fps"]) + 1e-6 >= minimum_fps for item in sessions),
    "all_sessions_complete": bool(sessions) and all(item["state"] == "complete" for item in sessions),
    "all_required_files_present": bool(sessions) and all(
        all(file_info["present"] for file_info in item["files"].values())
        for item in sessions
    ),
    "writer_drops_zero": bool(sessions) and all(int(item["dropped_pairs"]) == 0 for item in sessions),
    "timing_coverage_gaps_zero": bool(sessions) and all(not item["timing_coverage_gaps"] for item in sessions),
    "maximum_coverage_gap_seconds": max_gap,
    "coverage_gap_at_or_below_1s": max_gap <= 1.0,
    "writer_drops_total": sum(int(item["dropped_pairs"]) for item in sessions),
}
valid = all(
    bool(checks[key])
    for key in (
        "acceptance_plan_binding_present",
        "deployed_dependency_binding_present",
        "has_recording_sessions",
        "all_sessions_at_or_above_minimum_fps",
        "all_sessions_complete",
        "all_required_files_present",
        "writer_drops_zero",
        "timing_coverage_gaps_zero",
        "coverage_gap_at_or_below_1s",
    )
)
payload = {
    "schema_version": 1,
    "capture_id": state["capture_id"],
    "acceptance_plan_id": acceptance_plan_id or None,
    "acceptance_plan_sha256": acceptance_plan_sha256 or None,
    "deployed_dependencies": deployed_dependencies,
    "capture_started_at_utc": state["capture_started_at_utc"],
    "capture_stopped_at_utc": capture_stopped_at,
    "recording_root": str(recording_root),
    "minimum_required_fps": minimum_fps,
    "review_inputs_only": ["camera_a.mp4", "camera_b.mp4", "timing.jsonl"],
    "sessions": sessions,
    "capture_checks": checks,
    "capture_valid_for_review": valid,
}
capture_dir.mkdir(parents=True, exist_ok=True)
output = capture_dir / f"{state['capture_id']}.json"
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(output)
PY
)
rm -f "$state_file"
echo "controlled capture recorder restored"
cat "$HOME/.local/state/smartcampus/recorder/status.json"
echo "capture_manifest=$manifest_path"
cat "$manifest_path"
sha256sum "$manifest_path"
if ! jq -e '.capture_valid_for_review == true' "$manifest_path" >/dev/null; then
  echo "controlled capture manifest is not valid for acceptance review" >&2
  exit 9
fi
'@
