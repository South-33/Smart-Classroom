<#
.SYNOPSIS
Guardedly activate a frozen prospective passage-audit policy.

.DESCRIPTION
Verifies the candidate-blind boundary before opening collection, changes all
recorder audit controls in one recorder-only restart, then advances the local
active-policy pointer. The passage engine is never restarted. If postflight
verification fails, audits are paused again and the predecessor pointer is
restored.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Policy,

    [switch]$PlanOnly
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$transferScript = Join-Path $PSScriptRoot "pilot_recording_transfer.ps1"
$policyHelper = Join-Path $PSScriptRoot "pilot_policy.ps1"
$jetsonHelper = Join-Path $repoRoot "jetson\deploy\jetson.ps1"
$jetsonEnv = Join-Path $repoRoot "jetson\deploy\jetson_env.ps1"
$frozenDir = Join-Path $PSScriptRoot "frozen"
$harnessModule = "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness"

function Invoke-JsonNative {
    param(
        [Parameter(Mandatory = $true)][string]$Command,
        [Parameter(Mandatory = $true)][object[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$FailureMessage
    )
    $lines = @(& $Command @Arguments)
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit $LASTEXITCODE)"
    }
    $text = ($lines | ForEach-Object { [string]$_ }) -join "`n"
    if (-not $text.Trim()) {
        throw "$FailureMessage returned no JSON output."
    }
    try {
        return $text | ConvertFrom-Json
    }
    catch {
        throw "$FailureMessage returned invalid JSON: $($_.Exception.Message)"
    }
}

function Resolve-RepoReference {
    param([Parameter(Mandatory = $true)][string]$Path)
    $candidate = if ([System.IO.Path]::IsPathRooted($Path)) { $Path } else { Join-Path $repoRoot $Path }
    return (Resolve-Path -LiteralPath $candidate).Path
}

function Assert-HashReference {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$ExpectedSha,
        [Parameter(Mandatory = $true)][string]$Label
    )
    $resolved = Resolve-RepoReference $Path
    $actual = (Get-FileHash -LiteralPath $resolved -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $ExpectedSha.ToLowerInvariant()) {
        throw "$Label hash mismatch: $actual != $ExpectedSha ($resolved)"
    }
    return $resolved
}

foreach ($required in @($python, $transferScript, $policyHelper, $jetsonHelper, $jetsonEnv)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required helper is missing: $required"
    }
}

. $policyHelper

$targetPolicyPath = Resolve-RepoReference $Policy
$targetFrozenPrefix = (Resolve-Path -LiteralPath $frozenDir).Path.TrimEnd("\") + "\"
if (-not $targetPolicyPath.StartsWith($targetFrozenPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Activation target must be a frozen passage policy under $frozenDir"
}
$targetPolicy = Get-Content -LiteralPath $targetPolicyPath -Raw -Encoding UTF8 | ConvertFrom-Json
$targetPolicySha = (Get-FileHash -LiteralPath $targetPolicyPath -Algorithm SHA256).Hash.ToLowerInvariant()
if (-not [bool]$targetPolicy.created_before_capture) {
    throw "Target policy is not marked created_before_capture=true."
}
if ([string]$targetPolicy.policy_family -eq "anonymous_track_sequence_pilot_v1") {
    $anonymousScript = Join-Path $PSScriptRoot "pilot_activate_anonymous_policy.ps1"
    $anonymousArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $anonymousScript, "-Policy", $targetPolicyPath)
    if ($PlanOnly) { $anonymousArgs += "-PlanOnly" }
    & powershell @anonymousArgs
    exit $LASTEXITCODE
}
if ([string]$targetPolicy.frozen_candidate -ne "V32") {
    throw "Target activation policy must bind frozen_candidate=V32."
}

$activeBefore = Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot
$predecessorSha = ([string]$targetPolicy.predecessor.policy_sha256).ToLowerInvariant()
if (-not $predecessorSha -or $activeBefore.sha256 -ne $predecessorSha) {
    throw "Active prospective policy does not match target predecessor: active=$($activeBefore.sha256) expected=$predecessorSha"
}
[void](Assert-HashReference -Path ([string]$targetPolicy.predecessor.policy_path) -ExpectedSha $predecessorSha -Label "Predecessor policy")
[void](Assert-HashReference -Path ([string]$targetPolicy.predecessor.collection_closure_path) -ExpectedSha ([string]$targetPolicy.predecessor.collection_closure_sha256) -Label "Predecessor closure")
[void](Assert-HashReference -Path ([string]$targetPolicy.candidate.path) -ExpectedSha ([string]$targetPolicy.candidate.sha256) -Label "V32 candidate")
$authorizationPath = Assert-HashReference -Path ([string]$targetPolicy.authorization.path) -ExpectedSha ([string]$targetPolicy.authorization.sha256) -Label "V32 transfer authorization"
$authorization = Get-Content -LiteralPath $authorizationPath -Raw -Encoding UTF8 | ConvertFrom-Json
if ([string]$authorization.decision -ne [string]$targetPolicy.authorization.decision) {
    throw "V32 transfer authorization decision mismatch."
}
if ([bool]$authorization.production_acceptance) {
    throw "Transfer artifact unexpectedly claims installed-camera production acceptance."
}
if ([bool]$authorization.candidate_tuned_after_transfer) {
    throw "V32 was tuned after its frozen transfer evidence."
}

$runtimeEnvelope = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
    "runtime-status"
) -FailureMessage "Runtime boundary read failed"
$runtime = $runtimeEnvelope.runtime
$expectedBinding = $targetPolicy.runtime_contract.expected_binding
foreach ($key in @("mode", "candidate_id", "profile_sha256")) {
    $actual = [string]$runtime.passage.$key
    $expected = [string]$expectedBinding.$key
    if ($actual -ne $expected) {
        throw "Live runtime $key=$actual does not match target $expected"
    }
}
if (-not [bool]$runtime.production_binding.matches) {
    throw "Live runtime does not match deployed production binding."
}

$opportunitySnapshot = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
    "opportunities"
) -FailureMessage "Opportunity boundary read failed"
$collector = $opportunitySnapshot.collector
$boundary = $targetPolicy.opportunity_boundary
if ([bool]$collector.validation_audit_active -or [double]$collector.interval_seconds -ne 0.0) {
    throw "Recorder must be idle with validation audits paused before activation."
}
if ([string]$collector.implementation_sha256 -ne [string]$targetPolicy.collector_contract.implementation_sha256) {
    throw "Live collector implementation does not match target policy."
}
if ([string]$collector.boot_id -ne [string]$boundary.boot_id) {
    throw "Recorder boot id changed after the frozen opportunity boundary."
}
foreach ($key in @(
    "opportunity_count",
    "input_usable_count",
    "input_unavailable_count",
    "input_unknown_count",
    "operational_missed_count",
    "missed_count",
    "reset_count"
)) {
    if ([int64]$collector.$key -ne [int64]$boundary.$key) {
        throw "Opportunity boundary drift in ${key}: live=$($collector.$key) frozen=$($boundary.$key)"
    }
}
if (
    [int64]$opportunitySnapshot.ledger.row_count -ne [int64]$boundary.ledger_row_count -or
    [string]$opportunitySnapshot.ledger.sha256 -ne [string]$boundary.ledger_sha256
) {
    throw "Opportunity ledger changed after the target policy boundary was frozen."
}

$inbox = Invoke-JsonNative -Command "powershell" -Arguments @(
    "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
    "inbox"
) -FailureMessage "Audit inbox read failed"
$latestCompleted = [string](
    $inbox.sessions |
        Where-Object { [bool]$_.completed_for_disposition } |
        Sort-Object session_id |
        Select-Object -Last 1 -ExpandProperty session_id
)
if ($latestCompleted -ne [string]$targetPolicy.prospective_boundary.last_pre_policy_session_id) {
    throw "A completed audit exists outside the target pre-policy boundary: latest=$latestCompleted target=$($targetPolicy.prospective_boundary.last_pre_policy_session_id)"
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) "smartcampus-activate-policy-$PID-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
try {
    $inboxPath = Join-Path $tempRoot "inbox.json"
    $opportunityPath = Join-Path $tempRoot "opportunities.json"
    $inbox | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $inboxPath -Encoding UTF8
    $opportunitySnapshot | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $opportunityPath -Encoding UTF8

    $preservation = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "audit-preservation-plan",
        "--inbox", $inboxPath,
        "--frozen-dir", $frozenDir
    ) -FailureMessage "Preservation boundary check failed"
    if ([int]$preservation.summary.new_session_count -ne 0) {
        throw "There are completed predecessor audits that are not frozen."
    }

    $opportunityCheck = Invoke-JsonNative -Command $python -Arguments @(
        "-m", $harnessModule,
        "audit-opportunity-status",
        "--snapshot", $opportunityPath,
        "--policy", $targetPolicyPath
    ) -FailureMessage "Opportunity boundary verification failed"
    if (-not [bool]$opportunityCheck.valid) {
        throw "Target opportunity boundary is invalid: $(@($opportunityCheck.errors) -join '; ')"
    }
}
finally {
    Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
}

$duration = [double]$targetPolicy.capture_contract.expected_duration_seconds
$interval = [double]$targetPolicy.collection_schedule.audit_interval_seconds
$jitter = [double]$targetPolicy.collection_schedule.audit_jitter_seconds
$requireUsable = [bool]$targetPolicy.collection_schedule.require_passage_input_usable
$localUtcOffsetMinutes = 0
$isoWeekdays = @()
$localTimeWindows = @()
if ($null -ne $targetPolicy.collection_schedule.PSObject.Properties["local_utc_offset_minutes"]) {
    $localUtcOffsetMinutes = [int]$targetPolicy.collection_schedule.local_utc_offset_minutes
}
if ($null -ne $targetPolicy.collection_schedule.PSObject.Properties["iso_weekdays"] -and $null -ne $targetPolicy.collection_schedule.iso_weekdays) {
    $isoWeekdays = @($targetPolicy.collection_schedule.iso_weekdays | ForEach-Object { [int]$_ })
}
if ($null -ne $targetPolicy.collection_schedule.PSObject.Properties["local_time_windows"] -and $null -ne $targetPolicy.collection_schedule.local_time_windows) {
    $localTimeWindows = @($targetPolicy.collection_schedule.local_time_windows | ForEach-Object { [string]$_ })
}
$scopedByLocalClock = ($isoWeekdays.Count -gt 0 -or $localTimeWindows.Count -gt 0)
if ($localUtcOffsetMinutes -lt -720 -or $localUtcOffsetMinutes -gt 840) {
    throw "Target V32 local UTC offset must be between -720 and +840 minutes."
}
if (@($isoWeekdays | Where-Object { $_ -lt 1 -or $_ -gt 7 }).Count -gt 0) {
    throw "Target V32 ISO weekdays must be in 1..7."
}
foreach ($window in $localTimeWindows) {
    if ($window -notmatch '^\d{2}:\d{2}-\d{2}:\d{2}$') {
        throw "Target V32 local-time window is invalid: $window"
    }
}
$savedSize = @($targetPolicy.capture_contract.saved_video_size)
if ($savedSize.Count -ne 2) {
    throw "Target V32 policy must explicitly bind capture_contract.saved_video_size."
}
$outputWidth = [int]$savedSize[0]
$outputHeight = [int]$savedSize[1]
if (
    $duration -le 0 -or
    $interval -le $duration -or
    $jitter -lt 0 -or
    -not $requireUsable -or
    $outputWidth -le 0 -or
    $outputHeight -le 0
) {
    throw "Target V32 schedule is not a valid input-qualified randomized audit policy."
}
$minimumFirstDeadline = [math]::Max($duration + 1.0, $interval - $jitter)
if ($minimumFirstDeadline -lt 300.0) {
    throw "Target policy leaves less than five minutes for activation verification."
}
$activationRemainingFloor = [math]::Max(30.0, $minimumFirstDeadline - 60.0)

$plan = [pscustomobject]@{
    schema_version = 1
    mode = "pilot-passage-policy-activation"
    plan_only = [bool]$PlanOnly
    target_policy = [pscustomobject]@{
        path = $targetPolicyPath
        sha256 = $targetPolicySha
    }
    predecessor = [pscustomobject]@{
        path = [string]$activeBefore.path
        sha256 = [string]$activeBefore.sha256
    }
    clean_boundary = [pscustomobject]@{
        latest_completed_audit = $latestCompleted
        opportunity_count = [int]$collector.opportunity_count
        ledger_row_count = [int]$opportunitySnapshot.ledger.row_count
        collector_sha256 = [string]$collector.implementation_sha256
        runtime_candidate_id = [string]$runtime.passage.candidate_id
        runtime_profile_sha256 = [string]$runtime.passage.profile_sha256
    }
    schedule = [pscustomobject]@{
        duration_seconds = $duration
        interval_seconds = $interval
        jitter_seconds = $jitter
        require_passage_input_usable = $requireUsable
        saved_video_size = @($outputWidth, $outputHeight)
        local_utc_offset_minutes = $localUtcOffsetMinutes
        iso_weekdays = @($isoWeekdays)
        local_time_windows = @($localTimeWindows)
        scoped_by_local_clock = $scopedByLocalClock
        first_possible_deadline_seconds = $minimumFirstDeadline
        activation_remaining_floor_seconds = $activationRemainingFloor
    }
}
if ($PlanOnly) {
    $plan | ConvertTo-Json -Depth 8
    exit 0
}

. $jetsonEnv
Assert-JetsonClientTools

$remoteScript = @'
set -euo pipefail
env_file="$HOME/.config/smartcampus/recorder.env"
schedule="$HOME/.local/state/smartcampus/recorder/validation_audit_schedule.json"
status="$HOME/.local/state/smartcampus/recorder/status.json"
duration=__DURATION__
interval=__INTERVAL__
jitter=__JITTER__
require_usable=1
output_width=__OUTPUT_WIDTH__
output_height=__OUTPUT_HEIGHT__
local_utc_offset_minutes=__LOCAL_UTC_OFFSET_MINUTES__
audit_weekdays='__AUDIT_WEEKDAYS__'
audit_local_windows='__AUDIT_LOCAL_WINDOWS__'
remaining_floor=__REMAINING_FLOOR__
expected_collector_sha=__COLLECTOR_SHA__
backup_env=$(mktemp)
backup_schedule=$(mktemp)
success=0
cleanup() {
  rc=$?
  if [ "$success" -ne 1 ]; then
    echo 'Activation failed; restoring recorder policy and paused schedule' >&2
    cp "$backup_env" "$env_file" || true
    cp "$backup_schedule" "$schedule" || true
    systemctl --user restart smartcampus-recorder.service || true
  fi
  rm -f "$backup_env" "$backup_schedule"
  exit "$rc"
}
trap cleanup EXIT
cp "$env_file" "$backup_env"
cp "$schedule" "$backup_schedule"

python - "$status" <<'PY'
import json, sys
row=json.load(open(sys.argv[1], encoding='utf-8'))
if row.get('validation_audit_active'):
    raise SystemExit('validation audit became active before activation')
if float(row.get('validation_audit_interval_seconds', -1)) != 0.0:
    raise SystemExit('validation audits are not paused before activation')
PY

engine_pid_before=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_before=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
recorder_pid_before=$(systemctl --user show smartcampus-recorder.service -p MainPID --value)
counters_before=$(python - "$schedule" <<'PY'
import json, sys
r=json.load(open(sys.argv[1], encoding='utf-8'))
keys=('boot_id','missed_count','reset_count','opportunity_count','input_usable_count','input_unavailable_count','input_unknown_count','operational_missed_count')
print('|'.join(str(r.get(k,'')) for k in keys))
PY
)

python - "$env_file" "$duration" "$interval" "$jitter" "$require_usable" "$output_width" "$output_height" "$local_utc_offset_minutes" "$audit_weekdays" "$audit_local_windows" <<'PY'
from pathlib import Path
import sys
path=Path(sys.argv[1])
values={
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_DURATION_SECONDS': sys.argv[2],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_INTERVAL_SECONDS': sys.argv[3],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_JITTER_SECONDS': sys.argv[4],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_REQUIRE_PASSAGE_INPUT_USABLE': sys.argv[5],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_OUTPUT_WIDTH': sys.argv[6],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_OUTPUT_HEIGHT': sys.argv[7],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_LOCAL_UTC_OFFSET_MINUTES': sys.argv[8],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_WEEKDAYS': sys.argv[9],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_LOCAL_WINDOWS': sys.argv[10],
}
lines=path.read_text(encoding='utf-8').splitlines()
out=[]
seen=set()
for line in lines:
    key=line.split('=',1)[0] if '=' in line else ''
    if key in values:
        if key not in seen:
            out.append(f'{key}={values[key]}')
            seen.add(key)
    else:
        out.append(line)
for key,value in values.items():
    if key not in seen:
        out.append(f'{key}={value}')
path.write_text('\n'.join(out)+'\n', encoding='utf-8')
PY

systemctl --user restart smartcampus-recorder.service
recorder_pid_after=''
ready=false
for _ in $(seq 1 45); do
  recorder_pid_after=$(systemctl --user show smartcampus-recorder.service -p MainPID --value)
  if [ -n "$recorder_pid_after" ] && [ "$recorder_pid_after" != 0 ] && [ "$recorder_pid_after" != "$recorder_pid_before" ]; then
    ready=$(python - "$status" "$recorder_pid_after" "$expected_collector_sha" "$duration" "$interval" "$jitter" "$output_width" "$output_height" "$remaining_floor" "$local_utc_offset_minutes" "$audit_weekdays" "$audit_local_windows" <<'PY'
import json, sys
try:
    row=json.load(open(sys.argv[1], encoding='utf-8'))
except Exception:
    print('false')
    raise SystemExit
source_age=row.get('source_age_seconds')
next_seconds=row.get('next_validation_audit_seconds')
saved_size=row.get('validation_audit_output_size')
expected_weekdays=[int(value) for value in sys.argv[11].split(',') if value]
expected_windows=[value for value in sys.argv[12].split(',') if value]
ok=(
 int(row.get('pid') or 0)==int(sys.argv[2])
 and str(row.get('implementation_sha256') or '')==sys.argv[3]
 and str(row.get('mode') or '') not in ('','starting','stopped')
 and bool(row.get('health_allowed'))
 and source_age is not None and float(source_age)<=2.0
 and not bool(row.get('validation_audit_active'))
 and float(row.get('validation_audit_duration_seconds',-1))==float(sys.argv[4])
 and float(row.get('validation_audit_interval_seconds',-1))==float(sys.argv[5])
 and float(row.get('validation_audit_jitter_seconds',-1))==float(sys.argv[6])
 and bool(row.get('validation_audit_require_passage_input_usable'))
 and isinstance(saved_size, list) and len(saved_size)==2
 and int(saved_size[0])==int(sys.argv[7]) and int(saved_size[1])==int(sys.argv[8])
 and int(row.get('validation_audit_local_utc_offset_minutes',99999))==int(sys.argv[10])
 and list(row.get('validation_audit_weekdays') or [])==expected_weekdays
 and list(row.get('validation_audit_local_windows') or [])==expected_windows
 and bool(row.get('validation_audit_schedule_persisted'))
 and next_seconds is not None and float(next_seconds)>float(sys.argv[9])
)
print('true' if ok else 'false')
PY
)
    if [ "$ready" = true ]; then break; fi
  fi
  sleep 1
done
if [ "$ready" != true ]; then
  echo 'Recorder did not publish the exact ready V32 audit policy before timeout' >&2
  exit 51
fi

counters_after=$(python - "$schedule" <<'PY'
import json, sys
r=json.load(open(sys.argv[1], encoding='utf-8'))
keys=('boot_id','missed_count','reset_count','opportunity_count','input_usable_count','input_unavailable_count','input_unknown_count','operational_missed_count')
print('|'.join(str(r.get(k,'')) for k in keys))
PY
)
if [ "$counters_after" != "$counters_before" ]; then
  echo "Audit counters changed during activation: $counters_before -> $counters_after" >&2
  exit 52
fi

engine_pid_after=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_after=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
if [ "$engine_pid_after" != "$engine_pid_before" ] || [ "$engine_restarts_after" != "$engine_restarts_before" ]; then
  echo "Passage engine changed during recorder policy activation: pid $engine_pid_before->$engine_pid_after restarts $engine_restarts_before->$engine_restarts_after" >&2
  exit 53
fi

success=1
trap - EXIT
rm -f "$backup_env" "$backup_schedule"
'@
$remoteScript = $remoteScript.Replace("__DURATION__", [string]$duration)
$remoteScript = $remoteScript.Replace("__OUTPUT_WIDTH__", [string]$outputWidth)
$remoteScript = $remoteScript.Replace("__OUTPUT_HEIGHT__", [string]$outputHeight)
$remoteScript = $remoteScript.Replace("__LOCAL_UTC_OFFSET_MINUTES__", [string]$localUtcOffsetMinutes)
$remoteScript = $remoteScript.Replace("__AUDIT_WEEKDAYS__", (@($isoWeekdays) -join ','))
$remoteScript = $remoteScript.Replace("__AUDIT_LOCAL_WINDOWS__", (@($localTimeWindows) -join ','))
$remoteScript = $remoteScript.Replace("__REMAINING_FLOOR__", [string]$activationRemainingFloor)
$remoteScript = $remoteScript.Replace("__INTERVAL__", [string]$interval)
$remoteScript = $remoteScript.Replace("__JITTER__", [string]$jitter)
$remoteScript = $remoteScript.Replace("__COLLECTOR_SHA__", [string]$targetPolicy.collector_contract.implementation_sha256)

$remoteActivated = $false
try {
    Invoke-JetsonSshScript -ScriptText $remoteScript -FailureMessage "Remote recorder policy activation failed"
    $remoteActivated = $true

    $activeAfter = Set-PilotActiveProspectivePolicy -RepoRoot $repoRoot -PolicyPath $targetPolicyPath
    if ([string]$activeAfter.sha256 -ne $targetPolicySha) {
        throw "Active policy pointer did not bind target SHA."
    }

    $livePolicy = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "policy-status", "-Policy", $targetPolicyPath
    ) -FailureMessage "Post-activation live policy check failed"
    if (-not [bool]$livePolicy.conformant) {
        throw "Post-activation live policy mismatch: $(@($livePolicy.mismatches) -join '; ')"
    }

    $runtimeAfterEnvelope = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "runtime-status"
    ) -FailureMessage "Post-activation runtime check failed"
    $runtimeAfter = $runtimeAfterEnvelope.runtime
    foreach ($key in @("mode", "candidate_id", "profile_sha256")) {
        if ([string]$runtimeAfter.passage.$key -ne [string]$expectedBinding.$key) {
            throw "Runtime binding changed during activation ($key)."
        }
    }

    $opportunityAfter = Invoke-JsonNative -Command "powershell" -Arguments @(
        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
        "opportunities"
    ) -FailureMessage "Post-activation opportunity read failed"
    $tempOpportunity = Join-Path ([System.IO.Path]::GetTempPath()) "smartcampus-activate-post-$PID-$([guid]::NewGuid().ToString('N')).json"
    try {
        $opportunityAfter | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $tempOpportunity -Encoding UTF8
        $opportunityPostCheck = Invoke-JsonNative -Command $python -Arguments @(
            "-m", $harnessModule,
            "audit-opportunity-status",
            "--snapshot", $tempOpportunity,
            "--policy", $targetPolicyPath
        ) -FailureMessage "Post-activation opportunity verification failed"
    }
    finally {
        Remove-Item -LiteralPath $tempOpportunity -Force -ErrorAction SilentlyContinue
    }
    if (-not [bool]$opportunityPostCheck.valid) {
        throw "Post-activation opportunity ledger invalid: $(@($opportunityPostCheck.errors) -join '; ')"
    }
    if ([int]$opportunityPostCheck.summary.scheduled_opportunity_count -ne 0) {
        throw "An opportunity occurred before activation verification finished."
    }

    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-policy-activation"
        activated = $true
        target_policy = [pscustomobject]@{
            path = [string]$activeAfter.path
            sha256 = [string]$activeAfter.sha256
        }
        live_policy = $livePolicy
        opportunity_status = $opportunityPostCheck
        runtime = [pscustomobject]@{
            mode = [string]$runtimeAfter.passage.mode
            candidate_id = [string]$runtimeAfter.passage.candidate_id
            profile_sha256 = [string]$runtimeAfter.passage.profile_sha256
            production_binding_matches = [bool]$runtimeAfter.production_binding.matches
        }
    } | ConvertTo-Json -Depth 10
}
catch {
    if ($remoteActivated) {
        Write-Warning "Activation did not complete cleanly. Pausing audits and restoring the predecessor pointer."
        & powershell -NoProfile -ExecutionPolicy Bypass -File $jetsonHelper recorder-audit-policy pause
        [void](Set-PilotActiveProspectivePolicy -RepoRoot $repoRoot -PolicyPath ([string]$activeBefore.path))
    }
    throw
}
