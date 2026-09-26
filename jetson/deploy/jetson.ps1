<#
.SYNOPSIS
One front door for SmartCampus Jetson work from Windows.

.DESCRIPTION
Wraps the lower-level Jetson helpers so day-to-day work can use one command:
`jetson\deploy\jetson.ps1 exec ...`, `script ...`, `sync`, `plan`, or `shell`.
The lower-level helpers remain available for unusual cases, but this script is
the default interface for agents and humans.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson.ps1 exec "python jetson/services/check_readiness.py"

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson.ps1 script .\tmp\probe_jetson.sh

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson.ps1 plan

.EXAMPLE
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("deploy", "alignment", "engine-deploy", "recorder-deploy", "recorder-audit-policy", "recorder-audit-from-policy", "continuity-replay", "check", "doctor", "calibrate", "health", "diagnose", "soak", "profile", "capacity", "verify-restarts", "shell", "plan", "sync", "pull", "exec", "script", "run", "readiness", "pilot-preflight", "help")]
    [string]$Action = "help",

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs = @()
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")

function Invoke-Helper {
    param(
        [string]$Name,
        [string[]]$ForwardArgs = @()
    )
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot $Name) @ForwardArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Invoke-HelperDirect {
    param(
        [string]$Name,
        [hashtable]$Parameters
    )
    & (Join-Path $PSScriptRoot $Name) @Parameters
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Invoke-TimedStep {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name,
        [Parameter(Mandatory = $true)]
        [scriptblock]$Operation
    )
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    $succeeded = $false
    try {
        & $Operation
        $succeeded = $true
    }
    finally {
        $timer.Stop()
        $result = if ($succeeded) { "ok" } else { "failed" }
        Write-Host ("{0}: {1} in {2:N1}s" -f $Name, $result, $timer.Elapsed.TotalSeconds)
    }
}

function Quote-BashArgument {
    param([string]$Value)
    return "'" + $Value.Replace("'", "'\''") + "'"
}

function Invoke-CurrentRemotePython {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Script,
        [string[]]$Arguments = @()
    )
    $normalizedScript = $Script.Replace("\", "/").TrimStart("./")
    $localScript = Join-Path $repoRoot $normalizedScript.Replace("/", "\")
    if (-not (Test-Path -LiteralPath $localScript -PathType Leaf)) {
        throw "Current diagnostic script does not exist: $normalizedScript"
    }
    $source = Get-Content -LiteralPath $localScript -Raw -Encoding UTF8
    $delimiter = "__SMARTCAMPUS_CURRENT_PYTHON__"
    if ($source -match "(?m)^$([regex]::Escape($delimiter))$") {
        throw "Diagnostic source unexpectedly contains the transport delimiter: $normalizedScript"
    }
    $bootstrap = @'
import sys
script = sys.argv[1]
sys.argv = sys.argv[1:]
source = sys.stdin.read()
namespace = {"__name__": "__main__", "__file__": script, "__package__": None}
exec(compile(source, script, "exec"), namespace)
'@
    $quoted = @((Quote-BashArgument $normalizedScript))
    $quoted += @($Arguments | ForEach-Object { Quote-BashArgument $_ })
    $command = "python -c $(Quote-BashArgument $bootstrap) $($quoted -join ' ') <<'$delimiter'`n$source`n$delimiter"
    Invoke-HelperDirect "jetson_exec.ps1" @{
        Command = $command
    }
}

function Get-LocalCommit {
    $value = ((& git -C $repoRoot rev-parse HEAD) | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $value) {
        throw "Could not resolve the local Git commit."
    }
    return $value.ToLowerInvariant()
}

function Invoke-DeploymentAlignment {
    param([switch]$RequirePublishedMain)
    $head = Get-LocalCommit
    if ($RequirePublishedMain) {
        $origin = ((& git -C $repoRoot rev-parse origin/main) | Out-String).Trim().ToLowerInvariant()
        if ($LASTEXITCODE -ne 0 -or -not $origin) {
            throw "Could not resolve origin/main for deployment alignment."
        }
        if ($head -ne $origin) {
            throw "Local HEAD $head is not aligned with origin/main $origin. Push the intended production commit first."
        }
    }
    Invoke-CurrentRemotePython "jetson/services/check_deployment_alignment.py" @(
        "--expected-commit", $head,
        "--summary"
    )
}

function Show-Help {
    Write-Host "SmartCampus Jetson helper"
    Write-Host ""
    Write-Host "Everyday commands:"
    Write-Host "  .\dev.ps1 jetson deploy       Sync, verify hardware, and reload the full service stack"
    Write-Host "  .\dev.ps1 jetson alignment    Verify the deployed payload matches the current pushed commit"
    Write-Host "  .\dev.ps1 jetson engine-deploy <paths...>    Sync engine-owned Python only and restart only the engine"
    Write-Host "  .\dev.ps1 jetson recorder-deploy <paths...>  Sync recorder Python only and restart only the recorder"
    Write-Host "  .\dev.ps1 jetson recorder-audit-policy <seconds|pause|drain-pause>  Change audit duration or pause independent audits"
    Write-Host "  .\dev.ps1 jetson recorder-audit-from-policy <policy.json>  Activate the exact frozen audit schedule/scope"
    Write-Host "  .\dev.ps1 jetson continuity-replay ...   Replay retained clips through current continuity logic"
    Write-Host "  .\dev.ps1 jetson check        Full runtime/camera check; briefly restarts the engine"
    Write-Host "  .\dev.ps1 jetson doctor       Quick, read-only SSH and checkout setup check"
    Write-Host "  .\dev.ps1 jetson pilot-preflight [--ordinary-window-seconds N]  Verify frozen Passage + recorder evidence readiness"
    Write-Host "  .\dev.ps1 jetson health       Read-only live production health summary"
    Write-Host "  .\dev.ps1 jetson diagnose     Capture a deep read-only resource/stack snapshot"
    Write-Host "  .\dev.ps1 jetson soak ...     Qualify live throughput, resources, and service stability"
    Write-Host "  .\dev.ps1 jetson profile      Run canonical recorded workloads with regression gates (args optional)"
    Write-Host "  .\dev.ps1 jetson capacity ... Run synthetic pipeline capacity checks"
    Write-Host "  .\dev.ps1 jetson verify-restarts  Verify engine/UI restart isolation"
    Write-Host "  .\dev.ps1 jetson calibrate    Run the guided physical face-lighting sweep"
    Write-Host ""
    Write-Host "Advanced commands: plan, sync, pull, shell, exec, script, and readiness"
    Write-Host "  .\dev.ps1 jetson plan <paths...>  Preview a non-destructive selective sync"
    Write-Host "  .\dev.ps1 jetson sync <paths...>  Sync only those tracked paths; explicit switches still pass through"
    Write-Host "  .\dev.ps1 jetson pull <remote-repo-path> [local-repo-path]  Pull one evidence file/directory without touching services"
    Write-Host "Run plan before intentionally syncing large model assets."
    Write-Host "  connection settings live in ignored .codex\jetson.env; see jetson\env.example."
}

function Get-CheckScript {
    return @'
set -eu
service=smartcampus-engine.service
was_active=0
restart_before=$(systemctl --user show "$service" -p NRestarts --value 2>/dev/null || echo 0)
if systemctl --user is-active --quiet "$service" 2>/dev/null; then
  was_active=1
  echo "Temporarily stopping $service so camera diagnostics can own the devices"
  systemctl --user stop "$service"
fi
restore_service() {
  if [ "$was_active" = 1 ]; then
    echo "Restarting $service"
    systemctl --user start "$service"
  fi
}
trap restore_service EXIT
python jetson/services/check_bringup.py --concise
trap - EXIT
restore_service
if [ "$was_active" = 1 ]; then
  python jetson/services/check_production_runtime.py --wait-seconds 120 --summary
  restart_after=$(systemctl --user show "$service" -p NRestarts --value 2>/dev/null || echo 0)
  if [[ "$restart_before" =~ ^[0-9]+$ && "$restart_after" =~ ^[0-9]+$ ]] && (( restart_after > restart_before )); then
    echo "Engine auto-restarted during hardware verification ($restart_before -> $restart_after)" >&2
    exit 1
  fi
fi
'@
}

function Invoke-Check {
    $remote = Get-CheckScript
    Invoke-HelperDirect "jetson_exec.ps1" @{
        Command = $remote
    }
}

function Invoke-Doctor {
    . $PSScriptRoot\jetson_env.ps1
    Assert-JetsonClientTools
    Write-Host "SmartCampus Jetson doctor"
    Write-Host ("Target      : {0}@{1}" -f $JetsonDefaults.User, $JetsonDefaults.HostName)
    Write-Host ("Routes      : {0}" -f ($JetsonDefaults.HostCandidates -join " -> "))
    Write-Host ("SSH key     : {0}" -f $JetsonDefaults.KeyPath)
    Write-Host ("Remote repo : {0}" -f $JetsonDefaults.RemotePath)

    $remote = @"
set -eu
printf 'SSH         : OK - '
hostname
if [ ! -d '$($JetsonDefaults.RemotePath)' ]; then
  echo 'Remote repo : MISSING - $($JetsonDefaults.RemotePath)' >&2
  exit 20
fi
echo 'Remote repo : OK'
if [ ! -x '$($JetsonDefaults.RemotePath)/.venv/bin/python' ]; then
  echo 'Remote venv : MISSING - $($JetsonDefaults.RemotePath)/.venv' >&2
  exit 21
fi
printf 'Remote venv : OK - '
'$($JetsonDefaults.RemotePath)/.venv/bin/python' --version
cd '$($JetsonDefaults.RemotePath)'
if [ ! -d '$($JetsonDefaults.RemotePath)/pipeline/src' ]; then
  echo 'Package     : MISSING - $($JetsonDefaults.RemotePath)/pipeline/src' >&2
  exit 22
fi
export PYTHONPATH='$($JetsonDefaults.RemotePath)/pipeline/src:$($JetsonDefaults.RemotePath)'
.venv/bin/python -c "import smartcampus; print('Package     : OK - ' + smartcampus.__file__)"
"@
    # Reuse the script transport so Windows CRLF and PowerShell's native-pipe
    # encoding never leak into the Bash input stream.
    & (Join-Path $PSScriptRoot "jetson_exec.ps1") -Command $remote -NoCd -NoVenv
    if ($LASTEXITCODE -ne 0) {
        throw "Jetson doctor failed. Check .codex\jetson.env, network reachability, SSH authorization, and the remote checkout."
    }
    Write-Host "Jetson connection and checkout are ready."
}

switch ($Action) {
    "deploy" {
        $phaseCount = 8
        $localCommit = Get-LocalCommit
        Write-Host "[1/$phaseCount] Checking the Jetson connection"
        Invoke-TimedStep "Jetson connection" { Invoke-Doctor }
        Write-Host "[2/$phaseCount] Syncing the safe default code payload"
        # Model weights are device-local and protected by the sync script. Keep
        # the normal deploy small; pass -WithModels explicitly when a new
        # Jetson needs the large checkpoint payload.
        Invoke-TimedStep "Source sync" { Invoke-Helper "jetson_sync.ps1" (@("-RecordDeploymentManifest") + $ForwardArgs) }
        $remoteDeploy = @"
service=smartcampus-engine.service
echo 'Holding the GPU-heavy engine stopped across preparation and hardware verification'
systemctl --user stop "`$service" >/dev/null 2>&1 || true
restore_engine() {
  if ! systemctl --user is-active --quiet "`$service" 2>/dev/null; then
    echo "Restoring `$service after interrupted deployment"
    systemctl --user start "`$service" || true
  fi
}
trap restore_engine EXIT
echo '[3/$phaseCount] Refreshing qualified project metadata'
.venv/bin/python -m pip uninstall --disable-pip-version-check --quiet --yes smartcampus-doorway >/dev/null 2>&1 || true
.venv/bin/python -m pip install --disable-pip-version-check --quiet --only-binary=:all: convex==0.7.0
.venv/bin/python -m pip install --disable-pip-version-check --quiet --no-build-isolation --no-deps --editable .
echo '[4/$phaseCount] Preparing device-local runtime artifacts from config.json'
# Prepare the canonical detector, top-down pose, and face runtime artifacts.
# The outer deploy owns the engine stop/start, so prepare_models does not bounce
# the service between CUDA-heavy deployment phases.
bash jetson/deploy/prepare_models.sh
echo '[5/$phaseCount] Refreshing systemd service launchers'
bash jetson/deploy/install_services.sh --engine-only --defer-restarts
# Telemetry is CPU-only and should be current before the production engine is
# restarted. Recorder/remote/terminal wait until the engine is proven healthy.
systemctl --user restart smartcampus-telemetry.service
echo '[6/$phaseCount] Verifying runtime contract, acceleration, and attached cameras'
python jetson/services/check_bringup.py --concise
restart_before=`$(systemctl --user show "`$service" -p NRestarts --value 2>/dev/null || echo 0)
echo '[7/$phaseCount] Starting and verifying the final production service set'
systemctl --user start "`$service"
systemctl --user restart smartcampus-recorder.service smartcampus-remote.service smartcampus-terminal.service
systemctl --user is-active --quiet smartcampus-telemetry.service
systemctl --user is-active --quiet smartcampus-engine.service
systemctl --user is-active --quiet smartcampus-recorder.service
systemctl --user is-active --quiet smartcampus-terminal.service
systemctl --user is-active --quiet smartcampus-remote.service
python jetson/services/check_production_runtime.py --wait-seconds 120 --summary
restart_after=`$(systemctl --user show "`$service" -p NRestarts --value 2>/dev/null || echo 0)
if [[ "`$restart_before" =~ ^[0-9]+$ && "`$restart_after" =~ ^[0-9]+$ ]] && (( restart_after > restart_before )); then
  echo "Engine auto-restarted after deployment start (`$restart_before -> `$restart_after)" >&2
  exit 1
fi
echo '[8/$phaseCount] Verifying exact deployed source payload'
python jetson/services/check_deployment_alignment.py --expected-commit $localCommit --summary
trap - EXIT
"@
        Invoke-TimedStep "Remote deployment" {
            Invoke-HelperDirect "jetson_exec.ps1" @{
                Command = $remoteDeploy
            }
        }
        Write-Host "Jetson deploy passed."
    }
    "alignment" {
        if ($ForwardArgs.Count -gt 0) {
            throw "Usage: .\dev.ps1 jetson alignment"
        }
        Invoke-DeploymentAlignment -RequirePublishedMain
    }
    "engine-deploy" {
        if (-not $ForwardArgs -or $ForwardArgs.Count -eq 0) {
            throw "Usage: .\dev.ps1 jetson engine-deploy config.json pipeline/src/smartcampus/runtime/engine.py [other engine-owned paths]"
        }
        $allowedEngineFiles = @(
            "config.json",
            "pipeline/src/smartcampus/config.py",
            "pipeline/src/smartcampus/continuity.py",
            "pipeline/src/smartcampus/passage/track_sequence.py",
            "pipeline/src/smartcampus/passage/settlement.py",
            "pipeline/src/smartcampus/passage/pilot_runtime.py",
            "pipeline/src/smartcampus/passage/passage_current.pt",
            "pipeline/src/smartcampus/pipeline_contract.py",
            "pipeline/src/smartcampus/types.py",
            "pipeline/src/smartcampus/runtime/attendance.py",
            "pipeline/src/smartcampus/runtime/doorway.py",
            "pipeline/src/smartcampus/runtime/engine.py",
            "pipeline/src/smartcampus/runtime/inference_batch.py",
            "pipeline/src/smartcampus/runtime/preview_publish.py",
            "pipeline/src/smartcampus/runtime/passage_publish.py",
            "pipeline/src/smartcampus/runtime/run.py",
            "pipeline/src/smartcampus/runtime/recording_publish.py",
            "pipeline/src/smartcampus/runtime/recognition.py",
            "pipeline/src/smartcampus/runtime/scheduler.py",
            "pipeline/src/smartcampus/runtime/appearance_identity.py",
            "pipeline/src/smartcampus/cameras/adaptive_exposure.py",
            "pipeline/src/smartcampus/person/topdown_pose.py",
            "pipeline/src/smartcampus/person/ultralytics_tracker.py",
            "pipeline/src/smartcampus/person/ultralytics_batched.py",
            "pipeline/src/smartcampus/person/yolo_pose_frame.py",
            "pipeline/src/smartcampus/tensorrt_graph.py",
            "pipeline/src/smartcampus/runtime/backends.py",
            "pipeline/src/smartcampus/face/adaface_embedder.py",
            "jetson/services/check_production_runtime.py"
        )
        $requested = @(
            $ForwardArgs |
                ForEach-Object { ([string]$_).Replace("\", "/").TrimStart("./") } |
                Where-Object { $_ } |
                Select-Object -Unique
        )
        $unexpected = @($requested | Where-Object { $_ -notin $allowedEngineFiles })
        if ($unexpected.Count) {
            throw "Engine deploy accepts only engine-owned runtime files. Refusing: $($unexpected -join ', ')"
        }

        Write-Host "[1/4] Selectively syncing engine-owned source"
        Invoke-TimedStep "Engine source sync" {
            Invoke-HelperDirect "jetson_sync.ps1" @{
                Only = $requested
                IncludeUntracked = $true
            }
        }

        $pythonPaths = @($requested | Where-Object { $_.EndsWith(".py") })
        $quotedCompilePaths = @($pythonPaths | ForEach-Object { Quote-BashArgument $_ }) -join " "
        $remoteCompileCommand = if ($pythonPaths.Count -gt 0) {
            ".venv/bin/python -m py_compile $quotedCompilePaths"
        }
        else {
            "echo 'No Python source selected; compile check skipped'"
        }
        $remoteHashChecks = @(
            $requested | ForEach-Object {
                $relative = $_
                $localPath = Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..\..")) $relative
                if (-not (Test-Path -LiteralPath $localPath -PathType Leaf)) {
                    throw "Engine deploy source disappeared before verification: $relative"
                }
                $sha256 = (Get-FileHash -LiteralPath $localPath -Algorithm SHA256).Hash.ToLowerInvariant()
                "echo $sha256  $(Quote-BashArgument $relative) | sha256sum -c -"
            }
        ) -join "`n"
        $remoteDeploy = @'
set -euo pipefail
schedule="$HOME/.local/state/smartcampus/recorder/validation_audit_schedule.json"

echo '[2/4] Checking source and recorder boundary'
__SOURCE_HASH_CHECKS__
__COMPILE_COMMAND__
.venv/bin/python - <<'PY'
from smartcampus.runtime.recorder_status import read_recorder_status

status = read_recorder_status(max_age_seconds=15.0)
if not status:
    raise SystemExit('Recorder status is unavailable or stale')
audit = status.get('validation_audit') or {}
active = bool(audit.get('active', status.get('validation_audit_active', False)))
if active:
    raise SystemExit('Refusing engine deploy while a validation audit is active')
PY

recorder_pid_before=$(systemctl --user show smartcampus-recorder.service -p MainPID --value)
recorder_restarts_before=$(systemctl --user show smartcampus-recorder.service -p NRestarts --value)
if [ ! -f "$schedule" ]; then
  echo "Missing persisted audit schedule: $schedule" >&2
  exit 41
fi
schedule_sha_before=$(sha256sum "$schedule" | awk '{print $1}')

echo '[3/4] Restarting only smartcampus-engine.service'
systemctl --user restart smartcampus-engine.service
python jetson/services/check_production_runtime.py --wait-seconds 120 --summary

echo '[4/4] Verifying engine feature ownership and recorder isolation'
.venv/bin/python - <<'PY'
from smartcampus.config import load_production_config
from smartcampus.runtime.preview_ipc import read_status

status = read_status(max_age_seconds=5.0)
if not status:
    raise SystemExit('Engine status is unavailable or stale after restart')
config = load_production_config('config.json')
passage = status.get('passage') or {}
if config.passage.enabled:
    if config.passage.mode not in {'pilot', 'active_residual'}:
        raise SystemExit(f'Unsupported configured Passage mode: {config.passage.mode!r}')
    if not bool(passage.get('enabled')) or passage.get('mode') != config.passage.mode:
        raise SystemExit('Live engine Passage mode does not match tracked config')
    if not config.passage.model_path:
        raise SystemExit('Enabled Passage has no configured model path')
    import hashlib
    from pathlib import Path
    model_hash = hashlib.sha256(Path(config.passage.model_path).read_bytes()).hexdigest()
    if passage.get('model_sha256') != model_hash:
        raise SystemExit('Live Passage model hash does not match configured model')
    if config.passage.mode == 'active_residual':
        if passage.get('parent_model_sha256') != model_hash:
            raise SystemExit('Live Passage parent hash does not match configured parent model')
        if not config.passage.proposer_model_path or not config.passage.scorer_path:
            raise SystemExit('Active-residual Passage is missing proposer/scorer config')
        proposer_hash = hashlib.sha256(Path(config.passage.proposer_model_path).read_bytes()).hexdigest()
        scorer_hash = hashlib.sha256(Path(config.passage.scorer_path).read_bytes()).hexdigest()
        if passage.get('rolling_proposer_model_sha256') != proposer_hash:
            raise SystemExit('Live Passage proposer hash does not match configured proposer model')
        if passage.get('pair_scorer_sha256') != scorer_hash:
            raise SystemExit('Live Passage scorer hash does not match configured scorer')
    print(
        f'passage={config.passage.mode} '
        f'candidate={passage.get("candidate_id")} model_sha256={model_hash}'
    )
elif bool(passage.get('enabled')):
    raise SystemExit('Live engine unexpectedly reports Passage enabled while config disables it')
else:
    print('passage=False')
PY

recorder_pid_after=$(systemctl --user show smartcampus-recorder.service -p MainPID --value)
recorder_restarts_after=$(systemctl --user show smartcampus-recorder.service -p NRestarts --value)
schedule_sha_after=$(sha256sum "$schedule" | awk '{print $1}')
if [ "$recorder_pid_after" != "$recorder_pid_before" ] || [ "$recorder_restarts_after" != "$recorder_restarts_before" ]; then
  echo "Recorder changed during engine-only deploy: pid $recorder_pid_before -> $recorder_pid_after; restarts $recorder_restarts_before -> $recorder_restarts_after" >&2
  exit 42
fi
if [ "$schedule_sha_after" != "$schedule_sha_before" ]; then
  echo 'Persisted validation-audit schedule changed across engine restart' >&2
  exit 43
fi
echo "recorder_pid=$recorder_pid_after recorder_restarts=$recorder_restarts_after schedule_sha256=$schedule_sha_after"
'@
        $remoteDeploy = $remoteDeploy.Replace("__COMPILE_COMMAND__", $remoteCompileCommand)
        $remoteDeploy = $remoteDeploy.Replace("__SOURCE_HASH_CHECKS__", $remoteHashChecks)
        Invoke-TimedStep "Engine restart" {
            Invoke-HelperDirect "jetson_exec.ps1" @{ Command = $remoteDeploy }
        }
        Write-Host "Jetson engine deploy passed."
    }
    "recorder-deploy" {
        if (-not $ForwardArgs -or $ForwardArgs.Count -eq 0) {
            throw "Usage: .\dev.ps1 jetson recorder-deploy pipeline/src/smartcampus/runtime/automatic_recording.py [other recorder runtime .py paths]"
        }
        $allowedRecorderFiles = @(
            "pipeline/src/smartcampus/runtime/automatic_recording.py",
            "pipeline/src/smartcampus/runtime/recording_sessions.py",
            "pipeline/src/smartcampus/runtime/recording_ipc.py",
            "pipeline/src/smartcampus/runtime/recording_timing.py",
            "pipeline/src/smartcampus/runtime/recorder_status.py"
        )
        $requested = @(
            $ForwardArgs |
                ForEach-Object { ([string]$_).Replace("\", "/").TrimStart("./") } |
                Where-Object { $_ } |
                Select-Object -Unique
        )
        $unexpected = @($requested | Where-Object { $_ -notin $allowedRecorderFiles })
        if ($unexpected.Count) {
            throw "Recorder deploy accepts only recorder-owned runtime files. Refusing: $($unexpected -join ', ')"
        }

        Write-Host "[1/3] Selectively syncing recorder-owned source"
        Invoke-TimedStep "Recorder source sync" {
            Invoke-HelperDirect "jetson_sync.ps1" @{ Only = $requested }
        }

        $quotedCompilePaths = @($requested | ForEach-Object { Quote-BashArgument $_ }) -join " "
        $remoteDeploy = @'
set -euo pipefail
schedule="$HOME/.local/state/smartcampus/recorder/validation_audit_schedule.json"
echo '[2/3] Checking recorder source and preserving runtime invariants'
.venv/bin/python -m py_compile __COMPILE_PATHS__
engine_pid_before=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_before=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
recorder_restarts_before=$(systemctl --user show smartcampus-recorder.service -p NRestarts --value)
if [ ! -f "$schedule" ]; then
  echo "Missing persisted audit schedule: $schedule" >&2
  exit 31
fi
schedule_sha_before=$(sha256sum "$schedule" | awk '{print $1}')
schedule_json_before=$(cat "$schedule")

echo '[3/3] Restarting only smartcampus-recorder.service'
systemctl --user restart smartcampus-recorder.service
recorder_pid_after=$(systemctl --user show smartcampus-recorder.service -p MainPID --value)
for _ in $(seq 1 30); do
  if systemctl --user is-active --quiet smartcampus-recorder.service; then
    ready=$(python - "$recorder_pid_after" <<'PY'
import json
import sys
from pathlib import Path
p = Path.home() / '.local/state/smartcampus/recorder/status.json'
try:
    row = json.loads(p.read_text())
except Exception:
    print('false')
else:
    current_pid = int(row.get('pid') or 0)
    mode = str(row.get('mode') or '')
    health_allowed = bool(row.get('health_allowed'))
    source_age = row.get('source_age_seconds')
    source_ready = source_age is not None and float(source_age) <= 2.0
    ok = (
        current_pid == int(sys.argv[1])
        and mode not in ('', 'starting', 'stopped')
        and health_allowed
        and source_ready
    )
    print('true' if ok else 'false')
PY
)
    if [ "$ready" = true ]; then break; fi
  fi
  sleep 1
done
systemctl --user is-active --quiet smartcampus-recorder.service
if [ "${ready:-false}" != true ]; then
  echo "Recorder did not publish ready state for pid $recorder_pid_after within 30 seconds" >&2
  exit 34
fi
engine_pid_after=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_after=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
recorder_restarts_after=$(systemctl --user show smartcampus-recorder.service -p NRestarts --value)
schedule_sha_after=$(sha256sum "$schedule" | awk '{print $1}')
schedule_json_after=$(cat "$schedule")
if [ "$engine_pid_after" != "$engine_pid_before" ] || [ "$engine_restarts_after" != "$engine_restarts_before" ]; then
  echo "Engine changed during recorder-only deploy: pid $engine_pid_before -> $engine_pid_after; restarts $engine_restarts_before -> $engine_restarts_after" >&2
  exit 32
fi
if [ "$schedule_sha_after" != "$schedule_sha_before" ]; then
  echo 'Persisted validation-audit schedule changed across recorder restart' >&2
  echo "before=$schedule_json_before" >&2
  echo "after=$schedule_json_after" >&2
  exit 33
fi
echo "engine_pid=$engine_pid_after engine_restarts=$engine_restarts_after recorder_pid=$recorder_pid_after recorder_restarts=$recorder_restarts_before->$recorder_restarts_after schedule_sha256=$schedule_sha_after"
'@
        $remoteDeploy = $remoteDeploy.Replace("__COMPILE_PATHS__", $quotedCompilePaths)
        Invoke-TimedStep "Recorder restart" {
            Invoke-HelperDirect "jetson_exec.ps1" @{ Command = $remoteDeploy }
        }
        Write-Host "Recorder-only deploy passed."
    }
    "recorder-audit-from-policy" {
        if ($ForwardArgs.Count -ne 1) {
            throw "Usage: .\dev.ps1 jetson recorder-audit-from-policy <policy.json>"
        }
        $rawPolicyPath = [string]$ForwardArgs[0]
        $policyPath = if ([System.IO.Path]::IsPathRooted($rawPolicyPath)) {
            [System.IO.Path]::GetFullPath($rawPolicyPath)
        }
        else {
            [System.IO.Path]::GetFullPath((Join-Path $repoRoot $rawPolicyPath))
        }
        if (-not (Test-Path -LiteralPath $policyPath -PathType Leaf)) {
            throw "Frozen recorder policy does not exist: $policyPath"
        }
        $policy = Get-Content -LiteralPath $policyPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $schedule = $policy.collection_schedule
        $capture = $policy.capture_contract
        $collector = $policy.collector_contract
        $duration = [double]$capture.expected_duration_seconds
        $interval = [double]$schedule.audit_interval_seconds
        $jitter = [double]$schedule.audit_jitter_seconds
        $minimumRecoveryGap = if ($null -eq $schedule.minimum_recovery_gap_seconds) {
            0.0
        }
        else {
            [double]$schedule.minimum_recovery_gap_seconds
        }
        $requireUsable = [bool]$schedule.require_passage_input_usable
        $savedSize = @($capture.saved_video_size)
        if ($savedSize.Count -ne 2) {
            throw "Frozen recorder policy must bind capture_contract.saved_video_size=[width,height]."
        }
        $outputWidth = [int]$savedSize[0]
        $outputHeight = [int]$savedSize[1]
        $localUtcOffsetMinutes = if ($null -eq $schedule.local_utc_offset_minutes) {
            0
        }
        else {
            [int]$schedule.local_utc_offset_minutes
        }
        $isoWeekdays = @($schedule.iso_weekdays | ForEach-Object { [int]$_ })
        $localTimeWindows = @($schedule.local_time_windows | ForEach-Object { [string]$_ })
        $collectorSha = ([string]$collector.implementation_sha256).ToLowerInvariant()
        if (
            $duration -le 0 -or $interval -le $duration -or $jitter -lt 0 -or
            $minimumRecoveryGap -lt 0 -or ($interval - $duration) -lt $minimumRecoveryGap -or
            -not $requireUsable -or $outputWidth -le 0 -or $outputHeight -le 0 -or
            $collectorSha -notmatch '^[0-9a-f]{64}$'
        ) {
            throw "Frozen recorder policy has an invalid audit schedule or collector binding."
        }
        if ($localUtcOffsetMinutes -lt -720 -or $localUtcOffsetMinutes -gt 840) {
            throw "Frozen recorder policy has an invalid local UTC offset."
        }
        if (@($isoWeekdays | Where-Object { $_ -lt 1 -or $_ -gt 7 }).Count) {
            throw "Frozen recorder policy has an invalid ISO weekday."
        }
        foreach ($window in $localTimeWindows) {
            if ($window -notmatch '^\d{2}:\d{2}-\d{2}:\d{2}$') {
                throw "Frozen recorder policy has an invalid local-time window: $window"
            }
        }

        $remotePolicy = @'
set -euo pipefail
env_file="$HOME/.config/smartcampus/recorder.env"
schedule="$HOME/.local/state/smartcampus/recorder/validation_audit_schedule.json"
status="$HOME/.local/state/smartcampus/recorder/status.json"
duration=__DURATION__
interval=__INTERVAL__
jitter=__JITTER__
output_width=__OUTPUT_WIDTH__
output_height=__OUTPUT_HEIGHT__
local_utc_offset_minutes=__LOCAL_UTC_OFFSET_MINUTES__
audit_weekdays='__AUDIT_WEEKDAYS__'
audit_local_windows='__AUDIT_LOCAL_WINDOWS__'
expected_collector_sha=__COLLECTOR_SHA__
collector_source="pipeline/src/smartcampus/runtime/automatic_recording.py"
backup_env=$(mktemp)
backup_schedule=$(mktemp)
success=0
cleanup() {
  rc=$?
  if [ "$success" -ne 1 ]; then
    echo 'Frozen audit-policy activation failed; restoring paused recorder policy' >&2
    cp "$backup_env" "$env_file" || true
    cp "$backup_schedule" "$schedule" || true
    systemctl --user restart smartcampus-recorder.service || true
  fi
  rm -f "$backup_env" "$backup_schedule"
  exit "$rc"
}
if [ ! -f "$env_file" ] || [ ! -f "$schedule" ] || [ ! -f "$status" ]; then
  echo 'Recorder policy state is incomplete' >&2
  exit 61
fi
cp "$env_file" "$backup_env"
cp "$schedule" "$backup_schedule"
trap cleanup EXIT

python - "$status" "$expected_collector_sha" <<'PY'
import json, sys
row=json.load(open(sys.argv[1], encoding='utf-8'))
if bool(row.get('validation_audit_active')):
    raise SystemExit('validation audit is active before policy activation')
if float(row.get('validation_audit_interval_seconds', -1)) != 0.0:
    raise SystemExit('validation audits are not durably paused before policy activation')
if str(row.get('implementation_sha256') or '') != sys.argv[2]:
    raise SystemExit('live recorder implementation SHA does not match frozen policy')
if not bool(row.get('validation_audit_schedule_persisted')):
    raise SystemExit('validation audit schedule is not persisted before activation')
PY
source_sha=$(sha256sum "$collector_source" | awk '{print $1}')
if [ "$source_sha" != "$expected_collector_sha" ]; then
  echo "On-disk recorder source SHA $source_sha != frozen collector SHA $expected_collector_sha" >&2
  exit 65
fi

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

python - "$env_file" "$duration" "$interval" "$jitter" "$output_width" "$output_height" "$local_utc_offset_minutes" "$audit_weekdays" "$audit_local_windows" <<'PY'
from pathlib import Path
import sys
path=Path(sys.argv[1])
values={
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_DURATION_SECONDS': sys.argv[2],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_INTERVAL_SECONDS': sys.argv[3],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_JITTER_SECONDS': sys.argv[4],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_REQUIRE_PASSAGE_INPUT_USABLE': '1',
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_OUTPUT_WIDTH': sys.argv[5],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_OUTPUT_HEIGHT': sys.argv[6],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_LOCAL_UTC_OFFSET_MINUTES': sys.argv[7],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_WEEKDAYS': sys.argv[8],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_LOCAL_WINDOWS': sys.argv[9],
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
    ready=$(python - "$status" "$recorder_pid_after" "$expected_collector_sha" "$duration" "$interval" "$jitter" "$output_width" "$output_height" "$local_utc_offset_minutes" "$audit_weekdays" "$audit_local_windows" <<'PY'
import json, sys
try:
    row=json.load(open(sys.argv[1], encoding='utf-8'))
except Exception:
    print('false')
    raise SystemExit
expected_weekdays=[int(value) for value in sys.argv[10].split(',') if value]
expected_windows=[value for value in sys.argv[11].split(',') if value]
saved_size=row.get('validation_audit_output_size')
next_seconds=row.get('next_validation_audit_seconds')
source_age=row.get('source_age_seconds')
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
 and int(row.get('validation_audit_local_utc_offset_minutes',99999))==int(sys.argv[9])
 and list(row.get('validation_audit_weekdays') or [])==expected_weekdays
 and list(row.get('validation_audit_local_windows') or [])==expected_windows
 and bool(row.get('validation_audit_schedule_persisted'))
 and next_seconds is not None and float(next_seconds)>30.0
)
print('true' if ok else 'false')
PY
)
    if [ "$ready" = true ]; then break; fi
  fi
  sleep 1
done
if [ "$ready" != true ]; then
  echo 'Recorder did not publish the exact frozen audit policy before timeout' >&2
  python - "$status" "$recorder_pid_after" "$expected_collector_sha" "$duration" "$interval" "$jitter" "$output_width" "$output_height" "$local_utc_offset_minutes" "$audit_weekdays" "$audit_local_windows" <<'PY' >&2
import json, sys
row=json.load(open(sys.argv[1], encoding='utf-8'))
expected_weekdays=[int(value) for value in sys.argv[10].split(',') if value]
expected_windows=[value for value in sys.argv[11].split(',') if value]
checks={
 'pid': int(row.get('pid') or 0)==int(sys.argv[2]),
 'implementation_sha256': str(row.get('implementation_sha256') or '')==sys.argv[3],
 'mode_ready': str(row.get('mode') or '') not in ('','starting','stopped'),
 'health_allowed': bool(row.get('health_allowed')),
 'source_fresh': row.get('source_age_seconds') is not None and float(row.get('source_age_seconds'))<=2.0,
 'audit_idle': not bool(row.get('validation_audit_active')),
 'duration_seconds': float(row.get('validation_audit_duration_seconds',-1))==float(sys.argv[4]),
 'interval_seconds': float(row.get('validation_audit_interval_seconds',-1))==float(sys.argv[5]),
 'jitter_seconds': float(row.get('validation_audit_jitter_seconds',-1))==float(sys.argv[6]),
 'require_passage_input_usable': bool(row.get('validation_audit_require_passage_input_usable')),
 'output_size': row.get('validation_audit_output_size')==[int(sys.argv[7]),int(sys.argv[8])],
 'local_utc_offset_minutes': int(row.get('validation_audit_local_utc_offset_minutes',99999))==int(sys.argv[9]),
 'iso_weekdays': list(row.get('validation_audit_weekdays') or [])==expected_weekdays,
 'local_time_windows': list(row.get('validation_audit_local_windows') or [])==expected_windows,
 'schedule_persisted': bool(row.get('validation_audit_schedule_persisted')),
 'next_deadline_present': row.get('next_validation_audit_seconds') is not None,
}
print(json.dumps({'failed_checks':[key for key,value in checks.items() if not value],'observed':{
 'pid':row.get('pid'), 'implementation_sha256':row.get('implementation_sha256'),
 'mode':row.get('mode'), 'health_allowed':row.get('health_allowed'),
 'source_age_seconds':row.get('source_age_seconds'), 'validation_audit_active':row.get('validation_audit_active'),
 'duration_seconds':row.get('validation_audit_duration_seconds'), 'interval_seconds':row.get('validation_audit_interval_seconds'),
 'jitter_seconds':row.get('validation_audit_jitter_seconds'), 'require_passage_input_usable':row.get('validation_audit_require_passage_input_usable'),
 'output_size':row.get('validation_audit_output_size'), 'local_utc_offset_minutes':row.get('validation_audit_local_utc_offset_minutes'),
 'iso_weekdays':row.get('validation_audit_weekdays'), 'local_time_windows':row.get('validation_audit_local_windows'),
 'schedule_persisted':row.get('validation_audit_schedule_persisted'), 'next_validation_audit_seconds':row.get('next_validation_audit_seconds'),
}}, sort_keys=True))
PY
  exit 62
fi

counters_after=$(python - "$schedule" <<'PY'
import json, sys
r=json.load(open(sys.argv[1], encoding='utf-8'))
keys=('boot_id','missed_count','reset_count','opportunity_count','input_usable_count','input_unavailable_count','input_unknown_count','operational_missed_count')
print('|'.join(str(r.get(k,'')) for k in keys))
PY
)
if [ "$counters_after" != "$counters_before" ]; then
  echo "Audit counters changed during frozen policy activation: $counters_before -> $counters_after" >&2
  exit 63
fi
engine_pid_after=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_after=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
if [ "$engine_pid_after" != "$engine_pid_before" ] || [ "$engine_restarts_after" != "$engine_restarts_before" ]; then
  echo "Engine changed during recorder policy activation: pid $engine_pid_before->$engine_pid_after restarts $engine_restarts_before->$engine_restarts_after" >&2
  exit 64
fi

python - "$status" <<'PY'
import json, sys
row=json.load(open(sys.argv[1], encoding='utf-8'))
print(json.dumps({
 'mode':'recorder-audit-from-policy',
 'recorder_pid':row.get('pid'),
 'collector_sha256':row.get('implementation_sha256'),
 'duration_seconds':row.get('validation_audit_duration_seconds'),
 'interval_seconds':row.get('validation_audit_interval_seconds'),
 'jitter_seconds':row.get('validation_audit_jitter_seconds'),
 'output_size':row.get('validation_audit_output_size'),
 'local_utc_offset_minutes':row.get('validation_audit_local_utc_offset_minutes'),
 'iso_weekdays':row.get('validation_audit_weekdays'),
 'local_time_windows':row.get('validation_audit_local_windows'),
 'next_validation_audit_seconds':row.get('next_validation_audit_seconds'),
}, sort_keys=True))
PY
success=1
trap - EXIT
rm -f "$backup_env" "$backup_schedule"
'@
        $remotePolicy = $remotePolicy.Replace("__DURATION__", [string]$duration)
        $remotePolicy = $remotePolicy.Replace("__INTERVAL__", [string]$interval)
        $remotePolicy = $remotePolicy.Replace("__JITTER__", [string]$jitter)
        $remotePolicy = $remotePolicy.Replace("__OUTPUT_WIDTH__", [string]$outputWidth)
        $remotePolicy = $remotePolicy.Replace("__OUTPUT_HEIGHT__", [string]$outputHeight)
        $remotePolicy = $remotePolicy.Replace("__LOCAL_UTC_OFFSET_MINUTES__", [string]$localUtcOffsetMinutes)
        $remotePolicy = $remotePolicy.Replace("__AUDIT_WEEKDAYS__", (@($isoWeekdays) -join ','))
        $remotePolicy = $remotePolicy.Replace("__AUDIT_LOCAL_WINDOWS__", (@($localTimeWindows) -join ','))
        $remotePolicy = $remotePolicy.Replace("__COLLECTOR_SHA__", $collectorSha)
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = $remotePolicy }
    }
    "recorder-audit-policy" {
        if ($ForwardArgs.Count -ne 1) {
            throw "Usage: .\dev.ps1 jetson recorder-audit-policy <duration-seconds|pause|drain-pause>"
        }
        $policyArg = ([string]$ForwardArgs[0]).ToLowerInvariant()
        $drainPause = $policyArg -eq "drain-pause"
        $pauseAudits = $policyArg -in @("pause", "drain-pause")
        $duration = 0
        if (-not $pauseAudits -and (-not [int]::TryParse([string]$ForwardArgs[0], [ref]$duration) -or $duration -lt 10 -or $duration -gt 840)) {
            throw "Recorder audit duration must be an integer from 10 to 840 seconds."
        }
        $remotePolicy = @'
set -euo pipefail
duration=__DURATION__
pause_audits=__PAUSE_AUDITS__
drain_pause=__DRAIN_PAUSE__
env_file="$HOME/.config/smartcampus/recorder.env"
schedule="$HOME/.local/state/smartcampus/recorder/validation_audit_schedule.json"
status="$HOME/.local/state/smartcampus/recorder/status.json"
backup=$(mktemp)
schedule_backup=$(mktemp)
success=0
cleanup() {
  rc=$?
  if [ "$success" -ne 1 ]; then
    echo "Audit policy verification failed; restoring previous recorder.env and audit schedule" >&2
    cp "$backup" "$env_file"
    cp "$schedule_backup" "$schedule"
    systemctl --user restart smartcampus-recorder.service || true
  fi
  rm -f "$backup" "$schedule_backup"
  exit "$rc"
}

if [ ! -f "$env_file" ] || [ ! -f "$schedule" ] || [ ! -f "$status" ]; then
  echo 'Recorder policy state is incomplete; refusing audit-policy change' >&2
  rm -f "$backup" "$schedule_backup"
  exit 41
fi
audit_active=$(python - <<'PY'
import json
from pathlib import Path
p = Path.home() / '.local/state/smartcampus/recorder/status.json'
print('true' if json.loads(p.read_text()).get('validation_audit_active') else 'false')
PY
)
if [ "$audit_active" = true ] && [ "$drain_pause" = 1 ]; then
  # A 300s/301s validation schedule leaves only about one second between
  # audits. Poll on the Jetson itself so SSH round trips cannot repeatedly
  # miss that gap. Once the current audit closes, stop the recorder before
  # the next deadline can start another audit. The engine remains untouched.
  for _ in $(seq 1 9000); do
    sleep 0.05
    audit_active=$(python - <<'PY'
import json
from pathlib import Path
p = Path.home() / '.local/state/smartcampus/recorder/status.json'
try:
    row=json.loads(p.read_text())
except Exception:
    print('true')
else:
    print('true' if row.get('validation_audit_active') else 'false')
PY
)
    if [ "$audit_active" = false ]; then break; fi
  done
fi
if [ "$audit_active" = true ]; then
  echo 'A validation audit is active; refusing to change its policy' >&2
  rm -f "$backup" "$schedule_backup"
  exit 42
fi
if [ "$drain_pause" = 1 ]; then
  systemctl --user stop smartcampus-recorder.service
fi

cp "$env_file" "$backup"
cp "$schedule" "$schedule_backup"
trap cleanup EXIT

engine_pid_before=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_before=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
schedule_sha_before=$(sha256sum "$schedule" | awk '{print $1}')
read -r boot_before missed_before reset_before next_before < <(python - "$schedule" <<'PY'
import json, sys
row = json.load(open(sys.argv[1], encoding='utf-8'))
print(row.get('boot_id', ''), int(row.get('missed_count', 0)), int(row.get('reset_count', 0)), float(row.get('next_monotonic_seconds', 0.0)))
PY
)

python - "$env_file" "$duration" "$pause_audits" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
duration = int(sys.argv[2])
pause = sys.argv[3] == '1'
key = (
    'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_INTERVAL_SECONDS'
    if pause
    else 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_DURATION_SECONDS'
)
value = 0 if pause else duration
lines = path.read_text(encoding='utf-8').splitlines()
replacement = f'{key}={value}'
out = []
seen = False
for line in lines:
    if line.startswith(key + '='):
        if not seen:
            out.append(replacement)
            seen = True
        continue
    out.append(line)
if not seen:
    out.append(replacement)
path.write_text('\n'.join(out) + '\n', encoding='utf-8')
PY

systemctl --user restart smartcampus-recorder.service
for _ in $(seq 1 30); do
  if systemctl --user is-active --quiet smartcampus-recorder.service; then
    ready=$(python - "$duration" "$pause_audits" <<'PY'
import json, sys
from pathlib import Path
want = float(sys.argv[1])
pause = sys.argv[2] == '1'
p = Path.home() / '.local/state/smartcampus/recorder/status.json'
try:
    row = json.loads(p.read_text())
except Exception:
    print('false')
else:
    ready = row.get('mode') not in (None, '', 'starting')
    if pause:
        ok = ready and float(row.get('validation_audit_interval_seconds', -1)) == 0.0 and not bool(row.get('validation_audit_active'))
    else:
        ok = ready and float(row.get('validation_audit_duration_seconds', -1)) == want
    print('true' if ok else 'false')
PY
)
    if [ "$ready" = true ]; then break; fi
  fi
  sleep 1
done
systemctl --user is-active --quiet smartcampus-recorder.service

engine_pid_after=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_after=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
schedule_sha_after=$(sha256sum "$schedule" | awk '{print $1}')
if [ "$engine_pid_after" != "$engine_pid_before" ] || [ "$engine_restarts_after" != "$engine_restarts_before" ]; then
  echo "Engine changed during audit-policy switch: pid $engine_pid_before -> $engine_pid_after; restarts $engine_restarts_before -> $engine_restarts_after" >&2
  exit 43
fi
if [ "$pause_audits" = 1 ]; then
  read -r boot_after missed_after reset_after next_after < <(python - "$schedule" <<'PY'
import json, sys
row = json.load(open(sys.argv[1], encoding='utf-8'))
print(row.get('boot_id', ''), int(row.get('missed_count', 0)), int(row.get('reset_count', 0)), float(row.get('next_monotonic_seconds', 0.0)))
PY
  )
  if [ "$boot_after" != "$boot_before" ] || [ "$missed_after" != "$missed_before" ] || [ "$reset_after" != "$reset_before" ]; then
    echo "Audit counters changed during pause: boot $boot_before->$boot_after missed $missed_before->$missed_after reset $reset_before->$reset_after" >&2
    exit 44
  fi
  if ! python - "$next_after" <<'PY'
import sys
raise SystemExit(0 if abs(float(sys.argv[1])) <= 1e-9 else 1)
PY
  then
    echo "Paused audit schedule still has a future deadline: $next_after" >&2
    exit 45
  fi
elif [ "$schedule_sha_after" != "$schedule_sha_before" ]; then
  echo 'Persisted validation-audit deadline/counters changed during audit-duration switch' >&2
  exit 44
fi

python - "$duration" "$pause_audits" <<'PY'
import json, sys
from pathlib import Path
want = float(sys.argv[1])
pause = sys.argv[2] == '1'
p = Path.home() / '.local/state/smartcampus/recorder/status.json'
row = json.loads(p.read_text())
actual = float(row.get('validation_audit_duration_seconds', -1))
interval = float(row.get('validation_audit_interval_seconds', -1))
if pause and interval != 0.0:
    raise SystemExit(f'live recorder audit interval {interval} != paused value 0')
if not pause and actual != want:
    raise SystemExit(f'live recorder audit duration {actual} != requested {want}')
print(json.dumps({
    'mode': 'recorder-audit-policy',
    'collection_state': 'paused' if pause else 'scheduled',
    'duration_seconds': actual,
    'interval_seconds': interval,
    'jitter_seconds': row.get('validation_audit_jitter_seconds'),
    'next_validation_audit_seconds': row.get('next_validation_audit_seconds'),
    'validation_audit_missed_count': row.get('validation_audit_missed_count'),
    'validation_audit_schedule_reset_count': row.get('validation_audit_schedule_reset_count'),
}, sort_keys=True))
PY
success=1
trap - EXIT
rm -f "$backup" "$schedule_backup"
'@
        $remotePolicy = $remotePolicy.Replace("__DURATION__", [string]$duration)
        $remotePolicy = $remotePolicy.Replace("__PAUSE_AUDITS__", $(if ($pauseAudits) { "1" } else { "0" }))
        $remotePolicy = $remotePolicy.Replace("__DRAIN_PAUSE__", $(if ($drainPause) { "1" } else { "0" }))
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = $remotePolicy }
    }
    "check" {
        Invoke-Check
    }
    "exec" {
        if (-not $ForwardArgs -or -not ($ForwardArgs -join " ").Trim()) {
            throw "Usage: jetson\deploy\jetson.ps1 exec `"bash command`""
        }
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = ($ForwardArgs -join " ") }
    }
    "script" {
        if ($ForwardArgs.Count -ne 1) {
            throw "Usage: jetson\deploy\jetson.ps1 script .\path\to\script.sh"
        }
        Invoke-HelperDirect "jetson_exec.ps1" @{ ScriptPath = $ForwardArgs[0] }
    }
    "run" {
        if (-not $ForwardArgs -or -not ($ForwardArgs -join " ").Trim()) {
            throw "Usage: jetson\deploy\jetson.ps1 run `"raw ssh command`""
        }
        Invoke-HelperDirect "jetson_run.ps1" @{ Command = ($ForwardArgs -join " ") }
    }
    "shell" {
        Invoke-Helper "jetson_shell.ps1" $ForwardArgs
    }
    "sync" {
        $hasNamedArgs = @($ForwardArgs | Where-Object { ([string]$_).StartsWith("-") }).Count -gt 0
        if ($ForwardArgs.Count -gt 0 -and -not $hasNamedArgs) {
            Invoke-HelperDirect "jetson_sync.ps1" @{ Only = $ForwardArgs }
        }
        else {
            Invoke-Helper "jetson_sync.ps1" $ForwardArgs
        }
    }
    "pull" {
        if ($ForwardArgs.Count -lt 1 -or $ForwardArgs.Count -gt 2) {
            throw "Usage: .\dev.ps1 jetson pull <remote-repo-path> [local-repo-path]"
        }
        $remoteRelative = ([string]$ForwardArgs[0]).Replace("\", "/").TrimStart("./")
        $localRelative = if ($ForwardArgs.Count -eq 2) {
            ([string]$ForwardArgs[1]).Replace("\", "/").TrimStart("./")
        }
        else {
            $remoteRelative
        }
        foreach ($candidate in @($remoteRelative, $localRelative)) {
            if (-not $candidate -or [System.IO.Path]::IsPathRooted($candidate) -or @($candidate.Split("/") | Where-Object { $_ -eq ".." }).Count) {
                throw "Jetson pull paths must stay relative to the SmartCampus repository: $candidate"
            }
        }

        . $PSScriptRoot\jetson_env.ps1
        Assert-JetsonClientTools -NeedsScp
        $localPath = Join-Path $repoRoot.Path $localRelative
        if (Test-Path -LiteralPath $localPath) {
            throw "Jetson pull destination already exists; move or remove it first: $localRelative"
        }
        $localParent = Split-Path -Parent $localPath
        if ($localParent) {
            New-Item -ItemType Directory -Force -Path $localParent | Out-Null
        }
        $remotePath = $JetsonDefaults.RemotePath.TrimEnd("/") + "/" + $remoteRelative
        Write-Host "Pulling $remoteRelative -> $localRelative"
        Invoke-JetsonNative "scp" @(
            "-r",
            "-i", $JetsonDefaults.KeyPath,
            "-o", "ConnectTimeout=7",
            "-o", "StrictHostKeyChecking=accept-new",
            "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)`:$remotePath",
            $localPath
        ) "Could not pull Jetson evidence"
    }
    "plan" {
        $hasNamedArgs = @($ForwardArgs | Where-Object { ([string]$_).StartsWith("-") }).Count -gt 0
        if ($ForwardArgs.Count -gt 0 -and -not $hasNamedArgs) {
            Invoke-HelperDirect "jetson_sync.ps1" @{
                Only = $ForwardArgs
                PlanOnly = $true
            }
        }
        else {
            Invoke-Helper "jetson_sync.ps1" (@("-PlanOnly") + $ForwardArgs)
        }
    }
    "readiness" {
        Invoke-CurrentRemotePython "jetson/services/check_readiness.py" $ForwardArgs
    }
    "pilot-preflight" {
        $receiptPath = Join-Path $repoRoot "pipeline\validation\receipts\passage-h025-qualification.json"
        if (-not (Test-Path -LiteralPath $receiptPath -PathType Leaf)) {
            throw "Missing local Passage qualification receipt: $receiptPath"
        }
        $receiptBase64 = [Convert]::ToBase64String(
            [System.IO.File]::ReadAllBytes($receiptPath)
        )
        Invoke-CurrentRemotePython "jetson/services/check_pilot_preflight.py" (@(
            "--receipt-json-base64", $receiptBase64
        ) + $ForwardArgs)
    }
    "health" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/services/probe_stack.sh" }
    }
    "diagnose" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/services/diagnose_resources.sh" }
    }
    "continuity-replay" {
        $manifestPath = "output/validation/continuity_rescue_replay_manifest.json"
        $outputDir = "output/validation/continuity_rescue_replay_runs"
        $outputPath = "output/validation/continuity_rescue_replay.json"
        Invoke-CurrentRemotePython "pipeline/validation/build_continuity_rescue_replay_manifest.py" (@(
            "--output", $manifestPath
        ) + $ForwardArgs)
        Invoke-CurrentRemotePython "pipeline/validation/run_workload_profile.py" @(
            "--manifest", $manifestPath,
            "--output-dir", $outputDir,
            "--output", $outputPath,
            "--face-paths", "production",
            "--gpu-profiles", "turbo",
            "--runs-per-workload", "1",
            "--sample-fps", "0",
            "--warmup-pairs", "0",
            "--max-pairs", "1200",
            "--no-profile",
            "--manage-engine",
            "--no-enforce-gates"
        )
    }
    "soak" {
        Invoke-CurrentRemotePython "jetson/services/soak.py" $ForwardArgs
    }
    "profile" {
        Invoke-CurrentRemotePython "pipeline/validation/run_workload_profile.py" $ForwardArgs
    }
    "capacity" {
        Invoke-CurrentRemotePython "pipeline/validation/measure_pipeline_capacity.py" $ForwardArgs
    }
    "verify-restarts" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/services/verify_restart_isolation.sh" }
    }
    "doctor" {
        Invoke-Doctor
    }
    "calibrate" {
        . $PSScriptRoot\jetson_env.ps1
        Assert-JetsonClientTools
        $remoteArgs = @($ForwardArgs | ForEach-Object { Quote-BashArgument $_ }) -join " "
        $remotePath = Quote-BashArgument $JetsonDefaults.RemotePath
        $command = "cd $remotePath && . .venv/bin/activate && python jetson/calibration/live_face_exposure.py"
        if ($remoteArgs) { $command += " $remoteArgs" }
        Invoke-JetsonNative "ssh" @(
            "-t", "-i", $JetsonDefaults.KeyPath,
            "-o", "ConnectTimeout=7",
            "-o", "StrictHostKeyChecking=accept-new",
            "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)",
            $command
        ) "Jetson face-lighting calibration failed"
    }
    "help" {
        Show-Help
    }
}
