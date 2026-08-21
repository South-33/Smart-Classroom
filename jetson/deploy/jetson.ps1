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
    [ValidateSet("deploy", "check", "doctor", "desktop", "calibrate", "vnc", "health", "diagnose", "soak", "profile", "capacity", "verify-restarts", "shell", "plan", "sync", "exec", "script", "run", "readiness", "help")]
    [string]$Action = "help",

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs = @()
)

$ErrorActionPreference = "Stop"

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

function Invoke-RemotePython {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Script,
        [string[]]$Arguments = @()
    )
    $quoted = @((Quote-BashArgument $Script))
    $quoted += @($Arguments | ForEach-Object { Quote-BashArgument $_ })
    Invoke-HelperDirect "jetson_exec.ps1" @{
        Command = "python $($quoted -join ' ')"
    }
}

function Show-Help {
    Write-Host "SmartCampus Jetson helper"
    Write-Host ""
    Write-Host "Everyday commands:"
    Write-Host "  .\dev.ps1 jetson deploy       Sync, verify hardware, and reload the full service stack"
    Write-Host "  .\dev.ps1 jetson check        Verify the current remote code and hardware"
    Write-Host "  .\dev.ps1 jetson doctor       Diagnose SSH and checkout setup"
    Write-Host "  .\dev.ps1 jetson desktop status  Inspect the core services and fallback VNC units"
    Write-Host "  .\dev.ps1 jetson desktop start     Start the fallback X11/VNC desktop UI"
    Write-Host "  .\dev.ps1 jetson desktop stop      Stop the fallback X11/VNC desktop UI"
    Write-Host "  .\dev.ps1 jetson health       Summarize engine, IPC, remote bridge, SSH, and Tailscale health"
    Write-Host "  .\dev.ps1 jetson diagnose     Capture a deep read-only resource/stack snapshot"
    Write-Host "  .\dev.ps1 jetson soak ...     Qualify live throughput, resources, and service stability"
    Write-Host "  .\dev.ps1 jetson profile      Run canonical recorded workloads with regression gates (args optional)"
    Write-Host "  .\dev.ps1 jetson capacity ... Run synthetic pipeline capacity checks"
    Write-Host "  .\dev.ps1 jetson verify-restarts  Verify engine/UI restart isolation"
    Write-Host "  .\dev.ps1 jetson calibrate    Run the guided physical face-lighting sweep"
    Write-Host "  .\dev.ps1 jetson vnc          Open the independent 1920x1080 desktop UI"
    Write-Host "  .\dev.ps1 jetson vnc screen   Open the physical LCD mirror"
    Write-Host ""
    Write-Host "Advanced commands: plan, sync, shell, exec, script, readiness, and vnc install|status|uninstall"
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
python jetson/services/check_bringup.py
trap - EXIT
restore_service
if [ "$was_active" = 1 ]; then
  deadline=$((SECONDS + 120))
  ready_state=waiting
  while (( SECONDS < deadline )); do
    ready_state=$(python - <<'PY'
from smartcampus.runtime.preview_ipc import read_status
status = read_status(max_age_seconds=5) or {}
print(status.get("state") or "missing")
PY
)
    if [ "$ready_state" = running ]; then
      echo "Engine readiness: running"
      break
    fi
    if ! systemctl --user is-active --quiet "$service" 2>/dev/null; then
      echo "Engine readiness: service is not active (state=$ready_state)" >&2
      exit 1
    fi
    sleep 1
  done
  if [ "$ready_state" != running ]; then
    echo "Engine readiness timed out (state=$ready_state)" >&2
    exit 1
  fi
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
        $phaseCount = 6
        Write-Host "[1/$phaseCount] Checking the Jetson connection"
        Invoke-TimedStep "Jetson connection" { Invoke-Doctor }
        Write-Host "[2/$phaseCount] Syncing the safe default code payload"
        # Model weights are device-local and protected by the sync script. Keep
        # the normal deploy small; pass -WithModels explicitly when a new
        # Jetson needs the large checkpoint payload.
        Invoke-TimedStep "Source sync" { Invoke-Helper "jetson_sync.ps1" $ForwardArgs }
        $checkScript = Get-CheckScript
        $remoteDeploy = @"
echo '[3/$phaseCount] Preparing device-local runtime artifacts from config.json'
# Prepare the canonical detector, top-down pose, and face runtime artifacts.
bash jetson/deploy/prepare_models.sh
echo '[4/$phaseCount] Refreshing systemd service launchers'
bash jetson/deploy/install_services.sh --engine-only
echo '[5/$phaseCount] Verifying acceleration and attached cameras'
$checkScript
echo '[6/$phaseCount] Reloading terminal and Tailscale UI bridge'
systemctl --user restart smartcampus-terminal.service smartcampus-remote.service
systemctl --user is-active --quiet smartcampus-terminal.service
systemctl --user is-active --quiet smartcampus-remote.service
"@
        Invoke-TimedStep "Remote deployment" {
            Invoke-HelperDirect "jetson_exec.ps1" @{
                Command = $remoteDeploy
            }
        }
        Write-Host "Jetson deploy passed."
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
        Invoke-Helper "jetson_sync.ps1" $ForwardArgs
    }
    "plan" {
        Invoke-Helper "jetson_sync.ps1" (@("-PlanOnly") + $ForwardArgs)
    }
    "readiness" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "python jetson/services/check_readiness.py" }
    }
    "health" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/services/probe_stack.sh" }
    }
    "diagnose" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/services/diagnose_resources.sh" }
    }
    "soak" {
        Invoke-RemotePython "jetson/services/soak.py" $ForwardArgs
    }
    "profile" {
        Invoke-RemotePython "pipeline/validation/run_workload_profile.py" $ForwardArgs
    }
    "capacity" {
        Invoke-RemotePython "pipeline/validation/measure_pipeline_capacity.py" $ForwardArgs
    }
    "verify-restarts" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/services/verify_restart_isolation.sh" }
    }
    "doctor" {
        Invoke-Doctor
    }
    "desktop" {
        $desktopAction = if ($ForwardArgs.Count) { $ForwardArgs[0].ToLowerInvariant() } else { "start" }
        $allUnits = "smartcampus-telemetry.service smartcampus-engine.service smartcampus-recorder.service smartcampus-remote.service smartcampus-terminal.service smartcampus-desktop-display.service smartcampus-desktop-ui.service"
        $coreUnits = "smartcampus-telemetry.service smartcampus-engine.service smartcampus-recorder.service smartcampus-remote.service smartcampus-terminal.service"
        switch ($desktopAction) {
            "start" {
                Invoke-HelperDirect "jetson_exec.ps1" @{
                    NoCd = $true
                    NoVenv = $true
                    Command = "systemctl --user restart smartcampus-desktop-display.service smartcampus-desktop-ui.service"
                }
            }
            "stop" {
                Invoke-HelperDirect "jetson_exec.ps1" @{
                    NoCd = $true
                    NoVenv = $true
                    Command = "systemctl --user stop smartcampus-desktop-ui.service smartcampus-desktop-display.service"
                }
            }
            "install" {
                Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/deploy/install_services.sh" }
            }
            "status" {
                Invoke-HelperDirect "jetson_exec.ps1" @{
                    NoCd = $true
                    NoVenv = $true
                    Command = "systemctl --user --no-pager status $allUnits"
                }
            }
            "restart" {
                Invoke-HelperDirect "jetson_exec.ps1" @{
                    NoCd = $true
                    NoVenv = $true
                    Command = "systemctl --user restart $coreUnits"
                }
            }
            "logs" {
                Invoke-HelperDirect "jetson_exec.ps1" @{
                    NoCd = $true
                    NoVenv = $true
                    Command = "journalctl --user --no-pager -n 200 -u smartcampus-telemetry.service -u smartcampus-engine.service -u smartcampus-recorder.service -u smartcampus-remote.service -u smartcampus-terminal.service -u smartcampus-desktop-display.service -u smartcampus-desktop-ui.service"
                }
            }
            "uninstall" {
                Invoke-HelperDirect "jetson_exec.ps1" @{
                    NoCd = $true
                    NoVenv = $true
                    Command = "systemctl --user disable --now $allUnits 2>/dev/null || true; rm -f ~/.config/systemd/user/smartcampus-{telemetry,engine,recorder,remote,terminal,desktop-display,desktop-ui,kiosk,operator-display,operator,desktop}.service ~/.local/bin/smartcampus-{telemetry,engine,recorder,remote,terminal,desktop-display,desktop-ui,kiosk,operator-display,operator,desktop}; systemctl --user daemon-reload"
                }
            }
            default {
                throw "Unknown desktop action '$desktopAction'. Use start, stop, install, status, restart, logs, or uninstall."
            }
        }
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
    "vnc" {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "..\remote\vnc.ps1") @ForwardArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    "help" {
        Show-Help
    }
}
