<#
.SYNOPSIS
One front door for SmartCampus Jetson work from Windows.

.DESCRIPTION
Wraps the lower-level Jetson helpers so day-to-day work can use one command:
`jetson\tools\jetson.ps1 exec ...`, `script ...`, `sync`, `plan`, or `shell`.
The lower-level helpers remain available for unusual cases, but this script is
the default interface for agents and humans.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\tools\jetson.ps1 exec "python jetson/tools/jetson_smoke_test.py"

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\tools\jetson.ps1 script .\tmp\probe_jetson.sh

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\tools\jetson.ps1 plan

.EXAMPLE
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("deploy", "check", "doctor", "desktop", "calibrate", "vnc", "health", "shell", "plan", "sync", "exec", "script", "run", "smoke", "help")]
    [string]$Action = "help",

    [switch]$RestartClients,

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$Args
)

$ErrorActionPreference = "Stop"

# PowerShell 5.1 can route a named switch that follows a positional
# ValueFromRemainingArguments parameter into that remaining array when the
# script is invoked through dev.ps1. Normalize it here so the convenience flag
# cannot accidentally become a sync argument.
$remainingArgs = @($Args | Where-Object { $_ -notin @("-RestartClients", "--restart-clients") })
if ($remainingArgs.Count -ne @($Args).Count) {
    $RestartClients = $true
    $Args = $remainingArgs
}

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

function Show-Help {
    Write-Host "SmartCampus Jetson helper"
    Write-Host ""
    Write-Host "Everyday commands:"
    Write-Host "  .\dev.ps1 jetson deploy       Sync code, then verify the Jetson and attached cameras"
    Write-Host "  .\dev.ps1 jetson deploy -RestartClients  Also reload kiosk and operator Python clients"
    Write-Host "  .\dev.ps1 jetson check        Verify the current remote code and hardware"
    Write-Host "  .\dev.ps1 jetson doctor       Diagnose SSH and checkout setup"
    Write-Host "  .\dev.ps1 jetson desktop      Restart the independent operator display/app"
    Write-Host "  .\dev.ps1 jetson desktop install|status|restart|logs|uninstall"
    Write-Host "  .\dev.ps1 jetson health       Summarize engine, IPC, VNC, SSH, and Tailscale health"
    Write-Host "  .\dev.ps1 jetson calibrate    Run the guided physical face-lighting sweep"
    Write-Host "  .\dev.ps1 jetson vnc          Open the independent 1920x1080 operator desktop"
    Write-Host "  .\dev.ps1 jetson vnc screen   Open the physical LCD mirror"
    Write-Host ""
    Write-Host "Advanced commands: plan, sync, shell, exec, script, smoke, and vnc install|status|uninstall"
    Write-Host "Run plan before intentionally syncing large model assets."
    Write-Host "  connection settings live in ignored .codex\jetson.env; see jetson\env.example."
}

function Invoke-Check {
    $remote = @'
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
python jetson/tools/jetson_bringup_check.py
trap - EXIT
restore_service
if [ "$was_active" = 1 ]; then
  deadline=$((SECONDS + 120))
  ready_state=waiting
  while (( SECONDS < deadline )); do
    ready_state=$(python - <<'PY'
from smartcampus.preview_ipc import read_status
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
if [ -d '$($JetsonDefaults.RemotePath)/pipeline/src' ]; then
  export PYTHONPATH='$($JetsonDefaults.RemotePath)/pipeline/src'
elif [ -d '$($JetsonDefaults.RemotePath)/src' ]; then
  export PYTHONPATH='$($JetsonDefaults.RemotePath)/src'
else
  echo 'Package     : MISSING - no pipeline/src or legacy src directory' >&2
  exit 22
fi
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
        $phaseCount = if ($RestartClients) { 7 } else { 6 }
        Write-Host "[1/$phaseCount] Checking the Jetson connection"
        Invoke-TimedStep "Jetson connection" { Invoke-Doctor }
        Write-Host "[2/$phaseCount] Migrating any legacy device-local model drawer"
        Invoke-TimedStep "Model path migration" {
            Invoke-HelperDirect "jetson_exec.ps1" @{
                Command = "mkdir -p pipeline/models/person pipeline/models/face; if [ -d models/person ]; then cp -an models/person/*.pt pipeline/models/person/ 2>/dev/null || true; fi; if [ -d models/face ]; then cp -an models/face/*.pt pipeline/models/face/ 2>/dev/null || true; fi"
            }
        }
        Write-Host "[3/$phaseCount] Syncing the safe default code payload"
        # Model weights are device-local and protected by the sync script. Keep
        # the normal deploy small; pass -WithPipelineModels explicitly when a new
        # Jetson needs the large checkpoint payload.
        Invoke-TimedStep "Source sync" { Invoke-Helper "jetson_sync.ps1" $Args }
        Write-Host "[4/$phaseCount] Refreshing the ignored Jetson production config"
        Invoke-TimedStep "Production config" {
            Invoke-HelperDirect "jetson_exec.ps1" @{
                # Passage development and the production UI consume YOLO26 pose
                # keypoints. Keep deploy aligned with the shipped pose engine.
                Command = "test -f pipeline/models/person/yolo26n-pose.pt || { echo 'Missing pipeline/models/person/yolo26n-pose.pt; deploy once with -WithPipelineModels.' >&2; exit 31; }; test -f pipeline/models/face/adaface_ir101_webface12m.pt || { echo 'Missing pipeline/models/face/adaface_ir101_webface12m.pt; deploy once with -WithPipelineModels.' >&2; exit 32; }; python jetson/tools/jetson_prepare_yolo_engine.py --task pose --output yolo26n-pose.engine --write-config"
            }
        }
        Write-Host "[5/$phaseCount] Refreshing systemd service launchers"
        Invoke-TimedStep "Service launcher refresh" {
            Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/tools/install_jetson_kiosk_services.sh --engine-only" }
        }
        Write-Host "[6/$phaseCount] Verifying acceleration and attached cameras"
        Invoke-TimedStep "Hardware verification" { Invoke-Check }
        if ($RestartClients) {
            Write-Host "[7/$phaseCount] Reloading detached kiosk and operator clients"
            Invoke-TimedStep "Desktop client restart" {
                Invoke-HelperDirect "jetson_exec.ps1" @{
                    NoCd = $true
                    NoVenv = $true
                    Command = "systemctl --user restart smartcampus-kiosk.service smartcampus-operator.service; systemctl --user is-active --quiet smartcampus-kiosk.service; systemctl --user is-active --quiet smartcampus-operator.service"
                }
            }
        }
        Write-Host "Jetson deploy passed."
    }
    "check" {
        Invoke-Check
    }
    "exec" {
        if (-not $Args -or -not ($Args -join " ").Trim()) {
            throw "Usage: jetson\tools\jetson.ps1 exec `"bash command`""
        }
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = ($Args -join " ") }
    }
    "script" {
        if ($Args.Count -ne 1) {
            throw "Usage: jetson\tools\jetson.ps1 script .\path\to\script.sh"
        }
        Invoke-HelperDirect "jetson_exec.ps1" @{ ScriptPath = $Args[0] }
    }
    "run" {
        if (-not $Args -or -not ($Args -join " ").Trim()) {
            throw "Usage: jetson\tools\jetson.ps1 run `"raw ssh command`""
        }
        Invoke-HelperDirect "jetson_run.ps1" @{ Command = ($Args -join " ") }
    }
    "shell" {
        Invoke-Helper "jetson_shell.ps1" $Args
    }
    "sync" {
        Invoke-Helper "jetson_sync.ps1" $Args
    }
    "plan" {
        Invoke-Helper "jetson_sync.ps1" (@("-PlanOnly") + $Args)
    }
    "smoke" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "python jetson/tools/jetson_smoke_test.py" }
    }
    "health" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/tools/probe_stack.sh" }
    }
    "doctor" {
        Invoke-Doctor
    }
    "desktop" {
        $desktopAction = if ($Args.Count) { $Args[0].ToLowerInvariant() } else { "operator" }
        $allUnits = "smartcampus-telemetry.service smartcampus-engine.service smartcampus-kiosk.service smartcampus-operator-display.service smartcampus-operator.service"
        switch ($desktopAction) {
            "operator" {
                Invoke-HelperDirect "jetson_exec.ps1" @{
                    NoCd = $true
                    NoVenv = $true
                    Command = "systemctl --user restart smartcampus-operator-display.service smartcampus-operator.service"
                }
            }
            "install" {
                Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/tools/install_jetson_kiosk_services.sh" }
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
                    Command = "systemctl --user restart $allUnits"
                }
            }
            "logs" {
                Invoke-HelperDirect "jetson_exec.ps1" @{
                    NoCd = $true
                    NoVenv = $true
                    Command = "journalctl --user --no-pager -n 200 -u smartcampus-telemetry.service -u smartcampus-engine.service -u smartcampus-kiosk.service -u smartcampus-operator-display.service -u smartcampus-operator.service"
                }
            }
            "uninstall" {
                Invoke-HelperDirect "jetson_exec.ps1" @{
                    NoCd = $true
                    NoVenv = $true
                    Command = "systemctl --user disable --now $allUnits 2>/dev/null || true; rm -f ~/.config/systemd/user/smartcampus-{telemetry,engine,kiosk,operator-display,operator}.service ~/.local/bin/smartcampus-{telemetry,engine,kiosk,operator-display,operator}; systemctl --user daemon-reload"
                }
            }
            default {
                throw "Unknown desktop action '$desktopAction'. Use install, status, restart, logs, or uninstall."
            }
        }
    }
    "calibrate" {
        . $PSScriptRoot\jetson_env.ps1
        Assert-JetsonClientTools
        function Quote-BashArgument([string]$Value) {
            return "'" + $Value.Replace("'", "'\''") + "'"
        }
        $remoteArgs = @($Args | ForEach-Object { Quote-BashArgument $_ }) -join " "
        $remotePath = Quote-BashArgument $JetsonDefaults.RemotePath
        $command = "cd $remotePath && . .venv/bin/activate && python jetson/tools/calibrate_live_face_exposure.py"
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
        Invoke-Helper "jetson_vnc.ps1" $Args
    }
    "help" {
        Show-Help
    }
}
