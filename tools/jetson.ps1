<#
.SYNOPSIS
One front door for SmartCampus Jetson work from Windows.

.DESCRIPTION
Wraps the lower-level Jetson helpers so day-to-day work can use one command:
`tools\jetson.ps1 exec ...`, `script ...`, `sync`, `plan`, or `shell`.
The lower-level helpers remain available for unusual cases, but this script is
the default interface for agents and humans.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File tools\jetson.ps1 exec "python tools/jetson_smoke_test.py"

.EXAMPLE
powershell -ExecutionPolicy Bypass -File tools\jetson.ps1 script .\tmp\probe_jetson.sh

.EXAMPLE
powershell -ExecutionPolicy Bypass -File tools\jetson.ps1 plan

.EXAMPLE
powershell -ExecutionPolicy Bypass -File tools\jetson.ps1 sync -WithLivenessTest
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("exec", "script", "run", "shell", "sync", "plan", "smoke", "doctor", "desktop", "vnc", "help")]
    [string]$Action = "help",

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$Args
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

function Show-Help {
    Write-Host "SmartCampus Jetson helper"
    Write-Host ""
    Write-Host "Common commands:"
    Write-Host "  tools\jetson.ps1 doctor"
    Write-Host "  tools\jetson.ps1 smoke"
    Write-Host "  tools\jetson.ps1 exec `"python tools/check_runtime_acceleration.py`""
    Write-Host "  tools\jetson.ps1 script .\tmp\probe_jetson.sh"
    Write-Host "  tools\jetson.ps1 plan"
    Write-Host "  tools\jetson.ps1 sync -WithLivenessTest"
    Write-Host "  tools\jetson.ps1 shell"
    Write-Host "  tools\jetson.ps1 desktop"
    Write-Host "  tools\jetson.ps1 vnc [open|install|status|uninstall]"
    Write-Host ""
    Write-Host "Notes:"
    Write-Host "  exec/script automatically cd to the Jetson repo and activate .venv."
    Write-Host "  plan is sync dry-run; use it before large model or fixture syncs."
    Write-Host "  connection settings live in ignored .codex\jetson.env; see configs\jetson.env.example."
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
.venv/bin/python -c "import smartcampus; print('Package     : OK - ' + smartcampus.__file__)"
"@
    $options = @(
        "-i", $JetsonDefaults.KeyPath,
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=7",
        "-o", "StrictHostKeyChecking=accept-new",
        "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)",
        "bash -s"
    )
    $remote | & ssh @options
    if ($LASTEXITCODE -ne 0) {
        throw "Jetson doctor failed. Check .codex\jetson.env, network reachability, SSH authorization, and the remote checkout."
    }
    Write-Host "Jetson connection and checkout are ready."
}

switch ($Action) {
    "exec" {
        if (-not $Args -or -not ($Args -join " ").Trim()) {
            throw "Usage: tools\jetson.ps1 exec `"bash command`""
        }
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = ($Args -join " ") }
    }
    "script" {
        if ($Args.Count -ne 1) {
            throw "Usage: tools\jetson.ps1 script .\path\to\script.sh"
        }
        Invoke-HelperDirect "jetson_exec.ps1" @{ ScriptPath = $Args[0] }
    }
    "run" {
        if (-not $Args -or -not ($Args -join " ").Trim()) {
            throw "Usage: tools\jetson.ps1 run `"raw ssh command`""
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
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "python tools/jetson_smoke_test.py" }
    }
    "doctor" {
        Invoke-Doctor
    }
    "desktop" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ NoCd = $true; NoVenv = $true; Command = "bash -lc 'smartcampus-desktop'" }
    }
    "vnc" {
        Invoke-Helper "jetson_vnc.ps1" $Args
    }
    "help" {
        Show-Help
    }
}
