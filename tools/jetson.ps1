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
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("exec", "script", "run", "shell", "sync", "plan", "smoke", "desktop", "help")]
    [string]$Action,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Args
)

$ErrorActionPreference = "Stop"

function Invoke-Helper {
    param(
        [string]$Name,
        [string[]]$ForwardArgs = @()
    )
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot $Name) @ForwardArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Show-Help {
    Write-Host "SmartCampus Jetson helper"
    Write-Host ""
    Write-Host "Common commands:"
    Write-Host "  tools\jetson.ps1 exec `"python tools/jetson_smoke_test.py`""
    Write-Host "  tools\jetson.ps1 script .\tmp\probe_jetson.sh"
    Write-Host "  tools\jetson.ps1 plan"
    Write-Host "  tools\jetson.ps1 sync -WithLivenessTest"
    Write-Host "  tools\jetson.ps1 shell"
    Write-Host "  tools\jetson.ps1 desktop"
    Write-Host ""
    Write-Host "Notes:"
    Write-Host "  exec/script automatically cd to the Jetson repo and activate .venv."
    Write-Host "  plan is sync dry-run; use it before large model or fixture syncs."
}

switch ($Action) {
    "exec" {
        if (-not $Args -or -not ($Args -join " ").Trim()) {
            throw "Usage: tools\jetson.ps1 exec `"bash command`""
        }
        Invoke-Helper "jetson_exec.ps1" (@("-Command") + ($Args -join " "))
    }
    "script" {
        if ($Args.Count -ne 1) {
            throw "Usage: tools\jetson.ps1 script .\path\to\script.sh"
        }
        Invoke-Helper "jetson_exec.ps1" @("-ScriptPath", $Args[0])
    }
    "run" {
        if (-not $Args -or -not ($Args -join " ").Trim()) {
            throw "Usage: tools\jetson.ps1 run `"raw ssh command`""
        }
        Invoke-Helper "jetson_run.ps1" @(($Args -join " "))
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
        Invoke-Helper "jetson_exec.ps1" @("-Command", "python tools/jetson_smoke_test.py")
    }
    "desktop" {
        Invoke-Helper "jetson_exec.ps1" @("-NoCd", "-NoVenv", "-Command", "bash -lc 'smartcampus-desktop'")
    }
    "help" {
        Show-Help
    }
}
