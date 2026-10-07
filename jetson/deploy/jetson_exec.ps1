<#
.SYNOPSIS
Run a Bash script on the configured Jetson without PowerShell/SSH quote fights.

.DESCRIPTION
Streams the supplied command text or local script file to Bash over one SSH
session. Prefer this helper over jetson\deploy\jetson_run.ps1 for multi-line
commands, heredocs, regexes, or anything containing quotes/$ expansion.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson_exec.ps1 -Command @'
cd ~/SmartCampus
.venv/bin/python - <<'PY'
from pipeline.production.config import load_production_config
print(load_production_config("pipeline/production/config.json").version)
PY
'@

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson_exec.ps1 -ScriptPath .\tmp\probe.sh
#>
param(
    [Parameter(Position = 0)]
    [string]$Command,
    [string]$ScriptPath,
    [string]$HostName,
    [string]$User,
    [string]$RemotePath,
    [string]$KeyPath,
    [switch]$NoCd,
    [switch]$NoVenv,
    [switch]$CaptureOutput
)

$ErrorActionPreference = "Stop"

. $PSScriptRoot\jetson_env.ps1
$HostName = if ($HostName) { $HostName } else { $JetsonDefaults.HostName }
$User = if ($User) { $User } else { $JetsonDefaults.User }
$RemotePath = if ($RemotePath) { $RemotePath } else { $JetsonDefaults.RemotePath }
$KeyPath = if ($KeyPath) { $KeyPath } else { $JetsonDefaults.KeyPath }
Assert-JetsonClientTools -KeyPath $KeyPath

if ($Command -and $ScriptPath) {
    throw "Use either -Command or -ScriptPath, not both."
}
if (-not $Command -and -not $ScriptPath) {
    throw "Provide -Command or -ScriptPath."
}

function ConvertTo-Lf {
    param([string]$Text)
    $normalized = ($Text -replace "`r`n", "`n") -replace "`r", "`n"
    return $normalized.TrimStart([char]0xFEFF)
}

function Quote-Remote {
    param([string]$Value)
    return "'" + $Value.Replace("'", "'\''") + "'"
}

$body = if ($ScriptPath) {
    Get-Content -LiteralPath $ScriptPath -Raw
}
else {
    $Command
}

$preamble = @()
$preamble += "set -euo pipefail"
if (-not $NoCd) {
    $quotedRemotePath = Quote-Remote $RemotePath
    $preamble += "if [ ! -d $quotedRemotePath ]; then echo 'SmartCampus remote repo is missing: $RemotePath' >&2; exit 20; fi"
    $preamble += "cd $quotedRemotePath"
    $quotedPythonPath = Quote-Remote "$RemotePath/.:$RemotePath"
    $preamble += "export PYTHONPATH=$quotedPythonPath"
}
if (-not $NoVenv) {
    $preamble += "if [ ! -f .venv/bin/activate ]; then echo 'SmartCampus remote venv is missing: $RemotePath/.venv' >&2; exit 21; fi"
    $preamble += ". .venv/bin/activate"
}

$scriptText = ConvertTo-Lf (($preamble -join "`n") + "`n" + $body.TrimEnd() + "`n")
Invoke-JetsonSshScript `
    -ScriptText $scriptText `
    -HostName $HostName `
    -User $User `
    -KeyPath $KeyPath `
    -CaptureOutput:$CaptureOutput

# Callers historically inspect LASTEXITCODE because this helper used native
# scp/ssh directly. ProcessStartInfo does not update it, so preserve the public
# wrapper contract explicitly after a successful streamed command.
$global:LASTEXITCODE = 0
