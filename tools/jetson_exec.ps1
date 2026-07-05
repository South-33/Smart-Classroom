<#
.SYNOPSIS
Run a Bash script on the configured Jetson without PowerShell/SSH quote fights.

.DESCRIPTION
Writes the supplied command text or local script file to a temporary file, copies
it to the Jetson over SSH, executes it with bash, and removes the remote temp
file. Prefer this helper over tools\jetson_run.ps1 for multi-line commands,
heredocs, regexes, or anything containing quotes/$ expansion.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File tools\jetson_exec.ps1 -Command @'
cd ~/SmartCampus2
.venv/bin/python - <<'PY'
from smartcampus.desktop import resolve_desktop_config_path
print(resolve_desktop_config_path())
PY
'@

.EXAMPLE
powershell -ExecutionPolicy Bypass -File tools\jetson_exec.ps1 -ScriptPath .\tmp\probe.sh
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
    [switch]$NoVenv
)

$ErrorActionPreference = "Stop"

. $PSScriptRoot\jetson_env.ps1
$HostName = if ($HostName) { $HostName } else { $JetsonDefaults.HostName }
$User = if ($User) { $User } else { $JetsonDefaults.User }
$RemotePath = if ($RemotePath) { $RemotePath } else { $JetsonDefaults.RemotePath }
$KeyPath = if ($KeyPath) { $KeyPath } else { $JetsonDefaults.KeyPath }

if ($Command -and $ScriptPath) {
    throw "Use either -Command or -ScriptPath, not both."
}
if (-not $Command -and -not $ScriptPath) {
    if ($input.MoveNext()) {
        $chunks = New-Object System.Collections.Generic.List[string]
        $chunks.Add([string]$input.Current)
        while ($input.MoveNext()) {
            $chunks.Add([string]$input.Current)
        }
        $Command = $chunks -join [Environment]::NewLine
    }
    else {
        throw "Provide -Command, -ScriptPath, or pipe script text into this helper."
    }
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
    $preamble += "cd $(Quote-Remote $RemotePath)"
}
if (-not $NoVenv) {
    $preamble += "if [ -f .venv/bin/activate ]; then . .venv/bin/activate; fi"
}

$scriptText = ConvertTo-Lf (($preamble -join "`n") + "`n" + $body.TrimEnd() + "`n")
$localScript = Join-Path ([System.IO.Path]::GetTempPath()) ("smartcampus-jetson-exec-{0}.sh" -f ([System.Guid]::NewGuid().ToString("N")))
$remoteScript = "/tmp/smartcampus-jetson-exec-$([System.Guid]::NewGuid().ToString("N")).sh"

try {
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($localScript, $scriptText, $utf8NoBom)
    scp -q -i $KeyPath -o StrictHostKeyChecking=accept-new $localScript "$User@$HostName`:$remoteScript"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    ssh -i $KeyPath -o StrictHostKeyChecking=accept-new "$User@$HostName" "bash $(Quote-Remote $remoteScript); status=`$?; rm -f $(Quote-Remote $remoteScript); exit `$status"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    if (Test-Path $localScript) {
        Remove-Item -LiteralPath $localScript -Force
    }
}
