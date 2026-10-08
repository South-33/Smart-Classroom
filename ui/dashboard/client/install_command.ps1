param(
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path
$binDir = Join-Path $env:USERPROFILE ".local\bin"
$target = Join-Path $binDir "smartcampus.cmd"

if ($Uninstall) {
    Remove-Item -LiteralPath $target -Force -ErrorAction SilentlyContinue
    Write-Host "Removed $target"
    exit 0
}

New-Item -ItemType Directory -Path $binDir -Force | Out-Null
$remoteScript = Join-Path $repoRoot "ui\dashboard\client\launch.ps1"
# Repair the global command before invoking Cargo. A relocated checkout can
# have an obsolete launcher pointing at a script that no longer exists; a
# transient build failure must not leave that broken command installed.
$payload = "@echo off`r`npowershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$remoteScript`" %*`r`n"
[System.IO.File]::WriteAllText(
    $target,
    $payload,
    [System.Text.UTF8Encoding]::new($false)
)

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
$entries = @($userPath -split ";" | Where-Object { $_ })
if ($binDir -notin $entries) {
    [Environment]::SetEnvironmentVariable(
        "Path",
        (($binDir) + ";" + $userPath),
        "User"
    )
    Write-Host "Added $binDir to the user PATH. Open a new terminal before using smartcampus."
}

& $remoteScript -BuildOnly
if ($LASTEXITCODE -ne 0) {
    throw "SmartCampus native shell build failed."
}

Write-Host "Installed global SmartCampus launcher: $target"
Write-Host "Run 'smartcampus' from any terminal to open the SmartCampus app."
