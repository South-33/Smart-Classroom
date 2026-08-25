param(
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$binDir = Join-Path $env:USERPROFILE ".local\bin"
$target = Join-Path $binDir "smartcampus.cmd"

if ($Uninstall) {
    Remove-Item -LiteralPath $target -Force -ErrorAction SilentlyContinue
    Write-Host "Removed $target"
    exit 0
}

New-Item -ItemType Directory -Path $binDir -Force | Out-Null
$desktopLauncher = Join-Path $repoRoot "ui\desktop\launch.ps1"
if (-not (Test-Path $desktopLauncher)) {
    throw "SmartCampus desktop launcher is missing: $desktopLauncher"
}

# Build once at install time so the global command opens a native release
# executable immediately instead of starting a dev server or compiling on the
# first normal launch. The desktop launcher will rebuild later only when its
# tracked source is newer than the executable.
& $desktopLauncher -ForceBuild -BuildOnly | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "SmartCampus desktop build failed."
}

$remoteScript = Join-Path $repoRoot "ui\remote\launch.ps1"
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

Write-Host "Installed global SmartCampus launcher: $target"
Write-Host "Run 'smartcampus' from any terminal."
