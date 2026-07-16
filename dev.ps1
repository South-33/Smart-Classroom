<#
.SYNOPSIS
SmartCampus developer entry point for Windows.

.EXAMPLE
.\dev.ps1 doctor

.EXAMPLE
.\dev.ps1 desktop

.EXAMPLE
.\dev.ps1 jetson doctor
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("help", "doctor", "desktop", "test", "web-build", "clean", "jetson")]
    [string]$Action = "help",

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$ActionArgs = @()
)

$ErrorActionPreference = "Stop"
$repoRoot = $PSScriptRoot
$venvPython = Join-Path $repoRoot ".venv\Scripts\python.exe"

function Show-Help {
    Write-Host "SmartCampus developer helper"
    Write-Host ""
    Write-Host "  .\dev.ps1 doctor              Check the local development environment"
    Write-Host "  .\dev.ps1 desktop             Launch the repo-pinned desktop app"
    Write-Host "  .\dev.ps1 test [pytest args]   Run tests in the repo virtual environment"
    Write-Host "  .\dev.ps1 web-build           Build the hosted enrollment web app"
    Write-Host "  .\dev.ps1 clean               Remove disposable caches and build output"
    Write-Host "  .\dev.ps1 jetson doctor       Check SSH and the remote Jetson checkout"
    Write-Host "  .\dev.ps1 jetson help         Show all Jetson commands"
}

function Require-VenvPython {
    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        throw "Missing repo environment: $venvPython`nSee docs/development.md for setup."
    }
}

function Test-ExternalCommand {
    param([string]$Name)
    return $null -ne (Get-Command $Name -ErrorAction SilentlyContinue)
}

function Invoke-NativeChecked {
    param(
        [string]$Program,
        [string[]]$Arguments,
        [string]$FailureMessage
    )
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit $LASTEXITCODE)"
    }
}

function Invoke-Doctor {
    $failures = [System.Collections.Generic.List[string]]::new()
    Write-Host "SmartCampus local doctor"
    Write-Host ("Repository : {0}" -f $repoRoot)

    if (Test-Path -LiteralPath $venvPython -PathType Leaf) {
        $version = & $venvPython --version 2>&1
        Write-Host ("Python     : OK - {0}" -f $version)
        & $venvPython -c "import smartcampus; print('Package    : OK - ' + smartcampus.__file__)"
        if ($LASTEXITCODE -ne 0) { $failures.Add("smartcampus is not importable from .venv") }
    }
    else {
        Write-Host "Python     : MISSING - .venv\Scripts\python.exe"
        $failures.Add("repo virtual environment is missing")
    }

    foreach ($command in @("git", "node", "pnpm", "ssh", "scp", "tar")) {
        if (Test-ExternalCommand $command) {
            Write-Host ("{0,-10} : OK" -f $command)
        }
        else {
            Write-Host ("{0,-10} : MISSING" -f $command)
            $failures.Add("$command is not available on PATH")
        }
    }

    foreach ($path in @("config.json", "web\package.json", "tools\jetson.ps1")) {
        if (-not (Test-Path -LiteralPath (Join-Path $repoRoot $path))) {
            $failures.Add("required project file is missing: $path")
        }
    }

    if (Test-ExternalCommand "git") {
        $branch = (& git -C $repoRoot branch --show-current 2>$null)
        $changes = @(& git -C $repoRoot status --short 2>$null)
        Write-Host ("Git        : {0}; {1}" -f $branch, $(if ($changes.Count) { "$($changes.Count) changed path(s)" } else { "clean" }))
    }

    if ($failures.Count) {
        Write-Host ""
        Write-Host "Doctor found $($failures.Count) problem(s):"
        $failures | ForEach-Object { Write-Host "  - $_" }
        exit 1
    }
    Write-Host ""
    Write-Host "Local development environment is ready."
}

function Remove-DisposableCaches {
    $targets = [System.Collections.Generic.List[string]]::new()
    foreach ($relative in @(".pytest_cache", "web\dist")) {
        $path = Join-Path $repoRoot $relative
        if (Test-Path -LiteralPath $path) { $targets.Add($path) }
    }
    Get-ChildItem -LiteralPath $repoRoot -Directory -Force -Filter "pytest-cache-files-*" -ErrorAction SilentlyContinue |
        ForEach-Object { $targets.Add($_.FullName) }
    Get-ChildItem -LiteralPath $repoRoot -Directory -Recurse -Force -Filter "__pycache__" -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -notlike "*\.venv\*" -and $_.FullName -notlike "*\node_modules\*" } |
        ForEach-Object { $targets.Add($_.FullName) }

    if (-not $targets.Count) {
        Write-Host "No disposable project caches found."
        return
    }
    foreach ($target in $targets | Sort-Object -Unique) {
        $resolved = [System.IO.Path]::GetFullPath($target)
        if (-not $resolved.StartsWith([System.IO.Path]::GetFullPath($repoRoot), [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to remove a path outside the repository: $resolved"
        }
        Write-Host "Removing $resolved"
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}

Push-Location $repoRoot
try {
    switch ($Action) {
        "help" { Show-Help }
        "doctor" { Invoke-Doctor }
        "desktop" {
            Require-VenvPython
            Invoke-NativeChecked $venvPython (@("-m", "smartcampus.desktop") + $ActionArgs) "Desktop app failed"
        }
        "test" {
            Require-VenvPython
            Invoke-NativeChecked $venvPython (@("-m", "pytest") + $ActionArgs) "Tests failed"
        }
        "web-build" {
            if (-not (Test-ExternalCommand "pnpm")) { throw "pnpm is not available on PATH." }
            Invoke-NativeChecked "pnpm" @("--dir", "web", "build") "Web build failed"
        }
        "clean" { Remove-DisposableCaches }
        "jetson" {
            $jetson = Join-Path $repoRoot "tools\jetson.ps1"
            & $jetson @ActionArgs
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
    }
}
finally {
    Pop-Location
}
