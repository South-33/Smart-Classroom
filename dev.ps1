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
    [ValidateSet("help", "doctor", "check", "validate", "desktop", "client", "test", "verify", "web-build", "clean", "link", "jetson")]
    [string]$Action = "help",

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$ActionArgs = @()
)

$ErrorActionPreference = "Stop"
$repoRoot = $PSScriptRoot
$venvPython = Join-Path $repoRoot ".venv\Scripts\python.exe"
$src = Join-Path $repoRoot "pipeline\src"
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$src;$($env:PYTHONPATH)" } else { $src }

function Show-Help {
    Write-Host "SmartCampus developer helper"
    Write-Host ""
    Write-Host "  .\dev.ps1 doctor              Check the local development environment"
    Write-Host "  .\dev.ps1 check               Validate the canonical production pipeline"
    Write-Host "  .\dev.ps1 validate replay ...     Replay recorded video through production inference"
    Write-Host "  .\dev.ps1 validate profile ...    Run the named workload regression profile"
    Write-Host "  .\dev.ps1 validate capacity ...   Measure synthetic pipeline capacity"
    Write-Host "  .\dev.ps1 validate enrollment ... Compare enrollment template strategies"
    Write-Host "  .\dev.ps1 validate record ...     Record synchronized doorway cameras"
    Write-Host "  .\dev.ps1 validate passage ...    Replay raw video through passage logic"
    Write-Host "  .\dev.ps1 validate inspect ...    Build the synchronized replay viewer"
    Write-Host "  .\dev.ps1 desktop             Launch the Tauri desktop UI"
    Write-Host "  smartcampus                    Launch the configured Jetson desktop UI globally (after ui/remote/install_command.ps1)"
    Write-Host "  .\dev.ps1 desktop --remote <tailscale-ip-or-name>  Repo-local remote desktop UI"
    Write-Host "  .\dev.ps1 test [pytest args]   Run tests in the repo virtual environment"
    Write-Host "  .\dev.ps1 verify              Check Python, web, desktop, and native Tauri code"
    Write-Host "  .\dev.ps1 web-build           Build the hosted enrollment web app"
    Write-Host "  .\dev.ps1 clean               Remove disposable caches and build output"
    Write-Host "  .\dev.ps1 link status         Show offline Jetson link adapters"
    Write-Host "  .\dev.ps1 link ethernet       Set Ethernet to laptop 192.168.77.1/24"
    Write-Host "  .\dev.ps1 link usb            Set Jetson USB/RNDIS to 192.168.55.100/24"
    Write-Host "  .\dev.ps1 link dhcp           Restore the Ethernet adapter to DHCP"
    Write-Host "  .\dev.ps1 jetson deploy       Sync, verify hardware, and reload all SmartCampus services"
    Write-Host "  .\dev.ps1 jetson check        Verify the current Jetson and cameras"
    Write-Host "  .\dev.ps1 jetson doctor       Diagnose SSH and remote checkout setup"
    Write-Host "  .\dev.ps1 jetson health       Check services, acceleration, cameras, IPC, and telemetry"
    Write-Host "  .\dev.ps1 jetson diagnose     Capture a deep read-only resource/stack snapshot"
    Write-Host "  .\dev.ps1 jetson soak ...     Qualify live throughput and long-run stability"
    Write-Host "  .\dev.ps1 jetson profile      Run canonical replay regression gates on the Jetson (args optional)"
    Write-Host "  .\dev.ps1 jetson capacity ... Run synthetic pipeline capacity checks"
    Write-Host "  .\dev.ps1 jetson verify-restarts  Verify engine/UI restart isolation"
    Write-Host "  .\dev.ps1 jetson help         Show all Jetson commands"
}

function Require-VenvPython {
    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        throw "Missing repo environment: $venvPython`nSee README.md for local setup."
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

function Invoke-PythonTests {
    param([string[]]$PytestArgs = @())
    Require-VenvPython
    Write-Host "Checking Python static analysis and tests..."
    Invoke-NativeChecked $venvPython @("-m", "pyflakes", "pipeline", "jetson", "ui") "Python static checks failed"
    Invoke-NativeChecked $venvPython (@("-m", "pytest") + $PytestArgs) "Tests failed"
}

function Invoke-Verify {
    if ($ActionArgs.Count) { throw "Usage: .\dev.ps1 verify (use test for targeted pytest arguments)" }
    Require-VenvPython
    foreach ($command in @("pnpm", "cargo")) {
        if (-not (Test-ExternalCommand $command)) { throw "$command is required for full local verification." }
    }
    Invoke-PythonTests
    foreach ($project in @("web", "ui/desktop")) {
        Write-Host "Checking $project tests and build (including typechecks)..."
        Invoke-NativeChecked "pnpm" @("--dir", $project, "test") "$project tests failed"
        Invoke-NativeChecked "pnpm" @("--dir", $project, "build") "$project build failed"
    }
    Write-Host "Checking native Tauri code..."
    Invoke-NativeChecked "cargo" @("check", "--locked", "--manifest-path", "ui/desktop/src-tauri/Cargo.toml") "Native Tauri check failed"
    Write-Host "All local verification checks passed."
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

    foreach ($path in @("config.json", "web\package.json", "jetson\deploy\jetson.ps1")) {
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
    foreach ($relative in @(".pytest_cache", "tmp", "web\dist", "ui\desktop\dist", "ui\desktop\src-tauri\target")) {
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

    $legacyTools = Join-Path $repoRoot "tools"
    if (Test-Path -LiteralPath $legacyTools -PathType Container) {
        $remainingFiles = @(Get-ChildItem -LiteralPath $legacyTools -Recurse -File -Force -ErrorAction SilentlyContinue)
        if (-not $remainingFiles.Count) {
            Write-Host "Removing empty legacy tools directory"
            Remove-Item -LiteralPath $legacyTools -Recurse -Force
        }
    }
}

function Test-IsAdministrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Find-UsbEthernetAdapter {
    return Get-NetAdapter -IncludeHidden -ErrorAction SilentlyContinue |
        Where-Object { $_.InterfaceDescription -match "Remote NDIS|RNDIS|USB.*Ethernet" } |
        Sort-Object @{ Expression = { $_.Status -eq "Up" }; Descending = $true } |
        Select-Object -First 1
}

function Test-TcpPort {
    param([string]$HostName, [int]$Port, [int]$TimeoutMilliseconds = 500)
    $client = [Net.Sockets.TcpClient]::new()
    try {
        $pending = $client.BeginConnect($HostName, $Port, $null, $null)
        if (-not $pending.AsyncWaitHandle.WaitOne($TimeoutMilliseconds, $false)) { return $false }
        $client.EndConnect($pending)
        return $true
    }
    catch { return $false }
    finally { $client.Dispose() }
}

function Set-StaticLinkAddress {
    param([string]$AdapterName, [string]$Address)
    if (-not (Test-IsAdministrator)) {
        throw "Changing adapter addresses requires an Administrator PowerShell."
    }
    $adapter = Get-NetAdapter -Name $AdapterName -ErrorAction Stop
    Write-Host ("Configuring {0} ({1})" -f $adapter.Name, $adapter.InterfaceDescription)
    Set-NetIPInterface -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -Dhcp Disabled -ErrorAction Stop
    Get-NetIPAddress -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -ne $Address } |
        Remove-NetIPAddress -Confirm:$false -ErrorAction SilentlyContinue
    if (-not (Get-NetIPAddress -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -IPAddress $Address -ErrorAction SilentlyContinue)) {
        New-NetIPAddress -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -IPAddress $Address -PrefixLength 24 -ErrorAction Stop | Out-Null
    }
    Set-DnsClientServerAddress -InterfaceIndex $adapter.ifIndex -ResetServerAddresses -ErrorAction SilentlyContinue
    Write-Host "Configured $($adapter.Name) as $Address/24 with no gateway."
}

function Invoke-Link {
    $mode = if ($ActionArgs.Count) { $ActionArgs[0].ToLowerInvariant() } else { "status" }
    $adapterOverride = if ($ActionArgs.Count -ge 2) { $ActionArgs[1] } else { $null }
    switch ($mode) {
        "status" {
            Get-NetAdapter -IncludeHidden -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -eq "Ethernet" -or $_.InterfaceDescription -match "Remote NDIS|RNDIS|USB.*Ethernet" } |
                Select-Object Name, InterfaceDescription, Status, LinkSpeed |
                Format-Table -AutoSize
            foreach ($target in @("192.168.77.2", "192.168.55.1")) {
                $reachable = Test-TcpPort -HostName $target -Port 22
                Write-Host ("SSH {0,-15}: {1}" -f $target, $(if ($reachable) { "reachable" } else { "not reachable" }))
            }
        }
        "ethernet" {
            Set-StaticLinkAddress -AdapterName $(if ($adapterOverride) { $adapterOverride } else { "Ethernet" }) -Address "192.168.77.1"
            Write-Host 'Use: $env:SMARTCAMPUS_JETSON_HOST="192.168.77.2"; .\dev.ps1 jetson doctor'
        }
        "usb" {
            $adapter = if ($adapterOverride) { Get-NetAdapter -Name $adapterOverride -ErrorAction Stop } else { Find-UsbEthernetAdapter }
            if ($null -eq $adapter) {
                throw "No Jetson USB/RNDIS adapter found. Connect a data-capable cable to the Jetson USB-C device-mode port first."
            }
            Set-StaticLinkAddress -AdapterName $adapter.Name -Address "192.168.55.100"
            Write-Host 'Use: $env:SMARTCAMPUS_JETSON_HOST="192.168.55.1"; .\dev.ps1 jetson doctor'
        }
        "dhcp" {
            if (-not (Test-IsAdministrator)) { throw "Restoring DHCP requires an Administrator PowerShell." }
            $adapterName = if ($adapterOverride) { $adapterOverride } else { "Ethernet" }
            $adapter = Get-NetAdapter -Name $adapterName -ErrorAction Stop
            Get-NetIPAddress -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue |
                Where-Object { $_.PrefixOrigin -eq "Manual" } |
                Remove-NetIPAddress -Confirm:$false -ErrorAction SilentlyContinue
            Set-NetIPInterface -InterfaceIndex $adapter.ifIndex -AddressFamily IPv4 -Dhcp Enabled -ErrorAction Stop
            Set-DnsClientServerAddress -InterfaceIndex $adapter.ifIndex -ResetServerAddresses -ErrorAction SilentlyContinue
            Write-Host "Restored DHCP on $($adapter.Name)."
        }
        default { throw "Usage: .\dev.ps1 link status|ethernet|usb|dhcp [adapter name]" }
    }
}

Push-Location $repoRoot
try {
    switch ($Action) {
        "help" { Show-Help }
        "doctor" { Invoke-Doctor }
        "check" {
            Require-VenvPython
            Invoke-NativeChecked $venvPython @("-m", "smartcampus.pipeline_contract", "--config", "config.json") "Pipeline contract check failed"
        }
        "validate" {
            Require-VenvPython
            $validationAction = if ($ActionArgs.Count) { $ActionArgs[0].ToLowerInvariant() } else { "profile" }
            $validationArgs = if ($ActionArgs.Count -gt 1) { @($ActionArgs[1..($ActionArgs.Count - 1)]) } else { @() }
            $validationScript = switch ($validationAction) {
                "replay" { "pipeline/validation/run_production_replay.py" }
                "profile" { "pipeline/validation/run_workload_profile.py" }
                "capacity" { "pipeline/validation/measure_pipeline_capacity.py" }
                "enrollment" { "pipeline/src/smartcampus/face/validation/evaluate_enrollment_templates.py" }
                "record" { "pipeline/src/smartcampus/cameras/validation/record_dual_camera_dataset.py" }
                "passage" { "pipeline/src/smartcampus/passage/validation/replay_passage_dataset.py" }
                "inspect" { "pipeline/validation/inspect_production_replay.py" }
                default { throw "Usage: .\dev.ps1 validate replay|profile|capacity|enrollment|record|passage|inspect [args]" }
            }
            Invoke-NativeChecked $venvPython (@($validationScript) + $validationArgs) "Validation command failed"
        }
        "desktop" {
            $desktopLauncher = Join-Path $repoRoot "ui\desktop\launch.ps1"
            & $desktopLauncher @ActionArgs
            if ($LASTEXITCODE -ne 0) { throw "Desktop UI failed with exit code $LASTEXITCODE" }
        }
        "client" {
            # Compatibility alias for older local scripts; `desktop` is canonical.
            $desktopLauncher = Join-Path $repoRoot "ui\desktop\launch.ps1"
            & $desktopLauncher @ActionArgs
            if ($LASTEXITCODE -ne 0) { throw "Desktop UI failed with exit code $LASTEXITCODE" }
        }
        "test" {
            Invoke-PythonTests -PytestArgs $ActionArgs
        }
        "verify" { Invoke-Verify }
        "web-build" {
            if (-not (Test-ExternalCommand "pnpm")) { throw "pnpm is not available on PATH." }
            Invoke-NativeChecked "pnpm" @("--dir", "web", "build") "Web build failed"
        }
        "clean" { Remove-DisposableCaches }
        "link" { Invoke-Link }
        "jetson" {
            $jetson = Join-Path $repoRoot "jetson\deploy\jetson.ps1"
            & $jetson @ActionArgs
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
    }
}
finally {
    Pop-Location
}
