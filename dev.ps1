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
    [ValidateSet("help", "setup", "doctor", "check", "validate", "desktop", "test", "verify", "web-build", "clean", "link", "jetson")]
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
    Write-Host "  .\dev.ps1 setup [auto|gpu|cpu] Install/update the local Python environment; auto uses NVIDIA CUDA when available"
    Write-Host "  .\dev.ps1 doctor              Check the local development environment"
    Write-Host "  .\dev.ps1 check               Validate the canonical production pipeline"
    Write-Host "  .\dev.ps1 validate replay ...     Replay recorded video through production inference"
    Write-Host "  .\dev.ps1 validate profile ...    Run the named workload regression profile"
    Write-Host "  .\dev.ps1 validate capacity ...   Measure synthetic pipeline capacity"
    Write-Host "  .\dev.ps1 validate remote ...     Exercise both remote previews during a Jetson soak"
    Write-Host "  .\dev.ps1 validate enrollment ... Compare enrollment template strategies"
    Write-Host "  .\dev.ps1 validate record ...     Record synchronized doorway cameras"
    Write-Host "  .\dev.ps1 validate body-reid ...  Run historical spent Body ReID evidence"
    Write-Host "  .\dev.ps1 validate continuity-rescue ...  Gate event-triggered learned continuity rescue on current-tracker residuals"
    Write-Host "  .\dev.ps1 validate continuity-harvest ... Harvest/freeze tagged current-tracker rescue evidence"
    Write-Host "  .\dev.ps1 validate passage ...    ACTIVE Passage model-development loop; start with docs/passage.md"
    Write-Host "      status                         Show goal, loop, synthetic coverage, gaps, and working surface"
    Write-Host "      reconstruct --help             Turn one reviewed real failure into a synthetic-family work item"
    Write-Host "      curriculum --help              Inspect/generate synthetic world coverage without training"
    Write-Host "      train --help                   Train/evaluate bbox+pose Passage models"
    Write-Host "      evaluate-synthetic --help      Score a checkpoint on independent synthetic worlds/families"
    Write-Host "      audit-synthetic --help         Audit detector/tracker/lifecycle synthetic coverage without a model"
    Write-Host "      replay-installed --help        Replay reviewed real recordings through the production observation path"
    Write-Host "      evaluate-installed --help      Score model probabilities on reviewed real lifecycle windows"
    Write-Host "      benchmark-installed --help     Compare one explicit installed-camera suite"
    Write-Host "  .\dev.ps1 validate video inspect ... Agent-first real-recording failure inspection"
    Write-Host "  .\dev.ps1 validate passage-history ...  Legacy retired replay only"
    Write-Host "  .\dev.ps1 validate pilot-passage ...     LEGACY Sep-18 prospective evidence/qualification compatibility only"
    Write-Host "  .\dev.ps1 validate inspect ...    Build the synchronized replay viewer"
    Write-Host "  .\dev.ps1 validate video inspect ... Fast adaptive recording investigation for agents; use --mode blind for holdouts"
    Write-Host "  .\dev.ps1 desktop             Launch the Tauri desktop UI"
    Write-Host "  smartcampus                    Launch the configured Jetson desktop UI globally (after ui/remote/install_command.ps1)"
    Write-Host "  .\dev.ps1 desktop --remote <tailscale-ip-or-name>  Repo-local remote desktop UI"
    Write-Host "  .\dev.ps1 test [pytest args]   Run tests in the repo virtual environment"
    Write-Host "      Example: .\dev.ps1 test pipeline/tests/test_production_replay.py -q"
    Write-Host "  .\dev.ps1 verify              Check Python, web, desktop, and native Tauri code"
    Write-Host "  .\dev.ps1 web-build           Build the hosted enrollment web app"
    Write-Host "  .\dev.ps1 clean               Remove disposable caches and build output"
    Write-Host "  .\dev.ps1 link status         Show offline Jetson link adapters"
    Write-Host "  .\dev.ps1 link ethernet       Set Ethernet to laptop 192.168.77.1/24"
    Write-Host "  .\dev.ps1 link usb            Set Jetson USB/RNDIS to 192.168.55.100/24"
    Write-Host "  .\dev.ps1 link dhcp           Restore the Ethernet adapter to DHCP"
    Write-Host "  .\dev.ps1 jetson deploy       Sync, verify hardware, and reload all SmartCampus services"
    Write-Host "  .\dev.ps1 jetson alignment    Verify deployed source bytes match the current pushed commit"
    Write-Host "  .\dev.ps1 jetson engine-deploy <paths...>    Sync engine Python only and restart only the engine"
    Write-Host "  .\dev.ps1 jetson check        Verify the current Jetson and cameras"
    Write-Host "  .\dev.ps1 jetson doctor       Diagnose SSH and remote checkout setup"
    Write-Host "  .\dev.ps1 jetson health       Check services, acceleration, cameras, IPC, and telemetry"
    Write-Host "  .\dev.ps1 jetson diagnose     Capture a deep read-only resource/stack snapshot"
    Write-Host "  .\dev.ps1 jetson continuity-harvest ...  Freeze and summarize closed continuity-candidate evidence"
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

function Test-NvidiaGpu {
    if (-not (Test-ExternalCommand "nvidia-smi")) { return $false }
    & nvidia-smi --query-gpu=name --format=csv,noheader 1>$null 2>$null
    return $LASTEXITCODE -eq 0
}

function Invoke-LocalSetup {
    $mode = if ($ActionArgs.Count) { [string]$ActionArgs[0] } else { "auto" }
    if ($ActionArgs.Count -gt 1 -or $mode.ToLowerInvariant() -notin @("auto", "gpu", "cpu")) {
        throw "Usage: .\dev.ps1 setup [auto|gpu|cpu]"
    }

    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        if (-not (Test-ExternalCommand "python")) { throw "python is not available on PATH." }
        Write-Host "Creating .venv..."
        Invoke-NativeChecked "python" @("-m", "venv", ".venv") "Could not create the repo virtual environment"
    }

    $hasNvidia = Test-NvidiaGpu
    $useGpu = switch ($mode.ToLowerInvariant()) {
        "gpu" { $true }
        "cpu" { $false }
        default { $hasNvidia }
    }
    if ($useGpu -and -not $hasNvidia) {
        throw "GPU setup was requested, but nvidia-smi did not find a usable NVIDIA GPU. Use '.\dev.ps1 setup cpu' for a CPU-only environment."
    }

    Invoke-NativeChecked $venvPython @("-m", "pip", "install", "--disable-pip-version-check", "--upgrade", "pip") "pip upgrade failed"

    $targetTag = if ($useGpu) { "+cu130" } else { "+cpu" }
    $torchTag = @(& $venvPython -c "import torch, torchvision; print(torch.__version__); print(torchvision.__version__)" 2>$null)
    $torchReady = (
        $LASTEXITCODE -eq 0 -and
        $torchTag.Count -eq 2 -and
        [string]$torchTag[0] -like "2.14.0$targetTag*" -and
        [string]$torchTag[1] -like "0.29.0$targetTag*"
    )
    if (-not $torchReady) {
        $indexUrl = if ($useGpu) { "https://download.pytorch.org/whl/cu130" } else { "https://download.pytorch.org/whl/cpu" }
        $backendName = if ($useGpu) { "CUDA 13.0" } else { "CPU" }
        Write-Host "Installing PyTorch 2.14 $backendName wheels..."
        # Swap only the backend-specific wheels. The normal project install
        # below owns shared Python dependencies and avoids needless churn.
        Invoke-NativeChecked $venvPython @(
            "-m", "pip", "install", "--disable-pip-version-check", "--force-reinstall", "--no-deps",
            "torch==2.14.0", "torchvision==0.29.0", "--index-url", $indexUrl
        ) "$backendName PyTorch install failed"
    }
    else {
        Write-Host ("PyTorch backend already correct: {0}, {1}" -f $torchTag[0], $torchTag[1])
    }

    Write-Host "Installing SmartCampus local dependencies..."
    Invoke-NativeChecked $venvPython @("-m", "pip", "install", "--disable-pip-version-check", "-e", ".[prototype,desktop,test]") "SmartCampus dependency install failed"
    Invoke-NativeChecked $venvPython @("-m", "pip", "check", "--disable-pip-version-check") "Python dependency consistency check failed"

    Invoke-NativeChecked $venvPython @(
        "-c",
        "import torch; print('PyTorch    : ' + torch.__version__); print('Device     : ' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'))"
    ) "PyTorch verification failed"
    if ($useGpu) {
        Invoke-NativeChecked $venvPython @("-c", "import torch; assert torch.cuda.is_available(), 'CUDA wheels are installed but CUDA is unavailable; check the NVIDIA driver'") "CUDA verification failed"
    }
    Write-Host "Local Python environment is ready. Run '.\dev.ps1 doctor' for the full check."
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

function Invoke-NativeJsonChecked {
    param(
        [string]$Program,
        [string[]]$Arguments,
        [string]$FailureMessage
    )
    $output = @(& $Program @Arguments)
    if ($LASTEXITCODE -ne 0) {
        throw "$FailureMessage (exit $LASTEXITCODE)"
    }
    try {
        return (($output -join "`n") | ConvertFrom-Json)
    }
    catch {
        throw "$FailureMessage (command did not return valid JSON): $($_.Exception.Message)"
    }
}

function Invoke-PythonTests {
    param([string[]]$PytestArgs = @())
    Require-VenvPython

    # `pipeline` is itself a broad pytest target. Combining it with one test file
    # looks targeted but still runs the whole pipeline tree, which is slow and can
    # collide with another run. Fail closed on that easy mistake.
    $hasBroadPipelineTarget = $PytestArgs -contains "pipeline"
    $hasSpecificPipelineTest = @($PytestArgs | Where-Object {
        $_ -match '^pipeline[\/].+\.py(?:::.*)?$'
    }).Count -gt 0
    if ($hasBroadPipelineTarget -and $hasSpecificPipelineTest) {
        throw "Do not combine the broad 'pipeline' pytest target with a specific pipeline test. For one file use: .\dev.ps1 test pipeline/tests/<test_file>.py -q"
    }

    Write-Host "Checking Python static analysis and tests..."
    $specificPythonTargets = @(
        $PytestArgs |
            Where-Object { $_ -match '\.py(?:::.*)?$' } |
            ForEach-Object { ($_ -replace '::.*$', '') } |
            Select-Object -Unique
    )
    if ($specificPythonTargets.Count -gt 0) {
        # A targeted pytest run should stay targeted. Full repository pyflakes
        # remains part of unscoped `test` and `verify`, while focused iterations
        # check the files they named instead of paying the whole-repo scan cost.
        Invoke-NativeChecked $venvPython (@("-m", "pyflakes") + $specificPythonTargets) "Targeted Python static checks failed"
    }
    else {
        # Walking all of ui also walks node_modules/build trees. Check owned
        # Python files, including new untracked source. Keep the file discovery in
        # PowerShell so Python source never has to survive Windows `-c` quoting.
        # Run pyflakes in bounded batches to stay below command-line length limits.
        $pythonSources = @(
            & git ls-files --cached --others --exclude-standard -- pipeline jetson ui |
                Where-Object { $_ -like '*.py' -and (Test-Path -LiteralPath $_ -PathType Leaf) } |
                Sort-Object -Unique
        )
        if ($LASTEXITCODE -ne 0) {
            throw "Python source discovery failed (exit $LASTEXITCODE)"
        }
        Write-Host ("Static check: {0} repository Python files" -f $pythonSources.Count)
        $batchSize = 100
        for ($offset = 0; $offset -lt $pythonSources.Count; $offset += $batchSize) {
            $end = [Math]::Min($offset + $batchSize - 1, $pythonSources.Count - 1)
            Invoke-NativeChecked $venvPython (@("-m", "pyflakes") + $pythonSources[$offset..$end]) "Python static checks failed"
        }
    }
    Invoke-NativeChecked $venvPython (@("-m", "pytest") + $PytestArgs) "Tests failed"
}

function Invoke-Verify {
    if ($ActionArgs.Count) { throw "Usage: .\dev.ps1 verify (use test for targeted pytest arguments)" }
    Require-VenvPython

    # Python, web, desktop, and Rust are independent verification domains. A
    # failure in one should not hide the others and force another full slow run
    # just to discover the next problem. Keep every gate fail-closed, but report
    # all failures together at the end.
    $failures = [System.Collections.Generic.List[string]]::new()
    $runStep = {
        param(
            [string]$Name,
            [scriptblock]$Operation
        )
        try {
            & $Operation
            Write-Host ("{0}: PASS" -f $Name)
        }
        catch {
            $message = $_.Exception.Message
            $failures.Add(("{0}: {1}" -f $Name, $message))
            Write-Warning ("{0}: FAIL - {1}" -f $Name, $message)
        }
    }

    & $runStep "Python" { Invoke-PythonTests }

    $hasPnpm = Test-ExternalCommand "pnpm"
    if (-not $hasPnpm) {
        $failures.Add("JavaScript: pnpm is required for web and desktop verification")
    }
    else {
        foreach ($project in @("web", "ui/desktop")) {
            Write-Host "Checking $project tests and build (including typechecks)..."
            & $runStep "$project tests" {
                Invoke-NativeChecked "pnpm" @("--dir", $project, "test") "$project tests failed"
            }
            & $runStep "$project build" {
                Invoke-NativeChecked "pnpm" @("--dir", $project, "build") "$project build failed"
            }
        }
    }

    if (-not (Test-ExternalCommand "cargo")) {
        $failures.Add("Native Tauri: cargo is required for native verification")
    }
    else {
        Write-Host "Checking native Tauri code..."
        & $runStep "Native Tauri" {
            Invoke-NativeChecked "cargo" @("check", "--locked", "--manifest-path", "ui/desktop/src-tauri/Cargo.toml") "Native Tauri check failed"
        }
    }

    if ($failures.Count) {
        throw ("Local verification failed:`n - " + ($failures -join "`n - "))
    }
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
        $torchStatus = @(& $venvPython -c "import json, torch; print(json.dumps({'version':torch.__version__,'cuda_available':torch.cuda.is_available(),'cuda_build':torch.version.cuda,'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))" 2>$null)
        if ($LASTEXITCODE -eq 0 -and $torchStatus.Count) {
            $torch = (($torchStatus -join "`n") | ConvertFrom-Json)
            $torchDevice = if ($torch.cuda_available) { $torch.device } else { "CPU only" }
            $torchCuda = if ($torch.cuda_build) { $torch.cuda_build } else { "none" }
            Write-Host ("PyTorch    : {0}; {1}; CUDA build {2}" -f $torch.version, $torchDevice, $torchCuda)
            if ((Test-NvidiaGpu) -and -not $torch.cuda_available) {
                if ($torch.cuda_build) {
                    $failures.Add("CUDA PyTorch is installed but cannot use the NVIDIA GPU; check the driver or run '.\dev.ps1 setup gpu'")
                }
                else {
                    Write-Warning "Using CPU PyTorch despite an available NVIDIA GPU. If CPU mode was not intentional, run '.\dev.ps1 setup gpu'."
                }
            }
        }
        else {
            $failures.Add("PyTorch is not importable from .venv")
        }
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
        try {
            Remove-Item -LiteralPath $resolved -Recurse -Force -ErrorAction Stop
        }
        catch [System.UnauthorizedAccessException] {
            Write-Warning "Could not fully remove generated path because a file is in use: $resolved"
        }
        catch [System.IO.IOException] {
            Write-Warning "Could not fully remove generated path because a file is in use: $resolved"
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
        "setup" { Invoke-LocalSetup }
        "doctor" { Invoke-Doctor }
        "check" {
            Require-VenvPython
            Invoke-NativeChecked $venvPython @("-m", "smartcampus.pipeline_contract", "--config", "config.json") "Pipeline contract check failed"
        }
        "validate" {
            Require-VenvPython
            $validationAction = if ($ActionArgs.Count) { $ActionArgs[0].ToLowerInvariant() } else { "profile" }
            [string[]]$validationArgs = if ($ActionArgs.Count -gt 1) {
                @($ActionArgs[1..($ActionArgs.Count - 1)] | ForEach-Object { [string]$_ })
            }
            else {
                @()
            }
            if ($validationAction -eq "pilot-passage") {
                $pilotSubcommand = if ($validationArgs.Count -gt 0) { [string]$validationArgs[0] } else { "" }
                $activeProspectivePolicy = $null
                if ($pilotSubcommand.ToLowerInvariant() -in @("cycle", "policy-status", "prospective-status", "acceptance-status", "opportunities", "idle-cleanup-plan", "reject-successor")) {
                    . (Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_policy.ps1")
                    $activeProspectivePolicy = Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "status") {
                    $statusCompact = $false
                    if ($validationArgs.Count -gt 1) {
                        $statusArgs = @($validationArgs[1..($validationArgs.Count - 1)])
                        if ($statusArgs.Count -ne 1 -or [string]$statusArgs[0] -ine "-Compact") {
                            throw "pilot-passage status accepts only -Compact."
                        }
                        $statusCompact = $true
                    }
                    $statusScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_status.ps1"
                    $statusInvokeArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $statusScript)
                    if ($statusCompact) { $statusInvokeArgs += "-Compact" }
                    Invoke-NativeChecked "powershell" $statusInvokeArgs "Pilot passage status failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "idle-cleanup-plan") {
                    if ($validationArgs.Count -gt 1) {
                        throw "pilot-passage idle-cleanup-plan takes no arguments."
                    }
                    $frozenDir = "pipeline/validation/experiments/passage_research/frozen"
                    $policy = [string]$activeProspectivePolicy.path
                    Invoke-NativeChecked $venvPython @(
                        "-m", "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness",
                        "prospective-idle-cleanup-plan",
                        "--frozen-dir", $frozenDir,
                        "--policy", $policy
                    ) "Prospective pilot idle cleanup planning failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "cycle") {
                    $cycleCompact = $false
                    if ($validationArgs.Count -gt 1) {
                        $cycleArgs = @($validationArgs[1..($validationArgs.Count - 1)])
                        if ($cycleArgs.Count -eq 1 -and [string]$cycleArgs[0] -ieq "-Compact") {
                            $cycleCompact = $true
                        }
                        else {
                            throw "pilot-passage cycle accepts only -Compact. Use audit-cycle or positive-cycle for custom paths/options."
                        }
                    }
                    $preserveScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_audit_preserve.ps1"
                    $prospectiveScoutScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_prospective_audit_scout.ps1"
                    $transferScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_recording_transfer.ps1"
                    $reviewEvidenceHelper = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_review_evidence.ps1"
                    $agentHandoffHelper = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_agent_handoff.ps1"
                    $passageReviewRoot = Join-Path $repoRoot "output\passage_validation"
                    if (-not (Test-Path -LiteralPath $reviewEvidenceHelper -PathType Leaf)) {
                        throw "Pilot passage review-evidence helper is missing: $reviewEvidenceHelper"
                    }
                    if (-not (Test-Path -LiteralPath $agentHandoffHelper -PathType Leaf)) {
                        throw "Pilot passage agent-handoff helper is missing: $agentHandoffHelper"
                    }
                    . $reviewEvidenceHelper
                    . $agentHandoffHelper
                    $prospectivePolicy = [string]$activeProspectivePolicy.path
                    $policyStatus = Invoke-NativeJsonChecked "powershell" @(
                        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
                        "policy-status", "-Policy", $prospectivePolicy
                    ) "Pilot passage live audit-policy status failed"
                    $scheduleProjection = $null
                    if ([double]$policyStatus.live.interval_seconds -gt 0.0) {
                        $projectionArgs = @(
                            "-m", "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness",
                            "audit-schedule-projection",
                            "--observed-at-utc", ([string]$policyStatus.live.observed_at_utc),
                            "--next-deadline-seconds", ([string]$policyStatus.live.next_validation_audit_seconds),
                            "--interval-seconds", ([string]$policyStatus.live.interval_seconds),
                            "--duration-seconds", ([string]$policyStatus.live.duration_seconds),
                            "--jitter-seconds", ([string]$policyStatus.live.jitter_seconds),
                            "--local-utc-offset-minutes", ([string]$policyStatus.live.local_utc_offset_minutes)
                        )
                        foreach ($weekday in @($policyStatus.live.iso_weekdays)) {
                            $projectionArgs += @("--iso-weekday", ([string]$weekday))
                        }
                        foreach ($window in @($policyStatus.live.local_time_windows)) {
                            $projectionArgs += @("--local-time-window", ([string]$window))
                        }
                        $scheduleProjection = Invoke-NativeJsonChecked $venvPython $projectionArgs "Pilot passage in-scope audit projection failed"
                    }
                    # Preservation is chronological and activity-blind. Candidate-blind motion/
                    # pose screening is navigation only, so the normal catch-up path does not
                    # spend time rendering every saved frame for every audit.
                    $audit = Invoke-NativeJsonChecked "powershell" @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $preserveScript) "Pilot passage audit cycle failed"
                    $prospectiveStatus = Invoke-NativeJsonChecked $venvPython @(
                        "-m", "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness",
                        "prospective-audit-status",
                        "--frozen-dir", (Join-Path $repoRoot "pipeline\validation\experiments\passage_research\frozen"),
                        "--policy", $prospectivePolicy
                    ) "Prospective pilot audit status failed"
                    # Never let current live-state drift block preservation of already closed
                    # evidence. Preserve first, then fail closed before qualification/review so
                    # the off-contract capture remains available for chronological disposition.
                    # A frozen cohort closure intentionally permits interval=0 after every
                    # pre-pause audit has been preserved. That is a healthy terminal collection
                    # state, not live-policy drift. Any new audit after the closure fails closed
                    # here and must be assigned to a new prospective policy before review.
                    $collectionClosure = $prospectiveStatus.collection_closure
                    $pausedClosedCohort = (
                        $null -ne $collectionClosure -and
                        [bool]$collectionClosure.resume_requires_new_prospective_policy -and
                        [double]$policyStatus.live.interval_seconds -eq 0.0 -and
                        -not [bool]$policyStatus.live.validation_audit_active -and
                        [int]$audit.summary.new_session_count -eq 0
                    )
                    if (-not [bool]$policyStatus.conformant -and -not $pausedClosedCohort) {
                        $preserved = if ($null -ne $audit.preservation_artifact) { [string]$audit.preservation_artifact.path } else { "none" }
                        throw "Live recorder audit policy does not match the frozen prospective contract after preservation (artifact=$preserved): $(@($policyStatus.mismatches) -join '; ')"
                    }

                    # The stopping rule is driven by positive camera-only truth, not by proving
                    # every quiet five-minute audit negative as it arrives. Scout the immutable
                    # preservation queue first. This leaves cohort membership untouched and
                    # avoids rendering every saved frame until a session is worth immediate
                    # positive review or the target-reaching cutoff needs exhaustive cleanup.
                    $prospectiveScout = Invoke-NativeJsonChecked "powershell" @(
                        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $prospectiveScoutScript
                    ) "Prospective pilot camera-only scout failed"
                    # Refresh after preservation/scouting so the compact cycle result reports
                    # the current evidence state. Scouting itself never changes that state.
                    $prospectiveStatus = Invoke-NativeJsonChecked $venvPython @(
                        "-m", "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness",
                        "prospective-audit-status",
                        "--frozen-dir", (Join-Path $repoRoot "pipeline\validation\experiments\passage_research\frozen"),
                        "--policy", $prospectivePolicy
                    ) "Prospective pilot audit status refresh failed"
                    $idleCleanup = Invoke-NativeJsonChecked $venvPython @(
                        "-m", "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness",
                        "prospective-idle-cleanup-plan",
                        "--frozen-dir", (Join-Path $repoRoot "pipeline\validation\experiments\passage_research\frozen"),
                        "--policy", $prospectivePolicy
                    ) "Prospective pilot idle cleanup planning failed"
                    $scoutReviewSessions = @($prospectiveScout.review_sessions)
                    $hasScoutReviewWork = (
                        [int]$prospectiveScout.review_launch_count -gt 0 -or
                        $scoutReviewSessions.Count -gt 0
                    )

                    # Surface resumable exhaustive-review debt without running the
                    # expensive review preparation path. The checklist is
                    # disposable, so trust its counts only while it remains bound
                    # to the exact current review-index SHA.
                    $reviewDebt = $null
                    if ($null -ne $idleCleanup.next_item) {
                        $cleanupSessionId = [string]$idleCleanup.next_item.session_id
                        if ($cleanupSessionId -match '^(\d{8})_(\d{6})_[A-Za-z0-9]+$') {
                            $cleanupStamp = "$($Matches[1])_$($Matches[2])"
                            $legacyCleanupReviewDir = Join-Path $repoRoot "output\passage_validation\prospective_audit_review_${cleanupStamp}_${cleanupStamp}_every_frame_v1"
                            $compactCleanupReviewDir = Join-Path $repoRoot "output\passage_validation\prospective_audit_review_${cleanupStamp}_${cleanupStamp}_every_frame_v2"
                            $cleanupReviewDir = if (Test-Path -LiteralPath (Join-Path $legacyCleanupReviewDir "index.json") -PathType Leaf) {
                                $legacyCleanupReviewDir
                            } elseif (Test-Path -LiteralPath (Join-Path $compactCleanupReviewDir "index.json") -PathType Leaf) {
                                $compactCleanupReviewDir
                            } elseif (Test-Path -LiteralPath $legacyCleanupReviewDir) {
                                $legacyCleanupReviewDir
                            } else {
                                $compactCleanupReviewDir
                            }
                            $cleanupReviewIndex = Join-Path $cleanupReviewDir "index.json"
                            $cleanupReviewProgress = Join-Path $cleanupReviewDir "review_progress.json"
                            if (Test-Path -LiteralPath $cleanupReviewIndex -PathType Leaf) {
                                $indexJson = Get-Content -LiteralPath $cleanupReviewIndex -Raw | ConvertFrom-Json
                                $indexReviewUnits = @(Get-PilotCanonicalReviewUnits -Segments @($indexJson.segments))
                                $reviewUnitCounts = @(
                                    $indexJson.segments | ForEach-Object {
                                        if ($null -ne $_.review_units -and @($_.review_units).Count -gt 0) { @($_.review_units).Count }
                                        else { @($_.pages).Count }
                                    }
                                )
                                $pageCount = [int](($reviewUnitCounts | Measure-Object -Sum).Sum)
                                $totalSourceFrameCount = [int](
                                    ($indexReviewUnits | ForEach-Object {
                                        [int]$_.last_frame - [int]$_.first_frame + 1
                                    } | Measure-Object -Sum).Sum
                                )
                                $remainingSourceFrameCount = $totalSourceFrameCount
                                $reviewSavedFpsValues = @(
                                    $indexJson.segments | ForEach-Object { [double]$_.saved_fps }
                                )
                                $reviewSavedFps = if (
                                    $reviewSavedFpsValues.Count -gt 0 -and
                                    @($reviewSavedFpsValues | Where-Object { [math]::Abs($_ - $reviewSavedFpsValues[0]) -gt 0.01 }).Count -eq 0
                                ) { [double]$reviewSavedFpsValues[0] } else { 0.0 }
                                $reviewedPageCount = 0
                                $pendingPageCount = $pageCount
                                $reviewComplete = $false
                                $displayedPageCount = 0
                                $pendingDisplayPageCount = $pageCount
                                $displayComplete = $false
                                $nextVisualReviewUnit = $null
                                $progressBound = $false
                                if (Test-Path -LiteralPath $cleanupReviewProgress -PathType Leaf) {
                                    $progressJson = Get-Content -LiteralPath $cleanupReviewProgress -Raw | ConvertFrom-Json
                                    $indexSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $cleanupReviewIndex).Hash.ToLowerInvariant()
                                    $progressBound = ([string]$progressJson.review_index_sha256).ToLowerInvariant() -eq $indexSha
                                    if ($progressBound) {
                                        $progressSchemaVersion = [int]$progressJson.schema_version
                                        if ($progressSchemaVersion -ge 2) {
                                            $reviewedPageCount = if ($null -ne $progressJson.reviewed_review_unit_count) {
                                                [int]$progressJson.reviewed_review_unit_count
                                            } else { [int]$progressJson.reviewed_page_count }
                                            $pendingPageCount = if ($null -ne $progressJson.pending_review_unit_count) {
                                                [int]$progressJson.pending_review_unit_count
                                            } else { [int]$progressJson.pending_page_count }
                                            $reviewComplete = [bool]$progressJson.visual_review_complete
                                            $displayedPageCount = if ($null -ne $progressJson.displayed_review_unit_count) {
                                                [int]$progressJson.displayed_review_unit_count
                                            } else { [int]$progressJson.displayed_page_count }
                                            $pendingDisplayPageCount = if ($null -ne $progressJson.pending_display_review_unit_count) {
                                                [int]$progressJson.pending_display_review_unit_count
                                            } else { [int]$progressJson.pending_display_page_count }
                                            $displayComplete = [bool]$progressJson.display_complete
                                        } else {
                                            # v1 progress was written by the desktop player and only means
                                            # frames were displayed. Never reinterpret it as visual review.
                                            $displayedPageCount = if ($null -ne $progressJson.reviewed_review_unit_count) {
                                                [int]$progressJson.reviewed_review_unit_count
                                            } else { [int]$progressJson.reviewed_page_count }
                                            $pendingDisplayPageCount = if ($null -ne $progressJson.pending_review_unit_count) {
                                                [int]$progressJson.pending_review_unit_count
                                            } else { [int]$progressJson.pending_page_count }
                                            $displayComplete = [bool]$progressJson.complete
                                        }
                                        $progressUnits = @(
                                            if ($null -ne $progressJson.review_units) { @($progressJson.review_units) }
                                            else { @($progressJson.pages) }
                                        )
                                        $pendingUnitIds = [System.Collections.Generic.HashSet[string]]::new()
                                        if ($progressSchemaVersion -ge 2) {
                                            foreach ($pendingId in @(
                                                if ($null -ne $progressJson.pending_review_unit_ids) { @($progressJson.pending_review_unit_ids) }
                                                else { @($progressJson.pending_page_ids) }
                                            )) { [void]$pendingUnitIds.Add([string]$pendingId) }
                                            $progressNextUnit = $progressJson.next_review_unit
                                            if ($null -ne $progressNextUnit) {
                                                $nextVisualReviewUnit = Resolve-PilotReviewProgressUnit -IndexReviewUnits $indexReviewUnits -ProgressNextUnit $progressNextUnit -Context "Prospective review progress $cleanupReviewProgress"
                                            }
                                        } else {
                                            foreach ($unit in $progressUnits) { [void]$pendingUnitIds.Add([string]$unit.page_id) }
                                            if ($progressUnits.Count -gt 0) {
                                                $nextVisualReviewUnit = Resolve-PilotReviewProgressUnit -IndexReviewUnits $indexReviewUnits -ProgressNextUnit $progressUnits[0] -Context "Legacy prospective review progress $cleanupReviewProgress"
                                            }
                                        }
                                        $remainingSourceFrameCount = [int](
                                            ($indexReviewUnits | Where-Object {
                                                $pendingUnitIds.Contains([string]$_.page_id)
                                            } | ForEach-Object {
                                                [int]$_.last_frame - [int]$_.first_frame + 1
                                            } | Measure-Object -Sum).Sum
                                        )
                                    }
                                }
                                $reviewDebt = [pscustomobject]@{
                                    session_id = $cleanupSessionId
                                    review_index = $cleanupReviewIndex
                                    review_root = $cleanupReviewDir
                                    progress = if (Test-Path -LiteralPath $cleanupReviewProgress -PathType Leaf) { $cleanupReviewProgress } else { $null }
                                    progress_bound_to_review_index = $progressBound
                                    evidence_representation = if ([string]$indexJson.evidence_representation) {
                                        [string]$indexJson.evidence_representation
                                    } else { "hash_bound_contact_sheets_v1" }
                                    review_unit_count = $pageCount
                                    reviewed_review_unit_count = $reviewedPageCount
                                    pending_review_unit_count = $pendingPageCount
                                    displayed_review_unit_count = $displayedPageCount
                                    pending_display_review_unit_count = $pendingDisplayPageCount
                                    page_count = $pageCount
                                    reviewed_page_count = $reviewedPageCount
                                    pending_page_count = $pendingPageCount
                                    displayed_page_count = $displayedPageCount
                                    pending_display_page_count = $pendingDisplayPageCount
                                    saved_fps = $reviewSavedFps
                                    total_source_frame_count = $totalSourceFrameCount
                                    remaining_source_frame_count = $remainingSourceFrameCount
                                    total_playback_seconds = if ($reviewSavedFps -gt 0.0) { [math]::Round($totalSourceFrameCount / $reviewSavedFps, 3) } else { $null }
                                    remaining_playback_seconds = if ($reviewSavedFps -gt 0.0) { [math]::Round($remainingSourceFrameCount / $reviewSavedFps, 3) } else { $null }
                                    complete = $reviewComplete
                                    display_complete = $displayComplete
                                    next_visual_review_unit = $nextVisualReviewUnit
                                    review_player_command = ".\dev.ps1 validate pilot-passage prospective-review -SessionId $cleanupSessionId -LaunchPlayer"
                                }
                            }
                        }
                    }

                    # One reviewer-neutral work queue for coding agents. Keep high-yield
                    # positive confirmation work ahead of long exhaustive cleanup while
                    # retaining the chronological debt explicitly in the same response.
                    $selectedPositiveReviewQueue = @()
                    $findPositiveMineSession = {
                        param(
                            [Parameter(Mandatory = $true)][string]$SessionId,
                            [Parameter(Mandatory = $true)][string]$SelectionSha
                        )
                        if ($SessionId -notmatch '^(\d{8})_(\d{6})_[A-Za-z0-9]+$') { return $null }
                        $stamp = "$($Matches[1])_$($Matches[2])"
                        $mineDirs = @(
                            Get-ChildItem -LiteralPath $passageReviewRoot -Directory -Filter "prospective_audit_review_${stamp}_${stamp}_positive_mine_v*" -ErrorAction SilentlyContinue |
                                Sort-Object -Property LastWriteTimeUtc -Descending
                        )
                        foreach ($mineDir in $mineDirs) {
                            $mineIndex = Join-Path $mineDir.FullName "index.json"
                            if (-not (Test-Path -LiteralPath $mineIndex -PathType Leaf)) { continue }
                            try { $mineJson = Get-Content -LiteralPath $mineIndex -Raw | ConvertFrom-Json }
                            catch { continue }
                            if (
                                $SelectionSha -and
                                [string]$mineJson.selection.sha256 -and
                                ([string]$mineJson.selection.sha256).ToLowerInvariant() -ne $SelectionSha.ToLowerInvariant()
                            ) { continue }
                            $packetSession = @($mineJson.sessions | Where-Object { [string]$_.session_id -eq $SessionId } | Select-Object -First 1)
                            if ($packetSession.Count -and @($packetSession[0].candidates).Count) {
                                $mineIndexSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $mineIndex).Hash.ToLowerInvariant()
                                $progressPath = Join-Path (Join-Path $mineDir.FullName "positive_review_progress") "$SessionId.json"
                                $reviewedIds = @()
                                $progressCrossings = @()
                                $progressValid = $false
                                if (Test-Path -LiteralPath $progressPath -PathType Leaf) {
                                    try {
                                        $progressJson = Get-Content -LiteralPath $progressPath -Raw | ConvertFrom-Json
                                        $progressValid = (
                                            [int]$progressJson.schema_version -eq 1 -and
                                            [string]$progressJson.mode -eq "positive_review_progress_v1" -and
                                            $progressJson.authoritative_for_truth -eq $false -and
                                            $progressJson.authoritative_for_crossing_absence -eq $false -and
                                            $progressJson.candidate_output_opened -eq $false -and
                                            $progressJson.changes_prospective_selection_state -eq $false -and
                                            ([string]$progressJson.selection_sha256).ToLowerInvariant() -eq ([string]$mineJson.selection.sha256).ToLowerInvariant() -and
                                            ([string]$progressJson.positive_review_index_sha256).ToLowerInvariant() -eq $mineIndexSha -and
                                            [string]$progressJson.session_id -eq $SessionId
                                        )
                                        if ($progressValid) {
                                            $reviewedIds = @($progressJson.reviewed_candidate_ids | ForEach-Object { [string]$_ })
                                            $progressCrossings = @($progressJson.crossings)
                                        }
                                    }
                                    catch {
                                        $progressValid = $false
                                        $reviewedIds = @()
                                        $progressCrossings = @()
                                    }
                                }
                                return [pscustomobject]@{
                                    session = $packetSession[0]
                                    index_path = $mineIndex
                                    index_sha256 = $mineIndexSha
                                    review_root = Split-Path -Parent $mineIndex
                                    progress_path = $progressPath
                                    progress_valid = $progressValid
                                    reviewed_candidate_ids = $reviewedIds
                                    progress_crossings = $progressCrossings
                                }
                            }
                        }
                        return $null
                    }
                    foreach ($auditRow in @($prospectiveStatus.audits | Where-Object {
                        [string]$_.status -eq "unspent" -and @($_.session_ids).Count -eq 1
                    })) {
                        $selectedSessionId = [string]$auditRow.session_ids[0]
                        $selectedMine = & $findPositiveMineSession $selectedSessionId ([string]$auditRow.sha256)
                        if ($null -eq $selectedMine) { continue }
                        $selectedPacketSession = $selectedMine.session
                        $selectedReviewedIds = @($selectedMine.reviewed_candidate_ids)
                        if (@($selectedMine.progress_crossings).Count) {
                            $crossingArgs = @(
                                $selectedMine.progress_crossings | ForEach-Object {
                                    $clip = @($_.clip_window_seconds)
                                    if ($clip.Count -eq 2 -and [string]$_.direction -in @("entry", "exit")) {
                                        "$([string]$_.direction):$([double]$clip[0]):$([double]$clip[1])"
                                    }
                                }
                            )
                            if ($crossingArgs.Count) {
                                $crossingSwitches = (@($crossingArgs | ForEach-Object { "-Crossing $_" }) -join ' ')
                                $selectedPositiveReviewQueue += [pscustomobject]@{
                                    priority = 5
                                    work_type = "operator_positive_confirmation_ready"
                                    session_id = $selectedSessionId
                                    item_id = "persisted_positive_marks"
                                    candidate_type = "human_visual_navigation_marks"
                                    direction_hint = "confirmed_in_player_not_yet_truth"
                                    rank_score = 1.0
                                    window_seconds = @()
                                    review_sheet_path = $null
                                    review_sheet_sha256 = $null
                                    agent_zoom_command = $null
                                    confirmation_command = ".\dev.ps1 validate pilot-passage freeze-positive -SessionId $selectedSessionId $crossingSwitches -ConfirmVisibleCrossing"
                                    review_progress_path = [string]$selectedMine.progress_path
                                    requires_operator_confirmation = $true
                                    instruction = "The reviewer explicitly marked and visually completed this navigation window. Preserve the marks, but do not auto-freeze truth. Ask the operator to confirm before running confirmation_command."
                                }
                            }
                        }
                        foreach ($candidate in @($selectedPacketSession.candidates)) {
                            $window = @($candidate.window_seconds)
                            $candidateId = [string]$candidate.candidate_id
                            if ($selectedReviewedIds -contains $candidateId) { continue }
                            $sheetPath = [string]$candidate.review_sheet.path
                            $sheetSha = [string]$candidate.review_sheet.sha256
                            Assert-PilotReviewArtifact -RepoRoot $repoRoot -Path $sheetPath -Sha256 $sheetSha -AllowedRoot ([string]$selectedMine.review_root) -Context "selected positive review sheet ($selectedSessionId/$candidateId)" | Out-Null
                            $center = [double]$candidate.center_seconds
                            $zoomDir = "output/passage_validation/agent_zoom/$selectedSessionId/$candidateId"
                            $selectedPositiveReviewQueue += [pscustomobject]@{
                                priority = 10
                                work_type = "selected_positive_candidate"
                                session_id = $selectedSessionId
                                item_id = $candidateId
                                candidate_type = [string]$candidate.candidate_type
                                direction_hint = [string]$candidate.direction_hint
                                rank_score = [double]$candidate.rank_score
                                window_seconds = $window
                                review_sheet_path = $sheetPath
                                review_sheet_sha256 = $sheetSha
                                agent_zoom_command = if ($window.Count -eq 2) {
                                    ".\dev.ps1 validate video zoom --session output/automatic_recordings/$selectedSessionId --start $([double]$window[0]) --end $([double]$window[1]) --center $center --frames 24 --focus-seconds 2 --output-dir $zoomDir"
                                } else { $null }
                                confirmation_command = ".\dev.ps1 validate pilot-passage freeze-positive -SessionId $selectedSessionId -Crossing <entry|exit>:<start_seconds>:<end_seconds> -ConfirmVisibleCrossing"
                                review_progress_path = [string]$selectedMine.progress_path
                                instruction = "Inspect review_sheet_path. Zoom only if ambiguous. If synchronized A/B pixels confirm a physical crossing, run confirmation_command with exact direction/start/end."
                            }
                        }
                    }

                    $agentWorkQueue = @($selectedPositiveReviewQueue)
                    foreach ($row in @($prospectiveScout.review_queue)) {
                        Assert-PilotReviewArtifact -RepoRoot $repoRoot -Path ([string]$row.review_sheet_path) -Sha256 ([string]$row.review_sheet_sha256) -AllowedRoot ([string]$row.review_root) -Context "preserved scout review sheet ($([string]$row.session_id)/$([string]$row.candidate_id))" | Out-Null
                        $agentWorkQueue += [pscustomobject]@{
                            priority = 20
                            work_type = "preserved_scout_candidate"
                            session_id = [string]$row.session_id
                            item_id = [string]$row.candidate_id
                            candidate_type = [string]$row.candidate_type
                            direction_hint = [string]$row.direction_hint
                            rank_score = [double]$row.rank_score
                            window_seconds = @($row.window_seconds)
                            review_sheet_path = [string]$row.review_sheet_path
                            review_sheet_sha256 = [string]$row.review_sheet_sha256
                            agent_zoom_command = [string]$row.agent_zoom_command
                            confirmation_command = [string]$row.next_command_after_visual_confirmation
                            review_progress_path = [string]$row.review_progress_path
                            instruction = "Inspect review_sheet_path. Zoom only if ambiguous. If synchronized A/B pixels confirm a physical crossing, run confirmation_command with exact direction/start/end."
                        }
                    }
                    foreach ($row in @($prospectiveScout.attention_review_queue)) {
                        $agentWorkQueue += [pscustomobject]@{
                            priority = 30
                            work_type = "preserved_attention_window"
                            session_id = [string]$row.session_id
                            item_id = [string]$row.attention_id
                            candidate_type = [string]$row.review_type
                            direction_hint = [string]$row.direction_hint
                            rank_score = [double]$row.motion_strength
                            window_seconds = @($row.window_seconds)
                            review_sheet_path = $null
                            review_sheet_sha256 = $null
                            agent_zoom_command = [string]$row.agent_zoom_command
                            confirmation_command = [string]$row.next_command_after_visual_confirmation
                            review_progress_path = [string]$row.review_progress_path
                            instruction = "Run agent_zoom_command and inspect the rendered synchronized A/B page. Freeze only a visibly confirmed physical crossing."
                        }
                    }
                    foreach ($row in @($prospectiveStatus.positive_salvage_candidates)) {
                        $salvageSessionId = [string]$row.session_id
                        $salvageMine = & $findPositiveMineSession $salvageSessionId ([string]$row.source_selection.sha256)
                        if ($null -ne $salvageMine) {
                            $salvageMineSession = $salvageMine.session
                            $salvageReviewedIds = @($salvageMine.reviewed_candidate_ids)
                            foreach ($candidate in @($salvageMineSession.candidates)) {
                                $window = @($candidate.window_seconds)
                                $candidateId = [string]$candidate.candidate_id
                                if ($salvageReviewedIds -contains $candidateId) { continue }
                                $sheetPath = [string]$candidate.review_sheet.path
                                $sheetSha = [string]$candidate.review_sheet.sha256
                                Assert-PilotReviewArtifact -RepoRoot $repoRoot -Path $sheetPath -Sha256 $sheetSha -AllowedRoot ([string]$salvageMine.review_root) -Context "positive salvage review sheet ($salvageSessionId/$candidateId)" | Out-Null
                                $center = [double]$candidate.center_seconds
                                $zoomDir = "output/passage_validation/agent_zoom/$salvageSessionId/$candidateId"
                                $agentWorkQueue += [pscustomobject]@{
                                    priority = 15
                                    work_type = "positive_salvage_candidate"
                                    session_id = $salvageSessionId
                                    item_id = $candidateId
                                    candidate_type = [string]$candidate.candidate_type
                                    direction_hint = [string]$candidate.direction_hint
                                    rank_score = [double]$candidate.rank_score
                                    window_seconds = $window
                                    review_sheet_path = $sheetPath
                                    review_sheet_sha256 = $sheetSha
                                    agent_zoom_command = if ($window.Count -eq 2) {
                                        ".\dev.ps1 validate video zoom --session output/automatic_recordings/$salvageSessionId --start $([double]$window[0]) --end $([double]$window[1]) --center $center --frames 24 --focus-seconds 2 --output-dir $zoomDir"
                                    } else { $null }
                                    confirmation_command = ".\dev.ps1 validate pilot-passage freeze-positive -SessionId $salvageSessionId -Crossing <entry|exit>:<start_seconds>:<end_seconds> -ConfirmVisibleCrossing"
                                    completion_command = ".\dev.ps1 validate pilot-passage freeze-salvage -SessionId $salvageSessionId"
                                    review_progress_path = [string]$salvageMine.progress_path
                                    evidence_capability = "visible_positive_only"
                                    instruction = "Inspect review_sheet_path as a locator. If synchronized A/B pixels show a crossing, confirmation_command safely routes into positive-salvage review but does not freeze the supplied crossing yet. Complete the full candidate-blind salvage search before finalizing all visible crossings. This session can never establish absence."
                                }
                            }
                        } else {
                            $agentWorkQueue += [pscustomobject]@{
                                priority = 40
                                work_type = "positive_salvage_review"
                                session_id = $salvageSessionId
                                item_id = "positive_salvage"
                                candidate_type = [string]$row.qualification_basis
                                direction_hint = "unknown"
                                rank_score = 0.0
                                window_seconds = @()
                                review_sheet_path = $null
                                review_sheet_sha256 = $null
                                agent_zoom_command = $null
                                confirmation_command = $null
                                command = ".\dev.ps1 validate pilot-passage freeze-salvage -SessionId $salvageSessionId"
                                evidence_capability = "visible_positive_only"
                                instruction = "Run command to prepare/resume candidate-blind positive-salvage review. This session can contribute visible positive truth but can never establish absence."
                            }
                        }
                    }
                    if ($null -ne $idleCleanup.next_item) {
                        if ($null -ne $reviewDebt -and $null -ne $reviewDebt.next_visual_review_unit) {
                            $page = $reviewDebt.next_visual_review_unit
                            Assert-PilotReviewArtifact -RepoRoot $repoRoot -Path ([string]$page.path) -Sha256 ([string]$page.sha256) -AllowedRoot ([string]$reviewDebt.review_root) -Context "exhaustive review page ($($reviewDebt.session_id)/$([string]$page.page_id))" | Out-Null
                            $resumeCommand = [string]$idleCleanup.next_item.command
                            $markCommand = if ($resumeCommand -match '-UpgradeSessionId') {
                                ".\dev.ps1 validate pilot-passage prospective-review -UpgradeSessionId $($reviewDebt.session_id) -ReviewedPageId $([string]$page.page_id)"
                            } else {
                                ".\dev.ps1 validate pilot-passage prospective-review -SessionId $($reviewDebt.session_id) -ReviewedPageId $([string]$page.page_id)"
                            }
                            $agentWorkQueue += [pscustomobject]@{
                                priority = 50
                                work_type = "exhaustive_visual_page"
                                session_id = [string]$reviewDebt.session_id
                                item_id = [string]$page.page_id
                                candidate_type = "every_saved_frame"
                                direction_hint = "none"
                                rank_score = 0.0
                                window_seconds = @($page.first_clip_time_seconds, $page.last_clip_time_seconds)
                                review_sheet_path = [string]$page.path
                                review_sheet_sha256 = [string]$page.sha256
                                agent_zoom_command = $null
                                confirmation_command = $markCommand
                                instruction = "Inspect every synchronized A/B tile in review_sheet_path. If needed, zoom only the ambiguous source-time span. Then run confirmation_command to mark exactly this page visually reviewed."
                            }
                        } else {
                            $agentWorkQueue += [pscustomobject]@{
                                priority = 50
                                work_type = "exhaustive_prepare"
                                session_id = [string]$idleCleanup.next_item.session_id
                                item_id = "prepare"
                                candidate_type = "every_saved_frame"
                                direction_hint = "none"
                                rank_score = 0.0
                                window_seconds = @()
                                review_sheet_path = $null
                                review_sheet_sha256 = $null
                                agent_zoom_command = $null
                                confirmation_command = $null
                                command = [string]$idleCleanup.next_item.command
                                instruction = "Run command to prepare/resume the next chronological exhaustive review packet."
                            }
                        }
                    }
                    $agentWorkQueue = @(
                        $agentWorkQueue | Sort-Object -Property @(
                            @{ Expression = { [int]$_.priority }; Ascending = $true },
                            @{ Expression = { [double]$_.rank_score }; Descending = $true },
                            @{ Expression = { [string]$_.session_id }; Ascending = $true },
                            @{ Expression = { [string]$_.item_id }; Ascending = $true }
                        )
                    )
                    $firstAgentWork = if ($agentWorkQueue.Count) { $agentWorkQueue[0] } else { $null }
                    $hasHigherValueAgentWork = @($agentWorkQueue | Where-Object { [int]$_.priority -lt 50 }).Count -gt 0
                    $agentNextStep = Get-PilotAgentNextStep -WorkItem $firstAgentWork
                    $cycleNextAction = if ($null -ne $firstAgentWork) {
                        [string]$firstAgentWork.instruction
                    }
                    elseif (
                        -not [bool]$policyStatus.live.current_time_in_scope -and
                        -not $hasScoutReviewWork -and
                        [int]$prospectiveScout.plan.selected_session_count -eq 0 -and
                        $null -eq $idleCleanup.next_item
                    ) {
                        "wait_for_next_in_scope_validation_window"
                    }
                    else {
                        [string]$prospectiveScout.next_action
                    }
                    if (
                        $null -eq $agentNextStep -and
                        $cycleNextAction -eq "wait_for_next_in_scope_validation_window" -and
                        $null -ne $scheduleProjection -and
                        [string]$scheduleProjection.projected_end_local
                    ) {
                        $agentNextStep = Get-PilotAuditResumeStep -ScheduleProjection $scheduleProjection
                    }

                    $cycleResult = [pscustomobject]@{
                        mode = "pilot-passage-cycle"
                        live_policy = $policyStatus
                        next_in_scope_audit = $scheduleProjection
                        collection_state = if ($pausedClosedCohort) { "paused_closed_cohort" } elseif ([bool]$policyStatus.conformant) { "scheduled_open_cohort" } else { "unexpected_policy_drift" }
                        operational_policy_conformant = [bool]([bool]$policyStatus.conformant -or $pausedClosedCohort)
                        changed = [bool](
                            $audit.changed -or
                            $prospectiveScout.changed
                        )
                        audit = [pscustomobject]@{
                            changed = [bool]$audit.changed
                            new_session_count = [int]($audit.summary.new_session_count)
                            preservation_artifact = $audit.preservation_artifact
                            motion_screen_ran = $false
                        }
                        agent_work = [pscustomobject]@{
                            queue_count = $agentWorkQueue.Count
                            operator_confirmation_ready_count = @($agentWorkQueue | Where-Object { $_.work_type -eq "operator_positive_confirmation_ready" }).Count
                            selected_positive_candidate_count = @($agentWorkQueue | Where-Object { $_.work_type -eq "selected_positive_candidate" }).Count
                            preserved_scout_candidate_count = @($agentWorkQueue | Where-Object { $_.work_type -eq "preserved_scout_candidate" }).Count
                            preserved_attention_window_count = @($agentWorkQueue | Where-Object { $_.work_type -eq "preserved_attention_window" }).Count
                            positive_salvage_candidate_count = @($agentWorkQueue | Where-Object { $_.work_type -eq "positive_salvage_candidate" }).Count
                            positive_salvage_review_count = @($agentWorkQueue | Where-Object { $_.work_type -eq "positive_salvage_review" }).Count
                            exhaustive_work_count = @($agentWorkQueue | Where-Object { $_.work_type -in @("exhaustive_visual_page", "exhaustive_prepare") }).Count
                            next_item = $firstAgentWork
                            next_step = $agentNextStep
                            queue = $agentWorkQueue
                            policy = "Positive confirmation work is ordered before long exhaustive cleanup while the fixed truth target is unmet; chronological exhaustive debt stays visible and must be closed before scoring."
                        }
                        prospective_scout = [pscustomobject]@{
                            changed = [bool]$prospectiveScout.changed
                            selected_session_count = [int]$prospectiveScout.plan.selected_session_count
                            scouted_session_count = [int]$prospectiveScout.scouted_session_count
                            candidate_session_count = [int]$prospectiveScout.candidate_session_count
                            candidate_window_count = [int]$prospectiveScout.candidate_window_count
                            candidate_window_seconds = [double]$prospectiveScout.candidate_window_seconds
                            attention_review_session_count = [int]$prospectiveScout.attention_review_session_count
                            attention_review_window_count = [int]$prospectiveScout.attention_review_window_count
                            attention_review_window_seconds = [double]$prospectiveScout.attention_review_window_seconds
                            visual_review_window_count = if ($null -ne $prospectiveScout.visual_review_window_count) { [int]$prospectiveScout.visual_review_window_count } else { [int]$prospectiveScout.human_review_window_count }
                            visual_review_window_seconds = if ($null -ne $prospectiveScout.visual_review_window_seconds) { [double]$prospectiveScout.visual_review_window_seconds } else { [double]$prospectiveScout.human_review_window_seconds }
                            cache_hit_group_count = if ($null -ne $prospectiveScout.cache_hit_group_count) { [int]$prospectiveScout.cache_hit_group_count } else { 0 }
                            cache_miss_group_count = if ($null -ne $prospectiveScout.cache_miss_group_count) { [int]$prospectiveScout.cache_miss_group_count } else { 0 }
                            visually_reviewed_window_count = if ($null -ne $prospectiveScout.visually_reviewed_window_count) { [int]$prospectiveScout.visually_reviewed_window_count } else { 0 }
                            invalid_review_progress_count = if ($null -ne $prospectiveScout.invalid_review_progress_count) { [int]$prospectiveScout.invalid_review_progress_count } else { 0 }
                            # Compatibility aliases. New callers should use visual_review_*.
                            human_review_window_count = [int]$prospectiveScout.human_review_window_count
                            human_review_window_seconds = [double]$prospectiveScout.human_review_window_seconds
                            review_launch_count = [int]$prospectiveScout.review_launch_count
                            candidate_session_ids = @($prospectiveScout.candidate_session_ids)
                            attention_review_session_ids = @($prospectiveScout.attention_review_session_ids)
                            review_sessions = $scoutReviewSessions
                            review_queue = @($prospectiveScout.review_queue)
                            attention_review_queue = @($prospectiveScout.attention_review_queue)
                            disposition = if ($hasScoutReviewWork) { "scout_review_sessions_need_full_camera_review" } elseif ([int]$prospectiveScout.plan.selected_session_count) { "scouted_no_positive_proof" } else { "caught_up" }
                            next_action = [string]$prospectiveScout.next_action
                        }
                        prospective_review = [pscustomobject]@{
                            changed = $false
                            selected_session_count = 0
                            disposition = if ($selectedPositiveReviewQueue.Count) {
                                "deferred_while_selected_positive_review_available"
                            } elseif ($hasScoutReviewWork) {
                                "deferred_while_scout_review_needs_confirmation"
                            } elseif ($null -ne $idleCleanup.next_item) {
                                "earliest_guaranteed_cutoff_cleanup_available"
                            } else {
                                "deferred_until_new_in_scope_evidence"
                            }
                            pending_visual_review_page_count = if ($null -ne $reviewDebt) { [int]$reviewDebt.pending_page_count } else { 0 }
                            visual_review_complete = if ($null -ne $reviewDebt) { [bool]$reviewDebt.complete } else { $false }
                            displayed_page_count = if ($null -ne $reviewDebt) { [int]$reviewDebt.displayed_page_count } else { 0 }
                            display_complete = if ($null -ne $reviewDebt) { [bool]$reviewDebt.display_complete } else { $false }
                            # Compatibility aliases for old cycle consumers.
                            pending_page_count = if ($null -ne $reviewDebt) { [int]$reviewDebt.pending_page_count } else { 0 }
                            review_complete = if ($null -ne $reviewDebt) { [bool]$reviewDebt.complete } else { $false }
                            review_debt = $reviewDebt
                            idle_truth_cleanup = $idleCleanup
                            next_command = if ($hasHigherValueAgentWork) {
                                $null
                            } elseif ($null -ne $idleCleanup.next_item) {
                                [string]$idleCleanup.next_item.command
                            } else {
                                $null
                            }
                        }
                        prospective_evidence = [pscustomobject]@{
                            selected_session_count = [int]$prospectiveStatus.summary.selected_session_count
                            acquisition_fault_session_count = [int]$prospectiveStatus.summary.acquisition_fault_session_count
                            acquisition_fault_session_fraction = [double]$prospectiveStatus.summary.acquisition_fault_session_fraction
                            acquisition_fault_free_session_count = [int]$prospectiveStatus.summary.acquisition_fault_free_session_count
                            acquisition_fault_free_session_fraction = [double]$prospectiveStatus.summary.acquisition_fault_free_session_fraction
                            acquisition_fault_basis_session_counts = $prospectiveStatus.summary.acquisition_fault_basis_session_counts
                            acquisition_fault_camera_session_counts = $prospectiveStatus.summary.acquisition_fault_camera_session_counts
                            acquisition_fault_local_hour_counts = $prospectiveStatus.local_hour_counts.acquisition_fault_sessions
                            acquisition_fault_free_local_hour_counts = $prospectiveStatus.local_hour_counts.acquisition_fault_free_sessions
                            positive_salvage_candidate_session_count = [int]$prospectiveStatus.summary.positive_salvage_candidate_session_count
                            frozen_truth_crossings = [int]$prospectiveStatus.summary.frozen_truth_crossings
                            truth_crossing_target = [int]$prospectiveStatus.summary.truth_crossing_target
                            truth_crossings_remaining = [int]$prospectiveStatus.summary.truth_crossings_remaining
                            score_truth_crossings = $prospectiveStatus.summary.truth_crossings
                            recall_identifiable = [bool]$prospectiveStatus.summary.recall_identifiable
                            recall_evidence_state = [string]$prospectiveStatus.summary.recall_evidence_state
                            preserved_unselected_session_count = [int]$prospectiveStatus.summary.preserved_unselected_session_count
                            acceptance_error_budget = $prospectiveStatus.acceptance_error_budget
                            unspent_session_count = [int]$prospectiveStatus.summary.unspent_session_count
                            chain_error_count = [int]$prospectiveStatus.summary.chain_error_count
                        }
                        next_action = $cycleNextAction
                        ordinary_positive_discovery = [pscustomobject]@{
                            changed = $false
                            disposition = "not_polled_by_prospective_cycle"
                            discovered_new_session_count = $null
                            processed_session_count = 0
                            deferred_session_count = $null
                            selection = $null
                            top_handoff_motion_score = $null
                            next_action = "Run .\dev.ps1 validate pilot-passage positive-cycle when deliberate ordinary positive discovery is useful."
                        }
                    }
                    if ($cycleCompact) {
                        [pscustomobject]@{
                            schema_version = 1
                            mode = "pilot-passage-cycle-compact"
                            collection_state = [string]$cycleResult.collection_state
                            operational_policy_conformant = [bool]$cycleResult.operational_policy_conformant
                            changed = [bool]$cycleResult.changed
                            next_in_scope_audit = if ($null -eq $cycleResult.next_in_scope_audit) {
                                $null
                            }
                            else {
                                [pscustomobject]@{
                                    state = $cycleResult.next_in_scope_audit.state
                                    exact_under_current_phase = [bool]$cycleResult.next_in_scope_audit.exact_under_current_phase
                                    projected_start_local = $cycleResult.next_in_scope_audit.projected_start_local
                                    projected_end_local = $cycleResult.next_in_scope_audit.projected_end_local
                                    seconds_until_start_at_snapshot = $cycleResult.next_in_scope_audit.seconds_until_start_at_snapshot
                                }
                            }
                            readiness = [pscustomobject]@{
                                recorder_health_allowed = [bool]$policyStatus.live.health_allowed
                                clock_synchronized = [bool]$policyStatus.live.clock.ntp_synchronized
                                schedule_persisted = [bool]$policyStatus.live.schedule_persisted
                                disk_free_gib = if ($null -ne $policyStatus.live.retention.disk_free_bytes) {
                                    [math]::Round([double]$policyStatus.live.retention.disk_free_bytes / 1GB, 2)
                                } else { $null }
                                writer_drops = [int]$policyStatus.live.writer_drops
                                last_error = $policyStatus.live.last_error
                            }
                            audit = [pscustomobject]@{
                                changed = [bool]$cycleResult.audit.changed
                                new_session_count = [int]$cycleResult.audit.new_session_count
                            }
                            work_queue = [pscustomobject]@{
                                queue_count = [int]$cycleResult.agent_work.queue_count
                                positive_work_count = [int](
                                    [int]$cycleResult.agent_work.operator_confirmation_ready_count +
                                    [int]$cycleResult.agent_work.selected_positive_candidate_count +
                                    [int]$cycleResult.agent_work.preserved_scout_candidate_count +
                                    [int]$cycleResult.agent_work.preserved_attention_window_count +
                                    [int]$cycleResult.agent_work.positive_salvage_candidate_count +
                                    [int]$cycleResult.agent_work.positive_salvage_review_count
                                )
                                exhaustive_work_count = [int]$cycleResult.agent_work.exhaustive_work_count
                                next_item = $cycleResult.agent_work.next_item
                                next_step = $cycleResult.agent_work.next_step
                            }
                            evidence = [pscustomobject]@{
                                selected_session_count = [int]$cycleResult.prospective_evidence.selected_session_count
                                acquisition_fault_session_count = [int]$cycleResult.prospective_evidence.acquisition_fault_session_count
                                acquisition_fault_free_session_count = [int]$cycleResult.prospective_evidence.acquisition_fault_free_session_count
                                frozen_truth_crossings = [int]$cycleResult.prospective_evidence.frozen_truth_crossings
                                truth_crossing_target = [int]$cycleResult.prospective_evidence.truth_crossing_target
                                truth_crossings_remaining = [int]$cycleResult.prospective_evidence.truth_crossings_remaining
                                preserved_unselected_session_count = [int]$cycleResult.prospective_evidence.preserved_unselected_session_count
                                candidate_output_consulted = [bool]$cycleResult.prospective_evidence.acceptance_error_budget.current_frozen_truth.candidate_output_consulted
                                chain_error_count = [int]$cycleResult.prospective_evidence.chain_error_count
                            }
                            scout = [pscustomobject]@{
                                disposition = [string]$cycleResult.prospective_scout.disposition
                                candidate_session_count = [int]$cycleResult.prospective_scout.candidate_session_count
                                candidate_window_count = [int]$cycleResult.prospective_scout.candidate_window_count
                            }
                            next_action = [string]$cycleResult.next_action
                        } | ConvertTo-Json -Depth 7
                    }
                    else {
                        $cycleResult | ConvertTo-Json -Depth 8
                    }
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "policy-status") {
                    $policyArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    if ($policyArgs.Count) {
                        throw "pilot-passage policy-status takes no arguments."
                    }
                    $transferScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_recording_transfer.ps1"
                    $prospectivePolicy = [string]$activeProspectivePolicy.path
                    Invoke-NativeChecked "powershell" @(
                        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
                        "policy-status", "-Policy", $prospectivePolicy
                    ) "Pilot passage live audit-policy status failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "runtime-status") {
                    if ($validationArgs.Count -gt 1) {
                        throw "pilot-passage runtime-status takes no arguments."
                    }
                    $transferScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_recording_transfer.ps1"
                    Invoke-NativeChecked "powershell" @(
                        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
                        "runtime-status"
                    ) "Pilot passage live runtime-boundary status failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "opportunities") {
                    if ($validationArgs.Count -gt 1) {
                        throw "pilot-passage opportunities takes no arguments."
                    }
                    $transferScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_recording_transfer.ps1"
                    $snapshot = Invoke-NativeJsonChecked "powershell" @(
                        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
                        "opportunities"
                    ) "Pilot passage opportunity snapshot failed"
                    $tempOpportunityPath = Join-Path ([System.IO.Path]::GetTempPath()) "smartcampus-opportunities-$PID-$([guid]::NewGuid().ToString('N')).json"
                    try {
                        $snapshot | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $tempOpportunityPath -Encoding UTF8
                        Invoke-NativeChecked $venvPython @(
                            "-m", "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness",
                            "audit-opportunity-status",
                            "--snapshot", $tempOpportunityPath,
                            "--policy", ([string]$activeProspectivePolicy.path)
                        ) "Pilot passage opportunity verification failed"
                    }
                    finally {
                        Remove-Item -LiteralPath $tempOpportunityPath -Force -ErrorAction SilentlyContinue
                    }
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "activate-policy") {
                    $activateArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    if ($activateArgs.Count -lt 1) {
                        throw "Usage: .\dev.ps1 validate pilot-passage activate-policy <policy.json> [-PlanOnly]"
                    }
                    $activateScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_activate_policy.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $activateScript) + $activateArgs) "Pilot passage policy activation failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "close-at-truth-target") {
                    $closeArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $closeScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_close_at_truth_target.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $closeScript) + $closeArgs) "Pilot passage truth-target close failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "retire-runtime-contract") {
                    $retireArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $retireScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_retire_runtime_contract.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $retireScript) + $retireArgs) "Pilot passage runtime-contract retirement failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "reject-successor") {
                    if ($validationArgs.Count -gt 1) {
                        throw "pilot-passage reject-successor takes no arguments."
                    }
                    $frozenDir = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\frozen"
                    $candidatePlan = Join-Path $frozenDir "destination_border_clearance_v1_candidate_blind_plan.json"
                    $correction = Join-Path $frozenDir "destination_border_clearance_v1_candidate_blind_plan_correction_v1.json"
                    $output = Join-Path $frozenDir "destination_border_clearance_v1_production_rejection_without_scoring_v1.json"
                    Invoke-NativeChecked $venvPython @(
                        "-m", "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness",
                        "freeze-successor-production-rejection",
                        "--frozen-dir", $frozenDir,
                        "--policy", ([string]$activeProspectivePolicy.path),
                        "--candidate-plan", $candidatePlan,
                        "--correction", $correction,
                        "--config", (Join-Path $repoRoot "config.json"),
                        "--output", $output
                    ) "Pilot passage successor rejection failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "supersede-acquisition") {
                    $supersedeArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $supersedeScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_supersede_acquisition_policy.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $supersedeScript) + $supersedeArgs) "Pilot passage acquisition-policy supersession failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "prospective-review") {
                    $prospectiveArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $prospectiveReviewScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_prospective_audit_review.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $prospectiveReviewScript) + $prospectiveArgs) "Prospective pilot audit review preparation failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "freeze-positive") {
                    $positiveTruthArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $positiveTruthScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_freeze_confirmed_positive.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $positiveTruthScript) + $positiveTruthArgs) "Prospective confirmed positive truth freeze failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "freeze-salvage") {
                    $salvageArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $salvageScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_freeze_positive_salvage.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $salvageScript) + $salvageArgs) "Prospective positive-salvage finalization failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "freeze-exhaustive") {
                    $exhaustiveTruthArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $exhaustiveTruthScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_freeze_exhaustive_truth.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $exhaustiveTruthScript) + $exhaustiveTruthArgs) "Prospective exhaustive truth freeze failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "score-prospective") {
                    $scoreProspectiveArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $scoreProspectiveScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_score_prospective.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $scoreProspectiveScript) + $scoreProspectiveArgs) "Prospective passage score transaction failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "prepare-linkage-review") {
                    $linkagePacketArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $linkagePacketScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_prepare_linkage_review.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $linkagePacketScript) + $linkagePacketArgs) "Prospective actor-linkage review packet preparation failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "freeze-linkage-review") {
                    $linkageArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $linkageScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_freeze_linkage_review.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $linkageScript) + $linkageArgs) "Prospective actor-linkage review freeze failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -in @("positive-scout", "prospective-scout")) {
                    $scoutArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $scoutScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_prospective_audit_scout.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $scoutScript) + $scoutArgs) "Prospective pilot camera-only scout failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "prospective-status") {
                    $statusArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $frozenDir = "pipeline/validation/experiments/passage_research/frozen"
                    $policy = [string]$activeProspectivePolicy.path
                    Invoke-NativeChecked $venvPython (@(
                        "-m", "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness",
                        "prospective-audit-status",
                        "--frozen-dir", $frozenDir,
                        "--policy", $policy
                    ) + $statusArgs) "Prospective pilot audit status failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "acceptance-status") {
                    $acceptanceArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $frozenDir = "pipeline/validation/experiments/passage_research/frozen"
                    $policy = [string]$activeProspectivePolicy.path
                    Invoke-NativeChecked $venvPython (@(
                        "-m", "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness",
                        "prospective-acceptance-status",
                        "--frozen-dir", $frozenDir,
                        "--policy", $policy
                    ) + $acceptanceArgs) "Prospective pilot acceptance status failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "runtime-parity") {
                    $parityArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $parityScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_runtime_parity.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $parityScript) + $parityArgs) "Passage runtime parity qualification failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "runtime-soak") {
                    $soakArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $soakScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_runtime_soak.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $soakScript) + $soakArgs) "Passage runtime soak qualification failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "qualification-status") {
                    $qualificationArgs = @()
                    if ($validationArgs.Count -gt 1) {
                        $qualificationArgs = @($validationArgs[1..($validationArgs.Count - 1)])
                        if ($qualificationArgs.Count -ne 1 -or [string]$qualificationArgs[0] -ine "-Compact") {
                            throw "pilot-passage qualification-status accepts only -Compact."
                        }
                    }
                    $qualificationScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_runtime_qualification_status.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $qualificationScript) + $qualificationArgs) "Passage production qualification status failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "positive-cycle") {
                    $positiveArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $positiveScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_positive_cycle.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $positiveScript) + $positiveArgs) "Pilot passage positive-discovery cycle failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "audit-cycle") {
                    $preserveArgs = @("-Screen")
                    if ($validationArgs.Count -gt 1) {
                        $preserveArgs += @($validationArgs[1..($validationArgs.Count - 1)])
                    }
                    $preserveScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_audit_preserve.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $preserveScript) + $preserveArgs) "Pilot passage audit cycle failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "preserve-new-audits") {
                    $preserveArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $preserveScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_audit_preserve.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $preserveScript) + $preserveArgs) "Pilot passage audit preservation failed"
                    break
                }
                if ($pilotSubcommand.ToLowerInvariant() -in @("audit-inbox", "recording-inbox", "fetch-blind-media", "fetch-audit", "fetch-frozen-media", "fetch-live")) {
                    $transferMode = switch ($pilotSubcommand.ToLowerInvariant()) {
                        "audit-inbox" { "inbox" }
                        "recording-inbox" { "recording-inbox" }
                        "fetch-blind-media" { "blind" }
                        "fetch-audit" { "audit" }
                        "fetch-frozen-media" { "media" }
                        "fetch-live" { "live" }
                    }
                    $fetchArgs = if ($validationArgs.Count -gt 1) { @($validationArgs[1..($validationArgs.Count - 1)]) } else { @() }
                    $fetchScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_recording_transfer.ps1"
                    Invoke-NativeChecked "powershell" (@("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $fetchScript, $transferMode) + $fetchArgs) "Pilot passage recording transfer failed"
                    break
                }
                Invoke-NativeChecked $venvPython (@("-m", "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness") + $validationArgs) "Pilot passage validation command failed"
                break
            }
            if ($validationAction -eq "passage") {
                Invoke-NativeChecked $venvPython (@(
                    "-m", "smartcampus.passage.training"
                ) + $validationArgs) "Passage validation command failed"
                break
            }
            $validationScript = switch ($validationAction) {
                "replay" { "pipeline/validation/run_production_replay.py" }
                "profile" { "pipeline/validation/run_workload_profile.py" }
                "capacity" { "pipeline/validation/measure_pipeline_capacity.py" }
                "remote" { "ui/remote/client.py" }
                "enrollment" { "pipeline/src/smartcampus/face/validation/evaluate_enrollment_templates.py" }
                "record" { "pipeline/src/smartcampus/cameras/validation/record_dual_camera_dataset.py" }
                "body-reid" { "pipeline/validation/run_body_reid_evidence.py" }
                "continuity-rescue" { "pipeline/validation/run_continuity_rescue_evidence.py" }
                "continuity-harvest" { "pipeline/validation/run_continuity_rescue_harvest.py" }
                "passage-history" { "pipeline/src/smartcampus/passage/validation/replay_passage_dataset.py" }
                "inspect" { "pipeline/validation/inspect_production_replay.py" }
                "video" { "pipeline/validation/video_agent_harness.py" }
                default { throw "Usage: .\dev.ps1 validate replay|profile|capacity|remote|enrollment|record|body-reid|continuity-rescue|continuity-harvest|passage|passage-history|pilot-passage|inspect|video [args]" }
            }
            Invoke-NativeChecked $venvPython (@($validationScript) + $validationArgs) "Validation command failed"
        }
        "desktop" {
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
            $jetsonAction = if ($ActionArgs.Count) { [string]$ActionArgs[0] } else { "help" }
            if ($jetsonAction.ToLowerInvariant() -in @("deploy", "engine-deploy")) {
                Require-VenvPython
                Invoke-NativeChecked $venvPython @(
                    "-m", "smartcampus.pipeline_contract", "--config", "config.json"
                ) "Refusing Jetson deployment because the production pipeline contract is not canonical"
            }
            $jetson = Join-Path $repoRoot "jetson\deploy\jetson.ps1"
            & $jetson @ActionArgs
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
    }
}
finally {
    Pop-Location
}
