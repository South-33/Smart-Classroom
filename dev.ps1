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
    Write-Host "  .\dev.ps1 validate passage ...    ACTIVE Passage model-development loop; start with docs/passage.md"
    Write-Host "      status                         Show goal, loop, synthetic coverage, gaps, and working surface"
    Write-Host "      reconstruct --help             Turn one reviewed real failure into a synthetic-family work item"
    Write-Host "      curriculum --help              Inspect/generate synthetic world coverage without training"
    Write-Host "      train --help                   Train/evaluate bbox+pose Passage models"
    Write-Host "      train-scene-crossing --help    Train continuous joint two-camera crossing model"
    Write-Host "      train-cardinality --help       Train cardinality on production-shaped synthetic windows"
    Write-Host "      evaluate-synthetic --help      Score a checkpoint on independent synthetic worlds/families"
    Write-Host "      replay-installed --help        Replay reviewed real recordings through the production observation path"
    Write-Host "      evaluate-installed --help      Score model probabilities on reviewed real lifecycle windows"
    Write-Host "      benchmark-installed --help     Compare one explicit installed-camera suite"
    Write-Host "  .\dev.ps1 validate passage-history ...  Legacy retired replay only"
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
    Write-Host "  .\dev.ps1 jetson alignment    Verify exact deployed source payload hashes"
    Write-Host "  .\dev.ps1 jetson passage-benchmark ...  Benchmark current Passage bytes off-path on Jetson"
    Write-Host "  .\dev.ps1 jetson engine-deploy <paths...>    Sync engine Python only and restart only the engine"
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
    # Keep static analysis scoped to the same owned Python surface as pytest.
    # Pytest accepts directories as first-class targets, and our most common
    # domain loops use them (for example `test pipeline/src/smartcampus/passage`).
    # Treating only explicit *.py arguments as targeted made those directory
    # loops pay for a full-repository pyflakes scan on every iteration.
    $specificPythonTargets = [System.Collections.Generic.List[string]]::new()
    foreach ($argument in $PytestArgs) {
        if (-not $argument -or $argument.StartsWith("-")) { continue }
        $candidate = ($argument -replace '::.*$', '')
        if (-not (Test-Path -LiteralPath $candidate)) { continue }
        $item = Get-Item -LiteralPath $candidate
        if (-not $item.PSIsContainer) {
            if ($item.Extension -eq ".py") { $specificPythonTargets.Add($item.FullName) }
            continue
        }
        Get-ChildItem -LiteralPath $item.FullName -Recurse -File -Filter "*.py" -ErrorAction Stop |
            Where-Object {
                $_.FullName -notlike "*\__pycache__\*" -and
                $_.FullName -notlike "*\node_modules\*"
            } |
            ForEach-Object { $specificPythonTargets.Add($_.FullName) }
    }
    $specificPythonTargets = @($specificPythonTargets | Sort-Object -Unique)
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
    # A monolithic 1,000+ test process accumulates imported model/runtime state
    # and makes late suites dramatically slower. Keep the default run isolated
    # at the ownership boundaries already represented by the test tree.
    # Explicit/filtered runs still execute exactly once with the caller's args.
    $hasPositionalPytestArg = @(
        $PytestArgs | Where-Object { $_ -and -not $_.StartsWith("-") }
    ).Count -gt 0
    if ($specificPythonTargets.Count -eq 0 -and -not $hasPositionalPytestArg) {
        foreach ($domain in @(
            "pipeline/tests",
            "pipeline/src/smartcampus/cameras/tests",
            "pipeline/src/smartcampus/face/tests",
            "pipeline/src/smartcampus/passage/tests",
            "pipeline/src/smartcampus/person/tests",
            "pipeline/src/smartcampus/runtime/tests",
            "ui/tests",
            "jetson/tests"
        )) {
            Write-Host ("Tests: {0}" -f $domain)
            Invoke-NativeChecked $venvPython (@("-m", "pytest", $domain) + $PytestArgs) "$domain tests failed"
        }
    }
    else {
        Invoke-NativeChecked $venvPython (@("-m", "pytest") + $PytestArgs) "Tests failed"
    }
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
                "passage-history" { "pipeline/src/smartcampus/passage/validation/replay_passage_dataset.py" }
                "inspect" { "pipeline/validation/inspect_production_replay.py" }
                "video" { "pipeline/validation/video_agent_harness.py" }
                default { throw "Usage: .\dev.ps1 validate replay|profile|capacity|remote|enrollment|record|passage|passage-history|inspect|video [args]" }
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
                $contractArgs = @("-m", "smartcampus.pipeline_contract", "--config", "config.json")
                Invoke-NativeChecked $venvPython $contractArgs "Refusing Jetson deployment because the pipeline contract is not deployable"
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
