<#
.SYNOPSIS
SmartCampus developer entry point for Windows and Linux.

.EXAMPLE
.\dev.ps1 doctor

.EXAMPLE
.\dev.ps1 dashboard

.EXAMPLE
.\dev.ps1 jetson doctor
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("help", "setup", "doctor", "check", "validate", "benchmark", "dashboard", "test", "verify", "web-build", "clean", "link", "passage-job", "passage-run", "jetson")]
    [string]$Action = "help",

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$ActionArgs = @(),

    [Alias("h")]
    [switch]$Help
)

$ErrorActionPreference = "Stop"
$repoRoot = $PSScriptRoot
$isWindowsHost = [System.Environment]::OSVersion.Platform -eq [System.PlatformID]::Win32NT
$venvPython = Join-Path $repoRoot $(if ($isWindowsHost) { ".venv/Scripts/python.exe" } else { ".venv/bin/python" })
$src = Join-Path $repoRoot "."
$pathSeparator = [System.IO.Path]::PathSeparator
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$src$pathSeparator$($env:PYTHONPATH)" } else { $src }

# This catalog owns both validation dispatch and its help. Domain CLIs own
# their subcommands, so adding a Passage action does not require editing here.
$validationCommands = [ordered]@{
    "passage" = @{ Args = @("-m", "pipeline.passage.training"); Summary = "Passage status, reviewed-real benchmark and synthetic training" }
    "passage-evidence" = @{ Args = @("-m", "pipeline.passage.training.evidence_coverage"); Summary = "Reject Passage validation cohorts missing causal recall-risk cases before independent testing" }
    "passage-freeze" = @{ Args = @("-m", "pipeline.passage.benchmark.freeze_guard"); Summary = "Seal a committed Passage helper before freezing; with --receipt also verify frozen bytes" }
    "passage-experiment" = @{ Args = @("-m", "pipeline.passage.benchmark.experiment_preflight"); Summary = "One-shot read-only Passage experiment preflight: committed helper, wiring, lint/tests, freeze binding and heavy-job lock" }
    "passage-receipt" = @{ Args = @("-m", "pipeline.passage.benchmark.experiment_receipt"); Summary = "Seal a preflighted file-bound experiment draft or verify a completed result" }
    "video" = @{ Args = @("pipeline/passage/review/recordings.py"); Summary = "Recording diagnostics and frozen-label audits; normal review uses jetson passage-review" }
    "replay" = @{ Args = @("pipeline/passage/benchmark/replay.py"); Summary = "Replay recorded video through production inference" }
    "remote" = @{ Args = @("ui/dashboard/client/client.py"); Summary = "Exercise remote previews during a Jetson soak" }
    "record" = @{ Args = @("pipeline/cameras/record.py"); Summary = "Record synchronized doorway cameras" }
    "inspect" = @{ Args = @("pipeline/passage/review/replay.py"); Summary = "Build the synchronized replay viewer" }
}

function Show-Help {
    Write-Host "SmartCampus developer helper"
    Write-Host ""
    Write-Host "  .\dev.ps1 setup [auto|gpu|cpu] Install/update the local Python environment; auto uses NVIDIA CUDA when available"
    Write-Host "  .\dev.ps1 doctor              Check the local development environment"
    Write-Host "  .\dev.ps1 check               Check the selected production pipeline"
    Write-Host "  .\dev.ps1 validate --help     Discover validation, replay, recording and review tools"
    Write-Host "  .\dev.ps1 validate passage --help  Passage model-development commands"
    Write-Host "  .\dev.ps1 validate passage-evidence --receipt <file>  Check hard-case coverage before independent scoring"
    Write-Host "  .\dev.ps1 jetson passage-review --help  Pull recordings, review, and save labels"
    Write-Host "  .\dev.ps1 jetson benchmark run ...  Pause the pilot, measure production work, and restore services"
    Write-Host "  .\dev.ps1 jetson benchmark video [--case <name>]  Replay frozen real windows with production models"
    Write-Host "  .\dev.ps1 jetson benchmark collect <run>  Copy and verify a saved run before freeing duplicate device media"
    Write-Host "  .\dev.ps1 benchmark report <run>    Read saved measurements; compare <reference> <candidate> compares runs"
    Write-Host "  .\dev.ps1 dashboard           Open the configured Jetson dashboard in the SmartCampus app"
    Write-Host "  smartcampus                    Open the SmartCampus app globally (after ui/dashboard/client/install_command.ps1)"
    Write-Host "  .\dev.ps1 test [pytest args]   Run tests in the repo virtual environment"
    Write-Host "      Example: .\dev.ps1 test pipeline/passage/benchmark/test/test_production_replay.py -q"
    Write-Host "  .\dev.ps1 verify              Check Python, browser apps, and the desktop shell"
    Write-Host "  .\dev.ps1 web-build           Build the hosted enrollment web app"
    Write-Host "  .\dev.ps1 clean               Remove disposable caches and build output"
    Write-Host "  .\dev.ps1 link status         Show offline Jetson link adapters"
    Write-Host "  .\dev.ps1 link ethernet       Set Ethernet to laptop 192.168.77.1/24"
    Write-Host "  .\dev.ps1 link usb            Set Jetson USB/RNDIS to 192.168.55.100/24"
    Write-Host "  .\dev.ps1 link dhcp           Restore the Ethernet adapter to DHCP"
    Write-Host "  .\dev.ps1 passage-job [action]  Passage heavy-job/result status with compact decision, summary, checks and next action"
    Write-Host "  .\dev.ps1 passage-run --action <name> --helper <file> --receipt <freeze> --result <result> -- <command>  Guard one frozen scientific score against duplicate launch"
    Write-Host "  .\dev.ps1 jetson deploy       Sync, prepare device artifacts, reload services, and check health/alignment"
    Write-Host "  .\dev.ps1 jetson deploy-status  Read the last durable deploy result without touching the Jetson"
    Write-Host "  .\dev.ps1 jetson alignment    Verify exact deployed source payload hashes"
    Write-Host "  .\dev.ps1 jetson passage-benchmark ...  Benchmark current Passage bytes off-path on Jetson"
    Write-Host "  .\dev.ps1 jetson engine-deploy <paths...>    Sync engine-owned runtime source and restart only the engine"
    Write-Host "  .\dev.ps1 jetson check        Verify the current Jetson and cameras"
    Write-Host "  .\dev.ps1 jetson doctor       Diagnose SSH and remote checkout setup"
    Write-Host "  .\dev.ps1 jetson health       Check services, acceleration, cameras, IPC, and telemetry"
    Write-Host "  .\dev.ps1 jetson diagnose     Capture a deep read-only resource/stack snapshot"
    Write-Host "  .\dev.ps1 jetson soak ...     Measure live rates and long-run stability"
    Write-Host "  .\dev.ps1 jetson verify-restarts  Verify engine/UI restart isolation"
    Write-Host "  .\dev.ps1 jetson help         Show all Jetson commands"
}

function Show-ValidationHelp {
    Write-Host "Usage: .\dev.ps1 validate <command> [args]"
    Write-Host ""
    foreach ($entry in $validationCommands.GetEnumerator()) {
        Write-Host ("  {0,-18} {1}" -f $entry.Key, $entry.Value.Summary)
    }
    Write-Host ""
    Write-Host "Use '<command> --help' for options. No workload runs without an explicit command."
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
        $pythonCommand = if (Test-ExternalCommand "python") { "python" } elseif (Test-ExternalCommand "python3") { "python3" } else { $null }
        if (-not $pythonCommand) { throw "python/python3 is not available on PATH." }
        Write-Host "Creating .venv..."
        Invoke-NativeChecked $pythonCommand @("-m", "venv", ".venv") "Could not create the repo virtual environment"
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
        [string]$torchTag[0] -like "2.14.1$targetTag*" -and
        [string]$torchTag[1] -like "0.29.1$targetTag*"
    )
    if (-not $torchReady) {
        $indexUrl = if ($useGpu) { "https://download.pytorch.org/whl/cu130" } else { "https://download.pytorch.org/whl/cpu" }
        $backendName = if ($useGpu) { "CUDA 13.0" } else { "CPU" }
        Write-Host "Installing PyTorch 2.14 $backendName wheels..."
        # Swap only the backend-specific wheels. The normal project install
        # below owns shared Python dependencies and avoids needless churn.
        Invoke-NativeChecked $venvPython @(
            "-m", "pip", "install", "--disable-pip-version-check", "--force-reinstall", "--no-deps",
            "torch==2.14.1", "torchvision==0.29.1", "--index-url", $indexUrl
        ) "$backendName PyTorch install failed"
    }
    else {
        Write-Host ("PyTorch backend already correct: {0}, {1}" -f $torchTag[0], $torchTag[1])
    }

    Write-Host "Installing SmartCampus local dependencies..."
    Invoke-NativeChecked $venvPython @("-m", "pip", "install", "--disable-pip-version-check", "-e", ".[prototype,terminal,test,simulation]") "SmartCampus dependency install failed"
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
    $previousErrorAction = $ErrorActionPreference
    try {
        # Windows PowerShell turns native stderr into ErrorRecords. Tools such
        # as pnpm legitimately print script banners to stderr even when they
        # exit successfully, so do not let ErrorActionPreference=Stop convert
        # that output into a false verification failure. Native exit status is
        # the authoritative success signal.
        $ErrorActionPreference = "Continue"
        & $Program @Arguments 2>&1 | ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) {
                Write-Output $_.Exception.Message
            }
            else {
                Write-Output $_
            }
        }
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorAction
    }
    if ($exitCode -ne 0) {
        throw "$FailureMessage (exit $exitCode)"
    }
}

function Invoke-NativeJsonChecked {
    param(
        [string]$Program,
        [string[]]$Arguments,
        [string]$FailureMessage
    )
    $previousErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        $output = @(& $Program @Arguments)
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorAction
    }
    if ($exitCode -ne 0) {
        throw "$FailureMessage (exit $exitCode)"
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

    Write-Host "Checking Python static analysis and tests..."
    # Keep static analysis scoped to the same owned Python surface as pytest.
    # Pytest accepts directories as first-class targets, and our most common
    # domain loops use them (for example `test pipeline/passage`).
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
        & git ls-files --cached --others --exclude-standard -- $item.FullName |
            Where-Object { $_ -like '*.py' -and (Test-Path -LiteralPath $_ -PathType Leaf) } |
            ForEach-Object { $specificPythonTargets.Add((Join-Path $repoRoot $_)) }
        if ($LASTEXITCODE -ne 0) { throw "Targeted Python source discovery failed" }
    }
    $specificPythonTargets = @($specificPythonTargets | Sort-Object -Unique)
    if ($specificPythonTargets.Count -gt 0) {
        # A targeted pytest run should stay targeted. Full repository pyflakes
        # remains part of unscoped `test` and `verify`, while focused iterations
        # check the files they named instead of paying the whole-repo scan cost.
        for ($offset = 0; $offset -lt $specificPythonTargets.Count; $offset += 100) {
            $end = [Math]::Min($offset + 99, $specificPythonTargets.Count - 1)
            Invoke-NativeChecked $venvPython (@("-m", "pyflakes") + $specificPythonTargets[$offset..$end]) "Targeted Python static checks failed"
        }
    }
    else {
        # Walking all of ui also walks node_modules/build trees. Check owned
        # Python files, including new untracked source. Keep the file discovery in
        # PowerShell so Python source never has to survive Windows `-c` quoting.
        # Run pyflakes in bounded batches to stay below command-line length limits.
        $pythonSources = @(
            & git ls-files --cached --others --exclude-standard |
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
        $testFiles = @(
            $pythonSources |
                Where-Object {
                    (Split-Path -Leaf $_) -like 'test_*.py' -or
                    (Split-Path -Leaf $_) -like '*_test.py'
                }
        )
        $callerSetWorkers = @(
            $PytestArgs | Where-Object { $_ -eq "-n" -or $_ -like "-n*" -or $_ -like "--numprocesses*" }
        ).Count -gt 0
        $hasXdist = (
            (Test-Path -LiteralPath (Join-Path $repoRoot ".venv/Lib/site-packages/xdist") -PathType Container) -or
            (@(Get-ChildItem -Path (Join-Path $repoRoot ".venv/lib") -Filter "xdist" -Directory -Recurse -Depth 2 -ErrorAction SilentlyContinue).Count -gt 0)
        )
        if ($hasXdist -and -not $callerSetWorkers -and $testFiles.Count -gt 1) {
            $workers = [Math]::Max(2, [Math]::Min(6, [int][Math]::Floor([Environment]::ProcessorCount / 2)))
            $prevOmp = $env:OMP_NUM_THREADS
            $prevMkl = $env:MKL_NUM_THREADS
            try {
                $env:OMP_NUM_THREADS = "1"
                $env:MKL_NUM_THREADS = "1"
                Write-Host ("Tests: {0} files across {1} workers" -f $testFiles.Count, $workers)
                Invoke-NativeChecked $venvPython (@("-m", "pytest", "-n", "$workers", "--dist", "worksteal") + $testFiles + $PytestArgs) "Python tests failed"
            }
            finally {
                $env:OMP_NUM_THREADS = $prevOmp
                $env:MKL_NUM_THREADS = $prevMkl
            }
        }
        else {
            $testGroups = @($testFiles | Group-Object { Split-Path -Parent $_ })
            foreach ($group in $testGroups) {
                # Explicit files prevent a parent owner from recursively collecting
                # nested owners that will run in their own process later.
                Write-Host ("Tests: {0}" -f $group.Name)
                Invoke-NativeChecked $venvPython (@("-m", "pytest") + @($group.Group) + $PytestArgs) "$($group.Name) tests failed"
            }
        }
    }
    else {
        Invoke-NativeChecked $venvPython (@("-m", "pytest") + $PytestArgs) "Tests failed"
    }
}

function Invoke-Verify {
    if ($ActionArgs.Count) { throw "Usage: .\dev.ps1 verify (use test for targeted pytest arguments)" }
    Require-VenvPython

    # Python and the browser frontends are independent verification domains. A
    # failure in one should not hide the others and force another full slow run
    # just to discover the next problem. Report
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
        $failures.Add("JavaScript: pnpm is required for web verification")
    }
    else {
        & $runStep "Backend types" {
            Invoke-NativeChecked "pnpm" @("--dir", "backend", "typecheck") "Backend typecheck failed"
        }
        & $runStep "Backend tests" {
            Invoke-NativeChecked "pnpm" @("--dir", "backend", "test") "Backend tests failed"
        }
        foreach ($project in @("ui/enrollment", "ui/dashboard")) {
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
        $failures.Add("Desktop shell: cargo is required for desktop shell verification")
    }
    else {
        & $runStep "Desktop shell" {
            Invoke-NativeChecked "cargo" @(
                "check",
                "--locked",
                "--manifest-path",
                "ui/dashboard/desktop/Cargo.toml"
            ) "SmartCampus desktop shell check failed"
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
        & $venvPython -c "import pipeline.runtime; print('Package    : OK - ' + pipeline.runtime.__file__)"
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
        Write-Host ("Python     : MISSING - {0}" -f $venvPython)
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

    foreach ($path in @("pipeline/runtime/config.json", "ui/enrollment/package.json", "backend/package.json", "jetson/deploy/jetson.ps1")) {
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
    foreach ($relative in @(
        ".pytest_cache",
        "tmp",
        "ui/enrollment/dist",
        "ui/dashboard/dist",
        "ui/dashboard/desktop/target"
    )) {
        $path = Join-Path $repoRoot $relative
        if (Test-Path -LiteralPath $path) { $targets.Add($path) }
    }
    Get-ChildItem -LiteralPath $repoRoot -Directory -Force -Filter "pytest-cache-files-*" -ErrorAction SilentlyContinue |
        ForEach-Object { $targets.Add($_.FullName) }
    # Prune dependencies and evidence before walking, not after enumerating them.
    $skipDirectories = @(".git", ".venv", "node_modules", ".codex", ".worktrees", "output", "data", "dist", "target", "tmp")
    $pending = [System.Collections.Generic.Queue[string]]::new()
    $pending.Enqueue($repoRoot)
    while ($pending.Count) {
        foreach ($directory in Get-ChildItem -LiteralPath $pending.Dequeue() -Directory -Force -ErrorAction SilentlyContinue) {
            if ($directory.Attributes -band [System.IO.FileAttributes]::ReparsePoint) { continue }
            if ($directory.Name -eq "__pycache__") { $targets.Add($directory.FullName) }
            elseif ($directory.Name -notin $skipDirectories) { $pending.Enqueue($directory.FullName) }
        }
    }

    if (-not $targets.Count) {
        Write-Host "No disposable project caches found."
        return
    }
    foreach ($target in $targets | Sort-Object -Unique) {
        $resolved = [System.IO.Path]::GetFullPath($target)
        $rootPrefix = [System.IO.Path]::GetFullPath($repoRoot).TrimEnd([System.IO.Path]::DirectorySeparatorChar) + [System.IO.Path]::DirectorySeparatorChar
        if (-not $resolved.StartsWith($rootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to remove a path outside the repository: $resolved"
        }
        # A parent target (for example tmp/) may already have removed a nested
        # cache that was discovered during the initial scan. Treat that as a
        # successful cleanup rather than failing the whole command.
        if (-not (Test-Path -LiteralPath $resolved)) { continue }
        $ancestor = Get-Item -LiteralPath $resolved -Force
        while ($ancestor.FullName -ne $repoRoot) {
            if ($ancestor.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
                throw "Refusing to clean through a link: $($ancestor.FullName)"
            }
            $ancestor = $ancestor.Parent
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

function Invoke-PassageJobStatus {
    if ($ActionArgs.Count -gt 1) {
        throw "Usage: .\dev.ps1 passage-job [action]"
    }

    $lockPath = Join-Path $repoRoot ".codex\passage-heavy-job.lock"
    $receiptRoot = "pipeline/passage/benchmark/receipts"
    $receipts = Join-Path $repoRoot $receiptRoot
    $lock = $null
    if (Test-Path -LiteralPath $lockPath -PathType Leaf) {
        try {
            $lock = Get-Content -LiteralPath $lockPath -Raw | ConvertFrom-Json
        }
        catch {
            $lock = [pscustomobject]@{ pid = $null; action = $null; malformed = $true }
        }
    }

    $requestedAction = if ($ActionArgs.Count) { [string]$ActionArgs[0] } else { $null }
    function Resolve-PassageScientificAction {
        param([string]$Action)
        if (-not $Action) { return $null }
        $candidate = $Action -replace '-(?:prepare|render|run|train|fit|score)$', ''
        if (-not (Test-Path -LiteralPath $receipts -PathType Container)) { return $candidate }
        $matchingStem = Get-ChildItem -LiteralPath $receipts -File -Filter '*.json' |
            ForEach-Object {
                $name = $_.Name
                if ($name -match '^(.*?)-(?:freeze|result)-\d{8}\.json$') { [string]$Matches[1] }
            } |
            Where-Object { $_ -and ($candidate -eq $_ -or $candidate.StartsWith("$_-")) } |
            Sort-Object Length -Descending |
            Select-Object -First 1
        if ($matchingStem) { return [string]$matchingStem }
        return $candidate
    }
    function Find-PassageResultFile {
        param([string]$Action)
        if (-not $Action -or -not (Test-Path -LiteralPath $receipts -PathType Container)) { return $null }
        $escapedAction = [regex]::Escape($Action)
        return Get-ChildItem -LiteralPath $receipts -File -Filter "$Action*.json" |
            Where-Object { $_.Name -match "^$escapedAction(?:-result)?-\d{8}\.json$" } |
            Sort-Object { $_.BaseName.Substring($_.BaseName.Length - 8) }, Name -Descending |
            Select-Object -First 1
    }
    $canonicalRequestedAction = Resolve-PassageScientificAction $requestedAction
    $lockAction = if ($lock -and $lock.action) { [string]$lock.action } else { $null }
    $canonicalLockAction = Resolve-PassageScientificAction $lockAction
    $jobAction = if ($canonicalRequestedAction) { $canonicalRequestedAction } elseif ($canonicalLockAction) { $canonicalLockAction } else { $null }

    $process = $null
    if ($lock -and $lock.pid) {
        $process = Get-Process -Id ([int]$lock.pid) -ErrorAction SilentlyContinue
    }

    # The lock owner waits on the scientific child. Its CPU time alone does not
    # show progress. Report a best-effort live tree snapshot, not an epoch count.
    $processTree = $null
    if ($process) {
        try {
            $snapshot = @(Get-CimInstance Win32_Process -Property ProcessId,ParentProcessId,CreationDate -ErrorAction Stop)
            $rootNode = $snapshot | Where-Object { $_.ProcessId -eq $process.Id } | Select-Object -First 1
            if ($rootNode) {
                $nodes = @($rootNode)
                $seen = @{}; $seen[[int]$rootNode.ProcessId] = $true
                for ($i = 0; $i -lt $nodes.Count; $i++) {
                    $parent = $nodes[$i]
                    foreach ($child in $snapshot) {
                        if ($child.ParentProcessId -eq $parent.ProcessId -and
                            $child.CreationDate -ge $parent.CreationDate -and
                            -not $seen.ContainsKey([int]$child.ProcessId)) {
                            $seen[[int]$child.ProcessId] = $true
                            $nodes += $child
                        }
                    }
                }
                $live = @(foreach ($node in $nodes) {
                    $member = Get-Process -Id ([int]$node.ProcessId) -ErrorAction SilentlyContinue
                    if ($member -and [math]::Abs(($member.StartTime - $node.CreationDate).TotalSeconds) -lt 1) { $member }
                })
                if ($live | Where-Object { $_.Id -eq $process.Id }) {
                    $processTree = [ordered]@{
                        elapsed_seconds = [math]::Round(((Get-Date) - $process.StartTime).TotalSeconds, 1)
                        descendant_pids = @($live | Where-Object { $_.Id -ne $process.Id } | ForEach-Object { $_.Id })
                        live_cpu_seconds = [math]::Round([double]($live | Measure-Object CPU -Sum).Sum, 1)
                        live_working_set_mb = [math]::Round([double]($live | Measure-Object WorkingSet64 -Sum).Sum / 1MB, 1)
                    }
                }
            }
        }
        catch {
            # Missing CIM or a process exiting mid-snapshot must not alter the
            # lock disposition. Null means tree telemetry is unavailable.
        }
    }

    $resultFile = $null
    $discoveredFreezeFile = $null
    if ($jobAction -and (Test-Path -LiteralPath $receipts -PathType Container)) {
        $resultFile = Find-PassageResultFile $jobAction
    }
    elseif (Test-Path -LiteralPath $receipts -PathType Container) {
        # File times describe a checkout or copy, not when the research happened.
        # Follow Git history and resolve the newest committed scientific experiment
        # receipt, whether it is a completed result or a newer frozen experiment.
        # Tooling/audit/invalidation receipts are intentionally skipped.
        $recentReceipts = & git -C $repoRoot log -n 30 --format= --name-only --diff-filter=AM -- $receiptRoot |
            Where-Object { $_ -like '*.json' } | Select-Object -Unique
        foreach ($path in $recentReceipts) {
            $receiptName = [string][System.IO.Path]::GetFileName([string]$path)
            if ($receiptName -match '-result-\d{8}\.json$') {
                $receiptKind = 'result'
            }
            elseif ($receiptName -match '-freeze-\d{8}\.json$') {
                $receiptKind = 'freeze'
            }
            else {
                continue
            }
            $receiptStem = [string]($receiptName -replace "-$receiptKind-\d{8}\.json$", '')
            $candidatePath = Join-Path $repoRoot $path
            if (-not (Test-Path -LiteralPath $candidatePath -PathType Leaf)) { continue }
            try {
                $candidateJson = Get-Content -LiteralPath $candidatePath -Raw | ConvertFrom-Json
                $isScientificResult = $receiptKind -eq 'result' -and [bool]$candidateJson.decision
                $isScientificFreeze = $receiptKind -eq 'freeze' -and (
                    ($candidateJson.bindings -and $candidateJson.bindings.helper_sha256) -or
                    ([string]$candidateJson.status).StartsWith('frozen')
                )
                if ($isScientificResult) {
                    $resultFile = Get-Item -LiteralPath $candidatePath
                    $jobAction = $receiptStem
                    break
                }
                if ($isScientificFreeze) {
                    $discoveredFreezeFile = Get-Item -LiteralPath $candidatePath
                    $jobAction = $receiptStem
                    break
                }
            }
            catch {
                continue
            }
        }
    }

    # Git history can select a newly frozen canonical action before its local
    # result receipt is committed.  Re-scan that resolved action so a finished
    # experiment is never reported as ready to run again.
    if (-not $resultFile -and $jobAction) {
        $resultFile = Find-PassageResultFile $jobAction
    }

    $freezeFile = $discoveredFreezeFile
    $freezeJson = $null
    if ($jobAction -and -not $freezeFile -and (Test-Path -LiteralPath $receipts -PathType Container)) {
        $freezeFile = Get-ChildItem -LiteralPath $receipts -File -Filter "$jobAction-freeze-*.json" |
            Sort-Object Name -Descending | Select-Object -First 1
    }
    if ($freezeFile) {
        try {
            $freezeJson = Get-Content -LiteralPath $freezeFile.FullName -Raw | ConvertFrom-Json
        }
        catch {
            $freezeJson = $null
        }
        if (-not $resultFile -and $freezeJson.result_path) {
            $localResult = Join-Path $repoRoot ([string]$freezeJson.result_path)
            if (Test-Path -LiteralPath $localResult -PathType Leaf) {
                $resultFile = Get-Item -LiteralPath $localResult
            }
        }
    }

    $resultSummary = $null
    if ($resultFile) {
        try {
            $result = Get-Content -LiteralPath $resultFile.FullName -Raw | ConvertFrom-Json
            function Get-CompactPassageResultField {
                param(
                    [object]$Value,
                    [int]$MaxJsonChars = 6000
                )
                if ($null -eq $Value) { return $null }
                $json = $Value | ConvertTo-Json -Depth 8 -Compress
                if ($json.Length -le $MaxJsonChars) { return $Value }
                return [ordered]@{
                    omitted = "field_exceeds_compact_limit"
                    json_chars = $json.Length
                }
            }
            $validation = $result.validation
            $dense = if ($result.by_family) { $result.by_family.dense_crowd } else { $null }
            $acceptance = $result.acceptance
            $validationGate = if ($result.validation_gate) { $result.validation_gate } elseif ($validation -and $validation.gate) { $validation.gate } elseif ($validation -and $validation.event_scores) { $validation.event_scores.gate } else { $null }
            $independentGate = if ($result.independent_gate) { $result.independent_gate } elseif ($result.independent -and $result.independent.gate) { $result.independent.gate } elseif ($result.independent -and $result.independent.event_scores) { $result.independent.event_scores.gate } else { $null }
            $validationBaseline = if ($result.baseline) { $result.baseline } elseif ($validation -and $validation.baseline) { $validation.baseline } elseif ($validation -and $validation.event_scores) { $validation.event_scores.baseline } else { $null }
            $validationCandidate = if ($result.candidate) { $result.candidate } elseif ($validation -and $validation.candidate) { $validation.candidate } elseif ($validation -and $validation.event_scores) { $validation.event_scores.candidate } else { $null }
            $independentBaseline = if ($result.independent_baseline) { $result.independent_baseline } elseif ($result.independent -and $result.independent.baseline) { $result.independent.baseline } else { $null }
            $independentCandidate = if ($result.independent_candidate) { $result.independent_candidate } elseif ($result.independent -and $result.independent.candidate) { $result.independent.candidate } else { $null }
            if ($independentBaseline -and $independentBaseline.total) { $independentBaseline = $independentBaseline.total }
            if ($independentCandidate -and $independentCandidate.total) { $independentCandidate = $independentCandidate.total }
            if ($validationBaseline -and $validationBaseline.total) { $validationBaseline = $validationBaseline.total }
            if ($validationCandidate -and $validationCandidate.total) { $validationCandidate = $validationCandidate.total }
            $population = if ($result.population) { $result.population } elseif ($result.dev_population) { $result.dev_population } elseif ($result.train_population) { $result.train_population } else { $null }
            $reason = $null
            foreach ($candidateReason in @($result.reason, $result.scientific_conclusion, $result.interpretation)) {
                if ($candidateReason -is [string] -and $candidateReason) {
                    $reason = $candidateReason
                    break
                }
            }
            $resultSummary = [ordered]@{
                path = $resultFile.FullName.Substring($repoRoot.Length + 1).Replace('\', '/')
                receipt_bytes = $resultFile.Length
                kind = $result.kind
                decision = $result.decision
                failure_stage = $result.failure_stage
                reason = $reason
                summary = Get-CompactPassageResultField $result.summary
                checks = Get-CompactPassageResultField $result.checks
                next_action = if ($result.next_action -is [string]) { $result.next_action } else { $null }
                population = if ($population -and ($null -ne $population.supervised -or $null -ne $population.positive -or $null -ne $population.negative)) {
                    [ordered]@{ supervised = $population.supervised; positive = $population.positive; negative = $population.negative }
                } else { $null }
                validation = if ($validation -and ($null -ne $validation.auroc -or $null -ne $validation.max_zero_fp_true_positives_strict)) {
                    [ordered]@{ auroc = $validation.auroc; strict_zero_fp_tp = $validation.max_zero_fp_true_positives_strict }
                } else { $null }
                dense_validation_auroc = if ($dense) { $dense.auroc } else { $null }
                acceptance_pass = if ($acceptance) { $acceptance.pass } else { $null }
                validation_pass = if ($validationGate) { $validationGate.pass } else { $null }
                validation_baseline = if ($validationBaseline -and $null -ne $validationBaseline.tp) {
                    [ordered]@{ tp = $validationBaseline.tp; fp = $validationBaseline.fp; fn = $validationBaseline.fn; duplicates = $validationBaseline.duplicates }
                } else { $null }
                validation_candidate = if ($validationCandidate -and $null -ne $validationCandidate.tp) {
                    [ordered]@{ tp = $validationCandidate.tp; fp = $validationCandidate.fp; fn = $validationCandidate.fn; duplicates = $validationCandidate.duplicates }
                } else { $null }
                independent_pass = if ($independentGate) { $independentGate.pass } else { $null }
                independent_generated = $result.independent_generated
                independent_baseline = if ($independentBaseline -and $null -ne $independentBaseline.tp) {
                    [ordered]@{ tp = $independentBaseline.tp; fp = $independentBaseline.fp; fn = $independentBaseline.fn; duplicates = $independentBaseline.duplicates }
                } else { $null }
                independent_candidate = if ($independentCandidate -and $null -ne $independentCandidate.tp) {
                    [ordered]@{ tp = $independentCandidate.tp; fp = $independentCandidate.fp; fn = $independentCandidate.fn; duplicates = $independentCandidate.duplicates }
                } else { $null }
                modified = $resultFile.LastWriteTime.ToString('s')
            }
        }
        catch {
            $resultSummary = [ordered]@{
                path = $resultFile.FullName.Substring($repoRoot.Length + 1).Replace('\', '/')
                parse_error = $_.Exception.Message
            }
        }
    }

    $gitStatus = @(& git -C $repoRoot status --short --branch 2>$null)
    $gitHeader = if ($gitStatus.Count) { [string]$gitStatus[0] } else { "" }
    $dirty = if ($gitStatus.Count -gt 1) { @($gitStatus[1..($gitStatus.Count - 1)]) } else { @() }
    $branch = if ($gitHeader -match '^## ([^.\s]+)') { $Matches[1] } else { $null }
    $ahead = if ($gitHeader -match '\[ahead (\d+)') { [int]$Matches[1] } else { 0 }

    $experimentState = $null
    if ($jobAction) {
        $exactExperimentStem = $jobAction.Replace('-', '_')
        $baseExperimentStem = (($jobAction -replace '-v\d+$', '').Replace('-', '_'))
        $helperCandidates = @(@(
            "pipeline/passage/experiment/$exactExperimentStem/probe.py",
            "pipeline/passage/experiment/$baseExperimentStem/probe.py"
        ) | Select-Object -Unique)
        $helperRelative = $helperCandidates[-1]
        if ($freezeJson.helper_path) {
            $helperRelative = [string]$freezeJson.helper_path
        }
        else {
            foreach ($candidate in $helperCandidates) {
                $candidatePath = Join-Path $repoRoot ($candidate.Replace('/', '\'))
                if (Test-Path -LiteralPath $candidatePath -PathType Leaf) {
                    $helperRelative = $candidate
                    break
                }
            }
        }
        $helperPath = Join-Path $repoRoot ($helperRelative.Replace('/', '\'))
        $helperExists = Test-Path -LiteralPath $helperPath -PathType Leaf
        $helperTracked = $false
        $helperSha = $null
        if ($helperExists) {
            $trackedHelper = @(& git -C $repoRoot ls-files -- $helperRelative 2>$null)
            $helperTracked = $trackedHelper.Count -gt 0
            $helperSha = (Get-FileHash -LiteralPath $helperPath -Algorithm SHA256).Hash.ToLowerInvariant()
        }

        $freezeHelperSha = $null
        $freezeTracked = $false
        $freezeRelative = $null
        if ($freezeFile) {
            $freezeRelative = $freezeFile.FullName.Substring($repoRoot.Length + 1).Replace('\', '/')
            $trackedFreeze = @(& git -C $repoRoot ls-files -- $freezeRelative 2>$null)
            $freezeTracked = $trackedFreeze.Count -gt 0
            if ($freezeJson.bindings -and $freezeJson.bindings.helper_sha256) {
                $freezeHelperSha = ([string]$freezeJson.bindings.helper_sha256).ToLowerInvariant()
            }
        }

        $helperBindingMatch = if ($freezeHelperSha) { $freezeHelperSha -eq $helperSha } else { $null }
        $sameActionRunning = $process -and $canonicalLockAction -eq $jobAction
        $lifecycle = if ($resultFile) {
            "finished"
        }
        elseif ($sameActionRunning) {
            "running"
        }
        elseif ($freezeFile -and $helperBindingMatch -eq $false) {
            "frozen_helper_drift"
        }
        elseif ($freezeFile) {
            "frozen_ready"
        }
        elseif ($helperExists) {
            "draft_unfrozen"
        }
        else {
            "not_found"
        }

        $experimentState = [ordered]@{
            canonical_action = $jobAction
            lifecycle = $lifecycle
            helper = [ordered]@{
                path = $helperRelative
                exists = $helperExists
                tracked = $helperTracked
                sha256 = $helperSha
            }
            freeze = if ($freezeFile) {
                [ordered]@{
                    path = $freezeRelative
                    tracked = $freezeTracked
                    helper_sha256 = $freezeHelperSha
                    helper_binding_match = $helperBindingMatch
                }
            } else { $null }
            result_path = if ($resultSummary) { $resultSummary.path } else { $null }
        }
    }

    $disposition = "status_only"
    $recommendedNext = "inspect_status"
    if ($requestedAction -or $jobAction) {
        if ($resultFile) {
            $disposition = "read_result"
            $recommendedNext = "read_result_before_launching_any_work"
        }
        elseif ($process -and $canonicalLockAction -eq $jobAction) {
            $disposition = "follow_existing"
            $recommendedNext = "follow_existing_job_do_not_launch_duplicate"
        }
        elseif ($process) {
            $disposition = "blocked_by_other"
            $recommendedNext = "follow_other_heavy_job_before_launching_requested_action"
        }
        elseif ($experimentState -and $experimentState.lifecycle -eq "frozen_helper_drift") {
            $disposition = "binding_drift"
            $recommendedNext = "restore_frozen_helper_or_create_a_new_freeze_before_running"
        }
        elseif ($experimentState -and $experimentState.lifecycle -eq "draft_unfrozen") {
            $disposition = "freeze_before_run"
            $recommendedNext = "preflight_helper_imports_then_freeze_scientific_contract_before_scores_or_heavy_work"
        }
        else {
            $disposition = "ready_to_run"
            $recommendedNext = "validate_frozen_binding_then_launch_one_attached_job"
        }
    }

    $payload = [ordered]@{
        branch = $branch
        ahead_of_origin_main = $ahead
        dirty_count = $dirty.Count
        dirty = @($dirty | Select-Object -First 8)
        requested_action = $requestedAction
        disposition = $disposition
        recommended_next = $recommendedNext
        experiment = $experimentState
        heavy_job = if ($lock) {
            [ordered]@{
                action = $lock.action
                pid = $lock.pid
                alive = $null -ne $process
                cpu_seconds = if ($process) { [math]::Round([double]$process.CPU, 1) } else { $null }
                working_set_mb = if ($process) { [math]::Round([double]$process.WorkingSet64 / 1MB, 1) } else { $null }
                process_tree = $processTree
            }
        } else {
            [ordered]@{ action = $null; pid = $null; alive = $false; cpu_seconds = $null; working_set_mb = $null; process_tree = $null }
        }
        result = $resultSummary
    }
    $payload | ConvertTo-Json -Depth 6 -Compress
}

function Invoke-PassageScientificRun {
    Require-VenvPython
    if (-not $ActionArgs.Count) {
        throw "Usage: .\dev.ps1 passage-run --action <name> --helper <file> --receipt <freeze> --result <result> -- <command>"
    }
    $arguments = @("-m", "pipeline.passage.benchmark.scientific_run") + $ActionArgs
    Invoke-NativeChecked $venvPython $arguments "Passage scientific run was blocked or failed"
}

Push-Location $repoRoot
try {
    switch ($Action) {
        "help" { Show-Help }
        "setup" { Invoke-LocalSetup }
        "doctor" { Invoke-Doctor }
        "check" {
            Require-VenvPython
            Invoke-NativeChecked $venvPython @("-m", "pipeline.runtime.config", "--config", "pipeline/runtime/config.json") "Production settings are invalid"
        }
        "validate" {
            $validationAction = if ($ActionArgs.Count) { $ActionArgs[0].ToLowerInvariant() } else { "help" }
            if ($validationAction -in @("help", "--help", "-h")) {
                Show-ValidationHelp
                break
            }
            if (-not $validationCommands.Contains($validationAction)) {
                throw "Unknown validation command '$validationAction'. Run '.\dev.ps1 validate --help'."
            }
            Require-VenvPython
            [string[]]$validationArgs = if ($ActionArgs.Count -gt 1) {
                @($ActionArgs[1..($ActionArgs.Count - 1)] | ForEach-Object { [string]$_ })
            }
            else {
                @()
            }
            if ($Help) {
                $validationArgs += "--help"
            }
            $commandArgs = $validationCommands[$validationAction].Args
            Invoke-NativeChecked $venvPython (@($commandArgs) + $validationArgs) "Validation command failed"
        }
        "dashboard" {
            $dashboardLauncher = Join-Path $repoRoot "ui\dashboard\client\launch.ps1"
            & $dashboardLauncher @ActionArgs
        }
        "benchmark" {
            Require-VenvPython
            $benchmarkArgs = if ($ActionArgs.Count) { $ActionArgs } else { @("--help") }
            Invoke-NativeChecked $venvPython (@("-m", "jetson.benchmark") + $benchmarkArgs) "Benchmark command failed; read the saved run for missing work"
        }
        "test" {
            Invoke-PythonTests -PytestArgs $ActionArgs
        }
        "verify" { Invoke-Verify }
        "web-build" {
            if (-not (Test-ExternalCommand "pnpm")) { throw "pnpm is not available on PATH." }
            Invoke-NativeChecked "pnpm" @("--dir", "ui/enrollment", "build") "Enrollment build failed"
        }
        "clean" { Remove-DisposableCaches }
        "link" { Invoke-Link }
        "passage-job" { Invoke-PassageJobStatus }
        "passage-run" { Invoke-PassageScientificRun }
        "jetson" {
            $jetsonAction = if ($ActionArgs.Count) { [string]$ActionArgs[0] } else { "help" }
            if ($jetsonAction.ToLowerInvariant() -in @("deploy", "engine-deploy")) {
                Require-VenvPython
                $configArgs = @("-m", "pipeline.runtime.config", "--config", "pipeline/runtime/config.json")
                Invoke-NativeChecked $venvPython $configArgs "Production settings are invalid" | Out-Null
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
