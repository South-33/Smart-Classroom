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
    [ValidateSet("help", "doctor", "check", "validate", "desktop", "test", "verify", "web-build", "clean", "link", "jetson")]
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
    Write-Host "  .\dev.ps1 validate remote ...     Exercise both remote previews during a Jetson soak"
    Write-Host "  .\dev.ps1 validate enrollment ... Compare enrollment template strategies"
    Write-Host "  .\dev.ps1 validate record ...     Record synchronized doorway cameras"
    Write-Host "  .\dev.ps1 validate body-reid ...  Run historical spent Body ReID evidence"
    Write-Host "  .\dev.ps1 validate continuity-rescue ...  Gate event-triggered learned continuity rescue on current-tracker residuals"
    Write-Host "  .\dev.ps1 validate continuity-harvest ... Harvest/freeze tagged current-tracker rescue evidence"
    Write-Host "  .\dev.ps1 validate passage-successor ...  Train/evaluate the current bbox+pose per-track successor"
    Write-Host "  .\dev.ps1 validate passage ...    Historical retired passage replay only"
    Write-Host "  .\dev.ps1 validate pilot-passage ...  Historical retired V32 evidence tooling only"
    Write-Host "      status                         Show one read-only bird's-eye pilot/evidence/compute status"
    Write-Host "      audit-inbox ...               List remote completed audit occurrences using markers only"
    Write-Host "      policy-status ...              Verify live recorder audit policy against the frozen prospective contract"
    Write-Host "      opportunities                  Verify the all-clock audit opportunity ledger for the active policy"
    Write-Host "      activate-policy <policy.json>  Guardedly activate a frozen prospective policy on the Jetson"
    Write-Host "      close-at-truth-target ...      Pause at the raw truth target, then freeze the exact cutoff after chronology cleanup"
    Write-Host "      retire-runtime-contract ...    Pause and seal a superseded cohort as explicitly ineligible for old-policy scoring"
    Write-Host "      reject-successor               Freeze the current successor as production-rejected without opening candidate output"
    Write-Host "      supersede-acquisition ...      Historical V32 acquisition migration only; requires the retired live contract"
    Write-Host "      recording-inbox ...           List completed automatic recordings using zero-byte markers only"
    Write-Host "      cycle                          Preserve new audits and scout camera-only positives without eager exhaustive rendering"
    Write-Host "      audit-cycle ...               Preserve new audits and run candidate-blind motion ranking"
    Write-Host "      prospective-review ...        Prepare exhaustive review, or -PositiveOnly / -UpgradeSessionId fast paths"
    Write-Host "      idle-cleanup-plan              Show the one earliest pre-target exhaustive review that cannot become wasted cutoff work"
    Write-Host "      freeze-positive ...            Freeze visually confirmed sampled positive truth; auto-pause at the fixed target"
    Write-Host "      freeze-salvage ...             Finalize a negative-incapable audit after full positive-search review"
    Write-Host "      freeze-exhaustive ...          Finalize one every-frame audit by session ID; auto-advance cutoff cleanup"
    Write-Host "      score-prospective ...          Historical sealed V32 scorer; not a production qualification route"
    Write-Host "      prepare-linkage-review ...     Rebuild/reuse post-score synchronized A|B actor-linkage review sheets"
    Write-Host "      freeze-linkage-review ...      Freeze explicit same-person/wrong-person review for every scored event"
    Write-Host "      positive-scout ...            Scout preserved-unselected prospective audits without spending them as truth selections"
    Write-Host "      positive-cycle ...            Preserve/screen completed ordinary recordings for visible positives"
    Write-Host "      preserve-new-audits ...       Fetch and hash-bind every completed audit not yet frozen"
    Write-Host "      fetch-blind-media ...         Copy completed ordinary A/B media without candidate output"
    Write-Host "      fetch-audit ...               Copy only pre-truth-safe audit media from the Jetson"
    Write-Host "      fetch-frozen-media ...        Restore or verify only media bound by a frozen selection"
    Write-Host "      fetch-live ...                Copy live metadata only after frozen-truth binding checks"
    Write-Host "      audit-status ...              Derive scored/unspent audit state from frozen artifacts"
    Write-Host "      prospective-status ...        Show only evidence governed by the frozen prospective audit policy"
    Write-Host "      acceptance-status ...         Aggregate the prospective score and hash-bound wrong-person review gate"
    Write-Host "      audit-review-plan ...         List the next prospective preserved audits in chronological order"
    Write-Host "      recall-evidence-target ...    Plan independent positives needed for a requested recall Wilson lower95"
    Write-Host "      review-progress ...           Resume an exhaustive every-frame page review from a disposable checklist"
    Write-Host "  .\dev.ps1 validate inspect ...    Build the synchronized replay viewer"
    Write-Host "  .\dev.ps1 validate video ...      Fast coarse-to-fine recording investigation for agents"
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
        Invoke-NativeChecked $venvPython @("-m", "pyflakes", "pipeline", "jetson", "ui") "Python static checks failed"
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
                if ($pilotSubcommand.ToLowerInvariant() -in @("cycle", "status", "policy-status", "prospective-status", "acceptance-status", "opportunities", "idle-cleanup-plan", "reject-successor")) {
                    . (Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_policy.ps1")
                    $activeProspectivePolicy = Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot
                }
                if ($pilotSubcommand.ToLowerInvariant() -eq "status") {
                    if ($validationArgs.Count -gt 1) {
                        throw "pilot-passage status takes no arguments."
                    }
                    $statusScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_status.ps1"
                    Invoke-NativeChecked "powershell" @(
                        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $statusScript, "-Compact"
                    ) "Pilot passage status failed"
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
                    if ($validationArgs.Count -gt 1) {
                        throw "pilot-passage cycle takes no arguments. Use audit-cycle or positive-cycle for custom paths/options."
                    }
                    $preserveScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_audit_preserve.ps1"
                    $prospectiveScoutScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_prospective_audit_scout.ps1"
                    $positiveScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_positive_cycle.ps1"
                    $transferScript = Join-Path $repoRoot "pipeline\validation\experiments\passage_research\pilot_recording_transfer.ps1"
                    $prospectivePolicy = [string]$activeProspectivePolicy.path
                    $policyStatus = Invoke-NativeJsonChecked "powershell" @(
                        "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $transferScript,
                        "policy-status", "-Policy", $prospectivePolicy
                    ) "Pilot passage live audit-policy status failed"
                    # Preservation is chronological and activity-blind. Motion screening is
                    # useful only when a person deliberately wants navigation hints, so the
                    # normal catch-up path does not spend time rendering it for every audit.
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

                    # Routine cycle owns the prospective population-evidence lane. Ordinary
                    # recorder footage can help deliberately hunt for positive examples, but
                    # it cannot make prospective recall identifiable. Report that backlog
                    # without fetching/screening it here; `positive-cycle` remains the
                    # explicit lower-priority discovery command.
                    $positive = Invoke-NativeJsonChecked "powershell" @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $positiveScript, "-PlanOnly") "Pilot passage positive-discovery planning failed"
                    [pscustomobject]@{
                        mode = "pilot-passage-cycle"
                        live_policy = $policyStatus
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
                        prospective_scout = [pscustomobject]@{
                            changed = [bool]$prospectiveScout.changed
                            selected_session_count = [int]$prospectiveScout.plan.selected_session_count
                            candidate_window_count = [int]$prospectiveScout.candidate_window_count
                            candidate_session_ids = @($prospectiveScout.candidate_session_ids)
                            review_queue = @($prospectiveScout.review_queue)
                            disposition = if (@($prospectiveScout.candidate_session_ids).Count) { "candidate_sessions_need_full_camera_review" } elseif ([int]$prospectiveScout.plan.selected_session_count) { "scouted_no_positive_proof" } else { "caught_up" }
                            next_action = [string]$prospectiveScout.next_action
                        }
                        prospective_review = [pscustomobject]@{
                            changed = $false
                            selected_session_count = 0
                            disposition = if (@($prospectiveScout.candidate_session_ids).Count) {
                                "deferred_while_scout_positive_needs_confirmation"
                            } elseif ($null -ne $idleCleanup.next_item) {
                                "earliest_guaranteed_cutoff_cleanup_available"
                            } else {
                                "deferred_until_new_in_scope_evidence"
                            }
                            pending_page_count = 0
                            review_complete = $false
                            idle_truth_cleanup = $idleCleanup
                            next_command = if (@($prospectiveScout.candidate_session_ids).Count) {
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
                            truth_crossings = [int]$prospectiveStatus.summary.truth_crossings
                            recall_identifiable = [bool]$prospectiveStatus.summary.recall_identifiable
                            recall_evidence_state = [string]$prospectiveStatus.summary.recall_evidence_state
                            preserved_unselected_session_count = [int]$prospectiveStatus.summary.preserved_unselected_session_count
                            acceptance_error_budget = $prospectiveStatus.acceptance_error_budget
                            unspent_session_count = [int]$prospectiveStatus.summary.unspent_session_count
                            chain_error_count = [int]$prospectiveStatus.summary.chain_error_count
                        }
                        next_action = if (@($prospectiveScout.candidate_session_ids).Count) {
                            [string]$prospectiveScout.next_action
                        } elseif ($null -ne $idleCleanup.next_item) {
                            [string]$idleCleanup.next_item.command
                        } else {
                            [string]$prospectiveScout.next_action
                        }
                        ordinary_positive_discovery = [pscustomobject]@{
                            changed = $false
                            disposition = "reported_only"
                            discovered_new_session_count = [int]($positive.summary.new_session_count)
                            processed_session_count = 0
                            deferred_session_count = [int]($positive.summary.new_session_count)
                            selection = $null
                            top_handoff_motion_score = $null
                            next_action = "Run .\dev.ps1 validate pilot-passage positive-cycle when deliberate ordinary positive discovery is useful."
                        }
                    } | ConvertTo-Json -Depth 8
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
                if ($pilotSubcommand.ToLowerInvariant() -eq "positive-scout") {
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
            if ($validationAction -eq "passage-successor") {
                Invoke-NativeChecked $venvPython (@(
                    "-m", "pipeline.validation.experiments.passage_research.synthetic_track_model"
                ) + $validationArgs) "Passage successor validation command failed"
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
                "passage" { "pipeline/src/smartcampus/passage/validation/replay_passage_dataset.py" }
                "inspect" { "pipeline/validation/inspect_production_replay.py" }
                "video" { "pipeline/validation/video_agent_harness.py" }
                default { throw "Usage: .\dev.ps1 validate replay|profile|capacity|remote|enrollment|record|body-reid|continuity-rescue|continuity-harvest|passage|passage-successor|pilot-passage|inspect|video [args]" }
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
