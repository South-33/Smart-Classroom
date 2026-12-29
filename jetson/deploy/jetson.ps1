<#
.SYNOPSIS
One front door for SmartCampus Jetson work from Windows.

.DESCRIPTION
Wraps the lower-level Jetson helpers so day-to-day work can use one command:
`jetson\deploy\jetson.ps1 exec ...`, `script ...`, `sync`, `plan`, or `shell`.
The lower-level helpers remain available for unusual cases, but this script is
the default interface for agents and humans.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson.ps1 exec "python jetson/deploy/check_readiness.py"

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson.ps1 script .\jetson\deploy\output\tmp\probe.sh

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson.ps1 plan

.EXAMPLE
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("deploy", "deploy-status", "alignment", "benchmark", "passage-benchmark", "passage-review", "engine-deploy", "recorder-deploy", "check", "doctor", "health", "diagnose", "logs", "soak", "verify-restarts", "shell", "plan", "sync", "pull", "exec", "script", "run", "readiness", "help")]
    [string]$Action = "help",

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs = @()
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$recordingArchiveRelative = "pipeline/recording/data"
$passageReviewRootRelative = "pipeline/passage/review/data/reviews"
$passageReviewOutputRelative = "pipeline/passage/review/output"
$passageVideoReviewsRelative = "$passageReviewOutputRelative/video_reviews"
$passageReviewTransfersRelative = "$passageReviewOutputRelative/transfers"
$passageVideoTransportsRelative = "$passageReviewOutputRelative/video_transports"
$gitCommonDirectory = ((& git -C $repoRoot rev-parse --git-common-dir) | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $gitCommonDirectory) {
    throw "Could not resolve the shared Git directory for deploy state."
}
$gitCommonDirectory = if ([IO.Path]::IsPathRooted($gitCommonDirectory)) {
    [IO.Path]::GetFullPath($gitCommonDirectory)
}
else {
    [IO.Path]::GetFullPath((Join-Path $repoRoot $gitCommonDirectory))
}
$sharedRepoRoot = Split-Path -Parent $gitCommonDirectory
$deployResultPath = Join-Path $sharedRepoRoot ".codex\jetson-deploy-result.json"

$exclusiveJetsonActions = @(
    "deploy",
    "engine-deploy",
    "recorder-deploy",
    "sync",
    # Arbitrary remote command surfaces can stop/start/unmask services. They
    # must never overlap a benchmark or deploy that owns cameras and IPC.
    "exec",
    "script",
    "run",
    "shell",
    "check",
    "soak",
    "benchmark",
    "verify-restarts",
    "passage-benchmark"
)
$jetsonOperationMetadataPath = Join-Path $repoRoot ".codex\jetson-operation.json"
$jetsonOperationMutex = $null
$jetsonOperationMutexLocked = $false
$jetsonOperationWaitSeconds = 0.0
if ($Action -in $exclusiveJetsonActions) {
    if ($env:SMARTCAMPUS_JETSON_EXCLUSIVE_WAIT_SECONDS) {
        try {
            $jetsonOperationWaitSeconds = [double]::Parse(
                [string]$env:SMARTCAMPUS_JETSON_EXCLUSIVE_WAIT_SECONDS,
                [Globalization.CultureInfo]::InvariantCulture
            )
        }
        catch {
            throw "SMARTCAMPUS_JETSON_EXCLUSIVE_WAIT_SECONDS must be a number from 0 through 600."
        }
        if (
            [double]::IsNaN($jetsonOperationWaitSeconds) -or
            [double]::IsInfinity($jetsonOperationWaitSeconds) -or
            $jetsonOperationWaitSeconds -lt 0.0 -or
            $jetsonOperationWaitSeconds -gt 600.0
        ) {
            throw "SMARTCAMPUS_JETSON_EXCLUSIVE_WAIT_SECONDS must be a number from 0 through 600."
        }
    }
    $jetsonOperationMutex = [Threading.Mutex]::new(
        $false,
        "Global\SmartCampusJetsonExclusiveOperation"
    )
    try {
        $jetsonOperationMutexLocked = if ($jetsonOperationWaitSeconds -gt 0.0) {
            $jetsonOperationMutex.WaitOne(
                [TimeSpan]::FromSeconds($jetsonOperationWaitSeconds)
            )
        }
        else {
            $jetsonOperationMutex.WaitOne(0)
        }
    }
    catch [Threading.AbandonedMutexException] {
        # The previous command was killed. Windows transferred the abandoned
        # mutex to this process, so continuing is safe.
        $jetsonOperationMutexLocked = $true
    }
    if (-not $jetsonOperationMutexLocked) {
        $holderDetail = ""
        if (Test-Path -LiteralPath $jetsonOperationMetadataPath -PathType Leaf) {
            try {
                $holder = Get-Content -LiteralPath $jetsonOperationMetadataPath -Raw | ConvertFrom-Json
                $holderPid = [int]$holder.pid
                $holderProcess = Get-Process -Id $holderPid -ErrorAction SilentlyContinue
                if ($null -ne $holderProcess) {
                    $holderAction = [string]$holder.action
                    $holderStarted = [string]$holder.started_at_utc
                    $holderDetail = (
                        " Holder: PID {0}, action '{1}', started {2}." -f
                        $holderPid, $holderAction, $holderStarted
                    )
                }
            }
            catch {
                # Metadata is diagnostic only. A malformed/stale file must
                # never weaken the mutex or block a useful contention error.
            }
        }
        $jetsonOperationMutex.Dispose()
        $waitDetail = if ($jetsonOperationWaitSeconds -gt 0.0) {
            " Waited up to $($jetsonOperationWaitSeconds.ToString('0.###', [Globalization.CultureInfo]::InvariantCulture)) seconds."
        }
        else {
            ""
        }
        throw (
            "Another SmartCampus Jetson operation is already running. " +
            "Wait for it to finish before starting '$Action'." +
            $waitDetail +
            $holderDetail
        )
    }
    $metadataDirectory = Split-Path -Parent $jetsonOperationMetadataPath
    New-Item -ItemType Directory -Force -Path $metadataDirectory | Out-Null
    $metadataTemporary = "$jetsonOperationMetadataPath.tmp-$PID"
    @{
        pid = $PID
        action = $Action
        started_at_utc = [DateTime]::UtcNow.ToString("o")
    } | ConvertTo-Json -Compress | Set-Content -LiteralPath $metadataTemporary -Encoding UTF8
    Move-Item -LiteralPath $metadataTemporary -Destination $jetsonOperationMetadataPath -Force
}

function Invoke-Helper {
    param(
        [string]$Name,
        [string[]]$ForwardArgs = @()
    )
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot $Name) @ForwardArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Invoke-HelperDirect {
    param(
        [string]$Name,
        [hashtable]$Parameters
    )
    & (Join-Path $PSScriptRoot $Name) @Parameters
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

function Invoke-TimedStep {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name,
        [Parameter(Mandatory = $true)]
        [scriptblock]$Operation
    )
    $timer = [System.Diagnostics.Stopwatch]::StartNew()
    $succeeded = $false
    try {
        & $Operation
        $succeeded = $true
    }
    finally {
        $timer.Stop()
        $result = if ($succeeded) { "ok" } else { "failed" }
        Write-Host ("{0}: {1} in {2:N1}s" -f $Name, $result, $timer.Elapsed.TotalSeconds)
    }
}

function Quote-BashArgument {
    param([string]$Value)
    return "'" + $Value.Replace("'", "'\''") + "'"
}

function Invoke-CurrentRemotePython {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Script,
        [string[]]$Arguments = @(),
        [string]$OutputFile,
        [switch]$CaptureOutput
    )
    $normalizedScript = $Script.Replace("\", "/").TrimStart("./")
    $localScript = Join-Path $repoRoot $normalizedScript.Replace("/", "\")
    if (-not (Test-Path -LiteralPath $localScript -PathType Leaf)) {
        throw "Current diagnostic script does not exist: $normalizedScript"
    }
    $source = Get-Content -LiteralPath $localScript -Raw -Encoding UTF8
    $delimiter = "__SMARTCAMPUS_CURRENT_PYTHON__"
    if ($source -match "(?m)^$([regex]::Escape($delimiter))$") {
        throw "Diagnostic source unexpectedly contains the transport delimiter: $normalizedScript"
    }
    # Passage review runs the current development script against retained media
    # on the Jetson, without redeploying or restarting the production runtime.
    # Keep both pure readers at this revision, even if deployed code is older.
    $separator = "__SMARTCAMPUS_CURRENT_RECORDING_HELPER_SPLIT__"
    if ($normalizedScript -in @("pipeline/passage/review/recordings.py", "pipeline/passage/review/package.py")) {
        $parts = @(
            $source
            Get-Content -LiteralPath (Join-Path $repoRoot "pipeline\recording\timing.py") -Raw -Encoding UTF8
            Get-Content -LiteralPath (Join-Path $repoRoot "pipeline\recording\sidecars.py") -Raw -Encoding UTF8
        )
        foreach ($part in $parts) {
            if ($part.Contains($separator) -or $part.Contains($delimiter)) {
                throw "Current Passage review source contains a reserved transport marker"
            }
        }
        $source = $parts -join "`n$separator`n"
    }
    $bootstrap = @'
import sys
script = sys.argv[1]
sys.argv = sys.argv[1:]
source = sys.stdin.read()
if script in ("pipeline/passage/review/recordings.py", "pipeline/passage/review/package.py"):
    from pipeline.recording import timing, sidecars
    source, timing_source, sidecar_source = source.split("\n__SMARTCAMPUS_CURRENT_RECORDING_HELPER_SPLIT__\n")
    # Override only this short-lived subprocess. No deployed files or services change.
    for module, code in ((timing, timing_source), (sidecars, sidecar_source)):
        exec(compile(code, module.__file__, "exec"), module.__dict__)
namespace = {"__name__": "__main__", "__file__": script, "__package__": None}
exec(compile(source, script, "exec"), namespace)
'@
    $quoted = @((Quote-BashArgument $normalizedScript))
    $quoted += @($Arguments | ForEach-Object { Quote-BashArgument $_ })
    $redirect = if ($OutputFile) { " > $(Quote-BashArgument $OutputFile)" } else { "" }
    $command = "python -c $(Quote-BashArgument $bootstrap) $($quoted -join ' ')$redirect <<'$delimiter'`n$source`n$delimiter"
    Invoke-HelperDirect "jetson_exec.ps1" @{
        Command = $command
        CaptureOutput = [bool]$CaptureOutput
    }
}

function Invoke-LocalPassageVideoCache {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )
    $python = Join-Path $repoRoot.Path ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        $python = "python"
    }
    $script = Join-Path $repoRoot.Path "pipeline\passage\review\package.py"
    $output = & $python $script @Arguments
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        throw "Local Passage video cache operation failed: $($Arguments -join ' ')"
    }
    return $output
}

function Get-PassageReviewItem {
    param([string]$PackagePath)
    return (Invoke-LocalPassageVideoCache @("inspect", "--package", $PackagePath) | Out-String | ConvertFrom-Json)
}

function Invoke-LocalPassageReviewTool {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )
    $python = Join-Path $repoRoot.Path ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        $python = "python"
    }
    $script = Join-Path $repoRoot.Path "pipeline\passage\review\recordings.py"
    $output = & $python $script @Arguments
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        throw "Local Passage review operation failed: $($Arguments -join ' ')"
    }
    return $output
}

function Invoke-CurrentPassageReviewPlanner {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments,
        [Parameter(Mandatory = $true)]
        [string]$BenchmarkManifest,
        [switch]$CaptureOutput
    )
    . $PSScriptRoot\jetson_env.ps1
    Assert-JetsonClientTools -NeedsScp
    if (-not (Test-Path -LiteralPath $BenchmarkManifest -PathType Leaf)) {
        throw "Canonical Passage benchmark manifest is missing: $BenchmarkManifest"
    }
    $remoteTemp = "/tmp/smartcampus-passage-review-benchmark-$PID-$([guid]::NewGuid().ToString('N')).json"
    $remoteSpec = $JetsonDefaults.User + "@" + $JetsonDefaults.HostName + ":" + $remoteTemp
    try {
        Invoke-JetsonNative "scp" @(
            "-i", $JetsonDefaults.KeyPath,
            "-o", "ConnectTimeout=7",
            "-o", "StrictHostKeyChecking=accept-new",
            $BenchmarkManifest,
            $remoteSpec
        ) "Could not stage the current Passage benchmark for remote review planning"
        Invoke-CurrentRemotePython `
            "pipeline/passage/review/recordings.py" `
            ($Arguments + @("--benchmark-manifest", $remoteTemp)) `
            -CaptureOutput:$CaptureOutput
    }
    finally {
        Invoke-HelperDirect "jetson_exec.ps1" @{
            Command = "rm -f $(Quote-BashArgument $remoteTemp)"
        }
    }
}

function Sync-JetsonVideoReviewPackage {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RemoteRelative,
        [Parameter(Mandatory = $true)]
        [string]$SessionId
    )
    . $PSScriptRoot\jetson_env.ps1
    Assert-JetsonClientTools -NeedsScp
    $remote = $RemoteRelative.Replace("\", "/").TrimStart("./")
    if (-not $remote -or [System.IO.Path]::IsPathRooted($remote) -or @($remote.Split("/") | Where-Object { $_ -eq ".." }).Count) {
        throw "Remote video package must stay relative to the SmartCampus repository: $RemoteRelative"
    }
    if ($SessionId -notmatch '^[A-Za-z0-9_.-]+$') {
        throw "Unsafe review session id: $SessionId"
    }
    $localRoot = Join-Path $repoRoot.Path $passageVideoReviewsRelative
    New-Item -ItemType Directory -Force -Path $localRoot | Out-Null
    $localFinal = Join-Path $localRoot $SessionId
    $localTemp = "$localFinal.incoming-$PID"
    if (Test-Path -LiteralPath $localTemp) {
        Remove-Item -LiteralPath $localTemp -Recurse -Force
    }
    $remotePath = $JetsonDefaults.RemotePath.TrimEnd("/") + "/" + $remote
    $transfer = [System.Diagnostics.Stopwatch]::StartNew()
    Invoke-JetsonNative "scp" @(
        "-r",
        "-i", $JetsonDefaults.KeyPath,
        "-o", "ConnectTimeout=7",
        "-o", "StrictHostKeyChecking=accept-new",
        "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)`:$remotePath",
        $localTemp
    ) "Could not pull Jetson video review package"
    $transfer.Stop()
    $bytes = (Get-ChildItem -LiteralPath $localTemp -Recurse -File | Measure-Object -Property Length -Sum).Sum
    if ($null -eq $bytes) { $bytes = 0 }
    if (Test-Path -LiteralPath $localFinal) {
        Remove-Item -LiteralPath $localFinal -Recurse -Force
    }
    Move-Item -LiteralPath $localTemp -Destination $localFinal
    Write-Host ("Video review transfer: {0:N2} MiB in {1:N2}s" -f ($bytes / 1MB), $transfer.Elapsed.TotalSeconds)
    Write-Host "Video review package: $passageVideoReviewsRelative/$SessionId/package.json"
    Write-Host "Package metadata: $passageVideoReviewsRelative/$SessionId/package.json"
    try {
        $cleanup = (Invoke-LocalPassageVideoCache @(
            "clean",
            "--root", $localRoot,
            "--max-age-hours", "48",
            "--max-total-gb", "4"
        ) | Out-String | ConvertFrom-Json)
        if ([int]$cleanup.removed_count -gt 0) {
            Write-Host ("Video review cache cleanup: removed {0} package(s), {1:N2} MiB" -f $cleanup.removed_count, ($cleanup.removed_bytes / 1MB))
        }
    }
    catch {
        Write-Warning "Video review package was pulled, but local cache housekeeping failed: $($_.Exception.Message)"
    }
}

function Invoke-PassageVideoPrepare {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )
    $videoArgs = [System.Collections.Generic.List[string]]::new()
    foreach ($value in $Arguments) {
        [void]$videoArgs.Add([string]$value)
    }
    $sessionIndex = $videoArgs.IndexOf("--session")
    if ($sessionIndex -lt 0 -or $sessionIndex + 1 -ge $videoArgs.Count) {
        throw "Remote Passage video prepare requires --session <recording-session-id>."
    }
    if ($videoArgs.Contains("--output-dir")) {
        throw "Remote Passage video prepare owns --output-dir."
    }
    $sessionValue = ([string]$videoArgs[$sessionIndex + 1]).Replace("\", "/").TrimEnd("/")
    if (-not $sessionValue -or $sessionValue.Contains("..") -or [System.IO.Path]::IsPathRooted($sessionValue)) {
        throw "Remote Passage video session must be a recording id or a repo-relative recording archive path."
    }
    $remoteSession = if ($sessionValue.Contains("/")) { $sessionValue } else { "$recordingArchiveRelative/$sessionValue" }
    if (-not $remoteSession.StartsWith("$recordingArchiveRelative/", [System.StringComparison]::Ordinal)) {
        throw "Remote Passage video sessions must live under $recordingArchiveRelative."
    }
    $sessionId = ($remoteSession -split "/")[-1]
    if ($sessionId -notmatch '^[A-Za-z0-9_.-]+$') {
        throw "Unsafe recording session id: $sessionId"
    }
    $videoArgs[$sessionIndex + 1] = $remoteSession
    $remoteTransport = "$passageVideoTransportsRelative/$sessionId-$PID-$([guid]::NewGuid().ToString('N'))"
    [void]$videoArgs.Add("--output-dir")
    [void]$videoArgs.Add($remoteTransport)
    try {
        Invoke-CurrentRemotePython "pipeline/passage/review/package.py" (@("prepare") + $videoArgs.ToArray()) -CaptureOutput
        Sync-JetsonVideoReviewPackage -RemoteRelative $remoteTransport -SessionId $sessionId
    }
    finally {
        Invoke-HelperDirect "jetson_exec.ps1" @{
            Command = "rm -rf $(Quote-BashArgument $remoteTransport)"
        }
    }
}

function Sync-JetsonReviewSource {
    param(
        [Parameter(Mandatory = $true)]
        [string]$SessionId
    )
    . $PSScriptRoot\jetson_env.ps1
    Assert-JetsonClientTools -NeedsScp
    if ($SessionId -notmatch '^[A-Za-z0-9_.-]+$') {
        throw "Unsafe recording session id: $SessionId"
    }
    $packageDir = Join-Path (Join-Path $repoRoot.Path $passageVideoReviewsRelative) $SessionId
    if (
        (Test-Path -LiteralPath (Join-Path $packageDir "camera_a.mp4") -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $packageDir "camera_b.mp4") -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $packageDir "manifest.json") -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $packageDir "timing.jsonl") -PathType Leaf) -and
        ((Test-Path -LiteralPath (Join-Path $packageDir "samples.jsonl.gz")) -or (Test-Path -LiteralPath (Join-Path $packageDir "samples.jsonl")))
    ) {
        return $packageDir
    }
    New-Item -ItemType Directory -Force -Path $packageDir | Out-Null
    $incoming = "$packageDir.incoming-$PID-$([guid]::NewGuid().ToString('N'))"
    New-Item -ItemType Directory -Force -Path $incoming | Out-Null
    $remoteRoot = $JetsonDefaults.RemotePath.TrimEnd("/") + "/$recordingArchiveRelative/$SessionId"
    $remoteA = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)`:$remoteRoot/camera_a.mp4"
    $remoteB = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)`:$remoteRoot/camera_b.mp4"
    try {
        $sw = [Diagnostics.Stopwatch]::StartNew()
        Invoke-JetsonNative "scp" @(
            "-q",
            "-i", $JetsonDefaults.KeyPath,
            "-o", "ConnectTimeout=7",
            "-o", "StrictHostKeyChecking=accept-new",
            $remoteA,
            $remoteB,
            "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)`:$remoteRoot/manifest.json",
            "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)`:$remoteRoot/timing.jsonl",
            "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)`:$remoteRoot/samples.jsonl*",
            $incoming
        ) "Could not pull Passage recording source for $SessionId"
        $sw.Stop()
        foreach ($name in @(Get-ChildItem -LiteralPath $incoming -File | Select-Object -ExpandProperty Name)) {
            Move-Item -LiteralPath (Join-Path $incoming $name) -Destination (Join-Path $packageDir $name) -Force
        }
        Remove-Item -LiteralPath $incoming -Recurse -Force
        $bytes = (Get-ChildItem -LiteralPath $packageDir -File -Filter "camera_*.mp4" | Measure-Object Length -Sum).Sum
        Write-Verbose ("Passage raw source pull: {0:N2} MiB in {1:N2}s" -f ($bytes / 1MB), $sw.Elapsed.TotalSeconds)
        return $packageDir
    }
    catch {
        if (Test-Path -LiteralPath $incoming) {
            Remove-Item -LiteralPath $incoming -Recurse -Force
        }
        throw
    }
}

function Get-LocalCommit {
    $value = ((& git -C $repoRoot rev-parse HEAD) | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $value) {
        throw "Could not resolve the local Git commit."
    }
    return $value.ToLowerInvariant()
}

function Write-DeployResult {
    param(
        [Parameter(Mandatory = $true)]
        [System.Collections.IDictionary]$Result
    )
    $directory = Split-Path -Parent $deployResultPath
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
    $temporary = "$deployResultPath.tmp-$PID"
    $json = $Result | ConvertTo-Json -Depth 6
    [IO.File]::WriteAllText(
        $temporary,
        $json + [Environment]::NewLine,
        [Text.UTF8Encoding]::new($false)
    )
    Move-Item -LiteralPath $temporary -Destination $deployResultPath -Force
}

function Show-DeployStatus {
    if (-not (Test-Path -LiteralPath $deployResultPath -PathType Leaf)) {
        Write-Host "No deploy result has been recorded yet."
        Write-Host "receipt=$deployResultPath"
        return
    }
    $row = Get-Content -LiteralPath $deployResultPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $processAlive = $false
    if ([string]$row.status -eq "running" -and $null -ne $row.pid) {
        $processAlive = $null -ne (
            Get-Process -Id ([int]$row.pid) -ErrorAction SilentlyContinue
        )
    }
    [ordered]@{
        status = [string]$row.status
        stage = [string]$row.stage
        source_commit = [string]$row.source_commit
        pid = $row.pid
        process_alive = $processAlive
        started_at_utc = $row.started_at_utc
        finished_at_utc = $row.finished_at_utc
        elapsed_seconds = $row.elapsed_seconds
        runtime_verified = [bool]$row.runtime_verified
        alignment_verified = [bool]$row.alignment_verified
        error = $row.error
        receipt = $deployResultPath
    } | ConvertTo-Json -Depth 4
}

function Invoke-DeploymentAlignment {
    Invoke-CurrentRemotePython "jetson/deploy/check_deployment_alignment.py" @("--summary")
}

function Show-Help {
    Write-Host "SmartCampus Jetson helper"
    Write-Host ""
    Write-Host "Everyday commands:"
    Write-Host "  .\dev.ps1 jetson deploy       Sync, prepare device artifacts, reload services, and check health/alignment"
    Write-Host "  .\dev.ps1 jetson deploy-status  Read the last durable deploy result without touching the Jetson"
    Write-Host "  .\dev.ps1 jetson alignment    Verify the exact deployed payload hashes"
    Write-Host "  .\dev.ps1 jetson passage-benchmark ...  Benchmark current Passage bytes in /tmp without deployment"
    Write-Host "  .\dev.ps1 jetson passage-review status|catalog|pull|save ...  Find footage, review, and save labels"
    Write-Host "  .\dev.ps1 jetson engine-deploy <paths...>    Sync engine-owned runtime source and restart only the engine"
    Write-Host "  .\dev.ps1 jetson recorder-deploy <paths...>  Sync recorder Python only and restart only the recorder"
    Write-Host "  .\dev.ps1 jetson check        Full runtime/camera check; briefly restarts the engine"
    Write-Host "  .\dev.ps1 jetson doctor       Quick, read-only SSH and checkout setup check"
    Write-Host "  .\dev.ps1 jetson health       Read-only live production health summary"
    Write-Host "  .\dev.ps1 jetson diagnose     Capture a deep read-only resource/stack snapshot"
    Write-Host "  .\dev.ps1 jetson logs ...     View recording gaps/warnings or --download a full diagnostic log bundle"
    Write-Host "  .\dev.ps1 jetson soak ...     Qualify live throughput, resources, and service stability"
    Write-Host "  .\dev.ps1 jetson benchmark run ...  Measure production with timed scenarios (--phases, --disable, --probe); brief, query, report, compare, recover read saved runs"
    Write-Host "  .\dev.ps1 jetson benchmark trace record|report|inspect|query ...  Whole-device Perfetto + CUPTI GPU timeline tracing"
    Write-Host "  .\dev.ps1 jetson benchmark video [--case <name>]  Replay fixed real windows; accuracy needs truth labels"
    Write-Host "  .\dev.ps1 jetson benchmark collect <run>  Copy and verify saved evidence before freeing duplicate device media"
    Write-Host "  .\dev.ps1 jetson verify-restarts  Verify engine/UI restart isolation"
    Write-Host ""
    Write-Host "Advanced commands: plan, sync, pull, shell, exec, script, and readiness"
    Write-Host "  SMARTCAMPUS_JETSON_EXCLUSIVE_WAIT_SECONDS=<0..600>  Optionally wait for the exclusive Jetson lease instead of failing immediately"
    Write-Host "  .\dev.ps1 jetson plan <paths...>  Preview a non-destructive selective sync"
    Write-Host "  .\dev.ps1 jetson sync <paths...>  Sync selected source; explicit files can include owner trials"
    Write-Host "  .\dev.ps1 jetson pull <remote-repo-path> [local-repo-path]  Pull one evidence file/directory without touching services"
    Write-Host "Run plan before intentionally syncing large model assets."
    Write-Host "  connection settings live in ignored .codex\jetson.env; see jetson\env.example."
}

function Get-CheckScript {
    return @'
set -eu
service=smartcampus-engine.service
was_active=0
restart_before=$(systemctl --user show "$service" -p NRestarts --value 2>/dev/null || echo 0)
if systemctl --user is-active --quiet "$service" 2>/dev/null; then
  was_active=1
  echo "Temporarily stopping $service so camera diagnostics can own the devices"
  systemctl --user stop "$service"
fi
restore_service() {
  if [ "$was_active" = 1 ]; then
    echo "Restarting $service"
    systemctl --user start "$service"
  fi
}
trap restore_service EXIT
python jetson/deploy/check_bringup.py --concise
trap - EXIT
restore_service
if [ "$was_active" = 1 ]; then
  python jetson/deploy/check_production_runtime.py --wait-seconds 120 --summary
  restart_after=$(systemctl --user show "$service" -p NRestarts --value 2>/dev/null || echo 0)
  if [[ "$restart_before" =~ ^[0-9]+$ && "$restart_after" =~ ^[0-9]+$ ]] && (( restart_after > restart_before )); then
    echo "Engine auto-restarted during hardware verification ($restart_before -> $restart_after)" >&2
    exit 1
  fi
fi
'@
}

function Invoke-Check {
    $remote = Get-CheckScript
    Invoke-HelperDirect "jetson_exec.ps1" @{
        Command = $remote
    }
}

function Invoke-Doctor {
    . $PSScriptRoot\jetson_env.ps1
    Assert-JetsonClientTools
    Write-Host "SmartCampus Jetson doctor"
    Write-Host ("Target      : {0}@{1}" -f $JetsonDefaults.User, $JetsonDefaults.HostName)
    Write-Host ("Routes      : {0}" -f ($JetsonDefaults.HostCandidates -join " -> "))
    $configSource = if ($JetsonDefaults.ConfigFiles.Count) {
        $JetsonDefaults.ConfigFiles -join " -> "
    }
    else {
        "defaults / process environment"
    }
    Write-Host ("Config      : {0}" -f $configSource)
    Write-Host ("SSH key     : {0}" -f $JetsonDefaults.KeyPath)
    Write-Host ("Remote repo : {0}" -f $JetsonDefaults.RemotePath)

    $remote = @"
set -eu
printf 'SSH         : OK - '
hostname
if [ ! -d '$($JetsonDefaults.RemotePath)' ]; then
  echo 'Remote repo : MISSING - $($JetsonDefaults.RemotePath)' >&2
  exit 20
fi
echo 'Remote repo : OK'
if [ ! -x '$($JetsonDefaults.RemotePath)/.venv/bin/python' ]; then
  echo 'Remote venv : MISSING - $($JetsonDefaults.RemotePath)/.venv' >&2
  exit 21
fi
printf 'Remote venv : OK - '
'$($JetsonDefaults.RemotePath)/.venv/bin/python' --version
cd '$($JetsonDefaults.RemotePath)'
"@
    # Reuse the script transport so Windows CRLF and PowerShell's native-pipe
    # encoding never leak into the Bash input stream.
    & (Join-Path $PSScriptRoot "jetson_exec.ps1") -Command $remote -NoCd -NoVenv
    if ($LASTEXITCODE -ne 0) {
        throw "Jetson doctor failed. Check .codex\jetson.env, network reachability, SSH authorization, and the remote checkout."
    }
    Write-Host "Jetson connection and checkout are ready."
}

try {
switch ($Action) {
    "deploy" {
        $phaseCount = 7
        $deployStarted = [DateTimeOffset]::UtcNow
        $deployTimer = [Diagnostics.Stopwatch]::StartNew()
        $deployStage = "starting"
        $deployCommit = Get-LocalCommit
        $deployResult = [ordered]@{
            schema_version = 1
            action = "deploy"
            status = "running"
            stage = $deployStage
            source_commit = $deployCommit
            pid = $PID
            started_at_utc = $deployStarted.ToString("o")
            finished_at_utc = $null
            elapsed_seconds = $null
            runtime_verified = $false
            alignment_verified = $false
            error = $null
        }
        Write-DeployResult $deployResult
        try {
        $deployStage = "connection"
        $deployResult.stage = $deployStage
        Write-DeployResult $deployResult
        Write-Host "[1/$phaseCount] Checking the Jetson connection"
        Invoke-TimedStep "Jetson connection" { Invoke-Doctor }
        $deployStage = "source_sync"
        $deployResult.stage = $deployStage
        Write-DeployResult $deployResult
        Write-Host "[2/$phaseCount] Syncing the safe default code payload"
        if (-not (Get-Command pnpm -ErrorAction SilentlyContinue)) {
            throw "pnpm is required to build the dashboard before deployment."
        }
        & pnpm --dir (Join-Path $repoRoot "ui\dashboard") build
        if ($LASTEXITCODE -ne 0) {
            throw "Dashboard build failed."
        }
        # Model weights are device-local and protected by the sync script. Keep
        # the normal deploy small; pass -WithModels explicitly when a new
        # Jetson needs the large checkpoint payload.
        Invoke-TimedStep "Source sync" {
            & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "jetson_sync.ps1") -RecordDeploymentManifest @ForwardArgs
            if ($LASTEXITCODE -ne 0) {
                throw "Source sync failed with exit code $LASTEXITCODE."
            }
        }
        $remoteDeploy = @"
service=smartcampus-engine.service
echo 'Holding the GPU-heavy engine stopped while preparing runtime artifacts'
systemctl --user stop "`$service" >/dev/null 2>&1 || true
restore_engine() {
  if ! systemctl --user is-active --quiet "`$service" 2>/dev/null; then
    echo "Restoring `$service after interrupted deployment"
    systemctl --user start "`$service" || true
  fi
}
trap restore_engine EXIT
echo '[3/$phaseCount] Refreshing project metadata'
.venv/bin/python -m pip uninstall --disable-pip-version-check --quiet --yes smartcampus-doorway >/dev/null 2>&1 || true
.venv/bin/python -m pip install --disable-pip-version-check --quiet --no-build-isolation --no-deps --editable .
if ! .venv/bin/python -c 'import imageio_ffmpeg; raise SystemExit(0 if imageio_ffmpeg.__version__ == "0.6.0" and imageio_ffmpeg.get_ffmpeg_version() == "7.0.2-static" else 1)' >/dev/null 2>&1; then
  echo 'Installing pinned recorder FFmpeg runtime (imageio-ffmpeg 0.6.0)'
  .venv/bin/python -m pip install --disable-pip-version-check --quiet --no-deps --only-binary=:all: 'imageio-ffmpeg==0.6.0'
fi
echo '[4/$phaseCount] Refreshing systemd service launchers'
bash jetson/deploy/install_services.sh --engine-only --defer-restarts
echo '[5/$phaseCount] Preparing device-local runtime artifacts from pipeline/runtime/config.json'
# Prepare the canonical detector, top-down pose, and face runtime artifacts.
# The outer deploy owns the engine stop/start, so prepare_models does not bounce
# the service between CUDA-heavy deployment phases.
bash jetson/deploy/prepare_models.sh
# Telemetry is CPU-only and should be current before the production engine is
# restarted. Recorder/media/operator/shared/terminal wait until the engine is proven healthy.
systemctl --user restart smartcampus-telemetry.service
restart_before=`$(systemctl --user show "`$service" -p NRestarts --value 2>/dev/null || echo 0)
echo '[6/$phaseCount] Starting and checking the production services'
systemctl --user start "`$service"
systemctl --user restart smartcampus-recorder.service smartcampus-media.service smartcampus-remote.service smartcampus-shared.service smartcampus-terminal.service
bash jetson/deploy/configure_terminal_session.sh --activate
systemctl --user is-active --quiet smartcampus-telemetry.service
systemctl --user is-active --quiet smartcampus-engine.service
systemctl --user is-active --quiet smartcampus-recorder.service
systemctl --user is-active --quiet smartcampus-terminal.service
systemctl --user is-active --quiet smartcampus-media.service
systemctl --user is-active --quiet smartcampus-remote.service
systemctl --user is-active --quiet smartcampus-shared.service
python jetson/deploy/check_production_runtime.py --wait-seconds 120 --summary
restart_after=`$(systemctl --user show "`$service" -p NRestarts --value 2>/dev/null || echo 0)
if [[ "`$restart_before" =~ ^[0-9]+$ && "`$restart_after" =~ ^[0-9]+$ ]] && (( restart_after > restart_before )); then
  echo "Engine auto-restarted after deployment start (`$restart_before -> `$restart_after)" >&2
  exit 1
fi
echo '[7/$phaseCount] Verifying the deployed source payload'
python jetson/deploy/check_deployment_alignment.py --summary
        trap - EXIT
"@
        $deployStage = "remote_deployment"
        $deployResult.stage = $deployStage
        Write-DeployResult $deployResult
        Invoke-TimedStep "Remote deployment" {
            & (Join-Path $PSScriptRoot "jetson_exec.ps1") -Command $remoteDeploy
            if ($LASTEXITCODE -ne 0) {
                throw "Remote deployment failed with exit code $LASTEXITCODE."
            }
        }
        $deployTimer.Stop()
        $deployResult.status = "passed"
        $deployResult.stage = "complete"
        $deployResult.finished_at_utc = [DateTimeOffset]::UtcNow.ToString("o")
        $deployResult.elapsed_seconds = [Math]::Round($deployTimer.Elapsed.TotalSeconds, 3)
        $deployResult.runtime_verified = $true
        $deployResult.alignment_verified = $true
        Write-DeployResult $deployResult
        Write-Host "Jetson deploy passed."
        Write-Host "Deploy result: $deployResultPath"
        }
        catch {
            if ($deployTimer.IsRunning) {
                $deployTimer.Stop()
            }
            $deployResult.status = "failed"
            $deployResult.stage = $deployStage
            $deployResult.finished_at_utc = [DateTimeOffset]::UtcNow.ToString("o")
            $deployResult.elapsed_seconds = [Math]::Round($deployTimer.Elapsed.TotalSeconds, 3)
            $deployResult.error = $_.Exception.Message
            Write-DeployResult $deployResult
            throw
        }
    }
    "deploy-status" {
        if ($ForwardArgs.Count -gt 0) {
            throw "Usage: .\dev.ps1 jetson deploy-status"
        }
        Show-DeployStatus
    }
    "alignment" {
        if ($ForwardArgs.Count -gt 0) {
            throw "Usage: .\dev.ps1 jetson alignment"
        }
        Invoke-DeploymentAlignment
    }
    "passage-benchmark" {
        Invoke-Helper "passage_benchmark.ps1" $ForwardArgs
    }
    "passage-review" {
        if (-not $ForwardArgs -or $ForwardArgs.Count -eq 0 -or ([string]$ForwardArgs[0]).ToLowerInvariant() -eq "help" -or ($ForwardArgs -contains "--help") -or ($ForwardArgs -contains "-h")) {
            Write-Host "Passage review for agents"
            Write-Host "Workflow and save examples: pipeline/passage/passage.md#recording-review"
            Write-Host "  .\dev.ps1 jetson passage-review status [--date YYYY-MM-DD]"
            Write-Host "      Read current retained-session coverage from saved review state and benchmark truth."
            Write-Host "  .\dev.ps1 jetson passage-review catalog --date YYYY-MM-DD [--quality]"
            Write-Host "      List retained sessions using blind metadata. --quality checks paired-contact source timing without video downloads."
            Write-Host "  .\dev.ps1 jetson passage-review unconfirmed --date YYYY-MM-DD"
            Write-Host "      Development-only counts of review cues without a saved confirmation. No clips pulled or claimed."
            Write-Host "  .\dev.ps1 jetson passage-review source-status --session ID [--session ID ...]"
            Write-Host "      Check original paired videos and recorder sidecars before independent review; no pixels or predictions opened."
            Write-Host "  .\dev.ps1 jetson passage-review source-geometry --session ID [--session ID ...]"
            Write-Host "      Sample three paired raw source positions; save hashed sheets to the protected local review output."
            Write-Host "  .\dev.ps1 jetson passage-review pull --date YYYY-MM-DD [--count 6] [--watch] [--inspection-fps 1|4|8]"
            Write-Host "      Fill a review buffer. --watch refills it as save retires packages; run in a background terminal."
            Write-Host "      Pull returns one video per recording, with selected windows joined and source-clock gaps visible."
            Write-Host "  .\dev.ps1 jetson passage-review pull --session SESSION_ID  Fetch full source footage for context or re-review"
            Write-Host '  .\dev.ps1 jetson passage-review save --decisions-json $json  Save labels directly; no decision file needed'
            Write-Host "      JSON contains sessions with exact media filenames and decisions."
            Write-Host "      Save checks frame/media/track bounds locally, then keeps labels/observations, updates coverage, and deletes review footage."
            Write-Host "      Save a ready batch together: sessions accepts several items."
            Write-Host '      Fully watched negatives: {"truth":"no_crossing","whole_clip":true}. Clip bounds are returned by pull/inspect.'
            Write-Host "      --decisions FILE or --decisions - (stdin) are optional alternatives for large submissions."
            Write-Host "      --heldout-manifest FILE saves to an existing separate heldout manifest, not the diagnostic inventory."
            Write-Host "  .\dev.ps1 jetson passage-review refine --session SESSION_ID [--media CLIP.mp4 --start SECONDS --end SECONDS] [--inspection-fps 1|4|8]"
            Write-Host "      With no bounds, join all retained review windows into one video, preserving original source-frame labels."
            Write-Host "      Cut/replay any interval; use 8 FPS for a closer look. Bounds can reach neighboring package clips."
            Write-Host "      --crop X Y WIDTH HEIGHT adds zoom using normalized picture coordinates."
            Write-Host "  .\dev.ps1 jetson passage-review inspect  List ready videos; use cached footage first"
            Write-Host "      Ready items report source FPS and whether they clear the 10 FPS aggregate-rate floor."
            Write-Host "      --session ID shows that session's video paths and source-frame bounds. Video is the usual starting point."
            Write-Host "      --session ID --format image returns paired frames; add --sheet for one chronological contact sheet, plus the next-page command."
            Write-Host "      Image pages support --start/--end, --inspection-fps 1|4|8, --crop, --frames 1..24 and --offset."
            Write-Host "      For every frame in a short source interval: --format image --start-frame N --end-frame N (1..24 inclusive; original clip only)."
            Write-Host "      Add --media CLIP.mp4 --start S --end E to inspect saved observations."
            Write-Host "F is the original source-frame number. Save takes start_frame/end_frame integers; optional tracks are {ref,start_frame,end_frame} segments of the same person, including ID switches. No bare IDs or slowdown arithmetic. Batch JSON may contain sessions."
            break
        }
        $reviewAction = ([string]$ForwardArgs[0]).ToLowerInvariant()
        if ($reviewAction -in @("source-status", "source-geometry")) {
            if ($ForwardArgs.Count -lt 3 -or ($ForwardArgs.Count - 1) % 2 -ne 0) {
                throw "Usage: passage-review $reviewAction --session ID [--session ID ...]"
            }
            $sourceArgs = @("--root", $recordingArchiveRelative)
            $sourceIds = @()
            for ($i = 1; $i -lt $ForwardArgs.Count; $i += 2) {
                $id = [string]$ForwardArgs[$i + 1]
                if ($ForwardArgs[$i] -ne "--session" -or $id -notmatch '^\d{8}_\d{6}_[0-9A-Fa-f]{8}$' -or $id -in $sourceIds) {
                    throw "Expected distinct recording IDs after --session."
                }
                $sourceIds += $id
                $sourceArgs += @("--session", $id)
            }
            if ($reviewAction -eq "source-status") {
                Invoke-CurrentRemotePython "pipeline/passage/review/source_readiness.py" $sourceArgs -CaptureOutput
                break
            }
            $result = (Invoke-CurrentRemotePython "pipeline/passage/review/source_readiness.py" ($sourceArgs + @("--geometry")) -CaptureOutput | Out-String | ConvertFrom-Json)
            if ($result.kind -ne "passage_geometry_samples" -or ($result.sessions.session_id -join ",") -ne ($sourceIds -join ",")) {
                throw "Geometry sample response membership differs."
            }
            $localRoot = Join-Path $repoRoot.Path "$passageReviewOutputRelative/geometry-samples/$([guid]::NewGuid().ToString('N'))"
            New-Item -ItemType Directory -Path $localRoot -Force | Out-Null
            foreach ($row in $result.sessions) {
                if (-not $row.sampled) { continue }
                $data = [Convert]::FromBase64String($row.sheet_base64)
                $sha = [Security.Cryptography.SHA256]::Create()
                try { $digest = [BitConverter]::ToString($sha.ComputeHash($data)).Replace("-", "").ToLowerInvariant() }
                finally { $sha.Dispose() }
                if ($digest -ne $row.sheet_sha256 -or $data.Length -ne $row.sheet_bytes) {
                    throw "Geometry sheet bytes differ: $($row.session_id)"
                }
                $sheet = Join-Path $localRoot "$($row.session_id).jpg"
                [IO.File]::WriteAllBytes($sheet, $data)
                $row.PSObject.Properties.Remove("sheet_base64")
                $row | Add-Member -NotePropertyName sheet_path -NotePropertyValue $sheet
            }
            $result | Add-Member -NotePropertyName cache_dir -NotePropertyValue $localRoot
            $json = $result | ConvertTo-Json -Depth 10
            [IO.File]::WriteAllText((Join-Path $localRoot "samples.json"), $json + "`n", [Text.UTF8Encoding]::new($false))
            Write-Output $json
            break
        }
        if ($reviewAction -eq "unconfirmed") {
            if ($ForwardArgs.Count -ne 3 -or $ForwardArgs[1] -ne "--date" -or $ForwardArgs[2] -notmatch '^\d{4}-\d{2}-\d{2}$') {
                throw "Usage: .\dev.ps1 jetson passage-review unconfirmed --date YYYY-MM-DD"
            }
            $arguments = @("unconfirmed", "--root", $recordingArchiveRelative, "--date", $ForwardArgs[2])
            Invoke-CurrentRemotePython "pipeline/passage/review/recordings.py" $arguments -CaptureOutput
            break
        }
        if ($reviewAction -eq "catalog") {
            $quality = $ForwardArgs.Count -eq 4 -and $ForwardArgs[3] -ceq "--quality"
            if (($ForwardArgs.Count -ne 3 -and -not $quality) -or $ForwardArgs[1] -ne "--date" -or $ForwardArgs[2] -notmatch '^\d{4}-\d{2}-\d{2}$') {
                throw "Usage: .\dev.ps1 jetson passage-review catalog --date YYYY-MM-DD [--quality]"
            }
            $catalogArgs = @("catalog", "--root", $recordingArchiveRelative, "--mode", "blind", "--date", $ForwardArgs[2], "--full")
            if ($quality) { $catalogArgs += "--quality" }
            Invoke-CurrentRemotePython "pipeline/passage/review/recordings.py" $catalogArgs -CaptureOutput
            break
        }
        $inventoryOnly = $reviewAction -eq "status"
        if ($reviewAction -notin @("status", "pull", "next", "save", "refine", "inspect")) {
            throw "passage-review supports status, catalog, unconfirmed, pull, save, refine and inspect. See --help and pipeline/passage/passage.md#recording-review."
        }
        $reviewArgs = [System.Collections.Generic.List[string]]::new()
        foreach ($value in @($ForwardArgs | Select-Object -Skip 1)) {
            [void]$reviewArgs.Add([string]$value)
        }
        if ($reviewAction -eq "status") {
            $reviewAction = "day"
            [void]$reviewArgs.Add("--peek")
            [void]$reviewArgs.Add("--selection-integrity")
            [void]$reviewArgs.Add("candidate_blind_navigation")
        }
        if ($reviewAction -eq "pull") {
            if ($reviewArgs.Contains("--session")) {
                $sessionIndex = $reviewArgs.IndexOf("--session")
                if ($sessionIndex + 1 -ge $reviewArgs.Count -or $reviewArgs.Count -ne 2) { throw "Usage: passage-review pull --session SESSION_ID" }
                $sessionId = [string]$reviewArgs[$sessionIndex + 1]
                if ($sessionId -notmatch '^\d{8}_\d{6}_[0-9A-Fa-f]{8}$') { throw "Unsafe session id." }
                $owner = "remote-source-" + [guid]::NewGuid().ToString("N")
                $localPackage = Join-Path (Join-Path (Join-Path $repoRoot.Path $passageVideoReviewsRelative) $sessionId) "package.json"
                $needsClaim = -not (Test-Path -LiteralPath $localPackage -PathType Leaf)
                if ($needsClaim) {
                    Invoke-CurrentRemotePython "pipeline/passage/review/recordings.py" @("init-review", "--session", "$recordingArchiveRelative/$sessionId", "--review-root", $passageReviewRootRelative, "--claim-owner", $owner) -OutputFile "/dev/null"
                }
                try {
                    Invoke-PassageVideoPrepare -Arguments @("--session", $sessionId, "--full-source", "--selection-integrity", "candidate_blind_navigation") *> $null
                    if ($LASTEXITCODE -ne 0) { throw "Could not pull source footage for $sessionId" }
                }
                catch {
                    if ($needsClaim) {
                        Invoke-CurrentRemotePython "pipeline/passage/review/recordings.py" @("release-claims", "--review-root", $passageReviewRootRelative, "--owner", $owner) -OutputFile "/dev/null"
                    }
                    throw
                }
                Get-PassageReviewItem $localPackage | ConvertTo-Json -Depth 6
                break
            }
            $inspectionFps = 4
            $fpsIndex = $reviewArgs.IndexOf("--inspection-fps")
            if ($fpsIndex -ge 0) {
                if ($fpsIndex + 1 -ge $reviewArgs.Count) { throw "--inspection-fps requires 1, 4 or 8." }
                $inspectionFps = [int]$reviewArgs[$fpsIndex + 1]
                if ($inspectionFps -notin @(1, 4, 8)) { throw "--inspection-fps must be 1, 4 or 8." }
                $reviewArgs.RemoveAt($fpsIndex + 1)
                $reviewArgs.RemoveAt($fpsIndex)
            }
            $dateIndex = $reviewArgs.IndexOf("--date")
            if ($dateIndex -lt 0 -or $dateIndex + 1 -ge $reviewArgs.Count) {
                throw "Usage: .\dev.ps1 jetson passage-review pull --date YYYY-MM-DD [--count 6] [--watch]"
            }
            $dateValue = [string]$reviewArgs[$dateIndex + 1]
            if ($dateValue -notmatch '^\d{4}-\d{2}-\d{2}$') {
                throw "pull --date must use YYYY-MM-DD."
            }
            $count = 6
            $countIndex = $reviewArgs.IndexOf("--count")
            if ($countIndex -ge 0) {
                if ($countIndex + 1 -ge $reviewArgs.Count) { throw "--count requires a value." }
                $count = [int]$reviewArgs[$countIndex + 1]
            }
            if ($count -lt 1 -or $count -gt 24) {
                throw "pull --count must be between 1 and 24."
            }
            $watch = $reviewArgs.Contains("--watch")
            $allowedCount = $(if ($countIndex -ge 0) { 4 } else { 2 }) + [int]$watch
            if ($reviewArgs.Count -ne $allowedCount) {
                throw "Usage: .\dev.ps1 jetson passage-review pull --date YYYY-MM-DD [--count 6] [--watch]"
            }
            $prepared = [System.Collections.Generic.List[object]]::new()
            $done = $false
            $queueRoot = Join-Path $repoRoot.Path $passageVideoReviewsRelative
            $datePrefix = $dateValue.Replace("-", "")
            while ($watch -or $prepared.Count -lt $count) {
                $readyCount = @(Get-ChildItem -LiteralPath $queueRoot -Directory -ErrorAction SilentlyContinue |
                    Where-Object { $_.Name.StartsWith($datePrefix) -and (Test-Path -LiteralPath (Join-Path $_.FullName "package.json")) }).Count
                if ($readyCount -ge $count) {
                    if (-not $watch) { break }
                    Start-Sleep -Seconds 5
                    continue
                }
                $childOutput = & powershell -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath `
                    passage-review next --date $dateValue --inspection-fps $inspectionFps | Out-String
                if ($LASTEXITCODE -ne 0) { throw "Could not prepare the next Passage review item." }
                $item = $childOutput | ConvertFrom-Json
                if ($item.no_work_available) {
                    $done = [bool]$item.done
                    if (-not $watch -or ($done -and $readyCount -eq 0)) { break }
                    Start-Sleep -Seconds 10
                    continue
                }
                [void]$prepared.Add($item)
                Write-Output ($item | ConvertTo-Json -Depth 8 -Compress)
            }
            $ready = @(Get-ChildItem -LiteralPath $queueRoot -Directory -ErrorAction SilentlyContinue |
                Where-Object { $_.Name.StartsWith($datePrefix) -and (Test-Path -LiteralPath (Join-Path $_.FullName "package.json")) } |
                ForEach-Object {
                    Get-PassageReviewItem (Join-Path $_.FullName "package.json")
                })
            [pscustomobject]@{
                date = $dateValue
                prepared_count = $prepared.Count
                done = $done
                sessions = @($prepared | ForEach-Object { $_.session_id })
                ready_root = $queueRoot
                ready = $ready
            } | ConvertTo-Json -Depth 6
            break
        }
        if ($reviewAction -eq "next") {
            $inspectionFps = 4
            $fpsIndex = $reviewArgs.IndexOf("--inspection-fps")
            if ($fpsIndex -ge 0) {
                if ($fpsIndex + 1 -ge $reviewArgs.Count) { throw "--inspection-fps requires 1, 4 or 8." }
                $inspectionFps = [int]$reviewArgs[$fpsIndex + 1]
                if ($inspectionFps -notin @(1, 4, 8)) { throw "--inspection-fps must be 1, 4 or 8." }
                $reviewArgs.RemoveAt($fpsIndex + 1)
                $reviewArgs.RemoveAt($fpsIndex)
            }
            $dateIndex = $reviewArgs.IndexOf("--date")
            if ($dateIndex -lt 0 -or $dateIndex + 1 -ge $reviewArgs.Count -or $reviewArgs.Count -ne 2) {
                throw "Usage: .\dev.ps1 jetson passage-review next --date YYYY-MM-DD"
            }
            $dateValue = [string]$reviewArgs[$dateIndex + 1]
            if ($dateValue -notmatch '^\d{4}-\d{2}-\d{2}$') {
                throw "next --date must use YYYY-MM-DD."
            }
            $benchmark = Join-Path $repoRoot.Path "pipeline\passage\review\labels\passage_current_real_benchmark.json"
            $benchmarkSha = (Get-FileHash -LiteralPath $benchmark -Algorithm SHA256).Hash.ToLowerInvariant()
            $owner = "remote-agent-" + [guid]::NewGuid().ToString("N")
            $planArgs = [System.Collections.Generic.List[string]]::new()
            foreach ($value in @(
                "day", "--date", $dateValue,
                "--review-root", $passageReviewRootRelative,
                "--benchmark-sha256", $benchmarkSha,
                "--selection-integrity", "candidate_blind_navigation",
                "--claim-next", "--claim-owner", $owner,
                "--claim-ttl-seconds", "7200"
            )) { [void]$planArgs.Add([string]$value) }
            $planText = Invoke-CurrentPassageReviewPlanner `
                -BenchmarkManifest $benchmark `
                -Arguments $planArgs.ToArray() `
                -CaptureOutput
            $plan = $planText | ConvertFrom-Json
            if ($plan.next_action.action -eq "none") {
                [pscustomobject]@{
                    date = $dateValue
                    done = ($null -eq $plan.coverage.PSObject.Properties[$dateValue] -or $plan.coverage.PSObject.Properties[$dateValue].Value.pending_sessions -eq 0)
                    no_work_available = $true
                    reason = "no unclaimed unfinished sessions"
                } | ConvertTo-Json -Depth 4
                break
            }
            $remoteSession = [string]$plan.next_action.session
            $sessionId = ($remoteSession.Replace("\", "/") -split "/")[-1]
            $selection = [string]$plan.next_action.selection_integrity
            $sourceBytes = if ($null -ne $plan.next_action.source_bytes) { [int64]$plan.next_action.source_bytes } else { -1 }
            $rawLocalThresholdBytes = 48MB
            $windowArgs = @()
            if ($null -ne $plan.next_action.review_windows) {
                $windowsJson = ConvertTo-Json -InputObject @($plan.next_action.review_windows) -Depth 5 -Compress
                $windowArgs = @("--review-windows-base64", [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($windowsJson)))
            }
            try {
                if ($sourceBytes -ge 0 -and $sourceBytes -le $rawLocalThresholdBytes -and $plan.next_action.timing_integrity -eq $true) {
                    $localSource = Sync-JetsonReviewSource -SessionId $sessionId
                    $localPackage = Join-Path (Join-Path $repoRoot.Path $passageVideoReviewsRelative) $sessionId
                    Invoke-LocalPassageVideoCache (@(
                        "prepare",
                        "--session", $localSource,
                        "--output-dir", $localPackage,
                        "--inspection-fps", [string]$inspectionFps,
                        "--selection-integrity", $selection
                    ) + $windowArgs) | Out-Null
                }
                else {
                    $prepareArgs = @("--session", $sessionId, "--selection-integrity", $selection, "--inspection-fps", [string]$inspectionFps) + $windowArgs
                    Invoke-PassageVideoPrepare -Arguments $prepareArgs *> $null
                }
            }
            catch {
                try {
                    Invoke-CurrentRemotePython "pipeline/passage/review/recordings.py" @(
                        "release-claims",
                        "--review-root", $passageReviewRootRelative,
                        "--owner", $owner
                    ) -OutputFile "/dev/null"
                }
                catch {
                    Write-Warning "Could not release failed review lease for $sessionId"
                }
                try {
                    Invoke-LocalPassageVideoCache @(
                        "retire",
                        "--root", (Join-Path $repoRoot.Path $passageVideoReviewsRelative),
                        "--session", $sessionId
                    ) | Out-Null
                }
                catch {}
                throw
            }
            $packagePath = Join-Path (Join-Path (Join-Path $repoRoot.Path $passageVideoReviewsRelative) $sessionId) "package.json"
            if (-not (Test-Path -LiteralPath $packagePath -PathType Leaf)) {
                throw "Passage review package metadata is missing after prepare: $packagePath"
            }
            $package = Get-Content -LiteralPath $packagePath -Raw -Encoding UTF8 | ConvertFrom-Json
            $package.review_contract.boundary_context_required = [bool]$plan.next_action.boundary_context_required
            $package | Add-Member -NotePropertyName neighbor_sessions -NotePropertyValue @($plan.next_action.neighbor_sessions) -Force
            [IO.File]::WriteAllText($packagePath, ($package | ConvertTo-Json -Depth 60), [Text.UTF8Encoding]::new($false))
            $item = Get-PassageReviewItem $packagePath
            $item | Add-Member -NotePropertyName date -NotePropertyValue $dateValue
            $item | Add-Member -NotePropertyName done -NotePropertyValue $false
            $item | ConvertTo-Json -Depth 6
            break
        }
        if ($reviewAction -in @("refine", "inspect")) {
            $sessionIndex = $reviewArgs.IndexOf("--session")
            if ($reviewAction -eq "inspect" -and $sessionIndex -lt 0 -and $reviewArgs.Count -eq 0) {
                $ready = @(Get-ChildItem -LiteralPath (Join-Path $repoRoot.Path $passageVideoReviewsRelative) -Directory -ErrorAction SilentlyContinue |
                    Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName "package.json") } |
                    Sort-Object Name | ForEach-Object { Get-PassageReviewItem (Join-Path $_.FullName "package.json") })
                [pscustomobject]@{ ready = $ready; label_hint = 'Watch ready videos directly; inspect --session ID --format image provides image pages for comparison or image-only tools.' } | ConvertTo-Json -Depth 6
                break
            }
            if ($sessionIndex -lt 0 -or $sessionIndex + 1 -ge $reviewArgs.Count) { throw "$reviewAction requires --session ID" }
            $sessionId = $reviewArgs[$sessionIndex + 1]
            if ($sessionId -notmatch '^\d{8}_\d{6}_[0-9A-Fa-f]{8}$') { throw "Unsafe session id: $sessionId" }
            $reviewArgs.RemoveAt($sessionIndex + 1)
            $reviewArgs.RemoveAt($sessionIndex)
            $package = Join-Path (Join-Path (Join-Path $repoRoot.Path $passageVideoReviewsRelative) $sessionId) "package.json"
            if (-not (Test-Path -LiteralPath $package)) { throw "Pull the session first: passage-review pull --session $sessionId" }
            if ($reviewAction -eq "inspect" -and $reviewArgs.Count -eq 0) {
                Get-PassageReviewItem $package | ConvertTo-Json -Depth 6
                break
            }
            Invoke-LocalPassageVideoCache (@($reviewAction, "--package", $package) + $reviewArgs.ToArray())
            break
        }
        if ($reviewAction -eq "save") {
            $sessionIndex = $reviewArgs.IndexOf("--session")
            $decisionsIndex = $reviewArgs.IndexOf("--decisions")
            $decisionsJsonIndex = $reviewArgs.IndexOf("--decisions-json")
            if (($decisionsIndex -ge 0) -eq ($decisionsJsonIndex -ge 0)) {
                throw "save requires exactly one of --decisions FILE|- or --decisions-json JSON."
            }
            if ($decisionsJsonIndex -ge 0) {
                if ($decisionsJsonIndex + 1 -ge $reviewArgs.Count) { throw "--decisions-json requires JSON." }
                $decisionJson = [string]$reviewArgs[$decisionsJsonIndex + 1]
            }
            else {
                if ($decisionsIndex + 1 -ge $reviewArgs.Count) { throw "--decisions requires a file path or '-'." }
                $source = [string]$reviewArgs[$decisionsIndex + 1]
                $decisionJson = if ($source -eq "-") { [Console]::In.ReadToEnd() } else {
                    Get-Content -LiteralPath (Resolve-Path -LiteralPath $source) -Raw -Encoding UTF8
                }
            }
            try {
                $payload = $decisionJson | ConvertFrom-Json
            }
            catch {
                throw 'Invalid review JSON. Check its syntax and preserve quotes: use a here-string with .\dev.ps1 directly, or --decisions FILE|- across a native process boundary.'
            }
            if ($sessionIndex -ge 0) {
                if ($sessionIndex + 1 -ge $reviewArgs.Count) { throw "--session requires a session id." }
                $sessionId = [string]$reviewArgs[$sessionIndex + 1]
                $row = if ($payload -is [System.Array]) { [pscustomobject]@{ decisions = @($payload) } } else { $payload }
                $row | Add-Member -NotePropertyName session_id -NotePropertyValue $sessionId -Force
                $payload = @{ sessions = @($row) }
            }
            if (-not $payload.sessions) { throw 'Batch save expects {"sessions":[{"session_id":"...","decisions":[...]}]}.' }
            $defaultManifest = Join-Path $repoRoot.Path "pipeline\passage\review\labels\passage_current_real_benchmark.json"
            $targetManifest = $defaultManifest
            $wireOptions = @()
            $heldoutIndex = $reviewArgs.IndexOf("--heldout-manifest")
            if ($heldoutIndex -ge 0) {
                if ($heldoutIndex + 1 -ge $reviewArgs.Count) { throw "--heldout-manifest requires an existing manifest file." }
                $targetManifest = (Resolve-Path -LiteralPath $reviewArgs[$heldoutIndex + 1]).Path
                if ($targetManifest -eq $defaultManifest -or (Split-Path -Parent $targetManifest) -ne (Split-Path -Parent $defaultManifest)) {
                    throw "Heldout manifest must be a separate file in pipeline/passage/review/labels."
                }
                $heldout = Get-Content -LiteralPath $targetManifest -Raw -Encoding UTF8 | ConvertFrom-Json
                if ($null -eq $heldout.sessions -or @($heldout.sessions | Where-Object { $_.split -ne 'heldout' }).Count -gt 0) {
                    throw "Heldout manifest must contain only heldout sessions."
                }
                $diagnostic = Get-Content -LiteralPath $defaultManifest -Raw -Encoding UTF8 | ConvertFrom-Json
                $excluded = @($diagnostic.sessions | ForEach-Object { $_.session_id })
                if (@($payload.sessions | Where-Object { $_.session_id -in $excluded }).Count -gt 0) {
                    throw "Review batch overlaps excluded diagnostic manifest."
                }
                $wireOptions = @("--split", "heldout", "--exclude-manifest", $defaultManifest)
            }
            $timebaseIndex = $reviewArgs.IndexOf("--timebase")
            $timebase = if ($timebaseIndex -ge 0 -and $timebaseIndex + 1 -lt $reviewArgs.Count) { $reviewArgs[$timebaseIndex + 1] } else { "video" }
            if ($timebase -notin @("video", "session")) { throw "--timebase must be video or session." }
            $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($payload | ConvertTo-Json -Depth 40 -Compress)))
            $mapArgs = @("map-decisions", "--root", (Join-Path $repoRoot.Path $passageVideoReviewsRelative), "--decisions-base64", $encoded)
            if ($timebase -eq "session") { $mapArgs += "--source-time" }
            $normalized = Invoke-LocalPassageVideoCache $mapArgs | Out-String
            $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($normalized))
            $staged = Invoke-CurrentRemotePython "pipeline/passage/review/recordings.py" @("save-sessions", "--payload-base64", $encoded) -CaptureOutput | Out-String | ConvertFrom-Json
            . $PSScriptRoot\jetson_env.ps1
            Assert-JetsonClientTools -NeedsScp
            if ([string]$staged.archive -notmatch '^/tmp/smartcampus-review-[A-Za-z0-9_]+\.tar\.gz$') { throw "Unexpected review archive path." }
            $transferRoot = Join-Path $repoRoot.Path $passageReviewTransfersRelative
            New-Item -ItemType Directory -Force -Path $transferRoot | Out-Null
            $archive = Join-Path $transferRoot ([IO.Path]::GetFileName([string]$staged.archive))
            try {
                Invoke-JetsonNative "scp" @("-i", $JetsonDefaults.KeyPath, "-o", "ConnectTimeout=7", "-o", "StrictHostKeyChecking=accept-new", "$($JetsonDefaults.User)@$($JetsonDefaults.HostName):$($staged.archive)", $archive) "Could not retrieve saved review batch"
                $mutex = [Threading.Mutex]::new($false, "Global\SmartCampusPassageBenchmarkManifest")
                $locked = $false
                try {
                    $locked = $mutex.WaitOne([TimeSpan]::FromSeconds(60))
                    if (-not $locked) { throw "Timed out waiting for Passage benchmark manifest lock." }
                    $wired = Invoke-LocalPassageReviewTool (@("wire-bundle", "--archive", $archive, "--mirror-root", (Join-Path $repoRoot.Path $passageReviewRootRelative), "--benchmark-manifest", $targetManifest) + $wireOptions) | Out-String | ConvertFrom-Json
                }
                finally {
                    if ($locked) { $mutex.ReleaseMutex() }
                    $mutex.Dispose()
                }
                $finishPayload = @{ sessions = @($wired.sessions); archive = $staged.archive } | ConvertTo-Json -Depth 10 -Compress
                $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($finishPayload))
                $finished = Invoke-CurrentRemotePython "pipeline/passage/review/recordings.py" @("finish-sessions", "--payload-base64", $encoded) -CaptureOutput | Out-String | ConvertFrom-Json
                foreach ($row in $finished.sessions) {
                    $statePath = Join-Path (Join-Path (Join-Path $repoRoot.Path $passageReviewRootRelative) $row.session_id) "review.json"
                    [IO.File]::WriteAllText($statePath, ($row.state | ConvertTo-Json -Depth 60), [Text.UTF8Encoding]::new($false))
                    Invoke-LocalPassageVideoCache @("retire", "--root", (Join-Path $repoRoot.Path $passageVideoReviewsRelative), "--session", $row.session_id) | Out-Null
                }
                @{ saved = $true; complete = $true; sessions = @($wired.sessions) } | ConvertTo-Json -Depth 10
            }
            finally {
                if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
            }
            break
        }
        if ($reviewAction -eq "day") {
            $peekOnly = $reviewArgs.Remove("--peek")
            if (
                $reviewArgs.Contains("--review-root") -or
                $reviewArgs.Contains("--benchmark-manifest") -or
                $reviewArgs.Contains("--benchmark-sha256") -or
                $reviewArgs.Contains("--claim-next") -or
                $reviewArgs.Contains("--claim-owner") -or
                $reviewArgs.Contains("--claim-ttl-seconds")
            ) {
                throw "Remote day review owns --review-root and canonical benchmark selection so inventory tracking cannot drift."
            }
            $benchmark = Join-Path $repoRoot.Path "pipeline\passage\review\labels\passage_current_real_benchmark.json"
            if (-not (Test-Path -LiteralPath $benchmark -PathType Leaf)) {
                throw "Canonical Passage benchmark manifest is missing: $benchmark"
            }
            $benchmarkSha = (Get-FileHash -LiteralPath $benchmark -Algorithm SHA256).Hash.ToLowerInvariant()
            [void]$reviewArgs.Add("--review-root")
            [void]$reviewArgs.Add($passageReviewRootRelative)
            [void]$reviewArgs.Add("--benchmark-sha256")
            [void]$reviewArgs.Add($benchmarkSha)
            if (-not $peekOnly) {
                [void]$reviewArgs.Add("--claim-next")
                [void]$reviewArgs.Add("--claim-owner")
                [void]$reviewArgs.Add(("remote-agent-" + [guid]::NewGuid().ToString("N")))
                [void]$reviewArgs.Add("--claim-ttl-seconds")
                [void]$reviewArgs.Add("1200")
            }
            $plan = Invoke-CurrentPassageReviewPlanner `
                -BenchmarkManifest $benchmark `
                -Arguments (@("day") + $reviewArgs.ToArray()) `
                -CaptureOutput | Out-String | ConvertFrom-Json
            if ($inventoryOnly -and -not $reviewArgs.Contains("--full")) {
                $pendingDays = @($plan.coverage.PSObject.Properties | Where-Object { $_.Value.pending_sessions -gt 0 } | Sort-Object Name)
                [ordered]@{ coverage = $plan.coverage; next_pending_day = if ($pendingDays.Count) { $pendingDays[0].Name } else { $null } } | ConvertTo-Json -Depth 5
            }
            else { $plan | ConvertTo-Json -Depth 60 }
            break
        }

        throw "Usage: passage-review status, pull, save, refine, inspect or prompt. See --help."
    }
    "engine-deploy" {
        if (-not $ForwardArgs -or $ForwardArgs.Count -eq 0) {
            throw "Usage: .\dev.ps1 jetson engine-deploy pipeline/runtime/config.json pipeline/runtime/engine.py [other engine-owned paths]"
        }
        # Ownership follows folders, not a second list of runtime filenames.
        $repoPrefix = $repoRoot.Path.TrimEnd("\") + "\"
        $requested = @(
            foreach ($argument in $ForwardArgs) {
                $absolute = [IO.Path]::GetFullPath((Join-Path $repoRoot.Path ([string]$argument)))
                if (-not $absolute.StartsWith($repoPrefix, [StringComparison]::OrdinalIgnoreCase) -or
                    -not (Test-Path -LiteralPath $absolute -PathType Leaf)) {
                    throw "Engine deploy needs an existing file inside this repo: $argument"
                }
                $absolute.Substring($repoPrefix.Length).Replace("\", "/")
            }
        ) | Select-Object -Unique
        $unexpected = @($requested | Where-Object {
            $pipeline = $_ -match '^pipeline/(?!passage/).*\.(py|cpp|cu|ya?ml)$' -or $_ -eq 'pipeline/runtime/config.json' -or $_ -match '^pipeline/recognition/staged_half_candidate_v\d+\.json$'
            $passage = $_ -match '^pipeline/passage/[^/]+\.(py|pt)$'
            $check = $_ -eq 'jetson/deploy/check_production_runtime.py'
            $_ -match '/(tests?|experiment|output|data|models)/' -or -not ($pipeline -or $passage -or $check)
        })
        if ($unexpected.Count) {
            throw "Engine deploy accepts only engine-owned runtime files. Refusing: $($unexpected -join ', ')"
        }
        Write-Host "[1/4] Selectively syncing engine-owned source"
        Invoke-TimedStep "Engine source sync" {
            Invoke-HelperDirect "jetson_sync.ps1" @{
                Only = $requested
                IncludeUntracked = $true
            }
        }

        $pythonPaths = @($requested | Where-Object { $_.EndsWith(".py") })
        $quotedCompilePaths = @($pythonPaths | ForEach-Object { Quote-BashArgument $_ }) -join " "
        $remoteCompileCommand = if ($pythonPaths.Count -gt 0) {
            ".venv/bin/python -m py_compile $quotedCompilePaths"
        }
        else {
            "echo 'No Python source selected; compile check skipped'"
        }
        $remoteHashChecks = @(
            $requested | ForEach-Object {
                $relative = $_
                $localPath = Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..\..")) $relative
                if (-not (Test-Path -LiteralPath $localPath -PathType Leaf)) {
                    throw "Engine deploy source disappeared before verification: $relative"
                }
                $sha256 = (Get-FileHash -LiteralPath $localPath -Algorithm SHA256).Hash.ToLowerInvariant()
                "echo $sha256  $(Quote-BashArgument $relative) | sha256sum -c -"
            }
        ) -join "`n"
        $remoteDeploy = @'
set -euo pipefail

echo '[2/4] Checking source and recorder boundary'
__SOURCE_HASH_CHECKS__
__COMPILE_COMMAND__
.venv/bin/python - <<'PY'
from pipeline.recording.status import read_recorder_status

status = read_recorder_status(max_age_seconds=15.0)
if not status:
    raise SystemExit('Recorder status is unavailable or stale')
audit = status.get('validation_audit') or {}
active = bool(audit.get('active', status.get('validation_audit_active', False)))
if active:
    raise SystemExit('Refusing engine deploy while a validation audit is active')
PY

recorder_pid_before=$(systemctl --user show smartcampus-recorder.service -p MainPID --value)
recorder_restarts_before=$(systemctl --user show smartcampus-recorder.service -p NRestarts --value)

echo '[3/4] Restarting only smartcampus-engine.service'
systemctl --user restart smartcampus-engine.service
python jetson/deploy/check_production_runtime.py --engine-only --wait-seconds 120 --summary

echo '[4/4] Verifying engine feature ownership and recorder isolation'
.venv/bin/python - <<'PY'
from pipeline.runtime.config import load_production_config
from pipeline.preview.ipc import read_status

status = read_status(max_age_seconds=5.0)
if not status:
    raise SystemExit('Engine status is unavailable or stale after restart')
config = load_production_config('pipeline/runtime/config.json')
passage = status.get('passage') or {}
if config.passage.enabled:
    if not bool(passage.get('enabled')):
        raise SystemExit('Configured Passage is not running')
    if not config.passage.model_path:
        raise SystemExit('Enabled Passage has no configured model path')
    import hashlib
    from pathlib import Path
    model_hash = hashlib.sha256(Path(config.passage.model_path).read_bytes()).hexdigest()
    if passage.get('model_sha256') != model_hash:
        raise SystemExit('Live Passage model hash does not match configured model')
    print(
        f'passage=scene_crossing '
        f'candidate={passage.get("candidate_id")} model_sha256={model_hash}'
    )
elif bool(passage.get('enabled')):
    raise SystemExit('Live engine unexpectedly reports Passage enabled while config disables it')
else:
    print('passage=False')
PY

recorder_pid_after=$(systemctl --user show smartcampus-recorder.service -p MainPID --value)
recorder_restarts_after=$(systemctl --user show smartcampus-recorder.service -p NRestarts --value)
if [ "$recorder_pid_after" != "$recorder_pid_before" ] || [ "$recorder_restarts_after" != "$recorder_restarts_before" ]; then
  echo "Recorder changed during engine-only deploy: pid $recorder_pid_before -> $recorder_pid_after; restarts $recorder_restarts_before -> $recorder_restarts_after" >&2
  exit 42
fi
echo "recorder_pid=$recorder_pid_after recorder_restarts=$recorder_restarts_after"
'@
        $remoteDeploy = $remoteDeploy.Replace("__COMPILE_COMMAND__", $remoteCompileCommand)
        $remoteDeploy = $remoteDeploy.Replace("__SOURCE_HASH_CHECKS__", $remoteHashChecks)
        Invoke-TimedStep "Engine restart" {
            Invoke-HelperDirect "jetson_exec.ps1" @{ Command = $remoteDeploy }
        }
        Write-Host "Jetson engine deploy passed."
    }
    "recorder-deploy" {
        if (-not $ForwardArgs -or $ForwardArgs.Count -eq 0) {
            throw "Usage: .\dev.ps1 jetson recorder-deploy pipeline/recording/recorder.py [other recorder runtime .py paths]"
        }
        $repoPrefix = $repoRoot.Path.TrimEnd("\") + "\"
        $requested = @(
            foreach ($argument in $ForwardArgs) {
                $absolute = [IO.Path]::GetFullPath((Join-Path $repoRoot.Path ([string]$argument)))
                if (-not $absolute.StartsWith($repoPrefix, [StringComparison]::OrdinalIgnoreCase) -or
                    -not (Test-Path -LiteralPath $absolute -PathType Leaf)) {
                    throw "Recorder deploy needs an existing file inside this repo: $argument"
                }
                $absolute.Substring($repoPrefix.Length).Replace("\", "/")
            }
        ) | Select-Object -Unique
        # Direct runtime modules belong to recording. Tests, trials and data
        # are subfolders; shared production settings use the full deploy.
        $unexpected = @($requested | Where-Object { $_ -notmatch '^pipeline/recording/[^/]+\.py$' })
        if ($unexpected.Count) {
            throw "Recorder deploy accepts only recorder-owned runtime files. Refusing: $($unexpected -join ', ')"
        }

        Write-Host "[1/3] Selectively syncing recorder-owned source"
        Invoke-TimedStep "Recorder source sync" {
            Invoke-HelperDirect "jetson_sync.ps1" @{ Only = $requested }
        }

        $quotedCompilePaths = @($requested | ForEach-Object { Quote-BashArgument $_ }) -join " "
        $sourceHashChecks = @(
            foreach ($relative in $requested) {
                $sha256 = (Get-FileHash -LiteralPath (Join-Path $repoRoot.Path $relative) -Algorithm SHA256).Hash.ToLowerInvariant()
                "printf '%s  %s\n' $sha256 $(Quote-BashArgument $relative) | sha256sum -c -"
            }
        ) -join "`n"
        $remoteDeploy = @'
set -euo pipefail
echo '[2/3] Checking recorder source and preserving runtime invariants'
__SOURCE_HASH_CHECKS__
.venv/bin/python -m py_compile __COMPILE_PATHS__
engine_pid_before=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_before=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
recorder_restarts_before=$(systemctl --user show smartcampus-recorder.service -p NRestarts --value)

echo '[3/3] Restarting only smartcampus-recorder.service'
systemctl --user restart smartcampus-recorder.service
recorder_pid_after=$(systemctl --user show smartcampus-recorder.service -p MainPID --value)
for _ in $(seq 1 30); do
  if systemctl --user is-active --quiet smartcampus-recorder.service; then
    ready=$(python - "$recorder_pid_after" <<'PY'
import json
import sys
from pathlib import Path
p = Path.home() / '.local/state/smartcampus/recorder/status.json'
try:
    row = json.loads(p.read_text())
except Exception:
    print('false')
else:
    current_pid = int(row.get('pid') or 0)
    mode = str(row.get('mode') or '')
    health_allowed = bool(row.get('health_allowed'))
    source_age = row.get('source_age_seconds')
    source_ready = source_age is not None and float(source_age) <= 2.0
    ok = (
        current_pid == int(sys.argv[1])
        and mode not in ('', 'starting', 'stopped')
        and health_allowed
        and source_ready
    )
    print('true' if ok else 'false')
PY
)
    if [ "$ready" = true ]; then break; fi
  fi
  sleep 1
done
systemctl --user is-active --quiet smartcampus-recorder.service
if [ "${ready:-false}" != true ]; then
  echo "Recorder did not publish ready state for pid $recorder_pid_after within 30 seconds" >&2
  exit 34
fi
engine_pid_after=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_after=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
recorder_restarts_after=$(systemctl --user show smartcampus-recorder.service -p NRestarts --value)
if [ "$engine_pid_after" != "$engine_pid_before" ] || [ "$engine_restarts_after" != "$engine_restarts_before" ]; then
  echo "Engine changed during recorder-only deploy: pid $engine_pid_before -> $engine_pid_after; restarts $engine_restarts_before -> $engine_restarts_after" >&2
  exit 32
fi
echo "engine_pid=$engine_pid_after engine_restarts=$engine_restarts_after recorder_pid=$recorder_pid_after recorder_restarts=$recorder_restarts_before->$recorder_restarts_after"
'@
        $remoteDeploy = $remoteDeploy.Replace("__COMPILE_PATHS__", $quotedCompilePaths)
        $remoteDeploy = $remoteDeploy.Replace("__SOURCE_HASH_CHECKS__", $sourceHashChecks)
        Invoke-TimedStep "Recorder restart" {
            Invoke-HelperDirect "jetson_exec.ps1" @{ Command = $remoteDeploy }
        }
        Write-Host "Recorder-only deploy passed."
    }
    "check" {
        Invoke-Check
    }
    "exec" {
        if (-not $ForwardArgs -or -not ($ForwardArgs -join " ").Trim()) {
            throw "Usage: jetson\deploy\jetson.ps1 exec `"bash command`""
        }
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = ($ForwardArgs -join " ") }
    }
    "script" {
        if ($ForwardArgs.Count -ne 1) {
            throw "Usage: jetson\deploy\jetson.ps1 script .\path\to\script.sh"
        }
        Invoke-HelperDirect "jetson_exec.ps1" @{ ScriptPath = $ForwardArgs[0] }
    }
    "run" {
        if (-not $ForwardArgs -or -not ($ForwardArgs -join " ").Trim()) {
            throw "Usage: jetson\deploy\jetson.ps1 run `"raw ssh command`""
        }
        Invoke-HelperDirect "jetson_exec.ps1" @{
            Command = ($ForwardArgs -join " ")
            NoCd = $true
            NoVenv = $true
        }
    }
    "shell" {
        Invoke-Helper "jetson_shell.ps1" $ForwardArgs
    }
    "sync" {
        $hasNamedArgs = @($ForwardArgs | Where-Object { ([string]$_).StartsWith("-") }).Count -gt 0
        if ($ForwardArgs.Count -gt 0 -and -not $hasNamedArgs) {
            $explicitFiles = @($ForwardArgs | Where-Object { Test-Path -LiteralPath (Join-Path $repoRoot.Path $_) -PathType Leaf })
            Invoke-HelperDirect "jetson_sync.ps1" @{ Only = $ForwardArgs; IncludeUntracked = ($explicitFiles.Count -eq $ForwardArgs.Count) }
        }
        else {
            Invoke-Helper "jetson_sync.ps1" $ForwardArgs
        }
    }
    "pull" {
        if ($ForwardArgs.Count -lt 1 -or $ForwardArgs.Count -gt 2) {
            throw "Usage: .\dev.ps1 jetson pull <remote-repo-path> [local-repo-path]"
        }
        $remoteRelative = ([string]$ForwardArgs[0]).Replace("\", "/").TrimStart("./")
        $localRelative = if ($ForwardArgs.Count -eq 2) {
            ([string]$ForwardArgs[1]).Replace("\", "/").TrimStart("./")
        }
        else {
            $remoteRelative
        }
        foreach ($candidate in @($remoteRelative, $localRelative)) {
            if (-not $candidate -or [System.IO.Path]::IsPathRooted($candidate) -or @($candidate.Split("/") | Where-Object { $_ -eq ".." }).Count) {
                throw "Jetson pull paths must stay relative to the SmartCampus repository: $candidate"
            }
        }

        . $PSScriptRoot\jetson_env.ps1
        Assert-JetsonClientTools -NeedsScp
        $localPath = Join-Path $repoRoot.Path $localRelative
        if (Test-Path -LiteralPath $localPath) {
            throw "Jetson pull destination already exists; move or remove it first: $localRelative"
        }
        $localParent = Split-Path -Parent $localPath
        if ($localParent) {
            New-Item -ItemType Directory -Force -Path $localParent | Out-Null
        }
        $remotePath = $JetsonDefaults.RemotePath.TrimEnd("/") + "/" + $remoteRelative
        Write-Host "Pulling $remoteRelative -> $localRelative"
        Invoke-JetsonNative "scp" @(
            "-r",
            "-i", $JetsonDefaults.KeyPath,
            "-o", "ConnectTimeout=7",
            "-o", "StrictHostKeyChecking=accept-new",
            "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)`:$remotePath",
            $localPath
        ) "Could not pull Jetson evidence"
    }
    "plan" {
        $hasNamedArgs = @($ForwardArgs | Where-Object { ([string]$_).StartsWith("-") }).Count -gt 0
        if ($ForwardArgs.Count -gt 0 -and -not $hasNamedArgs) {
            $explicitFiles = @($ForwardArgs | Where-Object { Test-Path -LiteralPath (Join-Path $repoRoot.Path $_) -PathType Leaf })
            Invoke-HelperDirect "jetson_sync.ps1" @{
                Only = $ForwardArgs
                PlanOnly = $true
                IncludeUntracked = ($explicitFiles.Count -eq $ForwardArgs.Count)
            }
        }
        else {
            Invoke-Helper "jetson_sync.ps1" (@("-PlanOnly") + $ForwardArgs)
        }
    }
    "readiness" {
        Invoke-CurrentRemotePython "jetson/deploy/check_readiness.py" $ForwardArgs
    }
    "health" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/deploy/probe_stack.sh" }
    }
    "diagnose" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/deploy/diagnose_resources.sh" }
    }
    "logs" {
        $since = "24 hours ago"
        $unit = "all"
        $lines = 120
        $download = $false
        $outDir = Join-Path $repoRoot "jetson\deploy\output"
        for ($i = 0; $i -lt $ForwardArgs.Count; $i++) {
            $arg = $ForwardArgs[$i]
            switch ($arg) {
                "--since" {
                    if ($i + 1 -ge $ForwardArgs.Count) { throw "--since requires a value (e.g. '24 hours ago' or '7 days ago')." }
                    $since = $ForwardArgs[++$i]
                }
                "--unit" {
                    if ($i + 1 -ge $ForwardArgs.Count) { throw "--unit requires a value (all|recorder|engine|telemetry|kernel|gaps)." }
                    $unit = $ForwardArgs[++$i].ToLowerInvariant()
                }
                "--lines" {
                    if ($i + 1 -ge $ForwardArgs.Count) { throw "--lines requires an integer." }
                    $lines = [int]$ForwardArgs[++$i]
                }
                "--download" { $download = $true }
                "--out" {
                    if ($i + 1 -ge $ForwardArgs.Count) { throw "--out requires a directory path." }
                    $outDir = $ForwardArgs[++$i]
                }
                "--help" {
                    Write-Host "Usage: .\dev.ps1 jetson logs [--since '24 hours ago'] [--unit all|recorder|engine|telemetry|kernel|gaps] [--lines 120] [--download] [--out <dir>]"
                    return
                }
                default {
                    throw "Unknown logs option: $arg. Use --help for usage."
                }
            }
        }
        $quotedSince = Quote-BashArgument $since
        if ($download) {
            . $PSScriptRoot\jetson_env.ps1
            Assert-JetsonClientTools -NeedsScp
            $stamp = [DateTime]::Now.ToString("yyyyMMdd_HHmmss")
            $remoteArchive = "/tmp/smartcampus-logs-$stamp.tar.gz"
            $remoteCmd = @"
set -euo pipefail
stage="/tmp/smartcampus-logs-$stamp"
rm -rf "`$stage" "$remoteArchive"
mkdir -p "`$stage/journals" "`$stage/state"
journalctl --list-boots > "`$stage/boots.txt" 2>&1 || true
journalctl --disk-usage > "`$stage/journal-disk-usage.txt" 2>&1 || true
systemctl --user list-units 'smartcampus-*.service' --all --no-pager > "`$stage/services.txt" 2>&1 || true
df -h > "`$stage/disk.txt" 2>&1 || true
for u in smartcampus-engine smartcampus-recorder smartcampus-telemetry smartcampus-media smartcampus-remote smartcampus-shared smartcampus-terminal; do
  journalctl --user -u "`$u.service" --since $quotedSince --no-pager > "`$stage/journals/`$u.log" 2>&1 || true
done
journalctl -k --since $quotedSince --no-pager > "`$stage/journals/kernel.log" 2>&1 || true
for f in \
  "`$HOME/.local/state/smartcampus/recorder/status.json" \
  "`$HOME/.local/state/smartcampus/recorder/continuity_state.json" \
  "`$HOME/.local/state/smartcampus/recorder/continuity.jsonl"*; do
  [ -e "`$f" ] && cp -p "`$f" "`$stage/state/" || true
done
for f in "`$HOME/.local/state/smartcampus/telemetry/engine-health.jsonl"*; do
  [ -e "`$f" ] && cp -p "`$f" "`$stage/state/" || true
done
tar -czf "$remoteArchive" -C /tmp "smartcampus-logs-$stamp"
rm -rf "`$stage"
ls -lh "$remoteArchive"
"@
            Invoke-HelperDirect "jetson_exec.ps1" @{ Command = $remoteCmd }
            New-Item -ItemType Directory -Path $outDir -Force | Out-Null
            $localArchive = Join-Path $outDir "smartcampus-logs-$stamp.tar.gz"
            $remoteSpec = $JetsonDefaults.User + "@" + $JetsonDefaults.HostName + ":" + $remoteArchive
            try {
                Invoke-JetsonNative "scp" @(
                    "-q",
                    "-i", $JetsonDefaults.KeyPath,
                    "-o", "ConnectTimeout=7",
                    "-o", "StrictHostKeyChecking=accept-new",
                    $remoteSpec,
                    $localArchive
                ) "Could not download Jetson diagnostic log bundle"
                $sizeMb = [Math]::Round((Get-Item -LiteralPath $localArchive).Length / 1MB, 2)
                Write-Host "Downloaded diagnostic log bundle: $localArchive ($sizeMb MiB)"
            }
            finally {
                Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "rm -f $(Quote-BashArgument $remoteArchive)" }
            }
        }
        else {
            $remoteCmd = switch ($unit) {
                "gaps" {
                    "f=`$HOME/.local/state/smartcampus/recorder/continuity.jsonl; if [ -f `"`$f`" ]; then tail -n $lines `"`$f`"; else echo 'No continuity.jsonl yet.'; fi"
                }
                "recorder" {
                    "journalctl --user -u smartcampus-recorder.service --since $quotedSince -n $lines --no-pager"
                }
                "engine" {
                    "journalctl --user -u smartcampus-engine.service --since $quotedSince -n $lines --no-pager"
                }
                "telemetry" {
                    "journalctl --user -u smartcampus-telemetry.service --since $quotedSince -n $lines --no-pager"
                }
                "kernel" {
                    "journalctl -k --since $quotedSince --no-pager | grep -iE 'uvcvideo|usb|oom|killed|throttl|thermal|nvme|ext4|reset' | tail -n $lines || true"
                }
                default {
                    @"
echo '=== RECORDING CONTINUITY LEDGER (last 30) ==='
f="`$HOME/.local/state/smartcampus/recorder/continuity.jsonl"
if [ -f "`$f" ]; then tail -n 30 "`$f"; else echo '(no continuity.jsonl yet)'; fi
echo ''
echo '=== SMARTCAMPUS WARNINGS / ERRORS ==='
journalctl --user -u 'smartcampus-*.service' --since $quotedSince -p warning --no-pager | tail -n $lines || true
echo ''
echo '=== KERNEL USB / THERMAL / OOM ==='
journalctl -k --since $quotedSince --no-pager | grep -iE 'uvcvideo|oom|killed|throttl|nvme|ext4' | tail -n 40 || true
"@
                }
            }
            Invoke-HelperDirect "jetson_exec.ps1" @{ Command = $remoteCmd }
        }
    }
    "soak" {
        Invoke-CurrentRemotePython "jetson/deploy/soak.py" $ForwardArgs
    }
    "benchmark" {
        if ($ForwardArgs.Count -gt 0 -and $ForwardArgs[0] -eq "collect") {
            if ($ForwardArgs.Count -ne 2) { throw "Usage: .\dev.ps1 jetson benchmark collect <run>" }
            & (Join-Path $repoRoot "jetson/benchmark/collect.ps1") -Run $ForwardArgs[1]
            break
        }
        $arguments = if ($ForwardArgs.Count) { @($ForwardArgs) } else { @("--help") }
        $remoteScenario = $null
        try {
            if ($arguments.Count -gt 1 -and $arguments[0] -eq "run") {
                for ($index = 1; $index -lt $arguments.Count; $index++) {
                    $scenarioValue = $null
                    $scenarioValueIndex = $null
                    $scenarioInline = $false
                    if ($arguments[$index] -eq "--scenario") {
                        if ($index + 1 -ge $arguments.Count) {
                            throw "--scenario requires a path."
                        }
                        $scenarioValueIndex = $index + 1
                        $scenarioValue = $arguments[$scenarioValueIndex]
                    }
                    elseif ($arguments[$index].StartsWith("--scenario=")) {
                        $scenarioInline = $true
                        $scenarioValueIndex = $index
                        $scenarioValue = $arguments[$index].Substring("--scenario=".Length)
                        if (-not $scenarioValue) { throw "--scenario requires a path." }
                    }
                    else {
                        continue
                    }

                    $localScenario = $null
                    $scenarioCandidates = @($scenarioValue)
                    if (-not [IO.Path]::IsPathRooted($scenarioValue)) {
                        $scenarioCandidates += (Join-Path $repoRoot $scenarioValue)
                    }
                    foreach ($candidate in $scenarioCandidates) {
                        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                            $localScenario = (Resolve-Path -LiteralPath $candidate).Path
                            break
                        }
                    }
                    if ($null -eq $localScenario) {
                        continue
                    }
                    if ($null -ne $remoteScenario) {
                        throw "Benchmark run accepts one locally staged --scenario path."
                    }

                    . $PSScriptRoot\jetson_env.ps1
                    Assert-JetsonClientTools -NeedsScp
                    $remoteScenario = "/tmp/smartcampus-benchmark-scenario-$PID-$([guid]::NewGuid().ToString('N')).json"
                    $remoteSpec = $JetsonDefaults.User + "@" + $JetsonDefaults.HostName + ":" + $remoteScenario
                    Invoke-JetsonNative "scp" @(
                        "-q",
                        "-i", $JetsonDefaults.KeyPath,
                        "-o", "ConnectTimeout=7",
                        "-o", "StrictHostKeyChecking=accept-new",
                        $localScenario,
                        $remoteSpec
                    ) "Could not stage the benchmark scenario"
                    if ($scenarioInline) {
                        $arguments[$scenarioValueIndex] = "--scenario=$remoteScenario"
                    }
                    else {
                        $arguments[$scenarioValueIndex] = $remoteScenario
                    }
                }
            }
            $quoted = @($arguments | ForEach-Object { Quote-BashArgument $_ })
            Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "python -m jetson.benchmark $($quoted -join ' ')" }
        }
        finally {
            if ($null -ne $remoteScenario) {
                Invoke-HelperDirect "jetson_exec.ps1" @{
                    Command = "rm -f $(Quote-BashArgument $remoteScenario)"
                }
            }
        }
    }
    "verify-restarts" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/deploy/verify_restart_isolation.sh" }
    }
    "doctor" {
        Invoke-Doctor
    }
    "help" {
        Show-Help
    }
}
}
finally {
    if ($null -ne $jetsonOperationMutex) {
        try {
            if ($jetsonOperationMutexLocked) {
                if (Test-Path -LiteralPath $jetsonOperationMetadataPath -PathType Leaf) {
                    try {
                        $holder = Get-Content -LiteralPath $jetsonOperationMetadataPath -Raw | ConvertFrom-Json
                        if ([int]$holder.pid -eq $PID) {
                            Remove-Item -LiteralPath $jetsonOperationMetadataPath -Force
                        }
                    }
                    catch {
                        # The mutex is authoritative. Metadata cleanup must not
                        # prevent the exclusive device lease from being released.
                    }
                }
                $jetsonOperationMutex.ReleaseMutex()
            }
        }
        finally {
            $jetsonOperationMutex.Dispose()
        }
    }
}
