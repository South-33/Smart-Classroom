<#
.SYNOPSIS
One front door for SmartCampus Jetson work from Windows.

.DESCRIPTION
Wraps the lower-level Jetson helpers so day-to-day work can use one command:
`jetson\deploy\jetson.ps1 exec ...`, `script ...`, `sync`, `plan`, or `shell`.
The lower-level helpers remain available for unusual cases, but this script is
the default interface for agents and humans.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson.ps1 exec "python jetson/services/check_readiness.py"

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson.ps1 script .\tmp\probe_jetson.sh

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson.ps1 plan

.EXAMPLE
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("deploy", "alignment", "passage-benchmark", "passage-review", "passage-video", "engine-deploy", "recorder-deploy", "recorder-audit-policy", "recorder-audit-from-policy", "continuity-replay", "check", "doctor", "calibrate", "health", "diagnose", "soak", "profile", "capacity", "verify-restarts", "shell", "plan", "sync", "pull", "exec", "script", "run", "readiness", "help")]
    [string]$Action = "help",

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs = @()
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")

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
    $bootstrap = @'
import sys
script = sys.argv[1]
sys.argv = sys.argv[1:]
source = sys.stdin.read()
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
    $script = Join-Path $repoRoot.Path "pipeline\validation\video_review_harness.py"
    $output = & $python $script @Arguments
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        throw "Local Passage video cache operation failed: $($Arguments -join ' ')"
    }
    return $output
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
    $script = Join-Path $repoRoot.Path "pipeline\validation\video_agent_harness.py"
    $output = & $python $script @Arguments
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        throw "Local Passage review operation failed: $($Arguments -join ' ')"
    }
    return $output
}

function Assert-JetsonReviewClockHealthy {
    $helper = Join-Path $PSScriptRoot "jetson_run.ps1"
    $command = "timedatectl show -p Timezone --value; timedatectl show -p NTPSynchronized --value; timedatectl show -p NTP --value"
    $lines = @(& $helper -Command $command 6>$null)
    if ($LASTEXITCODE -ne 0 -or $lines.Count -lt 3) {
        throw "Could not verify Jetson clock synchronization before Passage review."
    }
    $timezone = [string]$lines[-3]
    $synchronized = [string]$lines[-2]
    $ntp = [string]$lines[-1]
    if ($timezone.Trim() -ne "Asia/Phnom_Penh") {
        throw "Jetson timezone is '$($timezone.Trim())'; expected Asia/Phnom_Penh before Passage review."
    }
    if ($synchronized.Trim().ToLowerInvariant() -ne "yes" -or $ntp.Trim().ToLowerInvariant() -ne "yes") {
        throw "Jetson wall clock is not NTP-synchronized; fix time sync before Passage review."
    }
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
            "pipeline/validation/video_agent_harness.py" `
            ($Arguments + @("--benchmark-manifest", $remoteTemp)) `
            -CaptureOutput:$CaptureOutput
    }
    finally {
        Invoke-HelperDirect "jetson_exec.ps1" @{
            Command = "rm -f $(Quote-BashArgument $remoteTemp)"
        }
    }
}

function Sync-JetsonReviewMirror {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RemoteRelative,
        [Parameter(Mandatory = $true)]
        [string]$SessionId,
        [switch]$Merge
    )
    . $PSScriptRoot\jetson_env.ps1
    Assert-JetsonClientTools -NeedsScp
    $remote = $RemoteRelative.Replace("\", "/").TrimStart("./")
    if (-not $remote -or [System.IO.Path]::IsPathRooted($remote) -or @($remote.Split("/") | Where-Object { $_ -eq ".." }).Count) {
        throw "Remote review output must stay relative to the SmartCampus repository: $RemoteRelative"
    }
    if ($SessionId -notmatch '^[A-Za-z0-9_.-]+$') {
        throw "Unsafe review session id: $SessionId"
    }
    $localRoot = Join-Path $repoRoot.Path "output\passage\jetson_reviews"
    New-Item -ItemType Directory -Force -Path $localRoot | Out-Null
    $localFinal = Join-Path $localRoot $SessionId
    $localTemp = "$localFinal.incoming-$PID"
    $resolvedRoot = [IO.Path]::GetFullPath($localRoot).TrimEnd('\') + '\'
    foreach ($target in @($localFinal, $localTemp)) {
        if (-not [IO.Path]::GetFullPath($target).StartsWith($resolvedRoot, [StringComparison]::OrdinalIgnoreCase)) {
            throw "Video review transfer target escapes its cache: $target"
        }
    }
    $previousNeighbors = @()
    if (Test-Path -LiteralPath $localFinal) {
        $previous = Get-Content -LiteralPath (Join-Path $localFinal "package.json") -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($previous.kind -ne "passage_video_native_review_package" -or $previous.disposable_review_cache -ne $true -or $previous.session_id -ne $SessionId) {
            throw "Refusing to replace an unmarked review cache: $localFinal"
        }
        if ($previous.PSObject.Properties.Name -contains "neighbor_sessions") { $previousNeighbors = @($previous.neighbor_sessions) }
    }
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
    ) "Could not mirror Jetson review evidence"
    $transfer.Stop()
    $mirrorBytes = (Get-ChildItem -LiteralPath $localTemp -Recurse -File | Measure-Object -Property Length -Sum).Sum
    if ($null -eq $mirrorBytes) { $mirrorBytes = 0 }
    if ($Merge) {
        Merge-ReviewTransportDirectory -Source $localTemp -Destination $localFinal
        Remove-Item -LiteralPath $localTemp -Recurse -Force
    }
    else {
        if (Test-Path -LiteralPath $localFinal) {
            Remove-Item -LiteralPath $localFinal -Recurse -Force
        }
        Move-Item -LiteralPath $localTemp -Destination $localFinal
    }
    Write-Host ("Evidence transfer: {0:N2} MiB in {1:N2}s" -f ($mirrorBytes / 1MB), $transfer.Elapsed.TotalSeconds)
    Write-Host "Evidence mirror: output/passage/jetson_reviews/$SessionId"
    $evidenceFiles = @(
        Get-ChildItem -LiteralPath $localFinal -Recurse -File |
            Where-Object { $_.Extension -in @(".jpg", ".jpeg", ".png", ".webp") -or $_.Name -eq "metadata.json" } |
            Sort-Object FullName
    )
    foreach ($file in @($evidenceFiles | Select-Object -First 12)) {
        $relative = $file.FullName
        $repoPrefix = $repoRoot.Path.TrimEnd("\", "/") + [System.IO.Path]::DirectorySeparatorChar
        if ($relative.StartsWith($repoPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
            $relative = $relative.Substring($repoPrefix.Length)
        }
        $relative = $relative.Replace("\", "/")
        Write-Host "Local evidence: $relative"
    }
    if ($evidenceFiles.Count -gt 12) {
        Write-Host "Local evidence: ... $($evidenceFiles.Count - 12) more files under output/passage/jetson_reviews/$SessionId"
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
    $localRoot = Join-Path $repoRoot.Path "output\passage\video_reviews"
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
    if ($previousNeighbors.Count) {
        $packagePath = Join-Path $localFinal "package.json"
        $package = Get-Content -LiteralPath $packagePath -Raw -Encoding UTF8 | ConvertFrom-Json
        $package | Add-Member -NotePropertyName neighbor_sessions -NotePropertyValue $previousNeighbors -Force
        [IO.File]::WriteAllText($packagePath, ($package | ConvertTo-Json -Depth 60), [Text.UTF8Encoding]::new($false))
    }
    Write-Host ("Video review transfer: {0:N2} MiB in {1:N2}s" -f ($bytes / 1MB), $transfer.Elapsed.TotalSeconds)
    Write-Host "Video review package: output/passage/video_reviews/$SessionId/package.json"
    Write-Host "Package metadata: output/passage/video_reviews/$SessionId/package.json"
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
    $packageDir = Join-Path $repoRoot.Path "output\passage\video_reviews\$SessionId"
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
    $remoteRoot = $JetsonDefaults.RemotePath.TrimEnd("/") + "/output/automatic_recordings/$SessionId"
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

function Merge-ReviewTransportDirectory {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Source,
        [Parameter(Mandatory = $true)]
        [string]$Destination
    )
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    foreach ($item in @(Get-ChildItem -LiteralPath $Source -Force)) {
        $target = Join-Path $Destination $item.Name
        if ($item.PSIsContainer) {
            if (Test-Path -LiteralPath $target -PathType Leaf) {
                Remove-Item -LiteralPath $target -Force
            }
            Merge-ReviewTransportDirectory -Source $item.FullName -Destination $target
        }
        else {
            if (Test-Path -LiteralPath $target -PathType Container) {
                Remove-Item -LiteralPath $target -Recurse -Force
            }
            Copy-Item -LiteralPath $item.FullName -Destination $target -Force
        }
    }
}

function Sync-JetsonReviewState {
    param(
        [Parameter(Mandatory = $true)]
        [string]$SessionId
    )
    . $PSScriptRoot\jetson_env.ps1
    Assert-JetsonClientTools -NeedsScp
    if ($SessionId -notmatch '^[A-Za-z0-9_.-]+$') {
        throw "Unsafe review session id: $SessionId"
    }
    $localDir = Join-Path $repoRoot.Path "output\passage\jetson_reviews\$SessionId"
    New-Item -ItemType Directory -Force -Path $localDir | Out-Null
    $localFinal = Join-Path $localDir "review.json"
    $localTemp = "$localFinal.incoming-$PID"
    if (Test-Path -LiteralPath $localTemp) {
        Remove-Item -LiteralPath $localTemp -Force
    }
    $remotePath = $JetsonDefaults.RemotePath.TrimEnd("/") + "/output/passage/reviews/$SessionId/review.json"
    $remoteSpec = $JetsonDefaults.User + "@" + $JetsonDefaults.HostName + ":" + $remotePath
    Invoke-JetsonNative "scp" @(
        "-i", $JetsonDefaults.KeyPath,
        "-o", "ConnectTimeout=7",
        "-o", "StrictHostKeyChecking=accept-new",
        $remoteSpec,
        $localTemp
    ) "Could not mirror Jetson review state"
    Move-Item -LiteralPath $localTemp -Destination $localFinal -Force
    Write-Host "Review state mirror: output/passage/jetson_reviews/$SessionId/review.json"
}

function Sync-JetsonBenchmarkSource {
    param(
        [Parameter(Mandatory = $true)]
        [string]$SessionId
    )
    . $PSScriptRoot\jetson_env.ps1
    Assert-JetsonClientTools -NeedsScp
    if ($SessionId -notmatch '^[A-Za-z0-9_.-]+$') {
        throw "Unsafe benchmark session id: $SessionId"
    }
    $localRoot = Join-Path $repoRoot.Path "output\passage\benchmark_sources"
    New-Item -ItemType Directory -Force -Path $localRoot | Out-Null
    $localFinal = Join-Path $localRoot $SessionId
    if (
        (Test-Path -LiteralPath (Join-Path $localFinal "camera_a.mp4") -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $localFinal "camera_b.mp4") -PathType Leaf)
    ) {
        return $localFinal
    }
    $localTemp = "$localFinal.incoming-$PID"
    if (Test-Path -LiteralPath $localTemp) {
        Remove-Item -LiteralPath $localTemp -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $localTemp | Out-Null
    $remoteRoot = $JetsonDefaults.RemotePath.TrimEnd("/") + "/output/automatic_recordings/$SessionId"
    try {
        foreach ($name in @("camera_a.mp4", "camera_b.mp4")) {
            Invoke-JetsonNative "scp" @(
                "-i", $JetsonDefaults.KeyPath,
                "-o", "ConnectTimeout=7",
                "-o", "StrictHostKeyChecking=accept-new",
                "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)`:$remoteRoot/$name",
                (Join-Path $localTemp $name)
            ) "Could not pull benchmark source $name for $SessionId"
        }
        try {
            Invoke-JetsonNative "scp" @(
                "-i", $JetsonDefaults.KeyPath,
                "-o", "ConnectTimeout=7",
                "-o", "StrictHostKeyChecking=accept-new",
                "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)`:$remoteRoot/manifest.json",
                (Join-Path $localTemp "manifest.json")
            ) "Could not pull benchmark source manifest for $SessionId"
        }
        catch {
            Write-Warning "Benchmark source manifest was unavailable for $SessionId; paired MP4s were retained."
        }
        if (Test-Path -LiteralPath $localFinal) {
            Remove-Item -LiteralPath $localFinal -Recurse -Force
        }
        Move-Item -LiteralPath $localTemp -Destination $localFinal
        return $localFinal
    }
    catch {
        if (Test-Path -LiteralPath $localTemp) {
            Remove-Item -LiteralPath $localTemp -Recurse -Force
        }
        throw
    }
}

function Get-PassageBenchmarkSource {
    param(
        [Parameter(Mandatory = $true)]
        [string]$SessionId
    )
    if ($SessionId -notmatch '^[A-Za-z0-9_.-]+$') {
        throw "Unsafe benchmark session id: $SessionId"
    }
    $benchmarkRoot = Join-Path $repoRoot.Path "output\passage\benchmark_sources"
    $benchmarkDir = Join-Path $benchmarkRoot $SessionId
    if (
        (Test-Path -LiteralPath (Join-Path $benchmarkDir "camera_a.mp4") -PathType Leaf) -and
        (Test-Path -LiteralPath (Join-Path $benchmarkDir "camera_b.mp4") -PathType Leaf)
    ) {
        return $benchmarkDir
    }

    $reviewDir = Join-Path $repoRoot.Path "output\passage\video_reviews\$SessionId"
    $reviewA = Join-Path $reviewDir "camera_a.mp4"
    $reviewB = Join-Path $reviewDir "camera_b.mp4"
    if ((Test-Path -LiteralPath $reviewA -PathType Leaf) -and (Test-Path -LiteralPath $reviewB -PathType Leaf)) {
        if (Test-Path -LiteralPath $benchmarkDir) {
            Remove-Item -LiteralPath $benchmarkDir -Recurse -Force
        }
        New-Item -ItemType Directory -Force -Path $benchmarkDir | Out-Null
        Move-Item -LiteralPath $reviewA -Destination (Join-Path $benchmarkDir "camera_a.mp4")
        Move-Item -LiteralPath $reviewB -Destination (Join-Path $benchmarkDir "camera_b.mp4")
        $reviewManifest = Join-Path $reviewDir "manifest.json"
        if (Test-Path -LiteralPath $reviewManifest -PathType Leaf) {
            Move-Item -LiteralPath $reviewManifest -Destination (Join-Path $benchmarkDir "manifest.json")
        }
        return $benchmarkDir
    }

    return Sync-JetsonBenchmarkSource -SessionId $SessionId
}

function Sync-JetsonReviewBatch {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RemoteRelative,
        [Parameter(Mandatory = $true)]
        [string]$BatchId
    )
    . $PSScriptRoot\jetson_env.ps1
    Assert-JetsonClientTools -NeedsScp
    $remote = $RemoteRelative.Replace("\", "/").TrimStart("./")
    if (-not $remote -or [System.IO.Path]::IsPathRooted($remote) -or @($remote.Split("/") | Where-Object { $_ -eq ".." }).Count) {
        throw "Remote batch output must stay relative to the SmartCampus repository: $RemoteRelative"
    }
    if ($BatchId -notmatch '^[A-Za-z0-9_.-]+$') {
        throw "Unsafe review batch id: $BatchId"
    }

    $batchRoot = Join-Path $repoRoot.Path "output\passage\jetson_review_batches"
    New-Item -ItemType Directory -Force -Path $batchRoot | Out-Null
    $localFinal = Join-Path $batchRoot $BatchId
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
    ) "Could not mirror Jetson review batch"
    $transfer.Stop()
    if (Test-Path -LiteralPath $localFinal) {
        Remove-Item -LiteralPath $localFinal -Recurse -Force
    }
    Move-Item -LiteralPath $localTemp -Destination $localFinal
    $batchBytes = (Get-ChildItem -LiteralPath $localFinal -Recurse -File | Measure-Object -Property Length -Sum).Sum
    if ($null -eq $batchBytes) { $batchBytes = 0 }
    Write-Host ("Batch transfer: {0:N2} MiB in {1:N2}s" -f ($batchBytes / 1MB), $transfer.Elapsed.TotalSeconds)

    $batchJson = Join-Path $localFinal "batch.json"
    if (-not (Test-Path -LiteralPath $batchJson -PathType Leaf)) {
        throw "Mirrored review batch is missing batch.json: $localFinal"
    }
    $batch = Get-Content -LiteralPath $batchJson -Raw -Encoding UTF8 | ConvertFrom-Json
    $reviewMirrorRoot = Join-Path $repoRoot.Path "output\passage\jetson_reviews"
    New-Item -ItemType Directory -Force -Path $reviewMirrorRoot | Out-Null
    Write-Host "Batch mirror: output/passage/jetson_review_batches/$BatchId"
    foreach ($mosaic in @($batch.mosaic_pages | Where-Object { $_ -and ([string]$_).Trim() })) {
        Write-Host "Batch mosaic: output/passage/jetson_review_batches/$BatchId/$mosaic"
    }
    foreach ($entry in @($batch.entries)) {
        $sessionId = [string]$entry.session_id
        if ($sessionId -notmatch '^[A-Za-z0-9_.-]+$') {
            throw "Unsafe session id in mirrored review batch: $sessionId"
        }
        $staged = Join-Path $localFinal $sessionId
        if (-not (Test-Path -LiteralPath $staged -PathType Container)) {
            throw "Batch is missing staged review directory for $sessionId"
        }
        $canonical = Join-Path $reviewMirrorRoot $sessionId
        Merge-ReviewTransportDirectory -Source $staged -Destination $canonical
        $image = Get-ChildItem -LiteralPath $staged -Recurse -File |
            Where-Object { $_.Extension -in @(".jpg", ".jpeg", ".png", ".webp") } |
            Sort-Object FullName |
            Select-Object -First 1
        if ($null -ne $image) {
            $relative = $image.FullName
            $repoPrefix = $repoRoot.Path.TrimEnd("\", "/") + [System.IO.Path]::DirectorySeparatorChar
            if ($relative.StartsWith($repoPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                $relative = $relative.Substring($repoPrefix.Length)
            }
            Write-Host "Batch evidence [$sessionId]: $($relative.Replace('\', '/'))"
        }
    }
    Write-Host "Batch sessions mirrored: $(@($batch.entries).Count)"
}

function Get-LocalCommit {
    $value = ((& git -C $repoRoot rev-parse HEAD) | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $value) {
        throw "Could not resolve the local Git commit."
    }
    return $value.ToLowerInvariant()
}

function Invoke-DeploymentAlignment {
    Invoke-CurrentRemotePython "jetson/services/check_deployment_alignment.py" @("--summary")
}

function Show-Help {
    Write-Host "SmartCampus Jetson helper"
    Write-Host ""
    Write-Host "Everyday commands:"
    Write-Host "  .\dev.ps1 jetson deploy       Sync, verify hardware, and reload the full service stack"
    Write-Host "  .\dev.ps1 jetson alignment    Verify the exact deployed payload hashes"
    Write-Host "  .\dev.ps1 jetson passage-benchmark ...  Benchmark current Passage bytes in /tmp without deployment"
    Write-Host "  .\dev.ps1 jetson passage-review status|pull|save ...  Check coverage, pull review batches, and save labels"
    Write-Host "  .\dev.ps1 jetson engine-deploy <paths...>    Sync engine-owned Python only and restart only the engine"
    Write-Host "  .\dev.ps1 jetson recorder-deploy <paths...>  Sync recorder Python only and restart only the recorder"
    Write-Host "  .\dev.ps1 jetson recorder-audit-policy <seconds|pause|drain-pause>  Change audit duration or pause independent audits"
    Write-Host "  .\dev.ps1 jetson recorder-audit-from-policy <policy.json>  Activate the exact frozen audit schedule/scope"
    Write-Host "  .\dev.ps1 jetson continuity-replay ...   Replay retained clips through current continuity logic"
    Write-Host "  .\dev.ps1 jetson check        Full runtime/camera check; briefly restarts the engine"
    Write-Host "  .\dev.ps1 jetson doctor       Quick, read-only SSH and checkout setup check"
    Write-Host "  .\dev.ps1 jetson health       Read-only live production health summary"
    Write-Host "  .\dev.ps1 jetson diagnose     Capture a deep read-only resource/stack snapshot"
    Write-Host "  .\dev.ps1 jetson soak ...     Qualify live throughput, resources, and service stability"
    Write-Host "  .\dev.ps1 jetson profile      Run canonical recorded workloads with regression gates (args optional)"
    Write-Host "  .\dev.ps1 jetson capacity ... Run synthetic pipeline capacity checks"
    Write-Host "  .\dev.ps1 jetson verify-restarts  Verify engine/UI restart isolation"
    Write-Host "  .\dev.ps1 jetson calibrate    Run the guided physical face-lighting sweep"
    Write-Host ""
    Write-Host "Advanced commands: plan, sync, pull, shell, exec, script, and readiness"
    Write-Host "  .\dev.ps1 jetson plan <paths...>  Preview a non-destructive selective sync"
    Write-Host "  .\dev.ps1 jetson sync <paths...>  Sync only those tracked paths; explicit switches still pass through"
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
python jetson/services/check_bringup.py --concise
trap - EXIT
restore_service
if [ "$was_active" = 1 ]; then
  python jetson/services/check_production_runtime.py --wait-seconds 120 --summary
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
if [ ! -d '$($JetsonDefaults.RemotePath)/pipeline/src' ]; then
  echo 'Package     : MISSING - $($JetsonDefaults.RemotePath)/pipeline/src' >&2
  exit 22
fi
export PYTHONPATH='$($JetsonDefaults.RemotePath)/pipeline/src:$($JetsonDefaults.RemotePath)'
.venv/bin/python -c "import smartcampus; print('Package     : OK - ' + smartcampus.__file__)"
"@
    # Reuse the script transport so Windows CRLF and PowerShell's native-pipe
    # encoding never leak into the Bash input stream.
    & (Join-Path $PSScriptRoot "jetson_exec.ps1") -Command $remote -NoCd -NoVenv
    if ($LASTEXITCODE -ne 0) {
        throw "Jetson doctor failed. Check .codex\jetson.env, network reachability, SSH authorization, and the remote checkout."
    }
    Write-Host "Jetson connection and checkout are ready."
}

switch ($Action) {
    "deploy" {
        $phaseCount = 8
        Write-Host "[1/$phaseCount] Checking the Jetson connection"
        Invoke-TimedStep "Jetson connection" { Invoke-Doctor }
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
        Invoke-TimedStep "Source sync" { Invoke-Helper "jetson_sync.ps1" (@("-RecordDeploymentManifest") + $ForwardArgs) }
        $remoteDeploy = @"
service=smartcampus-engine.service
echo 'Holding the GPU-heavy engine stopped across preparation and hardware verification'
systemctl --user stop "`$service" >/dev/null 2>&1 || true
restore_engine() {
  if ! systemctl --user is-active --quiet "`$service" 2>/dev/null; then
    echo "Restoring `$service after interrupted deployment"
    systemctl --user start "`$service" || true
  fi
}
trap restore_engine EXIT
echo '[3/$phaseCount] Refreshing qualified project metadata'
.venv/bin/python -m pip uninstall --disable-pip-version-check --quiet --yes smartcampus-doorway >/dev/null 2>&1 || true
.venv/bin/python -m pip install --disable-pip-version-check --quiet --only-binary=:all: convex==0.7.0 starlette==1.7.0 uvicorn==0.54.0
.venv/bin/python -m pip install --disable-pip-version-check --quiet --no-build-isolation --no-deps --editable .
echo '[4/$phaseCount] Preparing device-local runtime artifacts from config.json'
# Prepare the canonical detector, top-down pose, and face runtime artifacts.
# The outer deploy owns the engine stop/start, so prepare_models does not bounce
# the service between CUDA-heavy deployment phases.
bash jetson/deploy/prepare_models.sh
echo '[5/$phaseCount] Refreshing systemd service launchers'
bash jetson/deploy/install_services.sh --engine-only --defer-restarts
# Telemetry is CPU-only and should be current before the production engine is
# restarted. Recorder/remote/terminal wait until the engine is proven healthy.
systemctl --user restart smartcampus-telemetry.service
echo '[6/$phaseCount] Verifying runtime contract, acceleration, and attached cameras'
python jetson/services/check_bringup.py --concise
restart_before=`$(systemctl --user show "`$service" -p NRestarts --value 2>/dev/null || echo 0)
echo '[7/$phaseCount] Starting and verifying the final production service set'
systemctl --user start "`$service"
systemctl --user restart smartcampus-recorder.service smartcampus-remote.service smartcampus-terminal.service
systemctl --user is-active --quiet smartcampus-telemetry.service
systemctl --user is-active --quiet smartcampus-engine.service
systemctl --user is-active --quiet smartcampus-recorder.service
systemctl --user is-active --quiet smartcampus-terminal.service
systemctl --user is-active --quiet smartcampus-remote.service
python jetson/services/check_production_runtime.py --wait-seconds 120 --summary
restart_after=`$(systemctl --user show "`$service" -p NRestarts --value 2>/dev/null || echo 0)
if [[ "`$restart_before" =~ ^[0-9]+$ && "`$restart_after" =~ ^[0-9]+$ ]] && (( restart_after > restart_before )); then
  echo "Engine auto-restarted after deployment start (`$restart_before -> `$restart_after)" >&2
  exit 1
fi
echo '[8/$phaseCount] Verifying exact deployed source payload'
python jetson/services/check_deployment_alignment.py --summary
trap - EXIT
"@
        Invoke-TimedStep "Remote deployment" {
            Invoke-HelperDirect "jetson_exec.ps1" @{
                Command = $remoteDeploy
            }
        }
        Write-Host "Jetson deploy passed."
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
    "passage-video" {
        if (-not $ForwardArgs -or $ForwardArgs.Count -eq 0 -or ([string]$ForwardArgs[0]).ToLowerInvariant() -in @("help", "--help", "-h")) {
            Write-Host "Jetson Passage video-native review transport"
            Write-Host "  .\dev.ps1 jetson passage-video prepare --session SESSION_ID [--camera-width 480] [--crf 24] [--selection-integrity candidate_blind_navigation]"
            Write-Host "  Creates one temporary side-by-side MP4 on Jetson, pulls it to output/passage/video_reviews/<session-id>, then deletes the Jetson transport."
            Write-Host "  Inspect a local package through passage-review refine; package.json contains its timestamp mapping."
            break
        }
        $videoAction = ([string]$ForwardArgs[0]).ToLowerInvariant()
        if ($videoAction -ne "prepare") {
            throw "passage-video supports only prepare; use the local Passage video CLI for inventory, clean, and map-time"
        }
        $videoArgs = [System.Collections.Generic.List[string]]::new()
        foreach ($value in @($ForwardArgs | Select-Object -Skip 1)) {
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
            throw "Remote Passage video session must be a recording id or repo-relative output/automatic_recordings path."
        }
        $remoteSession = if ($sessionValue.Contains("/")) { $sessionValue } else { "output/automatic_recordings/$sessionValue" }
        if (-not $remoteSession.StartsWith("output/automatic_recordings/", [System.StringComparison]::Ordinal)) {
            throw "Remote Passage video sessions must live under output/automatic_recordings."
        }
        $sessionId = ($remoteSession -split "/")[-1]
        if ($sessionId -notmatch '^[A-Za-z0-9_.-]+$') {
            throw "Unsafe recording session id: $sessionId"
        }
        $videoArgs[$sessionIndex + 1] = $remoteSession
        $remoteTransport = "output/passage/video_transports/$sessionId-$PID-$([guid]::NewGuid().ToString('N'))"
        [void]$videoArgs.Add("--output-dir")
        [void]$videoArgs.Add($remoteTransport)
        try {
            Invoke-CurrentRemotePython "pipeline/validation/video_review_harness.py" (@("prepare") + $videoArgs.ToArray())
            Sync-JetsonVideoReviewPackage -RemoteRelative $remoteTransport -SessionId $sessionId
        }
        finally {
            Invoke-HelperDirect "jetson_exec.ps1" @{
                Command = "rm -rf $(Quote-BashArgument $remoteTransport)"
            }
        }
        break
    }
    "passage-review" {
        if (-not $ForwardArgs -or $ForwardArgs.Count -eq 0 -or ([string]$ForwardArgs[0]).ToLowerInvariant() -in @("help", "--help", "-h")) {
            Write-Host "Passage review for agents"
            Write-Host "  .\dev.ps1 jetson passage-review status [--date YYYY-MM-DD]"
            Write-Host "      Read current retained-session coverage from saved review state and benchmark truth."
            Write-Host "  .\dev.ps1 jetson passage-review pull --date YYYY-MM-DD [--count 6] [--watch] [--inspection-fps 1|4|8]"
            Write-Host "      Fill a review buffer. --watch refills it as save retires packages; run in a background terminal."
            Write-Host "  .\dev.ps1 jetson passage-review pull --session SESSION_ID  Fetch full source footage for context or re-review"
            Write-Host "  .\dev.ps1 jetson passage-review save --decisions batch.json  Save one or several sessions with their exact media filenames"
            Write-Host "      Save inline decisions; --decisions decisions.json and --decisions - (stdin) also work."
            Write-Host "      Save marks the session done, mirrors state, and retires disposable video."
            Write-Host "  .\dev.ps1 jetson passage-review refine --session SESSION_ID --media CLIP.mp4 --start SECONDS --end SECONDS [--inspection-fps 1|4|8]"
            Write-Host "      Cut/replay any interval; use 8 FPS for a closer look. Bounds can reach neighboring package clips."
            Write-Host "  .\dev.ps1 jetson passage-review prompt  Print the complete reviewer instructions"
            Write-Host "Save takes the printed start_at/end_at timestamps and tracks (T references); no slowdown arithmetic. Source frames or player seconds also work. Batch JSON may contain sessions."
            Write-Host "Older low-level actions remain available for recovery/debugging but are not the normal workflow."
            break
        }
        $reviewAction = ([string]$ForwardArgs[0]).ToLowerInvariant()
        if ($reviewAction -notin @("status", "pull", "next", "save", "prompt", "audit", "day", "batch", "refine", "label-batch", "release", "inspect", "label", "retract", "resolve-defer", "apply", "terminalize", "sync", "freeze")) {
            throw "passage-review supports status, pull or save (plus recovery actions)"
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
                Assert-JetsonReviewClockHealthy
                $owner = "remote-source-" + [guid]::NewGuid().ToString("N")
                $localPackage = Join-Path $repoRoot.Path "output\passage\video_reviews\$sessionId\package.json"
                $needsClaim = -not (Test-Path -LiteralPath $localPackage -PathType Leaf)
                if ($needsClaim) {
                    Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" @("init-review", "--session", "output/automatic_recordings/$sessionId", "--review-root", "output/passage/reviews", "--claim-owner", $owner) -OutputFile "/dev/null"
                }
                try {
                    & powershell -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath passage-video prepare --session $sessionId --full-source --selection-integrity candidate_blind_navigation
                    if ($LASTEXITCODE -ne 0) { throw "Could not pull source footage for $sessionId" }
                }
                catch {
                    if ($needsClaim) {
                        Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" @("release-claims", "--review-root", "output/passage/reviews", "--owner", $owner) -OutputFile "/dev/null"
                    }
                    throw
                }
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
            Assert-JetsonReviewClockHealthy
            $prepared = [System.Collections.Generic.List[object]]::new()
            $done = $false
            $queueRoot = Join-Path $repoRoot.Path "output\passage\video_reviews"
            $datePrefix = $dateValue.Replace("-", "")
            while ($watch -or $prepared.Count -lt $count) {
                $readyCount = @(Get-ChildItem -LiteralPath $queueRoot -Directory -ErrorAction SilentlyContinue |
                    Where-Object { $_.Name.StartsWith($datePrefix) -and (Test-Path -LiteralPath (Join-Path $_.FullName "package.json")) }).Count
                if ($watch -and $readyCount -ge $count) {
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
                    $package = Get-Content -LiteralPath (Join-Path $_.FullName "package.json") -Raw -Encoding UTF8 | ConvertFrom-Json
                    @{ session_id = $_.Name; clips = @($package.clips | ForEach-Object { @{ media = $_.path; duration_seconds = $_.duration_seconds } });
                       session_dir = $_.FullName; boundary_context_required = [bool]$package.review_contract.boundary_context_required;
                       neighbor_sessions = @($package.neighbor_sessions) }
                })
            [pscustomobject]@{
                date = $dateValue
                prepared_count = $prepared.Count
                done = $done
                sessions = @($prepared | ForEach-Object { $_.session_id })
                ready_root = "output/passage/video_reviews"
                ready = $ready
                review_instructions = (Invoke-LocalPassageVideoCache @("prompt") | Out-String).Trim()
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
            $benchmark = Join-Path $repoRoot.Path "pipeline\validation\ground_truth\passage_current_real_benchmark.json"
            $benchmarkSha = (Get-FileHash -LiteralPath $benchmark -Algorithm SHA256).Hash.ToLowerInvariant()
            $owner = "remote-agent-" + [guid]::NewGuid().ToString("N")
            $planArgs = [System.Collections.Generic.List[string]]::new()
            foreach ($value in @(
                "day", "--date", $dateValue,
                "--review-root", "output/passage/reviews",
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
            try {
                if ($sourceBytes -ge 0 -and $sourceBytes -le $rawLocalThresholdBytes -and $plan.next_action.timing_integrity -eq $true) {
                    $localSource = Sync-JetsonReviewSource -SessionId $sessionId
                    $localPackage = Join-Path $repoRoot.Path "output\passage\video_reviews\$sessionId"
                    Invoke-LocalPassageVideoCache @(
                        "prepare",
                        "--session", $localSource,
                        "--output-dir", $localPackage,
                        "--inspection-fps", [string]$inspectionFps,
                        "--selection-integrity", $selection
                    ) | Out-Null
                }
                else {
                    & powershell -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath `
                        passage-video prepare --session $sessionId --selection-integrity $selection --inspection-fps $inspectionFps *> $null
                    if ($LASTEXITCODE -ne 0) { throw "Could not prepare compact review video for $sessionId" }
                }
            }
            catch {
                try {
                    Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" @(
                        "release-claims",
                        "--review-root", "output/passage/reviews",
                        "--owner", $owner
                    ) -OutputFile "/dev/null"
                }
                catch {
                    Write-Warning "Could not release failed review lease for $sessionId"
                }
                try {
                    Invoke-LocalPassageVideoCache @(
                        "retire",
                        "--root", (Join-Path $repoRoot.Path "output\passage\video_reviews"),
                        "--session", $sessionId
                    ) | Out-Null
                }
                catch {}
                throw
            }
            $packagePath = Join-Path $repoRoot.Path "output\passage\video_reviews\$sessionId\package.json"
            if (-not (Test-Path -LiteralPath $packagePath -PathType Leaf)) {
                throw "Passage review package metadata is missing after prepare: $packagePath"
            }
            $package = Get-Content -LiteralPath $packagePath -Raw -Encoding UTF8 | ConvertFrom-Json
            $package | Add-Member -NotePropertyName neighbor_sessions -NotePropertyValue @($plan.next_action.neighbor_sessions) -Force
            [IO.File]::WriteAllText($packagePath, ($package | ConvertTo-Json -Depth 60), [Text.UTF8Encoding]::new($false))
            [pscustomobject]@{
                date = $dateValue
                done = $false
                session_id = $sessionId
                video = "output/passage/video_reviews/$sessionId/$($package.video.path)"
                session_dir = "output/passage/video_reviews/$sessionId"
                clips = @($package.clips | ForEach-Object { @{ media = $_.path; duration_seconds = $_.duration_seconds } })
                watch_all_clips = $true
                review_instructions = (Invoke-LocalPassageVideoCache @("prompt") | Out-String).Trim()
                observations = $package.observations
                label_timebase = $package.review_contract.label_timebase
                track_reference_count = @($package.track_fragments).Count
                boundary_context_required = [bool]$package.review_contract.boundary_context_required
                neighbor_sessions = @($plan.next_action.neighbor_sessions)
                duration_seconds = $package.timing.review_duration_seconds
                frame_count = ($package.clips | Measure-Object -Property frame_count -Sum).Sum
            } | ConvertTo-Json -Depth 4
            break
        }
        if ($reviewAction -eq "prompt") {
            Invoke-LocalPassageVideoCache @("prompt")
            break
        }
        if ($reviewAction -in @("refine", "inspect") -and $reviewArgs.Contains("--session")) {
            $sessionIndex = $reviewArgs.IndexOf("--session")
            if ($sessionIndex + 1 -ge $reviewArgs.Count) { throw "--session requires a session id." }
            $sessionId = $reviewArgs[$sessionIndex + 1]
            if ($sessionId -notmatch '^\d{8}_\d{6}_[0-9A-Fa-f]{8}$') { throw "Unsafe session id: $sessionId" }
            $reviewArgs.RemoveAt($sessionIndex + 1)
            $reviewArgs.RemoveAt($sessionIndex)
            $package = Join-Path $repoRoot.Path "output\passage\video_reviews\$sessionId\package.json"
            if ($reviewAction -eq "refine" -or (Test-Path -LiteralPath $package)) {
                Invoke-LocalPassageVideoCache (@($reviewAction, "--package", $package) + $reviewArgs.ToArray())
                break
            }
            [void]$reviewArgs.Add("--session")
            [void]$reviewArgs.Add($sessionId)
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
            $payload = $decisionJson | ConvertFrom-Json
            if ($sessionIndex -ge 0) {
                if ($sessionIndex + 1 -ge $reviewArgs.Count) { throw "--session requires a session id." }
                $sessionId = [string]$reviewArgs[$sessionIndex + 1]
                $rows = if ($payload -is [System.Array]) { @($payload) } else { @($payload.decisions) }
                $payload = @{ sessions = @(@{ session_id = $sessionId; decisions = $rows; media = $payload.media }) }
            }
            if (-not $payload.sessions) { throw 'Batch save expects {"sessions":[{"session_id":"...","decisions":[...]}]}.' }
            $timebaseIndex = $reviewArgs.IndexOf("--timebase")
            $timebase = if ($timebaseIndex -ge 0 -and $timebaseIndex + 1 -lt $reviewArgs.Count) { $reviewArgs[$timebaseIndex + 1] } else { "video" }
            if ($timebase -notin @("video", "session")) { throw "--timebase must be video or session." }
            $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($payload | ConvertTo-Json -Depth 40 -Compress)))
            $mapArgs = @("map-decisions", "--root", (Join-Path $repoRoot.Path "output\passage\video_reviews"), "--decisions-base64", $encoded)
            if ($timebase -eq "session") { $mapArgs += "--source-time" }
            $normalized = Invoke-LocalPassageVideoCache $mapArgs | Out-String
            $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($normalized))
            $staged = Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" @("save-sessions", "--payload-base64", $encoded) -CaptureOutput | Out-String | ConvertFrom-Json
            . $PSScriptRoot\jetson_env.ps1
            Assert-JetsonClientTools -NeedsScp
            if ([string]$staged.archive -notmatch '^/tmp/smartcampus-review-[A-Za-z0-9_]+\.tar\.gz$') { throw "Unexpected review archive path." }
            $transferRoot = Join-Path $repoRoot.Path "output\passage\transfers"
            New-Item -ItemType Directory -Force -Path $transferRoot | Out-Null
            $archive = Join-Path $transferRoot ([IO.Path]::GetFileName([string]$staged.archive))
            try {
                Invoke-JetsonNative "scp" @("-i", $JetsonDefaults.KeyPath, "-o", "ConnectTimeout=7", "-o", "StrictHostKeyChecking=accept-new", "$($JetsonDefaults.User)@$($JetsonDefaults.HostName):$($staged.archive)", $archive) "Could not retrieve saved review batch"
                $mutex = [Threading.Mutex]::new($false, "Global\SmartCampusPassageBenchmarkManifest")
                $locked = $false
                try {
                    $locked = $mutex.WaitOne([TimeSpan]::FromSeconds(60))
                    if (-not $locked) { throw "Timed out waiting for Passage benchmark manifest lock." }
                    $wired = Invoke-LocalPassageReviewTool @("wire-bundle", "--archive", $archive, "--mirror-root", (Join-Path $repoRoot.Path "output\passage\jetson_reviews"), "--benchmark-manifest", (Join-Path $repoRoot.Path "pipeline\validation\ground_truth\passage_current_real_benchmark.json")) | Out-String | ConvertFrom-Json
                }
                finally {
                    if ($locked) { $mutex.ReleaseMutex() }
                    $mutex.Dispose()
                }
                $finishPayload = @{ sessions = @($wired.sessions); archive = $staged.archive } | ConvertTo-Json -Depth 10 -Compress
                $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($finishPayload))
                $finished = Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" @("finish-sessions", "--payload-base64", $encoded) -CaptureOutput | Out-String | ConvertFrom-Json
                foreach ($row in $finished.sessions) {
                    $statePath = Join-Path $repoRoot.Path "output\passage\jetson_reviews\$($row.session_id)\review.json"
                    [IO.File]::WriteAllText($statePath, ($row.state | ConvertTo-Json -Depth 60), [Text.UTF8Encoding]::new($false))
                    Invoke-LocalPassageVideoCache @("retire", "--root", (Join-Path $repoRoot.Path "output\passage\video_reviews"), "--session", $row.session_id) | Out-Null
                }
                @{ saved = $true; complete = $true; sessions = @($wired.sessions) } | ConvertTo-Json -Depth 10
            }
            finally {
                if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
            }
            break
        }
        if ($reviewAction -eq "audit") {
            if (
                $reviewArgs.Contains("--review-root") -or
                $reviewArgs.Contains("--benchmark-manifest") -or
                $reviewArgs.Contains("--benchmark-sha256")
            ) {
                throw "Remote audit owns --review-root and canonical benchmark selection."
            }
            $dateIndex = $reviewArgs.IndexOf("--date")
            if ($dateIndex -lt 0 -or $dateIndex + 1 -ge $reviewArgs.Count -or $reviewArgs.Count -ne 2) {
                throw "Remote audit requires exactly --date YYYY-MM-DD."
            }
            $dateValue = [string]$reviewArgs[$dateIndex + 1]
            if ($dateValue -notmatch '^\d{4}-\d{2}-\d{2}$') {
                throw "Remote audit --date must use YYYY-MM-DD."
            }
            $benchmark = Join-Path $repoRoot.Path "pipeline\validation\ground_truth\passage_current_real_benchmark.json"
            if (-not (Test-Path -LiteralPath $benchmark -PathType Leaf)) {
                throw "Canonical Passage benchmark manifest is missing: $benchmark"
            }
            $benchmarkSha = (Get-FileHash -LiteralPath $benchmark -Algorithm SHA256).Hash.ToLowerInvariant()
            [void]$reviewArgs.Add("--review-root")
            [void]$reviewArgs.Add("output/passage/reviews")
            [void]$reviewArgs.Add("--benchmark-sha256")
            [void]$reviewArgs.Add($benchmarkSha)
            Invoke-CurrentPassageReviewPlanner `
                -BenchmarkManifest $benchmark `
                -Arguments (@("audit-reviews") + $reviewArgs.ToArray())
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
            $benchmark = Join-Path $repoRoot.Path "pipeline\validation\ground_truth\passage_current_real_benchmark.json"
            if (-not (Test-Path -LiteralPath $benchmark -PathType Leaf)) {
                throw "Canonical Passage benchmark manifest is missing: $benchmark"
            }
            $benchmarkSha = (Get-FileHash -LiteralPath $benchmark -Algorithm SHA256).Hash.ToLowerInvariant()
            [void]$reviewArgs.Add("--review-root")
            [void]$reviewArgs.Add("output/passage/reviews")
            [void]$reviewArgs.Add("--benchmark-sha256")
            [void]$reviewArgs.Add($benchmarkSha)
            if (-not $peekOnly) {
                [void]$reviewArgs.Add("--claim-next")
                [void]$reviewArgs.Add("--claim-owner")
                [void]$reviewArgs.Add(("remote-agent-" + [guid]::NewGuid().ToString("N")))
                [void]$reviewArgs.Add("--claim-ttl-seconds")
                [void]$reviewArgs.Add("1200")
            }
            Invoke-CurrentPassageReviewPlanner `
                -BenchmarkManifest $benchmark `
                -Arguments (@("day") + $reviewArgs.ToArray())
            break
        }

        if ($reviewAction -eq "batch") {
            $dateIndex = $reviewArgs.IndexOf("--date")
            if ($dateIndex -lt 0 -or $dateIndex + 1 -ge $reviewArgs.Count) {
                throw "Remote batch requires --date YYYY-MM-DD."
            }
            if (
                $reviewArgs.Contains("--review-root") -or
                $reviewArgs.Contains("--batch-root") -or
                $reviewArgs.Contains("--batch-id") -or
                $reviewArgs.Contains("--claim-owner") -or
                $reviewArgs.Contains("--benchmark-manifest") -or
                $reviewArgs.Contains("--benchmark-sha256")
            ) {
                throw "Remote batch owns review, batch, claim, and canonical benchmark paths."
            }
            $dateValue = [string]$reviewArgs[$dateIndex + 1]
            if ($dateValue -notmatch '^\d{4}-\d{2}-\d{2}$') {
                throw "Remote batch --date must use YYYY-MM-DD."
            }
            $benchmark = Join-Path $repoRoot.Path "pipeline\validation\ground_truth\passage_current_real_benchmark.json"
            if (-not (Test-Path -LiteralPath $benchmark -PathType Leaf)) {
                throw "Canonical Passage benchmark manifest is missing: $benchmark"
            }
            $benchmarkSha = (Get-FileHash -LiteralPath $benchmark -Algorithm SHA256).Hash.ToLowerInvariant()
            $batchId = $dateValue.Replace("-", "") + "-" + [guid]::NewGuid().ToString("N").Substring(0, 10)
            $owner = "remote-batch-$batchId"
            [void]$reviewArgs.Add("--review-root")
            [void]$reviewArgs.Add("output/passage/reviews")
            [void]$reviewArgs.Add("--batch-root")
            [void]$reviewArgs.Add("output/passage/review_batches")
            [void]$reviewArgs.Add("--batch-id")
            [void]$reviewArgs.Add($batchId)
            [void]$reviewArgs.Add("--claim-owner")
            [void]$reviewArgs.Add($owner)
            [void]$reviewArgs.Add("--claim-ttl-seconds")
            [void]$reviewArgs.Add("1200")
            [void]$reviewArgs.Add("--benchmark-sha256")
            [void]$reviewArgs.Add($benchmarkSha)
            Invoke-CurrentPassageReviewPlanner `
                -BenchmarkManifest $benchmark `
                -Arguments (@("batch") + $reviewArgs.ToArray())
            Sync-JetsonReviewBatch -RemoteRelative "output/passage/review_batches/$batchId" -BatchId $batchId
            break
        }

        if ($reviewAction -eq "refine") {
            $batchIndex = $reviewArgs.IndexOf("--batch")
            if ($batchIndex -lt 0 -or $batchIndex + 1 -ge $reviewArgs.Count) {
                throw "Remote refine requires --batch <batch-id>."
            }
            if (
                $reviewArgs.Contains("--source-batch") -or
                $reviewArgs.Contains("--output-batch-id") -or
                $reviewArgs.Contains("--batch-root") -or
                $reviewArgs.Contains("--claim-ttl-seconds")
            ) {
                throw "Remote refine owns source/output batch paths and claim TTL."
            }
            $sourceBatch = [string]$reviewArgs[$batchIndex + 1]
            if ($sourceBatch -notmatch '^[A-Za-z0-9_.-]+$') {
                throw "Unsafe source review batch id: $sourceBatch"
            }
            $reviewArgs.RemoveAt($batchIndex + 1)
            $reviewArgs.RemoveAt($batchIndex)

            $sessionsIndex = $reviewArgs.IndexOf("--sessions")
            if ($sessionsIndex -ge 0) {
                $rawSessionTokens = [System.Collections.Generic.List[string]]::new()
                $cursor = $sessionsIndex + 1
                while ($cursor -lt $reviewArgs.Count -and -not ([string]$reviewArgs[$cursor]).StartsWith("--")) {
                    [void]$rawSessionTokens.Add([string]$reviewArgs[$cursor])
                    $reviewArgs.RemoveAt($cursor)
                }
                if ($rawSessionTokens.Count -eq 0) {
                    throw "Remote refine --sessions requires one or more session ids."
                }
                $normalizedSessions = @(
                    (($rawSessionTokens.ToArray() -join " ") -split '[,;\s]+') |
                        Where-Object { $_ -and $_.Trim() } |
                        ForEach-Object { $_.Trim() }
                )
                foreach ($sessionId in $normalizedSessions) {
                    if ($sessionId -notmatch '^[A-Za-z0-9_.-]+$') {
                        throw "Unsafe session id in remote refine: $sessionId"
                    }
                }
                $reviewArgs.Insert($sessionsIndex + 1, ($normalizedSessions -join ","))
            }
            $refineId = $sourceBatch + "-r" + [guid]::NewGuid().ToString("N").Substring(0, 8)
            [void]$reviewArgs.Add("--source-batch")
            [void]$reviewArgs.Add("output/passage/review_batches/$sourceBatch/batch.json")
            [void]$reviewArgs.Add("--output-batch-id")
            [void]$reviewArgs.Add($refineId)
            [void]$reviewArgs.Add("--batch-root")
            [void]$reviewArgs.Add("output/passage/review_batches")
            [void]$reviewArgs.Add("--claim-ttl-seconds")
            [void]$reviewArgs.Add("1200")
            Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" (@("refine") + $reviewArgs.ToArray())
            Sync-JetsonReviewBatch -RemoteRelative "output/passage/review_batches/$refineId" -BatchId $refineId
            break
        }

        if ($reviewAction -eq "label-batch") {
            $batchIndex = $reviewArgs.IndexOf("--batch")
            $decisionsIndex = $reviewArgs.IndexOf("--decisions")
            if (
                $batchIndex -lt 0 -or $batchIndex + 1 -ge $reviewArgs.Count -or
                $decisionsIndex -lt 0 -or $decisionsIndex + 1 -ge $reviewArgs.Count -or
                $reviewArgs.Count -ne 4
            ) {
                throw "Remote label-batch requires exactly --batch <batch-id> --decisions <local-json-file>."
            }
            $batchId = [string]$reviewArgs[$batchIndex + 1]
            if ($batchId -notmatch '^[A-Za-z0-9_.-]+$') {
                throw "Unsafe review batch id: $batchId"
            }
            $decisionsPath = Resolve-Path -LiteralPath ([string]$reviewArgs[$decisionsIndex + 1]) -ErrorAction Stop
            if (-not (Test-Path -LiteralPath $decisionsPath -PathType Leaf)) {
                throw "Batch decisions file is missing: $decisionsPath"
            }
            $decisionJson = Get-Content -LiteralPath $decisionsPath -Raw -Encoding UTF8
            $null = $decisionJson | ConvertFrom-Json
            $decisionBase64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($decisionJson))
            $receiptId = $batchId + "-l" + [guid]::NewGuid().ToString("N").Substring(0, 8)
            Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" @(
                "label-batch",
                "--source-batch", "output/passage/review_batches/$batchId/batch.json",
                "--decisions-base64", $decisionBase64,
                "--output-batch-id", $receiptId,
                "--batch-root", "output/passage/review_batches"
            )
            Sync-JetsonReviewBatch -RemoteRelative "output/passage/review_batches/$receiptId" -BatchId $receiptId
            break
        }

        if ($reviewAction -eq "release") {
            $batchIndex = $reviewArgs.IndexOf("--batch")
            if ($batchIndex -lt 0 -or $batchIndex + 1 -ge $reviewArgs.Count -or $reviewArgs.Count -ne 2) {
                throw "Remote release requires exactly --batch <batch-id>."
            }
            $batchId = [string]$reviewArgs[$batchIndex + 1]
            if ($batchId -notmatch '^[A-Za-z0-9_.-]+$') {
                throw "Unsafe review batch id: $batchId"
            }
            Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" @(
                "release-claims",
                "--review-root", "output/passage/reviews",
                "--owner", "remote-batch-$batchId"
            )
            break
        }

        if ($reviewAction -eq "terminalize") {
            if ($reviewArgs.Contains("--review-root")) {
                throw "Remote terminalize owns --review-root."
            }
            $reasonIndex = $reviewArgs.IndexOf("--reason")
            $resolutionIndex = $reviewArgs.IndexOf("--resolution-reason")
            if (
                $reasonIndex -lt 0 -or $reasonIndex + 1 -ge $reviewArgs.Count -or
                $resolutionIndex -lt 0 -or $resolutionIndex + 1 -ge $reviewArgs.Count
            ) {
                throw "Remote terminalize requires --reason REASON --resolution-reason TEXT."
            }
            $reasonValue = [string]$reviewArgs[$reasonIndex + 1]
            $sessionPrefix = ""
            $prefixIndex = $reviewArgs.IndexOf("--session-prefix")
            if ($prefixIndex -ge 0) {
                if ($prefixIndex + 1 -ge $reviewArgs.Count) {
                    throw "Remote terminalize --session-prefix requires a value."
                }
                $sessionPrefix = [string]$reviewArgs[$prefixIndex + 1]
                if ($sessionPrefix -and $sessionPrefix -notmatch '^[A-Za-z0-9_.-]+$') {
                    throw "Unsafe terminalize session prefix: $sessionPrefix"
                }
            }
            $dryRun = $reviewArgs.Contains("--dry-run")
            $sessionsToSync = @()
            if (-not $dryRun) {
                $localMirrorRoot = Join-Path $repoRoot.Path "output\passage\jetson_reviews"
                if (Test-Path -LiteralPath $localMirrorRoot -PathType Container) {
                    $sessionsToSync = @(
                        Get-ChildItem -LiteralPath $localMirrorRoot -Directory |
                            Where-Object { -not $sessionPrefix -or $_.Name.StartsWith($sessionPrefix, [System.StringComparison]::Ordinal) } |
                            Where-Object {
                                $reviewPath = Join-Path $_.FullName "review.json"
                                if (-not (Test-Path -LiteralPath $reviewPath -PathType Leaf)) { return $false }
                                try {
                                    $review = Get-Content -LiteralPath $reviewPath -Raw -Encoding UTF8 | ConvertFrom-Json
                                    return @($review.deferred_intervals | Where-Object {
                                        $_.status -eq "deferred" -and $_.reason -eq $reasonValue
                                    }).Count -gt 0
                                }
                                catch {
                                    return $false
                                }
                            } |
                            Select-Object -ExpandProperty Name
                    )
                }
            }
            [void]$reviewArgs.Add("--review-root")
            [void]$reviewArgs.Add("output/passage/reviews")
            Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" (@("resolve-deferred-by-reason") + $reviewArgs.ToArray())
            if (-not $dryRun) {
                foreach ($sessionId in @($sessionsToSync | Sort-Object -Unique)) {
                    Sync-JetsonReviewState -SessionId $sessionId
                }
            }
            break
        }

        $sessionIndex = $reviewArgs.IndexOf("--session")
        if ($sessionIndex -lt 0 -or $sessionIndex + 1 -ge $reviewArgs.Count) {
            throw "Remote $reviewAction requires --session <recording-session-id>."
        }
        $sessionValue = ([string]$reviewArgs[$sessionIndex + 1]).Replace("\", "/").TrimEnd("/")
        if (-not $sessionValue -or $sessionValue.Contains("..") -or [System.IO.Path]::IsPathRooted($sessionValue)) {
            throw "Remote review session must be a recording id or repo-relative output/automatic_recordings path."
        }
        $remoteSession = if ($sessionValue.Contains("/")) { $sessionValue } else { "output/automatic_recordings/$sessionValue" }
        if (-not $remoteSession.StartsWith("output/automatic_recordings/", [System.StringComparison]::Ordinal)) {
            throw "Remote review sessions must live under output/automatic_recordings."
        }
        $sessionId = ($remoteSession -split "/")[-1]
        if ($sessionId -notmatch '^[A-Za-z0-9_.-]+$') {
            throw "Unsafe recording session id: $sessionId"
        }
        $remoteReviewDir = "output/passage/reviews/$sessionId"

        if ($reviewAction -eq "sync") {
            if ($reviewArgs.Count -ne 2) {
                throw "Remote sync accepts only --session <recording-session-id>."
            }
            Sync-JetsonReviewMirror -RemoteRelative $remoteReviewDir -SessionId $sessionId
            break
        }

        if ($reviewAction -eq "apply") {
            $decisionsIndex = $reviewArgs.IndexOf("--decisions")
            if ($decisionsIndex -lt 0 -or $decisionsIndex + 1 -ge $reviewArgs.Count) {
                throw "Remote apply requires --decisions <local-json-file>."
            }
            $decisionsPath = Resolve-Path -LiteralPath ([string]$reviewArgs[$decisionsIndex + 1]) -ErrorAction Stop
            if (-not (Test-Path -LiteralPath $decisionsPath -PathType Leaf)) {
                throw "Review decisions file is missing: $decisionsPath"
            }
            $keepClaim = $reviewArgs.Remove("--keep-claim")
            $decisionJson = Get-Content -LiteralPath $decisionsPath -Raw -Encoding UTF8
            $null = $decisionJson | ConvertFrom-Json
            $decisionBase64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($decisionJson))
            $remoteArgs = @(
                "apply-review",
                "--review", "$remoteReviewDir/review.json",
                "--decisions-base64", $decisionBase64
            )
            if (-not $keepClaim) {
                $remoteArgs += "--release-claim"
            }
            Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" $remoteArgs
            Sync-JetsonReviewState -SessionId $sessionId
            break
        }

        if ($reviewAction -eq "inspect") {
            if ($reviewArgs.Contains("--output-dir")) {
                throw "Remote inspect owns --output-dir so all agents share one resumable Jetson review state."
            }
            $reviewArgs[$sessionIndex + 1] = $remoteSession
            [void]$reviewArgs.Add("--output-dir")
            [void]$reviewArgs.Add($remoteReviewDir)
            $remoteTransportDir = "output/passage/review_transports/$sessionId-$PID-$([guid]::NewGuid().ToString('N'))"
            [void]$reviewArgs.Add("--transport-dir")
            [void]$reviewArgs.Add($remoteTransportDir)
            try {
                Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" (@("inspect") + $reviewArgs.ToArray())
                Sync-JetsonReviewMirror -RemoteRelative $remoteTransportDir -SessionId $sessionId -Merge
            }
            finally {
                Invoke-HelperDirect "jetson_exec.ps1" @{
                    Command = "rm -rf $(Quote-BashArgument $remoteTransportDir)"
                }
            }
            break
        }

        if ($reviewAction -eq "freeze") {
            if ($reviewArgs.Count -ne 2) {
                throw "Remote freeze accepts only --session <recording-session-id>."
            }
            $remoteTruth = "$remoteReviewDir/frozen_truth.json"
            Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" @(
                "promote-passage",
                "--review", "$remoteReviewDir/review.json",
                "--output", $remoteTruth,
                "--require-provenance"
            )
            Sync-JetsonReviewMirror -RemoteRelative $remoteReviewDir -SessionId $sessionId
            try {
                $retired = (Invoke-LocalPassageVideoCache @(
                    "retire",
                    "--root", (Join-Path $repoRoot.Path "output\passage\video_reviews"),
                    "--session", $sessionId
                ) | Out-String | ConvertFrom-Json)
                if ($retired.removed) {
                    Write-Host ("Local disposable video cache retired: {0:N2} MiB" -f ($retired.removed_bytes / 1MB))
                }
            }
            catch {
                Write-Warning "Frozen truth is durable, but local disposable video cleanup failed: $($_.Exception.Message)"
            }
            Write-Host "Frozen truth mirror: output/passage/jetson_reviews/$sessionId/frozen_truth.json"
            break
        }

        if ($reviewArgs.Contains("--review")) {
            throw "Use --session with remote label; the wrapper owns the Jetson review path."
        }
        $keepClaim = $reviewArgs.Remove("--keep-claim")
        $reviewArgs.RemoveAt($sessionIndex + 1)
        $reviewArgs.RemoveAt($sessionIndex)
        [void]$reviewArgs.Add("--review")
        [void]$reviewArgs.Add("$remoteReviewDir/review.json")
        if (-not $keepClaim) {
            [void]$reviewArgs.Add("--release-claim")
        }
        $reviewCommand = if ($reviewAction -eq "retract") {
            "retract"
        } elseif ($reviewAction -eq "resolve-defer") {
            "resolve-defer"
        } else {
            "label"
        }
        Invoke-CurrentRemotePython "pipeline/validation/video_agent_harness.py" (@($reviewCommand) + $reviewArgs.ToArray())
        Sync-JetsonReviewState -SessionId $sessionId
    }
    "engine-deploy" {
        if (-not $ForwardArgs -or $ForwardArgs.Count -eq 0) {
            throw "Usage: .\dev.ps1 jetson engine-deploy config.json pipeline/src/smartcampus/runtime/engine.py [other engine-owned paths]"
        }
        $allowedEngineFiles = @(
            "config.json",
            "pipeline/src/smartcampus/config.py",
            "pipeline/src/smartcampus/continuity.py",
            "pipeline/src/smartcampus/passage/scene_crossing.py",
            "pipeline/src/smartcampus/passage/scene_crossing_p043_dense_crowd_mixed_cadence.pt",
              "pipeline/src/smartcampus/passage/features.py",
            "pipeline/src/smartcampus/pipeline_contract.py",
            "pipeline/src/smartcampus/types.py",
            "pipeline/src/smartcampus/runtime/attendance.py",
            "pipeline/src/smartcampus/runtime/doorway.py",
            "pipeline/src/smartcampus/runtime/engine.py",
            "pipeline/src/smartcampus/runtime/inference_batch.py",
            "pipeline/src/smartcampus/runtime/preview_publish.py",
            "pipeline/src/smartcampus/runtime/passage_publish.py",
            "pipeline/src/smartcampus/runtime/run.py",
            "pipeline/src/smartcampus/runtime/recording_publish.py",
            "pipeline/src/smartcampus/runtime/recognition.py",
            "pipeline/src/smartcampus/runtime/scheduler.py",
            "pipeline/src/smartcampus/runtime/appearance_identity.py",
            "pipeline/src/smartcampus/cameras/adaptive_exposure.py",
            "pipeline/src/smartcampus/person/topdown_pose.py",
            "pipeline/src/smartcampus/person/ultralytics_tracker.py",
            "pipeline/src/smartcampus/person/ultralytics_batched.py",
            "pipeline/src/smartcampus/person/yolo_pose_frame.py",
            "pipeline/src/smartcampus/tensorrt_graph.py",
            "pipeline/src/smartcampus/runtime/backends.py",
            "pipeline/src/smartcampus/face/adaface_embedder.py",
            "jetson/services/check_production_runtime.py"
        )
        $requested = @(
            $ForwardArgs |
                ForEach-Object { ([string]$_).Replace("\", "/").TrimStart("./") } |
                Where-Object { $_ } |
                Select-Object -Unique
        )
        $unexpected = @($requested | Where-Object { $_ -notin $allowedEngineFiles })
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
schedule="$HOME/.local/state/smartcampus/recorder/validation_audit_schedule.json"

echo '[2/4] Checking source and recorder boundary'
__SOURCE_HASH_CHECKS__
__COMPILE_COMMAND__
.venv/bin/python - <<'PY'
from smartcampus.runtime.recorder_status import read_recorder_status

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
if [ ! -f "$schedule" ]; then
  echo "Missing persisted audit schedule: $schedule" >&2
  exit 41
fi
schedule_sha_before=$(sha256sum "$schedule" | awk '{print $1}')

echo '[3/4] Restarting only smartcampus-engine.service'
systemctl --user restart smartcampus-engine.service
python jetson/services/check_production_runtime.py --engine-only --wait-seconds 120 --summary

echo '[4/4] Verifying engine feature ownership and recorder isolation'
.venv/bin/python - <<'PY'
from smartcampus.config import load_production_config
from smartcampus.runtime.preview_ipc import read_status

status = read_status(max_age_seconds=5.0)
if not status:
    raise SystemExit('Engine status is unavailable or stale after restart')
config = load_production_config('config.json')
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
schedule_sha_after=$(sha256sum "$schedule" | awk '{print $1}')
if [ "$recorder_pid_after" != "$recorder_pid_before" ] || [ "$recorder_restarts_after" != "$recorder_restarts_before" ]; then
  echo "Recorder changed during engine-only deploy: pid $recorder_pid_before -> $recorder_pid_after; restarts $recorder_restarts_before -> $recorder_restarts_after" >&2
  exit 42
fi
if [ "$schedule_sha_after" != "$schedule_sha_before" ]; then
  echo 'Persisted validation-audit schedule changed across engine restart' >&2
  exit 43
fi
echo "recorder_pid=$recorder_pid_after recorder_restarts=$recorder_restarts_after schedule_sha256=$schedule_sha_after"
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
            throw "Usage: .\dev.ps1 jetson recorder-deploy pipeline/src/smartcampus/runtime/automatic_recording.py [other recorder runtime .py paths]"
        }
        $allowedRecorderFiles = @(
            "pipeline/src/smartcampus/runtime/automatic_recording.py",
            "pipeline/src/smartcampus/runtime/recording_sessions.py",
            "pipeline/src/smartcampus/runtime/recording_ipc.py",
            "pipeline/src/smartcampus/runtime/recording_timing.py",
            "pipeline/src/smartcampus/runtime/recorder_status.py"
        )
        $requested = @(
            $ForwardArgs |
                ForEach-Object { ([string]$_).Replace("\", "/").TrimStart("./") } |
                Where-Object { $_ } |
                Select-Object -Unique
        )
        $unexpected = @($requested | Where-Object { $_ -notin $allowedRecorderFiles })
        if ($unexpected.Count) {
            throw "Recorder deploy accepts only recorder-owned runtime files. Refusing: $($unexpected -join ', ')"
        }

        Write-Host "[1/3] Selectively syncing recorder-owned source"
        Invoke-TimedStep "Recorder source sync" {
            Invoke-HelperDirect "jetson_sync.ps1" @{ Only = $requested }
        }

        $quotedCompilePaths = @($requested | ForEach-Object { Quote-BashArgument $_ }) -join " "
        $remoteDeploy = @'
set -euo pipefail
schedule="$HOME/.local/state/smartcampus/recorder/validation_audit_schedule.json"
echo '[2/3] Checking recorder source and preserving runtime invariants'
.venv/bin/python -m py_compile __COMPILE_PATHS__
engine_pid_before=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_before=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
recorder_restarts_before=$(systemctl --user show smartcampus-recorder.service -p NRestarts --value)
if [ ! -f "$schedule" ]; then
  echo "Missing persisted audit schedule: $schedule" >&2
  exit 31
fi
schedule_sha_before=$(sha256sum "$schedule" | awk '{print $1}')
schedule_json_before=$(cat "$schedule")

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
schedule_sha_after=$(sha256sum "$schedule" | awk '{print $1}')
schedule_json_after=$(cat "$schedule")
if [ "$engine_pid_after" != "$engine_pid_before" ] || [ "$engine_restarts_after" != "$engine_restarts_before" ]; then
  echo "Engine changed during recorder-only deploy: pid $engine_pid_before -> $engine_pid_after; restarts $engine_restarts_before -> $engine_restarts_after" >&2
  exit 32
fi
if [ "$schedule_sha_after" != "$schedule_sha_before" ]; then
  echo 'Persisted validation-audit schedule changed across recorder restart' >&2
  echo "before=$schedule_json_before" >&2
  echo "after=$schedule_json_after" >&2
  exit 33
fi
echo "engine_pid=$engine_pid_after engine_restarts=$engine_restarts_after recorder_pid=$recorder_pid_after recorder_restarts=$recorder_restarts_before->$recorder_restarts_after schedule_sha256=$schedule_sha_after"
'@
        $remoteDeploy = $remoteDeploy.Replace("__COMPILE_PATHS__", $quotedCompilePaths)
        Invoke-TimedStep "Recorder restart" {
            Invoke-HelperDirect "jetson_exec.ps1" @{ Command = $remoteDeploy }
        }
        Write-Host "Recorder-only deploy passed."
    }
    "recorder-audit-from-policy" {
        if ($ForwardArgs.Count -ne 1) {
            throw "Usage: .\dev.ps1 jetson recorder-audit-from-policy <policy.json>"
        }
        $rawPolicyPath = [string]$ForwardArgs[0]
        $policyPath = if ([System.IO.Path]::IsPathRooted($rawPolicyPath)) {
            [System.IO.Path]::GetFullPath($rawPolicyPath)
        }
        else {
            [System.IO.Path]::GetFullPath((Join-Path $repoRoot $rawPolicyPath))
        }
        if (-not (Test-Path -LiteralPath $policyPath -PathType Leaf)) {
            throw "Frozen recorder policy does not exist: $policyPath"
        }
        $policy = Get-Content -LiteralPath $policyPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $schedule = $policy.collection_schedule
        $capture = $policy.capture_contract
        $collector = $policy.collector_contract
        $duration = [double]$capture.expected_duration_seconds
        $interval = [double]$schedule.audit_interval_seconds
        $jitter = [double]$schedule.audit_jitter_seconds
        $minimumRecoveryGap = if ($null -eq $schedule.minimum_recovery_gap_seconds) {
            0.0
        }
        else {
            [double]$schedule.minimum_recovery_gap_seconds
        }
        $requireUsable = [bool]$schedule.require_passage_input_usable
        $savedSize = @($capture.saved_video_size)
        if ($savedSize.Count -ne 2) {
            throw "Frozen recorder policy must bind capture_contract.saved_video_size=[width,height]."
        }
        $outputWidth = [int]$savedSize[0]
        $outputHeight = [int]$savedSize[1]
        $localUtcOffsetMinutes = if ($null -eq $schedule.local_utc_offset_minutes) {
            0
        }
        else {
            [int]$schedule.local_utc_offset_minutes
        }
        $isoWeekdays = @($schedule.iso_weekdays | ForEach-Object { [int]$_ })
        $localTimeWindows = @($schedule.local_time_windows | ForEach-Object { [string]$_ })
        $collectorSha = ([string]$collector.implementation_sha256).ToLowerInvariant()
        if (
            $duration -le 0 -or $interval -le $duration -or $jitter -lt 0 -or
            $minimumRecoveryGap -lt 0 -or ($interval - $duration) -lt $minimumRecoveryGap -or
            -not $requireUsable -or $outputWidth -le 0 -or $outputHeight -le 0 -or
            $collectorSha -notmatch '^[0-9a-f]{64}$'
        ) {
            throw "Frozen recorder policy has an invalid audit schedule or collector binding."
        }
        if ($localUtcOffsetMinutes -lt -720 -or $localUtcOffsetMinutes -gt 840) {
            throw "Frozen recorder policy has an invalid local UTC offset."
        }
        if (@($isoWeekdays | Where-Object { $_ -lt 1 -or $_ -gt 7 }).Count) {
            throw "Frozen recorder policy has an invalid ISO weekday."
        }
        foreach ($window in $localTimeWindows) {
            if ($window -notmatch '^\d{2}:\d{2}-\d{2}:\d{2}$') {
                throw "Frozen recorder policy has an invalid local-time window: $window"
            }
        }

        $remotePolicy = @'
set -euo pipefail
env_file="$HOME/.config/smartcampus/recorder.env"
schedule="$HOME/.local/state/smartcampus/recorder/validation_audit_schedule.json"
status="$HOME/.local/state/smartcampus/recorder/status.json"
duration=__DURATION__
interval=__INTERVAL__
jitter=__JITTER__
output_width=__OUTPUT_WIDTH__
output_height=__OUTPUT_HEIGHT__
local_utc_offset_minutes=__LOCAL_UTC_OFFSET_MINUTES__
audit_weekdays='__AUDIT_WEEKDAYS__'
audit_local_windows='__AUDIT_LOCAL_WINDOWS__'
expected_collector_sha=__COLLECTOR_SHA__
collector_source="pipeline/src/smartcampus/runtime/automatic_recording.py"
backup_env=$(mktemp)
backup_schedule=$(mktemp)
success=0
cleanup() {
  rc=$?
  if [ "$success" -ne 1 ]; then
    echo 'Frozen audit-policy activation failed; restoring paused recorder policy' >&2
    cp "$backup_env" "$env_file" || true
    cp "$backup_schedule" "$schedule" || true
    systemctl --user restart smartcampus-recorder.service || true
  fi
  rm -f "$backup_env" "$backup_schedule"
  exit "$rc"
}
if [ ! -f "$env_file" ] || [ ! -f "$schedule" ] || [ ! -f "$status" ]; then
  echo 'Recorder policy state is incomplete' >&2
  exit 61
fi
cp "$env_file" "$backup_env"
cp "$schedule" "$backup_schedule"
trap cleanup EXIT

python - "$status" "$expected_collector_sha" <<'PY'
import json, sys
row=json.load(open(sys.argv[1], encoding='utf-8'))
if bool(row.get('validation_audit_active')):
    raise SystemExit('validation audit is active before policy activation')
if float(row.get('validation_audit_interval_seconds', -1)) != 0.0:
    raise SystemExit('validation audits are not durably paused before policy activation')
if str(row.get('implementation_sha256') or '') != sys.argv[2]:
    raise SystemExit('live recorder implementation SHA does not match frozen policy')
if not bool(row.get('validation_audit_schedule_persisted')):
    raise SystemExit('validation audit schedule is not persisted before activation')
PY
source_sha=$(sha256sum "$collector_source" | awk '{print $1}')
if [ "$source_sha" != "$expected_collector_sha" ]; then
  echo "On-disk recorder source SHA $source_sha != frozen collector SHA $expected_collector_sha" >&2
  exit 65
fi

engine_pid_before=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_before=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
recorder_pid_before=$(systemctl --user show smartcampus-recorder.service -p MainPID --value)
counters_before=$(python - "$schedule" <<'PY'
import json, sys
r=json.load(open(sys.argv[1], encoding='utf-8'))
keys=('boot_id','missed_count','reset_count','opportunity_count','input_usable_count','input_unavailable_count','input_unknown_count','operational_missed_count')
print('|'.join(str(r.get(k,'')) for k in keys))
PY
)

python - "$env_file" "$duration" "$interval" "$jitter" "$output_width" "$output_height" "$local_utc_offset_minutes" "$audit_weekdays" "$audit_local_windows" <<'PY'
from pathlib import Path
import sys
path=Path(sys.argv[1])
values={
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_DURATION_SECONDS': sys.argv[2],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_INTERVAL_SECONDS': sys.argv[3],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_JITTER_SECONDS': sys.argv[4],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_REQUIRE_PASSAGE_INPUT_USABLE': '1',
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_OUTPUT_WIDTH': sys.argv[5],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_OUTPUT_HEIGHT': sys.argv[6],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_LOCAL_UTC_OFFSET_MINUTES': sys.argv[7],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_WEEKDAYS': sys.argv[8],
 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_LOCAL_WINDOWS': sys.argv[9],
}
lines=path.read_text(encoding='utf-8').splitlines()
out=[]
seen=set()
for line in lines:
    key=line.split('=',1)[0] if '=' in line else ''
    if key in values:
        if key not in seen:
            out.append(f'{key}={values[key]}')
            seen.add(key)
    else:
        out.append(line)
for key,value in values.items():
    if key not in seen:
        out.append(f'{key}={value}')
path.write_text('\n'.join(out)+'\n', encoding='utf-8')
PY

systemctl --user restart smartcampus-recorder.service
recorder_pid_after=''
ready=false
for _ in $(seq 1 45); do
  recorder_pid_after=$(systemctl --user show smartcampus-recorder.service -p MainPID --value)
  if [ -n "$recorder_pid_after" ] && [ "$recorder_pid_after" != 0 ] && [ "$recorder_pid_after" != "$recorder_pid_before" ]; then
    ready=$(python - "$status" "$recorder_pid_after" "$expected_collector_sha" "$duration" "$interval" "$jitter" "$output_width" "$output_height" "$local_utc_offset_minutes" "$audit_weekdays" "$audit_local_windows" <<'PY'
import json, sys
try:
    row=json.load(open(sys.argv[1], encoding='utf-8'))
except Exception:
    print('false')
    raise SystemExit
expected_weekdays=[int(value) for value in sys.argv[10].split(',') if value]
expected_windows=[value for value in sys.argv[11].split(',') if value]
saved_size=row.get('validation_audit_output_size')
next_seconds=row.get('next_validation_audit_seconds')
source_age=row.get('source_age_seconds')
ok=(
 int(row.get('pid') or 0)==int(sys.argv[2])
 and str(row.get('implementation_sha256') or '')==sys.argv[3]
 and str(row.get('mode') or '') not in ('','starting','stopped')
 and bool(row.get('health_allowed'))
 and source_age is not None and float(source_age)<=2.0
 and not bool(row.get('validation_audit_active'))
 and float(row.get('validation_audit_duration_seconds',-1))==float(sys.argv[4])
 and float(row.get('validation_audit_interval_seconds',-1))==float(sys.argv[5])
 and float(row.get('validation_audit_jitter_seconds',-1))==float(sys.argv[6])
 and bool(row.get('validation_audit_require_passage_input_usable'))
 and isinstance(saved_size, list) and len(saved_size)==2
 and int(saved_size[0])==int(sys.argv[7]) and int(saved_size[1])==int(sys.argv[8])
 and int(row.get('validation_audit_local_utc_offset_minutes',99999))==int(sys.argv[9])
 and list(row.get('validation_audit_weekdays') or [])==expected_weekdays
 and list(row.get('validation_audit_local_windows') or [])==expected_windows
 and bool(row.get('validation_audit_schedule_persisted'))
 and next_seconds is not None and float(next_seconds)>30.0
)
print('true' if ok else 'false')
PY
)
    if [ "$ready" = true ]; then break; fi
  fi
  sleep 1
done
if [ "$ready" != true ]; then
  echo 'Recorder did not publish the exact frozen audit policy before timeout' >&2
  python - "$status" "$recorder_pid_after" "$expected_collector_sha" "$duration" "$interval" "$jitter" "$output_width" "$output_height" "$local_utc_offset_minutes" "$audit_weekdays" "$audit_local_windows" <<'PY' >&2
import json, sys
row=json.load(open(sys.argv[1], encoding='utf-8'))
expected_weekdays=[int(value) for value in sys.argv[10].split(',') if value]
expected_windows=[value for value in sys.argv[11].split(',') if value]
checks={
 'pid': int(row.get('pid') or 0)==int(sys.argv[2]),
 'implementation_sha256': str(row.get('implementation_sha256') or '')==sys.argv[3],
 'mode_ready': str(row.get('mode') or '') not in ('','starting','stopped'),
 'health_allowed': bool(row.get('health_allowed')),
 'source_fresh': row.get('source_age_seconds') is not None and float(row.get('source_age_seconds'))<=2.0,
 'audit_idle': not bool(row.get('validation_audit_active')),
 'duration_seconds': float(row.get('validation_audit_duration_seconds',-1))==float(sys.argv[4]),
 'interval_seconds': float(row.get('validation_audit_interval_seconds',-1))==float(sys.argv[5]),
 'jitter_seconds': float(row.get('validation_audit_jitter_seconds',-1))==float(sys.argv[6]),
 'require_passage_input_usable': bool(row.get('validation_audit_require_passage_input_usable')),
 'output_size': row.get('validation_audit_output_size')==[int(sys.argv[7]),int(sys.argv[8])],
 'local_utc_offset_minutes': int(row.get('validation_audit_local_utc_offset_minutes',99999))==int(sys.argv[9]),
 'iso_weekdays': list(row.get('validation_audit_weekdays') or [])==expected_weekdays,
 'local_time_windows': list(row.get('validation_audit_local_windows') or [])==expected_windows,
 'schedule_persisted': bool(row.get('validation_audit_schedule_persisted')),
 'next_deadline_present': row.get('next_validation_audit_seconds') is not None,
}
print(json.dumps({'failed_checks':[key for key,value in checks.items() if not value],'observed':{
 'pid':row.get('pid'), 'implementation_sha256':row.get('implementation_sha256'),
 'mode':row.get('mode'), 'health_allowed':row.get('health_allowed'),
 'source_age_seconds':row.get('source_age_seconds'), 'validation_audit_active':row.get('validation_audit_active'),
 'duration_seconds':row.get('validation_audit_duration_seconds'), 'interval_seconds':row.get('validation_audit_interval_seconds'),
 'jitter_seconds':row.get('validation_audit_jitter_seconds'), 'require_passage_input_usable':row.get('validation_audit_require_passage_input_usable'),
 'output_size':row.get('validation_audit_output_size'), 'local_utc_offset_minutes':row.get('validation_audit_local_utc_offset_minutes'),
 'iso_weekdays':row.get('validation_audit_weekdays'), 'local_time_windows':row.get('validation_audit_local_windows'),
 'schedule_persisted':row.get('validation_audit_schedule_persisted'), 'next_validation_audit_seconds':row.get('next_validation_audit_seconds'),
}}, sort_keys=True))
PY
  exit 62
fi

counters_after=$(python - "$schedule" <<'PY'
import json, sys
r=json.load(open(sys.argv[1], encoding='utf-8'))
keys=('boot_id','missed_count','reset_count','opportunity_count','input_usable_count','input_unavailable_count','input_unknown_count','operational_missed_count')
print('|'.join(str(r.get(k,'')) for k in keys))
PY
)
if [ "$counters_after" != "$counters_before" ]; then
  echo "Audit counters changed during frozen policy activation: $counters_before -> $counters_after" >&2
  exit 63
fi
engine_pid_after=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_after=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
if [ "$engine_pid_after" != "$engine_pid_before" ] || [ "$engine_restarts_after" != "$engine_restarts_before" ]; then
  echo "Engine changed during recorder policy activation: pid $engine_pid_before->$engine_pid_after restarts $engine_restarts_before->$engine_restarts_after" >&2
  exit 64
fi

python - "$status" <<'PY'
import json, sys
row=json.load(open(sys.argv[1], encoding='utf-8'))
print(json.dumps({
 'mode':'recorder-audit-from-policy',
 'recorder_pid':row.get('pid'),
 'collector_sha256':row.get('implementation_sha256'),
 'duration_seconds':row.get('validation_audit_duration_seconds'),
 'interval_seconds':row.get('validation_audit_interval_seconds'),
 'jitter_seconds':row.get('validation_audit_jitter_seconds'),
 'output_size':row.get('validation_audit_output_size'),
 'local_utc_offset_minutes':row.get('validation_audit_local_utc_offset_minutes'),
 'iso_weekdays':row.get('validation_audit_weekdays'),
 'local_time_windows':row.get('validation_audit_local_windows'),
 'next_validation_audit_seconds':row.get('next_validation_audit_seconds'),
}, sort_keys=True))
PY
success=1
trap - EXIT
rm -f "$backup_env" "$backup_schedule"
'@
        $remotePolicy = $remotePolicy.Replace("__DURATION__", [string]$duration)
        $remotePolicy = $remotePolicy.Replace("__INTERVAL__", [string]$interval)
        $remotePolicy = $remotePolicy.Replace("__JITTER__", [string]$jitter)
        $remotePolicy = $remotePolicy.Replace("__OUTPUT_WIDTH__", [string]$outputWidth)
        $remotePolicy = $remotePolicy.Replace("__OUTPUT_HEIGHT__", [string]$outputHeight)
        $remotePolicy = $remotePolicy.Replace("__LOCAL_UTC_OFFSET_MINUTES__", [string]$localUtcOffsetMinutes)
        $remotePolicy = $remotePolicy.Replace("__AUDIT_WEEKDAYS__", (@($isoWeekdays) -join ','))
        $remotePolicy = $remotePolicy.Replace("__AUDIT_LOCAL_WINDOWS__", (@($localTimeWindows) -join ','))
        $remotePolicy = $remotePolicy.Replace("__COLLECTOR_SHA__", $collectorSha)
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = $remotePolicy }
    }
    "recorder-audit-policy" {
        if ($ForwardArgs.Count -ne 1) {
            throw "Usage: .\dev.ps1 jetson recorder-audit-policy <duration-seconds|pause|drain-pause>"
        }
        $policyArg = ([string]$ForwardArgs[0]).ToLowerInvariant()
        $drainPause = $policyArg -eq "drain-pause"
        $pauseAudits = $policyArg -in @("pause", "drain-pause")
        $duration = 0
        if (-not $pauseAudits -and (-not [int]::TryParse([string]$ForwardArgs[0], [ref]$duration) -or $duration -lt 10 -or $duration -gt 840)) {
            throw "Recorder audit duration must be an integer from 10 to 840 seconds."
        }
        $remotePolicy = @'
set -euo pipefail
duration=__DURATION__
pause_audits=__PAUSE_AUDITS__
drain_pause=__DRAIN_PAUSE__
env_file="$HOME/.config/smartcampus/recorder.env"
schedule="$HOME/.local/state/smartcampus/recorder/validation_audit_schedule.json"
status="$HOME/.local/state/smartcampus/recorder/status.json"
backup=$(mktemp)
schedule_backup=$(mktemp)
success=0
cleanup() {
  rc=$?
  if [ "$success" -ne 1 ]; then
    echo "Audit policy verification failed; restoring previous recorder.env and audit schedule" >&2
    cp "$backup" "$env_file"
    cp "$schedule_backup" "$schedule"
    systemctl --user restart smartcampus-recorder.service || true
  fi
  rm -f "$backup" "$schedule_backup"
  exit "$rc"
}

if [ ! -f "$env_file" ] || [ ! -f "$schedule" ] || [ ! -f "$status" ]; then
  echo 'Recorder policy state is incomplete; refusing audit-policy change' >&2
  rm -f "$backup" "$schedule_backup"
  exit 41
fi
audit_active=$(python - <<'PY'
import json
from pathlib import Path
p = Path.home() / '.local/state/smartcampus/recorder/status.json'
print('true' if json.loads(p.read_text()).get('validation_audit_active') else 'false')
PY
)
if [ "$audit_active" = true ] && [ "$drain_pause" = 1 ]; then
  # A 300s/301s validation schedule leaves only about one second between
  # audits. Poll on the Jetson itself so SSH round trips cannot repeatedly
  # miss that gap. Once the current audit closes, stop the recorder before
  # the next deadline can start another audit. The engine remains untouched.
  for _ in $(seq 1 9000); do
    sleep 0.05
    audit_active=$(python - <<'PY'
import json
from pathlib import Path
p = Path.home() / '.local/state/smartcampus/recorder/status.json'
try:
    row=json.loads(p.read_text())
except Exception:
    print('true')
else:
    print('true' if row.get('validation_audit_active') else 'false')
PY
)
    if [ "$audit_active" = false ]; then break; fi
  done
fi
if [ "$audit_active" = true ]; then
  echo 'A validation audit is active; refusing to change its policy' >&2
  rm -f "$backup" "$schedule_backup"
  exit 42
fi
if [ "$drain_pause" = 1 ]; then
  systemctl --user stop smartcampus-recorder.service
fi

cp "$env_file" "$backup"
cp "$schedule" "$schedule_backup"
trap cleanup EXIT

engine_pid_before=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_before=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
schedule_sha_before=$(sha256sum "$schedule" | awk '{print $1}')
read -r boot_before missed_before reset_before next_before < <(python - "$schedule" <<'PY'
import json, sys
row = json.load(open(sys.argv[1], encoding='utf-8'))
print(row.get('boot_id', ''), int(row.get('missed_count', 0)), int(row.get('reset_count', 0)), float(row.get('next_monotonic_seconds', 0.0)))
PY
)

python - "$env_file" "$duration" "$pause_audits" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
duration = int(sys.argv[2])
pause = sys.argv[3] == '1'
key = (
    'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_INTERVAL_SECONDS'
    if pause
    else 'SMARTCAMPUS_RECORDING_VALIDATION_AUDIT_DURATION_SECONDS'
)
value = 0 if pause else duration
lines = path.read_text(encoding='utf-8').splitlines()
replacement = f'{key}={value}'
out = []
seen = False
for line in lines:
    if line.startswith(key + '='):
        if not seen:
            out.append(replacement)
            seen = True
        continue
    out.append(line)
if not seen:
    out.append(replacement)
path.write_text('\n'.join(out) + '\n', encoding='utf-8')
PY

systemctl --user restart smartcampus-recorder.service
for _ in $(seq 1 30); do
  if systemctl --user is-active --quiet smartcampus-recorder.service; then
    ready=$(python - "$duration" "$pause_audits" <<'PY'
import json, sys
from pathlib import Path
want = float(sys.argv[1])
pause = sys.argv[2] == '1'
p = Path.home() / '.local/state/smartcampus/recorder/status.json'
try:
    row = json.loads(p.read_text())
except Exception:
    print('false')
else:
    ready = row.get('mode') not in (None, '', 'starting')
    if pause:
        ok = ready and float(row.get('validation_audit_interval_seconds', -1)) == 0.0 and not bool(row.get('validation_audit_active'))
    else:
        ok = ready and float(row.get('validation_audit_duration_seconds', -1)) == want
    print('true' if ok else 'false')
PY
)
    if [ "$ready" = true ]; then break; fi
  fi
  sleep 1
done
systemctl --user is-active --quiet smartcampus-recorder.service

engine_pid_after=$(systemctl --user show smartcampus-engine.service -p MainPID --value)
engine_restarts_after=$(systemctl --user show smartcampus-engine.service -p NRestarts --value)
schedule_sha_after=$(sha256sum "$schedule" | awk '{print $1}')
if [ "$engine_pid_after" != "$engine_pid_before" ] || [ "$engine_restarts_after" != "$engine_restarts_before" ]; then
  echo "Engine changed during audit-policy switch: pid $engine_pid_before -> $engine_pid_after; restarts $engine_restarts_before -> $engine_restarts_after" >&2
  exit 43
fi
if [ "$pause_audits" = 1 ]; then
  read -r boot_after missed_after reset_after next_after < <(python - "$schedule" <<'PY'
import json, sys
row = json.load(open(sys.argv[1], encoding='utf-8'))
print(row.get('boot_id', ''), int(row.get('missed_count', 0)), int(row.get('reset_count', 0)), float(row.get('next_monotonic_seconds', 0.0)))
PY
  )
  if [ "$boot_after" != "$boot_before" ] || [ "$missed_after" != "$missed_before" ] || [ "$reset_after" != "$reset_before" ]; then
    echo "Audit counters changed during pause: boot $boot_before->$boot_after missed $missed_before->$missed_after reset $reset_before->$reset_after" >&2
    exit 44
  fi
  if ! python - "$next_after" <<'PY'
import sys
raise SystemExit(0 if abs(float(sys.argv[1])) <= 1e-9 else 1)
PY
  then
    echo "Paused audit schedule still has a future deadline: $next_after" >&2
    exit 45
  fi
elif [ "$schedule_sha_after" != "$schedule_sha_before" ]; then
  echo 'Persisted validation-audit deadline/counters changed during audit-duration switch' >&2
  exit 44
fi

python - "$duration" "$pause_audits" <<'PY'
import json, sys
from pathlib import Path
want = float(sys.argv[1])
pause = sys.argv[2] == '1'
p = Path.home() / '.local/state/smartcampus/recorder/status.json'
row = json.loads(p.read_text())
actual = float(row.get('validation_audit_duration_seconds', -1))
interval = float(row.get('validation_audit_interval_seconds', -1))
if pause and interval != 0.0:
    raise SystemExit(f'live recorder audit interval {interval} != paused value 0')
if not pause and actual != want:
    raise SystemExit(f'live recorder audit duration {actual} != requested {want}')
print(json.dumps({
    'mode': 'recorder-audit-policy',
    'collection_state': 'paused' if pause else 'scheduled',
    'duration_seconds': actual,
    'interval_seconds': interval,
    'jitter_seconds': row.get('validation_audit_jitter_seconds'),
    'next_validation_audit_seconds': row.get('next_validation_audit_seconds'),
    'validation_audit_missed_count': row.get('validation_audit_missed_count'),
    'validation_audit_schedule_reset_count': row.get('validation_audit_schedule_reset_count'),
}, sort_keys=True))
PY
success=1
trap - EXIT
rm -f "$backup" "$schedule_backup"
'@
        $remotePolicy = $remotePolicy.Replace("__DURATION__", [string]$duration)
        $remotePolicy = $remotePolicy.Replace("__PAUSE_AUDITS__", $(if ($pauseAudits) { "1" } else { "0" }))
        $remotePolicy = $remotePolicy.Replace("__DRAIN_PAUSE__", $(if ($drainPause) { "1" } else { "0" }))
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = $remotePolicy }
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
        Invoke-HelperDirect "jetson_run.ps1" @{ Command = ($ForwardArgs -join " ") }
    }
    "shell" {
        Invoke-Helper "jetson_shell.ps1" $ForwardArgs
    }
    "sync" {
        $hasNamedArgs = @($ForwardArgs | Where-Object { ([string]$_).StartsWith("-") }).Count -gt 0
        if ($ForwardArgs.Count -gt 0 -and -not $hasNamedArgs) {
            Invoke-HelperDirect "jetson_sync.ps1" @{ Only = $ForwardArgs }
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
            Invoke-HelperDirect "jetson_sync.ps1" @{
                Only = $ForwardArgs
                PlanOnly = $true
            }
        }
        else {
            Invoke-Helper "jetson_sync.ps1" (@("-PlanOnly") + $ForwardArgs)
        }
    }
    "readiness" {
        Invoke-CurrentRemotePython "jetson/services/check_readiness.py" $ForwardArgs
    }
    "health" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/services/probe_stack.sh" }
    }
    "diagnose" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/services/diagnose_resources.sh" }
    }
    "continuity-replay" {
        $manifestPath = "output/validation/continuity_rescue_replay_manifest.json"
        $outputDir = "output/validation/continuity_rescue_replay_runs"
        $outputPath = "output/validation/continuity_rescue_replay.json"
        Invoke-CurrentRemotePython "pipeline/validation/build_continuity_rescue_replay_manifest.py" (@(
            "--output", $manifestPath
        ) + $ForwardArgs)
        Invoke-CurrentRemotePython "pipeline/validation/run_workload_profile.py" @(
            "--manifest", $manifestPath,
            "--output-dir", $outputDir,
            "--output", $outputPath,
            "--face-paths", "production",
            "--gpu-profiles", "turbo",
            "--runs-per-workload", "1",
            "--sample-fps", "0",
            "--warmup-pairs", "0",
            "--max-pairs", "1200",
            "--no-profile",
            "--manage-engine",
            "--no-enforce-gates"
        )
    }
    "soak" {
        Invoke-CurrentRemotePython "jetson/services/soak.py" $ForwardArgs
    }
    "profile" {
        Invoke-CurrentRemotePython "pipeline/validation/run_workload_profile.py" $ForwardArgs
    }
    "capacity" {
        Invoke-CurrentRemotePython "pipeline/validation/measure_pipeline_capacity.py" $ForwardArgs
    }
    "verify-restarts" {
        Invoke-HelperDirect "jetson_exec.ps1" @{ Command = "bash jetson/services/verify_restart_isolation.sh" }
    }
    "doctor" {
        Invoke-Doctor
    }
    "calibrate" {
        . $PSScriptRoot\jetson_env.ps1
        Assert-JetsonClientTools
        $remoteArgs = @($ForwardArgs | ForEach-Object { Quote-BashArgument $_ }) -join " "
        $remotePath = Quote-BashArgument $JetsonDefaults.RemotePath
        $command = "cd $remotePath && . .venv/bin/activate && python jetson/calibration/live_face_exposure.py"
        if ($remoteArgs) { $command += " $remoteArgs" }
        Invoke-JetsonNative "ssh" @(
            "-t", "-i", $JetsonDefaults.KeyPath,
            "-o", "ConnectTimeout=7",
            "-o", "StrictHostKeyChecking=accept-new",
            "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)",
            $command
        ) "Jetson face-lighting calibration failed"
    }
    "help" {
        Show-Help
    }
}
