<#
.SYNOPSIS
Sync the SmartCampus checkout from this Windows laptop to the Jetson runner.

.DESCRIPTION
Creates a local tarball, copies it over SSH, and applies it on the Jetson with
rsync --delete. Runtime-heavy and local-only folders are excluded by default.
Use -PlanOnly before large syncs; use -WithDataModels or related switches when
the Jetson needs model or benchmark assets.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File tools\jetson_sync.ps1 -PlanOnly

.EXAMPLE
powershell -ExecutionPolicy Bypass -File tools\jetson_sync.ps1 -WithDataModels
#>
param(
    [string]$HostName,
    [string]$User,
    [string]$RemotePath,
    [string]$KeyPath,
    [switch]$WithGit,
    [switch]$WithLivenessTest,
    [switch]$WithDataModels,
    [switch]$WithDataBenchmarks,
    [switch]$WithDataJobs,
    [switch]$WithRootModels,
    [switch]$All,
    [string[]]$Exclude = @(),
    [int]$LargeThresholdMB = 1024,
    [switch]$ForceLarge,
    [switch]$PlanOnly,
    [int]$TopFiles = 12
)

$ErrorActionPreference = "Stop"

. $PSScriptRoot\jetson_env.ps1
$HostName = if ($HostName) { $HostName } else { $JetsonDefaults.HostName }
$User = if ($User) { $User } else { $JetsonDefaults.User }
$RemotePath = if ($RemotePath) { $RemotePath } else { $JetsonDefaults.RemotePath }
$KeyPath = if ($KeyPath) { $KeyPath } else { $JetsonDefaults.KeyPath }
Assert-JetsonClientTools -KeyPath $KeyPath -NeedsScp -NeedsTar
if ($All) {
    $WithGit = $true
    $WithLivenessTest = $true
    $WithDataModels = $true
    $WithDataBenchmarks = $true
    $WithDataJobs = $true
    $WithRootModels = $true
}

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$archive = Join-Path ([System.IO.Path]::GetTempPath()) ("smartcampus2-jetson-sync-{0}.tar.gz" -f ([System.Guid]::NewGuid().ToString("N")))
$fileList = Join-Path ([System.IO.Path]::GetTempPath()) ("smartcampus2-jetson-sync-files-{0}.txt" -f ([System.Guid]::NewGuid().ToString("N")))
$syncId = [System.Guid]::NewGuid().ToString("N")
$remoteArchive = "/tmp/smartcampus2-jetson-sync-$syncId.tar.gz"
$remoteStage = "/tmp/smartcampus2-jetson-sync-$syncId-stage"
$promotedDoorwayModels = @(
    "data/models/doorway_motion_outside_v1.onnx",
    "data/models/doorway_motion_inside_v1.onnx"
)

function Convert-ToSyncPath {
    param([string]$Path)
    $converted = $Path.Replace("\", "/")
    if ($converted.StartsWith("./")) {
        $converted = $converted.Substring(2)
    }
    return $converted.TrimStart("/")
}

function Get-RelativeSyncPath {
    param([string]$FullName)
    $root = [string]$repoRoot
    $full = [string](Resolve-Path -LiteralPath $FullName)
    if ($full.StartsWith($root)) {
        return Convert-ToSyncPath $full.Substring($root.Length).TrimStart("\", "/")
    }
    return Convert-ToSyncPath $FullName
}

function Test-SyncExcluded {
    param(
        [string]$RelativePath,
        [bool]$IsDirectory
    )
    $path = Convert-ToSyncPath $RelativePath
    $dirPath = if ($IsDirectory -and -not $path.EndsWith("/")) { "$path/" } else { $path }
    $isPromotedDoorwayModel = $promotedDoorwayModels -contains $path
    $isPromotedDoorwayParent = $IsDirectory -and @(
        $promotedDoorwayModels | Where-Object { $_.StartsWith($dirPath) }
    ).Count -gt 0

    if ($path -eq "" -or $path -eq ".") { return $false }
    if ($path -match '(^|/)(__pycache__|node_modules)(/|$)') { return $true }
    if ($path -like "*.pyc") { return $true }
    if (-not $path.Contains("/") -and $path -like "*.ps1") { return $true }

    $alwaysExcludedPrefixes = @(
        ".agent/",
        ".agents/",
        ".codex/",
        ".pytest_cache/",
        ".vercel/",
        ".venv/",
        "student-app/.expo/",
        "student-app/.vercel/",
        "student-app/node_modules/",
        "web/.agents/",
        "web/.claude/",
        "web/.vercel/",
        "web/convex/_generated/ai/",
        "web/dist/",
        "web/node_modules/",
        "output/",
        "tmp/",
        "Arducam Noise/",
        "Classroom + Doorway + Hall Lidar scan/"
    )
    foreach ($prefix in $alwaysExcludedPrefixes) {
        if ($dirPath.StartsWith($prefix)) { return $true }
    }
    if ($path -like "ardu_noise_capture_*" -or $path -like "ardu_noise_capture_*/*") { return $true }
    if ($path -like "data/models/*broken*") { return $true }
    foreach ($extraExclude in $Exclude) {
        $extra = Convert-ToSyncPath $extraExclude
        if (-not $extra) { continue }
        if ($path -like $extra -or $dirPath.StartsWith($extra.TrimEnd("/") + "/")) {
            return $true
        }
    }

    if (-not $WithGit -and $dirPath.StartsWith(".git/")) { return $true }
    if (-not $WithLivenessTest -and $dirPath.StartsWith("Liveness test/")) { return $true }
    if (-not $WithRootModels) {
        if ($dirPath.StartsWith("models/")) { return $true }
        if (-not $path.Contains("/") -and $path -match '\.(engine|onnx|pt)$') { return $true }
    }

    if ($WithDataModels -or $WithDataBenchmarks -or $WithDataJobs) {
        if (-not $WithDataModels -and $dirPath.StartsWith("data/models/")) { return $true }
        if (-not $WithDataBenchmarks -and $dirPath.StartsWith("data/benchmarks/")) { return $true }
        if (-not $WithDataJobs -and $dirPath.StartsWith("data/jobs/")) { return $true }
        if ($dirPath.StartsWith("data/runtime/")) { return $true }
        if ($dirPath.StartsWith("data/student_enrollment_sessions/")) { return $true }
        if ($dirPath.StartsWith("data/trackers/")) { return $true }
    }
    elseif ($dirPath.StartsWith("data/") -and -not $isPromotedDoorwayModel -and -not $isPromotedDoorwayParent) {
        return $true
    }

    return $false
}

function Format-Bytes {
    param([double]$Bytes)
    if ($Bytes -ge 1GB) { return "{0:N2} GB" -f ($Bytes / 1GB) }
    if ($Bytes -ge 1MB) { return "{0:N1} MB" -f ($Bytes / 1MB) }
    if ($Bytes -ge 1KB) { return "{0:N1} KB" -f ($Bytes / 1KB) }
    return "$Bytes B"
}

function Get-SyncFiles {
    $pending = [System.Collections.Generic.Stack[System.IO.DirectoryInfo]]::new()
    $pending.Push([System.IO.DirectoryInfo]::new($repoRoot))
    while ($pending.Count -gt 0) {
        $directory = $pending.Pop()
        try {
            $items = Get-ChildItem -LiteralPath $directory.FullName -Force -ErrorAction Stop
        }
        catch {
            Write-Warning ("Skipping unreadable sync directory {0}: {1}" -f $directory.FullName, $_.Exception.Message)
            continue
        }
        foreach ($item in $items) {
            $relative = Get-RelativeSyncPath $item.FullName
            if ($item.PSIsContainer) {
                if (
                    -not (Test-SyncExcluded -RelativePath $relative -IsDirectory:$true) -and
                    -not ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint)
                ) {
                    $pending.Push([System.IO.DirectoryInfo]$item)
                }
                continue
            }
            if (-not (Test-SyncExcluded -RelativePath $relative -IsDirectory:$false)) {
                $item
            }
        }
    }
}

function Get-SyncPlan {
    $files = @(Get-SyncFiles | ForEach-Object {
        $relative = Get-RelativeSyncPath $_.FullName
        [pscustomobject]@{
            Path = Convert-ToSyncPath $relative
            Length = [int64]$_.Length
        }
    })
    $totalBytes = ($files | Measure-Object -Property Length -Sum).Sum
    if ($null -eq $totalBytes) { $totalBytes = 0 }
    [pscustomobject]@{
        Files = $files
        TotalBytes = [int64]$totalBytes
    }
}

function Quote-ForRemoteShell {
    param([string]$Value)
    return "'" + $Value.Replace("'", "'\''") + "'"
}

Push-Location $repoRoot
try {
    $plan = Get-SyncPlan
    Write-Host ("Jetson sync target : {0}@{1}:{2}" -f $User, $HostName, $RemotePath)
    Write-Host ("Payload estimate   : {0} across {1} files" -f (Format-Bytes $plan.TotalBytes), $plan.Files.Count)
    $largest = $plan.Files | Sort-Object Length -Descending | Select-Object -First $TopFiles
    if ($largest) {
        Write-Host "Largest included files:"
        foreach ($file in $largest) {
            Write-Host ("  {0,10}  {1}" -f (Format-Bytes $file.Length), $file.Path)
        }
    }
    if ($plan.TotalBytes -ge 1GB) {
        Write-Warning "Payload is over 1 GB. Check the largest files above before syncing."
    }
    $thresholdBytes = [int64]$LargeThresholdMB * 1MB
    if ($plan.TotalBytes -gt $thresholdBytes -and -not $ForceLarge -and -not $PlanOnly) {
        throw "Payload exceeds ${LargeThresholdMB} MB. Re-run with -ForceLarge to sync anyway, or use -Exclude path/to/file."
    }
    if ($PlanOnly) {
        Write-Host "Plan only; no files were copied."
        return
    }

    Invoke-JetsonNative "ssh" @("-i", $KeyPath, "-o", "ConnectTimeout=7", "-o", "StrictHostKeyChecking=accept-new", "$User@$HostName", "mkdir -p '$RemotePath'") "Could not create the Jetson checkout directory"

    $plan.Files | ForEach-Object { $_.Path } | Set-Content -LiteralPath $fileList -Encoding ascii
    Invoke-JetsonNative "tar" @("-czf", $archive, "-T", $fileList) "Could not create the Jetson sync archive"
    $archiveSize = (Get-Item -LiteralPath $archive).Length
    Write-Host ("Archive size       : {0}" -f (Format-Bytes $archiveSize))

    Invoke-JetsonNative "scp" @("-i", $KeyPath, "-o", "ConnectTimeout=7", "-o", "StrictHostKeyChecking=accept-new", $archive, "$User@$HostName`:$remoteArchive") "Could not copy the sync archive to the Jetson"

    $deleteProtect = @(
        "/.codex/",
        "/.venv/",
        "/output/",
        "/tmp/",
        "/*.engine",
        "/*.onnx",
        "/*.pt",
        "/data/runtime/",
        "/data/student_enrollment_sessions/",
        "/data/trackers/",
        "/web/node_modules/",
        "/web/dist/",
        "/student-app/node_modules/"
    )
    foreach ($extraExclude in $Exclude) {
        $extra = Convert-ToSyncPath $extraExclude
        if (-not $extra) { continue }
        if (-not $extra.EndsWith("/") -and -not [System.IO.Path]::HasExtension($extra)) {
            $extra = "$extra/"
        }
        if ($extra.Contains("/") -and -not $extra.StartsWith("/")) {
            $extra = "/$extra"
        }
        $deleteProtect += $extra
    }
    if (-not $WithGit) { $deleteProtect += "/.git/" }
    if (-not $WithLivenessTest) { $deleteProtect += "/Liveness test/" }
    if (-not $WithRootModels) { $deleteProtect += "/models/" }
    if (-not ($WithDataModels -or $WithDataBenchmarks -or $WithDataJobs)) {
        $deleteProtect += "/data/"
    }
    else {
        if (-not $WithDataModels) { $deleteProtect += "/data/models/" }
        if (-not $WithDataBenchmarks) { $deleteProtect += "/data/benchmarks/" }
        if (-not $WithDataJobs) { $deleteProtect += "/data/jobs/" }
    }

    $remoteRsyncExcludes = ($deleteProtect | ForEach-Object { "--exclude=" + (Quote-ForRemoteShell $_) }) -join " "
    $promoteCommands = @($promotedDoorwayModels | ForEach-Object {
        $remoteModel = "$RemotePath/$_"
        $stagedModel = "$remoteStage/$_"
        "if [ -f '$stagedModel' ]; then mkdir -p '$(Split-Path -Parent $remoteModel)'; cp -f '$stagedModel' '$remoteModel'; fi"
    }) -join "; "
    $remoteCommand = "set -e; rm -rf '$remoteStage'; mkdir -p '$remoteStage'; tar -xzf '$remoteArchive' -C '$remoteStage'; rsync -a --delete $remoteRsyncExcludes '$remoteStage'/ '$RemotePath'/; $promoteCommands; rm -rf '$remoteStage' '$remoteArchive'; find '$RemotePath' -maxdepth 1 -type f -name '*.ps1' -delete; echo synced '$RemotePath'"
    Invoke-JetsonNative "ssh" @("-i", $KeyPath, "-o", "ConnectTimeout=7", "-o", "StrictHostKeyChecking=accept-new", "$User@$HostName", $remoteCommand) "Jetson sync apply failed"
}
finally {
    Pop-Location
    if (Test-Path $archive) {
        Remove-Item -LiteralPath $archive -Force
    }
    if (Test-Path $fileList) {
        Remove-Item -LiteralPath $fileList -Force
    }
}
