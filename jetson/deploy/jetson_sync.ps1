<#
.SYNOPSIS
Sync the SmartCampus checkout from this Windows laptop to the Jetson runner.

.DESCRIPTION
Creates a local tarball, copies it over SSH, and applies it on the Jetson with
rsync --delete. Runtime-heavy and local-only folders are excluded by default.
The hosted enrollment web tree is excluded. The dashboard source is small and
its locally built dist/ payload is included so the Jetson can serve it without
Node or a second web service. Use -PlanOnly before large
syncs; use -WithDataModels or related switches when the Jetson needs generated
data assets. Active detector and face weights stay device-local and are
preserved by the normal deploy wrapper. A normal full tracked sync records the
exact source manifest used by deployment alignment.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson_sync.ps1 -PlanOnly

.EXAMPLE
powershell -ExecutionPolicy Bypass -File jetson\deploy\jetson_sync.ps1 -WithDataModels
#>
param(
    [string]$HostName,
    [string]$User,
    [string]$RemotePath,
    [string]$KeyPath,
    [switch]$WithGit,
    [switch]$WithDataModels,
    [switch]$WithDataBenchmarks,
    [switch]$WithDataJobs,
    [switch]$WithModels,
    [switch]$WithTests,
    [switch]$All,
    [string[]]$Exclude = @(),
    [string[]]$Only = @(),
    [switch]$IncludeUntracked,
    [int]$LargeThresholdMB = 1024,
    [switch]$ForceLarge,
    [switch]$PlanOnly,
    [switch]$RecordDeploymentManifest,
    [int]$TopFiles = 12
)

$ErrorActionPreference = "Stop"
$Only = @(
    $Only |
        ForEach-Object { $_ -split "," } |
        ForEach-Object { $_.Trim() } |
        Where-Object { $_ }
)
if ($IncludeUntracked -and (-not $Only -or $Only.Count -eq 0)) {
    throw "-IncludeUntracked is only allowed with an explicit -Only selection."
}

. $PSScriptRoot\jetson_env.ps1
$HostName = if ($HostName) { $HostName } else { $JetsonDefaults.HostName }
$User = if ($User) { $User } else { $JetsonDefaults.User }
$RemotePath = if ($RemotePath) { $RemotePath } else { $JetsonDefaults.RemotePath }
$KeyPath = if ($KeyPath) { $KeyPath } else { $JetsonDefaults.KeyPath }
if (-not $PlanOnly) {
    Assert-JetsonClientTools -KeyPath $KeyPath -NeedsScp -NeedsTar
}
if ($All) {
    $WithGit = $true
    $WithDataModels = $true
    $WithDataBenchmarks = $true
    $WithDataJobs = $true
    $WithModels = $true
    $WithTests = $true
}
if ($RecordDeploymentManifest -and ($Only -and $Only.Count -gt 0)) {
    throw "-RecordDeploymentManifest is only valid for a full sync, not -Only selective sync."
}
if ($RecordDeploymentManifest -and $IncludeUntracked) {
    throw "-RecordDeploymentManifest cannot include ad-hoc untracked source."
}
if ($RecordDeploymentManifest -and $WithGit) {
    throw "-RecordDeploymentManifest records deployable source, not mutable .git metadata."
}
$writeDeploymentManifest = [bool](
    $RecordDeploymentManifest -or
    ((-not $Only -or $Only.Count -eq 0) -and -not $WithGit)
)

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$archive = Join-Path ([System.IO.Path]::GetTempPath()) ("smartcampus-jetson-sync-{0}.tar.gz" -f ([System.Guid]::NewGuid().ToString("N")))
$fileList = Join-Path ([System.IO.Path]::GetTempPath()) ("smartcampus-jetson-sync-files-{0}.txt" -f ([System.Guid]::NewGuid().ToString("N")))
$deploymentManifest = Join-Path ([System.IO.Path]::GetTempPath()) ("smartcampus-deployment-manifest-{0}.json" -f ([System.Guid]::NewGuid().ToString("N")))
$syncId = [System.Guid]::NewGuid().ToString("N")
$remoteArchive = "/tmp/smartcampus-jetson-sync-$syncId.tar.gz"
$remoteStage = "/tmp/smartcampus-jetson-sync-$syncId-stage"
$remoteDeploymentManifest = "/tmp/smartcampus-deployment-manifest-$syncId.json"
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Get-Sha256Hex {
    param([Parameter(Mandatory = $true)][string]$Path)
    $stream = [System.IO.File]::OpenRead($Path)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        return ([System.BitConverter]::ToString($sha.ComputeHash($stream))).Replace("-", "").ToLowerInvariant()
    }
    finally {
        $sha.Dispose()
        $stream.Dispose()
    }
}

function Convert-ToSyncPath {
    param([string]$Path)
    $converted = $Path.Replace("\", "/")
    if ($converted.StartsWith("./")) {
        $converted = $converted.Substring(2)
    }
    return $converted.TrimStart("/")
}

$trackedPaths = [System.Collections.Generic.HashSet[string]]::new(
    [System.StringComparer]::OrdinalIgnoreCase
)
$trackedFiles = @(& git -C $repoRoot ls-files)
if ($LASTEXITCODE -ne 0) {
    throw "Could not read the tracked-file list for Jetson sync."
}
foreach ($trackedFile in $trackedFiles) {
    [void]$trackedPaths.Add((Convert-ToSyncPath $trackedFile))
}

function Test-SyncSourceAllowed {
    param([string]$RelativePath)
    $path = Convert-ToSyncPath $RelativePath
    if ($trackedPaths.Contains($path)) { return $true }
    # Browser dist trees are controlled generated deployment artifacts. They are
    # the ignored trees allowed into a normal payload so the Jetson never needs
    # Node/pnpm just to serve static UI bytes.
    if ($path.StartsWith("ui/dashboard/dist/") -or $path.StartsWith("ui/portal/dist/")) { return $true }
    if (
        $IncludeUntracked -and
        $Only -and
        $Only.Count -gt 0 -and
        (Test-SyncIncluded -RelativePath $path -IsDirectory:$false)
    ) {
        return $true
    }
    if ($WithGit -and ($path -eq ".git" -or $path.StartsWith(".git/"))) { return $true }
    if ($WithModels) {
        if ($path.StartsWith("pipeline/detection/models/")) { return $true }
        if ($path.StartsWith("pipeline/pose/models/")) { return $true }
        if ($path.StartsWith("pipeline/recognition/models/")) { return $true }
        if (-not $path.Contains("/") -and $path -match '\.(engine|onnx|pt)$') { return $true }
    }
    if ($WithDataModels -and $path.StartsWith("data/models/")) { return $true }
    if ($WithDataBenchmarks -and $path.StartsWith("data/benchmarks/")) { return $true }
    if ($WithDataJobs -and $path.StartsWith("data/jobs/")) { return $true }
    return $false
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

function Test-SyncIncluded {
    param(
        [string]$RelativePath,
        [bool]$IsDirectory
    )
    if (-not $Only -or $Only.Count -eq 0) { return $true }
    $path = (Convert-ToSyncPath $RelativePath).TrimEnd("/")
    foreach ($rawOnly in $Only) {
        $selected = (Convert-ToSyncPath $rawOnly).TrimEnd("/")
        if (-not $selected) { continue }
        if ($path -eq $selected) { return $true }
        if ($path.StartsWith($selected + "/")) { return $true }
        if ($IsDirectory -and $selected.StartsWith($path + "/")) { return $true }
    }
    return $false
}

function Test-SyncExcluded {
    param(
        [string]$RelativePath,
        [bool]$IsDirectory
    )
    $path = Convert-ToSyncPath $RelativePath
    $dirPath = if ($IsDirectory -and -not $path.EndsWith("/")) { "$path/" } else { $path }
    if ($path -eq "" -or $path -eq ".") { return $false }
    if ($path -match '(^|/)(__pycache__|node_modules|[^/]+\.egg-info)(/|$)') { return $true }
    # Environment files are device-local credentials. Never package a laptop
    # copy and never let rsync --delete remove the Jetson copy.
    if ($path -match '(^|/)\.env($|\.)') { return $true }
    if ($path -like "*.pyc" -or $path -like "*.ps1") { return $true }
    if ($path -match '(^|/)(output|tmp|node_modules|target)(/|$)') { return $true }
    if ($path -match '(^|/)experiment(/|$)' -and
        -not ($IncludeUntracked -and $Only -and (Test-SyncIncluded -RelativePath $path -IsDirectory:$IsDirectory))) { return $true }
    if (-not $WithTests -and ($path -match '(^|/)tests?(/|$)' -or $path -match '(^|/)test_[^/]+\.py$')) {
        return $true
    }
    # Deploy the browser build plus the Python dashboard package roots needed by
    # the remote server and physical terminal. Keep the parent directory and
    # __init__.py so traversal/imports work; exclude unrelated dashboard source.
    if ($dirPath.StartsWith("ui/dashboard/")) {
        $dashboardRuntimePath = (
            $path -eq "ui/dashboard" -or
            $path -eq "ui/dashboard/__init__.py" -or
            $dirPath.StartsWith("ui/dashboard/dist/") -or
            $dirPath.StartsWith("ui/dashboard/terminal/") -or
            $dirPath.StartsWith("ui/dashboard/server/")
        )
        if (-not $dashboardRuntimePath) { return $true }
    }
    # The stakeholder portal ships only its Python server and built browser
    # assets. Source/tooling stay on the development laptop.
    if ($dirPath.StartsWith("ui/portal/")) {
        $portalRuntimePath = (
            $path -eq "ui/portal" -or
            $path -eq "ui/portal/__init__.py" -or
            $path -eq "ui/portal/server.py" -or
            $dirPath.StartsWith("ui/portal/dist/")
        )
        if (-not $portalRuntimePath) { return $true }
    }

    $alwaysExcludedPrefixes = @(
        ".agent/",
        ".agents/",
        ".codex/",
        ".pytest_cache/",
        ".vercel/",
        ".venv/",
        "ui/web/",
        "backend/",
        "classroom/private/",
        "classroom/reference/",
        "output/",
        "tmp/",
        "Arducam Noise/",
        "data/scenes/classroom_doorway_lidar/",
        "data/evaluation/liveness/"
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
    if (-not $WithModels) {
        if ($dirPath.StartsWith("pipeline/detection/models/")) { return $true }
        if ($dirPath.StartsWith("pipeline/pose/models/")) { return $true }
        if ($dirPath.StartsWith("pipeline/recognition/models/")) { return $true }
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
    elseif ($dirPath.StartsWith("data/")) {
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
    $seenDirectories = [System.Collections.Generic.HashSet[string]]::new(
        [System.StringComparer]::OrdinalIgnoreCase
    )
    $seenFiles = [System.Collections.Generic.HashSet[string]]::new(
        [System.StringComparer]::OrdinalIgnoreCase
    )

    if ($Only -and $Only.Count -gt 0) {
        foreach ($rawOnly in $Only) {
            $selected = (Convert-ToSyncPath $rawOnly).TrimEnd("/")
            if (-not $selected) { continue }
            $candidate = Join-Path $repoRoot $selected
            if (-not (Test-Path -LiteralPath $candidate)) { continue }
            $item = Get-Item -LiteralPath $candidate -Force
            if ($item.PSIsContainer) {
                if (
                    -not (Test-SyncExcluded -RelativePath $selected -IsDirectory:$true) -and
                    -not ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -and
                    $seenDirectories.Add($item.FullName)
                ) {
                    $pending.Push([System.IO.DirectoryInfo]$item)
                }
                continue
            }
            if (
                (Test-SyncSourceAllowed -RelativePath $selected) -and
                -not (Test-SyncExcluded -RelativePath $selected -IsDirectory:$false) -and
                $seenFiles.Add($item.FullName)
            ) {
                $item
            }
        }
    }
    else {
        [void]$seenDirectories.Add([string]$repoRoot)
        $pending.Push([System.IO.DirectoryInfo]::new($repoRoot))
    }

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
            if ($item.Name -match '^(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?$') {
                Write-Warning ("Skipping Windows device-name entry from sync payload: {0}" -f $item.Name)
                continue
            }
            $relative = Get-RelativeSyncPath $item.FullName
            if ($item.PSIsContainer) {
                if (
                    (Test-SyncIncluded -RelativePath $relative -IsDirectory:$true) -and
                    -not (Test-SyncExcluded -RelativePath $relative -IsDirectory:$true) -and
                    -not ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -and
                    $seenDirectories.Add($item.FullName)
                ) {
                    $pending.Push([System.IO.DirectoryInfo]$item)
                }
                continue
            }
            if (
                (Test-SyncIncluded -RelativePath $relative -IsDirectory:$false) -and
                (Test-SyncSourceAllowed -RelativePath $relative) -and
                -not (Test-SyncExcluded -RelativePath $relative -IsDirectory:$false) -and
                $seenFiles.Add($item.FullName)
            ) {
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

function Write-DeploymentManifest {
    param([object]$Plan)
    $sourceCommit = ((& git -C $repoRoot rev-parse HEAD) | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $sourceCommit) {
        throw "Could not resolve the source commit for the deployment manifest."
    }
    $trackedChanges = @(& git -C $repoRoot status --porcelain --untracked-files=no)
    if ($LASTEXITCODE -ne 0) {
        throw "Could not inspect the working tree for the deployment manifest."
    }
    $rows = @(
        $Plan.Files |
            Sort-Object Path |
            ForEach-Object {
                $relative = [string]$_.Path
                $fullPath = Join-Path $repoRoot $relative
                $hash = Get-Sha256Hex -Path $fullPath
                [ordered]@{
                    path = $relative
                    bytes = [int64]$_.Length
                    sha256 = $hash
                }
            }
    )
    $payload = [ordered]@{
        schema_version = 1
        kind = "smartcampus_jetson_source_payload"
        source_commit = $sourceCommit.ToLowerInvariant()
        workspace_dirty = [bool]($trackedChanges.Count -gt 0)
        created_at_utc = [DateTime]::UtcNow.ToString("o")
        file_count = $rows.Count
        total_bytes = [int64]$Plan.TotalBytes
        files = $rows
    }
    [System.IO.File]::WriteAllText(
        $deploymentManifest,
        (($payload | ConvertTo-Json -Depth 6) + "`n"),
        $utf8NoBom
    )
}

function Get-UnmatchedOnlySelections {
    param([object[]]$Files)
    if (-not $Only -or $Only.Count -eq 0) { return @() }
    $planned = @($Files | ForEach-Object { (Convert-ToSyncPath $_.Path).TrimEnd("/") })
    $missing = @()
    foreach ($rawOnly in $Only) {
        $selected = (Convert-ToSyncPath $rawOnly).TrimEnd("/")
        if (-not $selected) { continue }
        $matched = $false
        foreach ($path in $planned) {
            if ($path -eq $selected -or $path.StartsWith($selected + "/")) {
                $matched = $true
                break
            }
        }
        if (-not $matched) { $missing += $selected }
    }
    return $missing
}

function Quote-ForRemoteShell {
    param([string]$Value)
    return "'" + $Value.Replace("'", "'\''") + "'"
}

Push-Location $repoRoot
try {
    $plan = Get-SyncPlan
    if (-not $Only -or $Only.Count -eq 0) {
        $plannedPaths = [System.Collections.Generic.HashSet[string]]::new(
            [System.StringComparer]::OrdinalIgnoreCase
        )
        foreach ($file in $plan.Files) {
            [void]$plannedPaths.Add((Convert-ToSyncPath $file.Path))
        }
        $requiredRuntimePaths = @(
            "ui/dashboard/__init__.py",
            "ui/dashboard/server/server.py",
            "ui/dashboard/terminal/app.py"
        )
        $missingRuntimePaths = @(
            $requiredRuntimePaths | Where-Object { -not $plannedPaths.Contains($_) }
        )
        if ($missingRuntimePaths.Count -gt 0) {
            throw (
                "Jetson sync payload is missing required dashboard runtime source: {0}" -f
                ($missingRuntimePaths -join ", ")
            )
        }
    }
    Write-Host ("Jetson sync target : {0}@{1}:{2}" -f $User, $HostName, $RemotePath)
    Write-Host ("Payload estimate   : {0} across {1} files" -f (Format-Bytes $plan.TotalBytes), $plan.Files.Count)
    if ($Only -and $Only.Count -gt 0) {
        Write-Host ("Selective sync    : {0}" -f (($Only | ForEach-Object { Convert-ToSyncPath $_ }) -join ", "))
        if ($IncludeUntracked) {
            Write-Host "Untracked policy  : explicitly selected untracked files allowed"
        }
    }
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
    $unmatchedOnly = @(Get-UnmatchedOnlySelections -Files $plan.Files)
    if ($unmatchedOnly.Count -gt 0) {
        $hint = if ($IncludeUntracked) {
            "Check -Only, exclusions, and whether the paths exist."
        }
        else {
            "Check -Only/exclusions. If these are intentional untracked work files, re-run with -IncludeUntracked."
        }
        throw ("Selective sync omitted requested path(s): {0}. {1}" -f ($unmatchedOnly -join ", "), $hint)
    }
    $thresholdBytes = [int64]$LargeThresholdMB * 1MB
    if ($plan.TotalBytes -gt $thresholdBytes -and -not $ForceLarge -and -not $PlanOnly) {
        throw "Payload exceeds ${LargeThresholdMB} MB. Re-run with -ForceLarge to sync anyway, or use -Exclude path/to/file."
    }
    if ($PlanOnly) {
        Write-Host "Plan only; no files were copied."
        return
    }

    if ($writeDeploymentManifest) {
        Write-DeploymentManifest -Plan $plan
        Write-Host "Deployment receipt : exact synced payload will be hash-bound; commit is provenance only"
    }

    $fileListText = (($plan.Files | ForEach-Object { $_.Path }) -join "`n") + "`n"
    [System.IO.File]::WriteAllText($fileList, $fileListText, $utf8NoBom)
    Invoke-JetsonNative "tar" @("-czf", $archive, "-T", $fileList) "Could not create the Jetson sync archive"
    $archiveSize = (Get-Item -LiteralPath $archive).Length
    Write-Host ("Archive size       : {0}" -f (Format-Bytes $archiveSize))

    Invoke-JetsonNative "scp" @("-i", $KeyPath, "-o", "ConnectTimeout=7", "-o", "StrictHostKeyChecking=accept-new", $archive, "$User@$HostName`:$remoteArchive") "Could not copy the sync archive to the Jetson"
    if ($writeDeploymentManifest) {
        Invoke-JetsonNative "scp" @("-i", $KeyPath, "-o", "ConnectTimeout=7", "-o", "StrictHostKeyChecking=accept-new", $deploymentManifest, "$User@$HostName`:$remoteDeploymentManifest") "Could not copy the deployment manifest to the Jetson"
    }

    $deleteProtect = @(
        ".env*",
        "/.codex/",
        "/.venv/",
        "/output/",
        "**/output/***",
        "**/tmp/***",
        "**/experiment/***",
        "**/data/***",
        "/pipeline/recording/data/",
        "**/node_modules/***",
        "**/target/***",
        "/*.engine",
        "/*.engine.json",
        "/*.onnx",
        "/*.pt",
        "/data/runtime/",
        "/data/student_enrollment_sessions/",
        "/data/trackers/",
        "/Arducam Noise/",
        "/data/scenes/classroom_doorway_lidar/",
        "/data/evaluation/liveness/"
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
    if (-not $WithModels) {
        $deleteProtect += "/pipeline/detection/models/"
        $deleteProtect += "/pipeline/pose/models/"
        $deleteProtect += "/pipeline/recognition/models/"
    }
    if (-not ($WithDataModels -or $WithDataBenchmarks -or $WithDataJobs)) {
        $deleteProtect += "/data/"
    }
    else {
        if (-not $WithDataModels) { $deleteProtect += "/data/models/" }
        if (-not $WithDataBenchmarks) { $deleteProtect += "/data/benchmarks/" }
        if (-not $WithDataJobs) { $deleteProtect += "/data/jobs/" }
    }

    # The archive already contains only selected payload files. Protect device
    # data from deletion without hiding tracked owner data from transfer.
    $remoteRsyncExcludes = ($deleteProtect | ForEach-Object { "--filter=" + (Quote-ForRemoteShell ("P " + $_)) }) -join " "
    $deleteFlag = if ($Only -and $Only.Count -gt 0) { "" } else { "--delete" }
    $receiptCommand = if ($writeDeploymentManifest) {
        "mkdir -p '$RemotePath/jetson/deploy/output'; mv '$remoteDeploymentManifest' '$RemotePath/jetson/deploy/output/source_manifest.json';"
    }
    elseif ($Only -and $Only.Count -gt 0) {
        # A selective sync makes the previous receipt stale, but preserving it
        # lets alignment report the exact changed or missing hashes. Deleting
        # it here loses that evidence and produces only "manifest missing".
        "rm -f '$remoteDeploymentManifest';"
    }
    else {
        "rm -f '$RemotePath/jetson/deploy/output/source_manifest.json' '$remoteDeploymentManifest';"
    }
    $remoteCommand = "set -e; mkdir -p '$RemotePath'; rm -rf '$remoteStage'; mkdir -p '$remoteStage'; tar -xzf '$remoteArchive' -C '$remoteStage'; rsync -a $deleteFlag $remoteRsyncExcludes '$remoteStage'/ '$RemotePath'/; rm -rf '$remoteStage' '$remoteArchive'; find '$RemotePath' -maxdepth 1 -type f -name '*.ps1' -delete; $receiptCommand echo synced '$RemotePath'"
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
    if (Test-Path $deploymentManifest) {
        Remove-Item -LiteralPath $deploymentManifest -Force
    }
}
