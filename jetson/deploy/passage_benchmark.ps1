<#
.SYNOPSIS
Benchmark the current Passage working tree on Jetson without deploying it.

.DESCRIPTION
Packages the current local pipeline source, stages it under a unique /tmp directory
on the Jetson, runs the production-shaped Passage synthetic runtime evaluator at low
priority, pulls the JSON report back, and removes the remote staging directory.

This command never writes the live checkout, changes config, or restarts services.
Use it when you want Jetson evidence without changing the live pilot. Its output is
off-path benchmark evidence, not a live-service result.

.EXAMPLE
.\dev.ps1 jetson passage-benchmark -Output pipeline/passage/benchmark/output/jetson/candidate.json --scene-crossing-model pipeline/passage/scene_crossing_p048_lived_in_goal_worlds.pt --scale 0.02
#>
param(
    [string]$Output,
    [ValidateRange(0, 19)]
    [int]$Nice = 10,
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$EvaluationArgs = @()
)

$ErrorActionPreference = "Stop"
. $PSScriptRoot\jetson_env.ps1

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Assert-JetsonClientTools -NeedsScp -NeedsTar

if ($EvaluationArgs -contains "--report") {
    throw "Do not pass --report directly. Use -Output so the helper can pull the remote report safely."
}
if ($EvaluationArgs.Count -eq 1 -and $EvaluationArgs[0] -in @("help", "--help", "-h")) {
    Write-Host "Jetson off-path Passage benchmark"
    Write-Host "  .\\dev.ps1 jetson passage-benchmark -Output pipeline/passage/benchmark/output/jetson/candidate.json --scene-crossing-model <model> [synthetic evaluator args]"
    Write-Host "  Internally stages pipeline.passage.training.synthetic_runtime_evaluation; it is not a separate public Passage command."
    Write-Host "  Current source is staged under /tmp; live checkout and services are untouched."
    return
}
if (-not $EvaluationArgs -or $EvaluationArgs.Count -eq 0) {
    throw "Pass synthetic evaluator arguments, for example --scene-crossing-model <model> --scale 0.02"
}

# Experimental checkpoints belong under output/. Stage the explicitly selected
# file alongside source instead of requiring a copy into the production package.
$modelIndex = [Array]::IndexOf($EvaluationArgs, "--scene-crossing-model")
if ($modelIndex -lt 0 -or $modelIndex + 1 -ge $EvaluationArgs.Count) {
    throw "Pass --scene-crossing-model followed by a checkpoint path inside the repository."
}
$modelArgument = $EvaluationArgs[$modelIndex + 1]
$modelPath = [IO.Path]::GetFullPath($(if ([IO.Path]::IsPathRooted($modelArgument)) {
    $modelArgument
} else {
    Join-Path $repoRoot $modelArgument
}))
$rootPrefix = $repoRoot.Path.TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
if (-not $modelPath.StartsWith($rootPrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw "The Passage benchmark checkpoint must be inside the repository."
}
if (-not (Test-Path -LiteralPath $modelPath -PathType Leaf)) {
    throw "Passage benchmark checkpoint does not exist: $modelPath"
}
$modelRelative = $modelPath.Substring($rootPrefix.Length).Replace("\", "/")
$EvaluationArgs[$modelIndex + 1] = $modelRelative

if (-not $Output) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $Output = "pipeline/passage/benchmark/output/jetson/current-runtime-$stamp.json"
}
$outputPath = if ([IO.Path]::IsPathRooted($Output)) {
    [IO.Path]::GetFullPath($Output)
}
else {
    [IO.Path]::GetFullPath((Join-Path $repoRoot $Output))
}
$outputParent = Split-Path -Parent $outputPath
if ($outputParent) {
    New-Item -ItemType Directory -Force -Path $outputParent | Out-Null
}

function Quote-BashArgument {
    param([string]$Value)
    return "'" + $Value.Replace("'", "'\''") + "'"
}

$id = [Guid]::NewGuid().ToString("N")
$archive = Join-Path ([IO.Path]::GetTempPath()) "smartcampus-passage-current-$id.tar.gz"
$archiveList = Join-Path ([IO.Path]::GetTempPath()) "smartcampus-passage-current-$id.files.txt"
$remoteArchive = "/tmp/smartcampus-passage-current-$id.tar.gz"
$remoteStage = "/tmp/smartcampus-passage-current-$id"
$remoteReport = "/tmp/smartcampus-passage-current-$id.json"
$remoteTarget = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)"
$preparedRelative = "pipeline/passage/benchmark/output/jetson/prepared-$id.json.gz"
$preparedPath = Join-Path $repoRoot $preparedRelative

try {
    # Native pedestrian simulation belongs on the development host. Replay the
    # exact generated observations on ARM, without installing training tools.
    $localPython = Join-Path $repoRoot ".venv/Scripts/python.exe"
    & $localPython -m pipeline.passage.training.synthetic_runtime_evaluation @EvaluationArgs `
        --prepare-only $preparedPath --report $outputPath
    if ($LASTEXITCODE -ne 0) { throw "Could not prepare the synthetic Passage benchmark observations." }

    # Package the same canonical source set that the evaluator hashes for
    # provenance. Broad directory archives accidentally include multi-gigabyte
    # training caches, benchmark output and production evidence that cannot
    # affect this off-path replay. Keep the selected checkpoint and prepared
    # tape explicit because artifact bindings own those bytes separately.
    $sourcePaths = @(
        & $localPython -c "from pipeline.passage.training.source_binding import source_bindings; print('\n'.join(source_bindings()))"
    ) | Where-Object { $_ -and $_.Trim() }
    if ($LASTEXITCODE -ne 0 -or -not $sourcePaths) {
        throw "Could not enumerate the Passage benchmark source binding."
    }
    $archivePaths = @(
        $sourcePaths
        "pipeline/__init__.py"
        $modelRelative
        $preparedRelative
    ) |
        Sort-Object -Unique
    Set-Content -LiteralPath $archiveList -Value $archivePaths -Encoding ascii

    Push-Location $repoRoot
    try {
        & tar -czf $archive -T $archiveList
        if ($LASTEXITCODE -ne 0) {
            throw "Could not package the current Passage benchmark source."
        }
    }
    finally {
        Pop-Location
    }

    $archiveBytes = (Get-Item -LiteralPath $archive).Length
    Write-Host (
        "Passage benchmark payload: {0:N1} MiB across {1} files" -f `
        ($archiveBytes / 1MB), $archivePaths.Count
    )

    Invoke-JetsonNative "scp" @(
        "-i", $JetsonDefaults.KeyPath,
        "-o", "ConnectTimeout=7",
        "-o", "StrictHostKeyChecking=accept-new",
        $archive,
        "$remoteTarget`:$remoteArchive"
    ) "Could not stage current Passage source on the Jetson"

    $quotedArgs = @($EvaluationArgs | ForEach-Object { Quote-BashArgument $_ })
    $remotePython = "$($JetsonDefaults.RemotePath.TrimEnd('/'))/.venv/bin/python"
    $command = @(
        "set -eu",
        "rm -rf $(Quote-BashArgument $remoteStage)",
        "mkdir -p $(Quote-BashArgument $remoteStage)",
        "tar -xzf $(Quote-BashArgument $remoteArchive) -C $(Quote-BashArgument $remoteStage)",
        "cd $(Quote-BashArgument $remoteStage)",
        "PYTHONPATH=$(Quote-BashArgument "$remoteStage/.") nice -n $Nice $(Quote-BashArgument $remotePython) -m pipeline.passage.training.synthetic_runtime_evaluation $($quotedArgs -join ' ') --prepared-dataset $(Quote-BashArgument $preparedRelative) --report $(Quote-BashArgument $remoteReport)"
    ) -join "`n"
    Invoke-JetsonSshScript -ScriptText $command -FailureMessage "Off-path Passage benchmark failed"

    Invoke-JetsonNative "scp" @(
        "-i", $JetsonDefaults.KeyPath,
        "-o", "ConnectTimeout=7",
        "-o", "StrictHostKeyChecking=accept-new",
        "$remoteTarget`:$remoteReport",
        $outputPath
    ) "Could not pull the off-path Passage benchmark report"

    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $outputPath).Hash.ToLowerInvariant()
    Write-Host "Off-path Passage benchmark complete."
    Write-Host "  Live checkout/services: untouched"
    Write-Host "  Deployment alignment:   not required"
    Write-Host "  Evidence class:         benchmark only, not qualification"
    Write-Host "  Report:                 $outputPath"
    Write-Host "  Report SHA-256:         $hash"
}
finally {
    if (Test-Path -LiteralPath $preparedPath) {
        Remove-Item -Force -LiteralPath $preparedPath
    }
    if (Test-Path -LiteralPath $archive) {
        Remove-Item -Force -LiteralPath $archive
    }
    if (Test-Path -LiteralPath $archiveList) {
        Remove-Item -Force -LiteralPath $archiveList
    }
    $cleanup = "rm -rf $(Quote-BashArgument $remoteStage) $(Quote-BashArgument $remoteArchive) $(Quote-BashArgument $remoteReport)"
    try {
        Invoke-JetsonSshScript -ScriptText $cleanup -FailureMessage "Could not clean temporary Passage benchmark files"
    }
    catch {
        Write-Warning $_
    }
}
