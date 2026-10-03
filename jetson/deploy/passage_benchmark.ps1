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
.\dev.ps1 jetson passage-benchmark -Output output/passage/jetson/candidate.json --scene-crossing-model pipeline/src/smartcampus/passage/scene_crossing_p048_lived_in_goal_worlds.pt --scale 0.02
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
    Write-Host "  .\\dev.ps1 jetson passage-benchmark -Output output/passage/jetson/candidate.json --scene-crossing-model <model> [synthetic evaluator args]"
    Write-Host "  Internally stages smartcampus.passage.training.synthetic_runtime_evaluation; it is not a separate public Passage command."
    Write-Host "  Current source is staged under /tmp; live checkout and services are untouched."
    return
}
if (-not $EvaluationArgs -or $EvaluationArgs.Count -eq 0) {
    throw "Pass synthetic evaluator arguments, for example --scene-crossing-model <model> --scale 0.02"
}

if (-not $Output) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $Output = "output/passage/jetson/current-runtime-$stamp.json"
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
$remoteArchive = "/tmp/smartcampus-passage-current-$id.tar.gz"
$remoteStage = "/tmp/smartcampus-passage-current-$id"
$remoteReport = "/tmp/smartcampus-passage-current-$id.json"
$remoteTarget = "$($JetsonDefaults.User)@$($JetsonDefaults.HostName)"
$preparedRelative = "output/passage/jetson/prepared-$id.json.gz"
$preparedPath = Join-Path $repoRoot $preparedRelative

try {
    # Native pedestrian simulation belongs on the development host. Replay the
    # exact generated observations on ARM, without installing training tools.
    $localPython = Join-Path $repoRoot ".venv/Scripts/python.exe"
    & $localPython -m smartcampus.passage.training.synthetic_runtime_evaluation @EvaluationArgs `
        --prepare-only $preparedPath --report $outputPath
    if ($LASTEXITCODE -ne 0) { throw "Could not prepare the synthetic Passage benchmark observations." }
    Push-Location $repoRoot
    try {
        & tar -czf $archive `
            --exclude="pipeline/src/smartcampus/face/models" `
            --exclude="pipeline/src/smartcampus/person/models" `
            --exclude="*/__pycache__" `
            pipeline/src/smartcampus `
            pipeline/validation/reconstructions `
            $preparedRelative `
            config.json `
            dev.ps1
        if ($LASTEXITCODE -ne 0) {
            throw "Could not package the current Passage benchmark source."
        }
    }
    finally {
        Pop-Location
    }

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
        "PYTHONPATH=$(Quote-BashArgument "$remoteStage/pipeline/src") nice -n $Nice $(Quote-BashArgument $remotePython) -m smartcampus.passage.training.synthetic_runtime_evaluation $($quotedArgs -join ' ') --prepared-dataset $(Quote-BashArgument $preparedRelative) --report $(Quote-BashArgument $remoteReport)"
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
    $cleanup = "rm -rf $(Quote-BashArgument $remoteStage) $(Quote-BashArgument $remoteArchive) $(Quote-BashArgument $remoteReport)"
    try {
        Invoke-JetsonSshScript -ScriptText $cleanup -FailureMessage "Could not clean temporary Passage benchmark files"
    }
    catch {
        Write-Warning $_
    }
}
