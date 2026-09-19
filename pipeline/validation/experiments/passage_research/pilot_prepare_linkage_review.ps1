<#
.SYNOPSIS
Render synchronized post-score camera sheets for prospective actor-linkage review.

.DESCRIPTION
This helper is deliberately post-score only. It resolves the active frozen Passage
prospective policy, verifies the exact frozen camera media, and renders A|B
context around every emitted event in the hash-bound linkage template. The
packet never decides same-person vs wrong-person and is not acceptance evidence.
Use freeze-linkage-review after visually classifying every event.
#>
param(
    [string]$Media = "output/automatic_recordings",

    [Alias("frozen-dir")]
    [string]$FrozenDir = "pipeline/validation/experiments/passage_research/frozen",

    [string]$Policy = "",

    [Alias("output-root")]
    [string]$OutputRoot = "output/passage_validation",

    [Alias("context-seconds")]
    [ValidateRange(0.1, 10.0)]
    [double]$ContextSeconds = 1.5
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
$policyHelper = Join-Path $PSScriptRoot "pilot_policy.ps1"
$harnessModule = "pipeline.validation.experiments.passage_research.pilot_auto_passage_harness"

function Resolve-RepoPath {
    param([Parameter(Mandatory = $true)][string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) { return [System.IO.Path]::GetFullPath($Path) }
    return [System.IO.Path]::GetFullPath((Join-Path $repoRoot $Path))
}

function Invoke-JsonNative {
    param(
        [Parameter(Mandatory = $true)][string]$Command,
        [Parameter(Mandatory = $true)][object[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$FailureMessage
    )
    $lines = @(& $Command @Arguments)
    if ($LASTEXITCODE -ne 0) { throw "$FailureMessage (exit $LASTEXITCODE)" }
    $text = ($lines | ForEach-Object { [string]$_ }) -join "`n"
    if (-not $text.Trim()) { throw "$FailureMessage returned no JSON output." }
    try { return $text | ConvertFrom-Json }
    catch { throw "$FailureMessage returned invalid JSON: $($_.Exception.Message)" }
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python virtual environment is missing: $python"
}
if (-not (Test-Path -LiteralPath $policyHelper -PathType Leaf)) {
    throw "Prospective policy helper is missing: $policyHelper"
}

. $policyHelper
$policyPath = if ($Policy) {
    Resolve-RepoPath $Policy
}
else {
    [string](Get-PilotActiveProspectivePolicy -RepoRoot $repoRoot).path
}
$frozenRoot = Resolve-RepoPath $FrozenDir
$mediaRoot = Resolve-RepoPath $Media
$outputRootPath = Resolve-RepoPath $OutputRoot
$policySha = (Get-FileHash -LiteralPath $policyPath -Algorithm SHA256).Hash.ToLowerInvariant()
$outputDir = Join-Path $outputRootPath "prospective_linkage_review_packet_$($policySha.Substring(0, 12))"

$acceptance = Invoke-JsonNative -Command $python -Arguments @(
    "-m", $harnessModule,
    "prospective-acceptance-status",
    "--frozen-dir", $frozenRoot,
    "--policy", $policyPath
) -FailureMessage "Prospective acceptance status failed"
if (-not [bool]$acceptance.acceptance_checks.score_coverage_complete) {
    throw "Actor-linkage review packet requires complete prospective score coverage."
}

$packet = Invoke-JsonNative -Command $python -Arguments @(
    "-m", $harnessModule,
    "prepare-prospective-linkage-review",
    "--frozen-dir", $frozenRoot,
    "--policy", $policyPath,
    "--media", $mediaRoot,
    "--output-dir", $outputDir,
    "--context-seconds", $ContextSeconds
) -FailureMessage "Prospective actor-linkage review packet preparation failed"
$packet | ConvertTo-Json -Depth 16
