<#
.SYNOPSIS
Freeze the exact actor-linkage review required by prospective passage acceptance.

.DESCRIPTION
This is a post-score-only helper. It derives the hash-bound linkage template
from the current prospective acceptance state and requires an explicit decision
for every emitted event. No event defaults to same-person and omitted events
fail closed.
#>
param(
    [Alias("same-person-event-key")]
    [string[]]$SamePersonEventKey = @(),

    [Alias("wrong-person-event-key")]
    [string[]]$WrongPersonEventKey = @(),

    [Alias("confirm-reviewed-all-events")]
    [switch]$ConfirmReviewedAllEvents,

    [Alias("frozen-dir")]
    [string]$FrozenDir = "pipeline/validation/experiments/passage_research/frozen",

    [string]$Policy = ""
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

if (-not $ConfirmReviewedAllEvents) {
    throw "Refusing actor-linkage freeze without -ConfirmReviewedAllEvents."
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

$before = Invoke-JsonNative -Command $python -Arguments @(
    "-m", $harnessModule,
    "prospective-acceptance-status",
    "--frozen-dir", $frozenRoot,
    "--policy", $policyPath
) -FailureMessage "Prospective acceptance status failed"

if (-not [bool]$before.acceptance_checks.score_coverage_complete) {
    throw "Actor-linkage review cannot be frozen before prospective score coverage is complete."
}
if ([bool]$before.linkage_review.complete) {
    [pscustomobject]@{
        schema_version = 1
        mode = "pilot-passage-freeze-linkage-review"
        changed = $false
        reused = $true
        acceptance = $before
    } | ConvertTo-Json -Depth 16
    exit 0
}

$expectedEventKeys = @($before.linkage_review.template.links | ForEach-Object { [string]$_.event_key })
if ($expectedEventKeys.Count -eq 0) {
    throw "Prospective score emitted no events requiring actor-linkage review."
}
$policySha = [string]$before.policy.sha256
$outputPath = Join-Path $frozenRoot "prospective_actor_linkage_review_$($policySha.Substring(0, 12))_v1.json"

$freezeArgs = @(
    "-m", $harnessModule,
    "freeze-prospective-linkage-review",
    "--frozen-dir", $frozenRoot,
    "--policy", $policyPath,
    "--output", $outputPath,
    "--confirm-reviewed-all-events"
)
foreach ($eventKey in $SamePersonEventKey) {
    $freezeArgs += @("--same-person-event-key", $eventKey)
}
foreach ($eventKey in $WrongPersonEventKey) {
    $freezeArgs += @("--wrong-person-event-key", $eventKey)
}

$review = Invoke-JsonNative -Command $python -Arguments $freezeArgs -FailureMessage "Prospective actor-linkage review freeze failed"
$acceptance = Invoke-JsonNative -Command $python -Arguments @(
    "-m", $harnessModule,
    "prospective-acceptance-status",
    "--frozen-dir", $frozenRoot,
    "--policy", $policyPath,
    "--linkage-review", $outputPath
) -FailureMessage "Post-linkage prospective acceptance status failed"

[pscustomobject]@{
    schema_version = 1
    mode = "pilot-passage-freeze-linkage-review"
    changed = -not [bool]$review.reused
    review_path = $outputPath
    review_sha256 = (Get-FileHash -LiteralPath $outputPath -Algorithm SHA256).Hash.ToLowerInvariant()
    reviewed_event_count = $expectedEventKeys.Count
    acceptance = $acceptance
    next_action = if ([bool]$acceptance.acceptance_complete) {
        if ([bool]$acceptance.pass) { "prospective_acceptance_passed" } else { "prospective_acceptance_failed" }
    } else {
        "inspect_incomplete_acceptance_status"
    }
} | ConvertTo-Json -Depth 16
